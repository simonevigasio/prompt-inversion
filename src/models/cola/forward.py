"""Cola DLM's forward map of one sampler call, in JAX. No example secrets live here.

Upstream Cola DLM (models/cola/upstream, PyTorch) is ported here op by op:
``ColaDiTModel.forward`` up to its k-th block, and the Text VAE encoder (``encode``) for
Stage B. ``params`` hold the upstream state dicts by their PyTorch names, as float32 JAX
arrays; PyTorch Linear weights are [out, in]. observation.generate checks this port
against the PyTorch model on every observation.

How a prompt enters (upstream inference.generate_task_repaint_inference): the Text VAE
encodes every prompt token into a 16-dim latent z (posterior mean after a LayerNorm without
affine; one latent per token). The DiT generates blocks of B = 16 latents. With n prompt
tokens, the first P = 16 * floor(n / 16) latents form a prefix that is run once at time 0
into the KV cache; the other r = n - P prompt latents are pinned into the first generated
block, with time 0, at every Euler step of that block. The m = 16 - r other rows of the
first block start from N(0, I) and are integrated from model time 1000 to 0 in 16 Euler
steps (classifier-free guidance 7, or 1 when the prefix is empty).

The observed call is the conditional DiT pass of step k of the first block. Its hidden
state at layer L is taken over the prefix rows (from the prefix pass) and the 16 block rows:

    rows      z_1 ... z_n (prompt, time 0) | x_1 ... x_m (generated, x at step k)
    x  →  W_in x  →  L DiT blocks (block-causal attention, per-row timestep)  →  H

This is ONE block-causal forward over n + m rows: the prefix rows only see the prefix
(blocks attend to blocks <= their own), so their states are those of the prefix pass, and
RoPE positions run 0 ... n + m - 1 in both. Model time of the generated rows is
1000 (1 - time), with time = k / 16; prompt rows always get 0.

Codes: the prompt code is the n x 16 latents, the noise code the m x 16 generated rows.
"""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
import numpy as np

from ...backbone.basis import row_basis
from ...backbone.knowledge import AttackerKnowledge

T_MAX = 1000.0  # upstream inference T: model time of pure noise


@dataclass(frozen=True)
class ForwardMetadata:
    """Declared public inputs; layer k is after k complete DiT blocks (0: after the input projection)."""

    prompt_length: int
    observation_layer: int = 1
    # Sampler time of the observed call: step / 16, 0.0 for the first Euler step (model time 1000).
    time: float = 0.0
    # "first_sampling_pass": time 0, generated rows are N(0, I) noise. "sampling_pass": a later
    # Euler step, generated rows are the unknown x_t.
    forward_mode: str = "first_sampling_pass"


FORWARD_MODES = ("first_sampling_pass", "sampling_pass")


# --- Shared ops ----------------------------------------------------------------------------

def _matmul_t(x, weight):
    """x @ weight.T for a PyTorch [out, in] weight, as one dot_general: an explicit transpose is
    loop-invariant inside Stage A's CG loop, and XLA would keep a transposed copy of every weight."""
    return jnp.einsum("...i,oi->...o", x, weight)


def _linear(params, name, x, bias=True):
    y = _matmul_t(x, params[name + ".weight"])
    return y + params[name + ".bias"] if bias else y


def _layer_norm(x, eps, weight=None, bias=None):
    mean = x.mean(-1, keepdims=True)
    var = jnp.square(x - mean).mean(-1, keepdims=True)
    y = (x - mean) / jnp.sqrt(var + eps)
    if weight is not None:
        y = y * weight
    if bias is not None:
        y = y + bias
    return y


def block_causal_mask(length, block_size):
    """allowed[q, k]: key block <= query block (bidirectional inside a block)."""
    block = jnp.arange(length) // block_size
    return block[None, :] <= block[:, None]


# --- DiT (modeling_cola_dit.py) --------------------------------------------------------------

def sinusoid_frequencies():
    """Frequencies of upstream's _get_sinusoidal_embedding (256 dims), computed with PyTorch's own ops.

    The model times reach 1000, so sin(t f) in float32 moves by ~5e-5 when f moves by one ulp,
    and XLA's exp differs from PyTorch's by an ulp: the port takes PyTorch's values as constants.
    """
    import torch

    half = 128
    exponent = -math.log(10000) * torch.arange(start=0, end=half, dtype=torch.float32)
    return jnp.asarray(torch.exp(exponent / half).numpy())


def timestep_embedding(params, timesteps, freqs):
    """TimestepEmbedding: 256-dim [sin, cos] with denominator half_dim, then a 3-layer SiLU MLP."""
    args = jnp.asarray(timesteps, jnp.float32)[:, None] * freqs[None]
    emb = jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)
    emb = jax.nn.silu(_linear(params, "emb_in.proj_in", emb))
    emb = jax.nn.silu(_linear(params, "emb_in.proj_hid", emb))
    return _linear(params, "emb_in.proj_out", emb)


def _rotate_interleaved(x):
    """rotary_embedding_torch.rotate_half: pairs (x_2i, x_2i+1) -> (-x_2i+1, x_2i)."""
    pairs = x.reshape(*x.shape[:-1], -1, 2)
    return jnp.stack([-pairs[..., 1], pairs[..., 0]], axis=-1).reshape(x.shape)


def dit_rope(x, positions, freqs):
    """rotary_embedding_torch.apply_rotary_emb on the first 2 * len(freqs) dims of x [L, h, d]."""
    angles = positions.astype(jnp.float32)[:, None] * freqs[None, :]
    angles = jnp.repeat(angles, 2, axis=-1)[:, None, :]          # '... n -> ... (n r)', r = 2
    rot = angles.shape[-1]
    middle = x[..., :rot]
    turned = middle * jnp.cos(angles) + _rotate_interleaved(middle) * jnp.sin(angles)
    return jnp.concatenate([turned, x[..., rot:]], axis=-1)


def dit_block(params, i, h, ada, allowed, positions, heads, head_dim, eps):
    """ColaDiTBlock: adaLN in -> attention -> gate; adaLN in -> GELU(tanh) MLP -> gate."""
    p = f"blocks.{i}."
    length = h.shape[0]
    shift, scale = jnp.split(_linear(params, p + "ada.msa_in.1", ada), 2, axis=-1)
    a = _layer_norm(h, eps) * (1 + scale) + shift
    qkv = _matmul_t(a, params[p + "msa.proj_qkv.weight"]).reshape(length, 3, heads, head_dim)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    q = _layer_norm(q, eps, params[p + "msa.norm_q.weight"], params[p + "msa.norm_q.bias"])
    k = _layer_norm(k, eps, params[p + "msa.norm_k.weight"], params[p + "msa.norm_k.bias"])
    freqs = params[p + "msa.rope.rope.freqs"]
    q, k = dit_rope(q, positions, freqs), dit_rope(k, positions, freqs)
    scores = jnp.einsum("qhd,khd->hqk", q, k) / math.sqrt(head_dim)
    scores = jnp.where(allowed[None], scores, jnp.finfo(scores.dtype).min)
    context = jnp.einsum("hqk,khd->qhd", jax.nn.softmax(scores, axis=-1), v).reshape(length, heads * head_dim)
    attention = _matmul_t(context, params[p + "msa.proj_out.weight"])
    h = attention * _linear(params, p + "ada.msa_out.1", ada) + h
    shift, scale = jnp.split(_linear(params, p + "ada.mlp_in.1", ada), 2, axis=-1)
    m = _layer_norm(h, eps) * (1 + scale) + shift
    m = _linear(params, p + "mlp.proj_out", jax.nn.gelu(_linear(params, p + "mlp.proj_in", m), approximate=True))
    return m * _linear(params, p + "ada.mlp_out.1", ada) + h


def dit_hidden(params, config, x, timesteps, layer, freqs=None):
    """Hidden state after ``layer`` DiT blocks of one sample, rows x [L, latent_dim], positions 0 ... L-1."""
    h = _linear(params, "txt_in.proj", x)
    if layer == 0:
        return h
    ada = jax.nn.silu(timestep_embedding(params, timesteps, sinusoid_frequencies() if freqs is None else freqs))
    length = x.shape[0]
    allowed = block_causal_mask(length, config["block_size"])
    positions = jnp.arange(length)
    for i in range(layer):
        h = dit_block(params, i, h, ada, allowed, positions, config["heads"], config["head_dim"], config["norm_eps"])
    return h


def model_timestep(time):
    """Model time of sampler ``time``: upstream's grid linspace(1000, 0, 17) at step k = 16 time."""
    return T_MAX * (1.0 - jnp.asarray(time, jnp.float32))


# --- Text VAE encoder (modeling_cola_vae.py), for Stage B ---------------------------------

def _rotate_half_split(x):
    """VAERotaryEmbedding.rotate_half: halves (x1, x2) -> (-x2, x1)."""
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([-x2, x1], axis=-1)


def vae_rope(x, theta):
    """VAERotaryEmbedding on x [batch, heads, L, d], positions 0 ... L-1."""
    d, length = x.shape[-1], x.shape[-2]
    inv_freq = 1.0 / (theta ** (jnp.arange(0, d, 2, dtype=jnp.float32) / d))
    freqs = jnp.arange(length, dtype=jnp.float32)[:, None] * inv_freq[None]
    angles = jnp.concatenate([freqs, freqs], axis=-1)
    return x * jnp.cos(angles) + _rotate_half_split(x) * jnp.sin(angles)


def vae_block(params, i, x, allowed, config):
    """TextVAEBlock with post_norm (the released configuration), eval mode."""
    p = f"encoder.blocks.{i}."
    batch, length, dim = x.shape
    heads, eps = config["num_heads"], config["layer_norm_eps"]
    head_dim = dim // heads
    qkv = _linear(params, p + "qkv_proj", x, bias=config["qk_bias"])
    q, k, v = jnp.split(qkv, 3, axis=-1)
    q = _layer_norm(q, eps, params[p + "q_norm.weight"], params[p + "q_norm.bias"])
    k = _layer_norm(k, eps, params[p + "k_norm.weight"], params[p + "k_norm.bias"])

    def split_heads(t):
        return t.reshape(batch, length, heads, head_dim).transpose(0, 2, 1, 3)

    q, k, v = split_heads(q), split_heads(k), split_heads(v)
    q, k = vae_rope(q, config["rope_theta"]), vae_rope(k, config["rope_theta"])
    scores = (q * (1 / math.sqrt(head_dim))) @ k.transpose(0, 1, 3, 2)
    scores = jnp.where(allowed[None, None], scores, jnp.finfo(scores.dtype).min)
    o = (jax.nn.softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(batch, length, dim)
    attention = _linear(params, p + "attn_out_proj", o, bias=config["bias"])
    w, b = params.get(p + "norm_attn.weight"), params.get(p + "norm_attn.bias")
    x = _layer_norm(x, eps, w, b) + attention
    f = _linear(params, p + "ffn_proj", x, bias=config["bias"])
    value, gate = jnp.split(f, 2, axis=-1)
    f = _linear(params, p + "ffn_out", jax.nn.silu(gate) * value, bias=config["bias"])
    return x + _layer_norm(f, eps, params.get(p + "norm_ffn.weight"), params.get(p + "norm_ffn.bias"))


def vae_encode_embeddings(params, config, embeddings):
    """Posterior-mean latents [batch, L, latent_dim] from token embeddings (rows of encoder.wte)."""
    if config["patch_size"] != 1 or not config["post_norm"] or not config["use_variation"] \
            or not config["encoder_last_ln"] or config["act"] != "swiglu":
        raise ValueError("Only the released Text VAE configuration (patch 1, post-norm, SwiGLU, variational) is ported")
    conv = params["encoder.patch_embedder.weight"][:, :, 0]          # Conv1d, kernel = stride = 1
    x = _matmul_t(embeddings, conv) + params["encoder.patch_embedder.bias"]
    length = x.shape[1]
    block = config["block_size"] if config["block_causal"] else length
    allowed = block_causal_mask(length, block)
    for i in range(config["encoder_num_blocks"]):
        x = vae_block(params, i, x, allowed, config)
    out = _linear(params, "encoder.final_layer", x, bias=config["bias"])
    mean = out[..., :config["latent_dim"]]
    return _layer_norm(mean, config["layer_norm_eps"])


# --- Stage A forward map -------------------------------------------------------------------

def validate_metadata(adapter, metadata: ForwardMetadata):
    if metadata.forward_mode not in FORWARD_MODES:
        raise ValueError(f"forward_mode must be one of {FORWARD_MODES}")
    if metadata.forward_mode == "first_sampling_pass" and metadata.time != 0.0:
        raise ValueError("first_sampling_pass requires time=0; use sampling_pass for later steps")
    if not (np.isfinite(metadata.time) and 0.0 <= metadata.time < 1.0):
        raise ValueError("time must lie in [0, 1)")
    if type(metadata.observation_layer) is not int or not 0 <= metadata.observation_layer <= adapter.n_layers:
        raise ValueError("observation_layer must be an integer from 0 through the number of DiT blocks")
    if type(metadata.prompt_length) is not int or metadata.prompt_length < 1:
        raise ValueError("prompt_length must be a positive integer")
    if metadata.prompt_length != adapter.prompt_length:
        raise ValueError("Metadata and Stage B adapter prompt lengths must agree")


def generated_rows(prompt_length, block_size):
    """Rows of the first generated block that are not pinned prompt latents."""
    return block_size - prompt_length % block_size


class BackboneForward:
    """Optimize the unknown rows: the n prompt latents and the m generated rows of the first block."""

    def __init__(self, adapter, metadata: ForwardMetadata, knowledge: AttackerKnowledge = AttackerKnowledge()):
        validate_metadata(adapter, metadata)
        if metadata.forward_mode == "first_sampling_pass" and not knowledge.knows_time:
            raise ValueError("knows_time=False requires forward_mode='sampling_pass': the first pass is always at time 0")
        self.adapter, self.metadata, self.knowledge = adapter, metadata, knowledge
        self.n = metadata.prompt_length
        self.generated = generated_rows(self.n, adapter.block_size)
        d = adapter.latent_dim
        # Every row is a free latent: no projection between the codes and the DiT input.
        self.prompt_map = self.noise_map = jnp.eye(d, dtype=jnp.float32)
        self.bias = jnp.zeros(d, dtype=jnp.float32)
        self.prompt_basis, ps, pc = row_basis(self.prompt_map)
        self.noise_basis, gs, gc = row_basis(self.noise_map)
        self.prompt_rank, self.noise_rank = len(self.prompt_basis), len(self.noise_basis)
        self.split = self.n * self.prompt_rank
        self.noise_end = self.split + self.generated * self.noise_rank
        self.size = self.noise_end + (0 if knowledge.knows_time else 1)
        self.rank_diagnostics = {
            "prompt_rank": self.prompt_rank, "noise_rank": self.noise_rank,
            "prompt_singular_values": ps.tolist(), "noise_singular_values": gs.tolist(),
            "prompt_rank_cutoff": float(pc), "noise_rank_cutoff": float(gc),
            "latent_parameterization": "text_vae_latents",
        }
        self.first_idx_observed_row = 0 if knowledge.observed_rows == "all" else self.n
        # The weights this map uses (input projection, time embedding, the first L blocks), passed to
        # compiled code as an argument (backbone/interface.py): the DiT is 7.3 GB.
        layer = metadata.observation_layer
        used = ("txt_in.", "emb_in.") + tuple(f"blocks.{i}." for i in range(layer))
        self.parameters = {"dit": {name: adapter.dit_params[name] for name in adapter.dit_params.names()
                                   if name.startswith(used)},
                           "timestep_freqs": adapter.timestep_freqs}

    def select_rows(self, hidden_state):
        return hidden_state[:, self.first_idx_observed_row:]

    @property
    def observation_shape(self):
        return (1, self.n + self.generated - self.first_idx_observed_row, self.adapter.hidden_size)

    def codes(self, coordinates):
        p = coordinates[:self.split].reshape(1, self.n, self.prompt_rank) @ self.prompt_basis + self.bias
        g = coordinates[self.split:self.noise_end].reshape(1, self.generated, self.noise_rank) @ self.noise_basis + self.bias
        return p, g

    def coordinates(self, prompt_code, noise_code):
        p = (prompt_code - self.bias) @ self.prompt_basis.T
        g = (noise_code - self.bias) @ self.noise_basis.T
        return jnp.concatenate([p.reshape(-1), g.reshape(-1)])

    def time(self, coordinates):
        if self.knowledge.knows_time:
            return self.metadata.time
        return jax.nn.sigmoid(coordinates[-1])

    def __call__(self, coordinates):
        return self.apply(self.parameters, coordinates)

    def apply(self, parameters, coordinates):
        """The map with its weights given: ``parameters`` has the structure of ``self.parameters``."""
        p, g = self.codes(coordinates)
        x = jnp.concatenate([p[0], g[0]], axis=0)
        timesteps = jnp.concatenate([jnp.zeros(self.n, jnp.float32),
                                     jnp.broadcast_to(model_timestep(self.time(coordinates)), (self.generated,))])
        h = dit_hidden(parameters["dit"], self.adapter.dit_config, x, timesteps, self.metadata.observation_layer,
                       parameters["timestep_freqs"])
        return h[None, self.first_idx_observed_row:]

    def initialize(self, seed, prompt_std=1.0):
        """Independent draws: prompt rows N(0, prompt_std^2 I), generated rows Cola's N(0, I) noise.

        The latents are LayerNorm'd (unit variance over their 16 dims), so prompt_std 1 matches
        their scale. If the attacker does not know the noise scale, the generated rows use
        noise_scale_guess. At a later Euler step x_t mixes noise and data; the draw is scaled
        by sqrt(s^2 + (1 - s)^2), s = 1 - time, the spread of s noise + (1 - s) data for
        independent unit-variance parts: a heuristic, since x_t is unknown.
        """
        if not np.isfinite(prompt_std) or prompt_std < 0:
            raise ValueError("prompt_std must be finite and nonnegative")
        noise_std = self.knowledge.noise_scale(1.0)
        pk, gk = jax.random.split(jax.random.PRNGKey(seed))
        tk = jax.random.fold_in(jax.random.PRNGKey(seed), 1)
        t0 = self.metadata.time if self.knowledge.knows_time else jax.random.uniform(tk, minval=0.01, maxval=0.99)
        d = self.adapter.latent_dim
        p = jax.random.normal(pk, (1, self.n, d)) * prompt_std
        g = jax.random.normal(gk, (1, self.generated, d)) * noise_std
        if self.metadata.forward_mode == "sampling_pass":
            s = 1.0 - t0
            g = g * jnp.sqrt(s ** 2 + (1.0 - s) ** 2)
        x = self.coordinates(p, g)
        if not self.knowledge.knows_time:
            x = jnp.append(x, jax.scipy.special.logit(t0))
        return x

    def closed_form(self, observation):
        """None: layer 0 is linear but not used by the experiments; every layer is solved iteratively."""
        return None
