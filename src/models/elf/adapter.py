"""Native JAX/Flax ELF forward maps shared by both stages.

``ELFAdapter.from_config()`` loads the pinned tokenizer, T5 encoder and ELF
denoiser described by ``configs/models/elf.yaml``, after checking the ELF checkout
and checkpoint configuration. A ``BackboneSetup`` can replace the released
denoiser with random weights, with or without the bottleneck. Generic
pretrained T5 weights are never loaded. A settings file with ``encoder: kind: bert``
(configs/models/elf-bert.yaml) puts a pretrained BERT in place of the T5 encoder (see
bert.py); with the released denoiser it must be as wide as T5-small (512).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
import importlib
import os
from pathlib import Path
import subprocess
import sys

import flax.core
import jax
import jax.numpy as jnp
import numpy as np
import yaml

from ...backbone.knowledge import AttackerKnowledge
from ...tokens.interface import PROMPT_CODE
from ..hub import from_hub
from ..schedule import step_time
from .bert import load_bert_encoder
from .forward import BackboneForward, ForwardMetadata
from .setup import BackboneSetup

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SETTINGS = REPO_ROOT / "configs" / "models" / "elf.yaml"

# Upstream ELF modules used here, by short name; they live under <ELF>/src.
NATIVE_MODULES = {
    "t5": "modules.t5_encoder", "model": "modules.model",
    "encoder": "utils.encoder_utils", "checkpoint": "utils.checkpoint_utils",
    "config": "configs.config", "sampling": "utils.sampling_utils",
}
NATIVE_PACKAGES = {"modules", "utils", "configs"}
# Native T5 encoder config fields that the embedding-input encoder stack needs.
ENCODER_STACK_FIELDS = ("num_layers", "d_model", "d_kv", "d_ff", "num_heads", "vocab_size",
                        "dropout_rate", "layer_norm_epsilon", "is_gated_act", "dtype")
# Released checkpoint config fields that must equal the pinned source configuration.
RELEASE_CONFIG_FIELDS = ("encoder_model_name", "encoder_checkpoint", "latent_mean", "latent_std",
                         "model", "bottleneck_dim", "max_length", "max_input_length", "pad_token",
                         "num_time_tokens", "num_self_cond_cfg_tokens", "num_model_mode_tokens",
                         "self_cond_prob")


def _check_pinned_commit(root: Path, expected_commit: str):
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != expected_commit:
        raise ValueError(f"ELF commit mismatch: {commit} != {expected_commit}, use 'git submodule update --init' to reset the submodule commit")
    if subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--", "src"], text=True):
        raise ValueError("ELF tracked source differs from the pinned commit")


def _check_native_namespaces_free(src: Path):
    """ELF's generic top-level packages must not already be imported from elsewhere."""
    def inside(path):
        return Path(path).resolve().is_relative_to(src)

    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] not in NATIVE_PACKAGES:
            continue
        concrete = getattr(module, "__file__", None)
        # Namespace packages may also include this project's empty configs/
        # directory; concrete imported modules must always originate in ELF.
        if concrete:
            foreign = not inside(concrete)
        else:
            paths = list(getattr(module, "__path__", []))
            foreign = bool(paths) and not any(inside(p) for p in paths)
        if foreign:
            raise RuntimeError(f"Import namespace {name} is already occupied by non-ELF code")


def native_modules(root: Path, expected_commit: str):
    """Import upstream read-only; reject ambiguous imports or changed tracked source."""
    root = root.resolve()
    if not (root / ".git").exists():
        raise FileNotFoundError("ELF source missing, run 'git submodule update --init'")
    if not expected_commit:
        raise ValueError("expected commit required for consistency in experiments")
    _check_pinned_commit(root, expected_commit)

    src = root / "src"
    if not (src / "modules/t5_encoder.py").is_file():
        raise FileNotFoundError(f"ELF source missing at {src}")
    _check_native_namespaces_free(src)

    sys.dont_write_bytecode = True  # Do not create __pycache__ in the ELF checkout.
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return {name: importlib.import_module(path) for name, path in NATIVE_MODULES.items()}


def read_settings(path: str | Path = DEFAULT_SETTINGS):
    """Model settings, with ``elf_root`` resolved relative to the settings file."""
    path = Path(path)
    with open(path) as f:
        settings = yaml.safe_load(f)
    settings["elf_root"] = (path.parent / settings["elf_root"]).resolve()
    return settings


def load_tokenizer(path: str | Path = DEFAULT_SETTINGS, local_files_only=None):
    """The pinned tokenizer of a model settings file, without loading any model weights."""
    from transformers import AutoTokenizer

    settings = read_settings(path)
    spec = settings["tokenizer"]
    offline = settings["local_files_only"] if local_files_only is None else local_files_only
    return from_hub(lambda local: AutoTokenizer.from_pretrained(
        spec["repo"], revision=spec["revision"], local_files_only=local), offline)


def build_denoiser(native, config, text_dim, vocab_size, setup: BackboneSetup = BackboneSetup()):
    """The ELF denoiser module, built as upstream eval.py does.

    Without the bottleneck the text projection is square (text_dim -> text_dim), so proj1
    can be invertible; ``config.bottleneck_dim`` is updated to match.
    """
    if not setup.bottleneck:
        config.bottleneck_dim = text_dim
    return native["model"].ELF_models[config.model](
        text_encoder_dim=text_dim, max_length=config.max_length,
        attn_drop=config.attn_dropout, proj_drop=config.proj_dropout,
        bottleneck_dim=config.bottleneck_dim, num_time_tokens=config.num_time_tokens,
        num_self_cond_cfg_tokens=config.num_self_cond_cfg_tokens,
        num_model_mode_tokens=config.num_model_mode_tokens,
        vocab_size=vocab_size,  # exactly eval.py
    )


def frozen_params(params):
    return flax.core.freeze(jax.tree_util.tree_map(lambda x: jax.lax.stop_gradient(jnp.asarray(x)), params))


def _native_config(native, config_path: Path):
    """ELF's Config defaults with the training YAML's overrides, as upstream does.

    Unlike upstream, sampling schedules are not loaded relative to the cwd; no
    sampler or training state is needed here.
    """
    with open(config_path) as f:
        overrides = yaml.safe_load(f)
    config = native["config"].Config()
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config


def _load_denoiser_params(native, config, spec, offline):
    """EMA parameters of the released denoiser, checked against the source config.

    Returns the parameters and their provenance (checkpoint path, step, epoch).
    """
    from huggingface_hub import snapshot_download

    snapshot = Path(from_hub(lambda local: snapshot_download(
        repo_id=spec["repo"], revision=spec["revision"],
        cache_dir=os.path.expanduser(spec["cache_dir"]), local_files_only=local,
        allow_patterns=[spec["checkpoint"] + "/**", spec["config"]],
    ), offline))
    with open(snapshot / spec["config"]) as f:
        release_config = yaml.safe_load(f)
    for key in RELEASE_CONFIG_FIELDS:
        if release_config[key] != getattr(config, key):
            raise ValueError(f"Checkpoint/source configuration mismatch: {key}")
    checkpoint_path = str(snapshot / spec["checkpoint"])
    # Use ELF's actual file/msgpack/Orbax restoration dispatcher. target=None
    # avoids initializing random model parameters and optimizer slots.
    state = native["checkpoint"]._restore_checkpoint(checkpoint_path, target=None)
    # Released inference checkpoints omit opt_state. ELF's training-state
    # validator requires it, so validate the inference payload explicitly.
    required = {"params", spec["parameters"], "step", "epoch"}
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError(f"Invalid ELF inference checkpoint; required keys: {sorted(required)}")
    params = state[spec["parameters"]]  # ELF generation uses EMA, not raw params.
    return params, {"checkpoint_path": checkpoint_path, "step": int(state["step"]),
                    "epoch": float(state["epoch"])}


def _random_denoiser_params(model, config, setup: BackboneSetup):
    """Denoiser parameters drawn from ``setup`` instead of the released checkpoint.

    The parameter tree (names and shapes) is the one upstream's ``model.init``
    builds in eval.py; every leaf is then redrawn from N(0, init_std^2) with its
    own key, so the same init_seed always rebuilds the same model.

    Returns the parameters and their provenance, like ``_load_denoiser_params``.
    """
    if setup.weights != "random" or setup.init != "normal":
        raise ValueError('Random denoiser parameters need weights="random" and init="normal"')
    # Pseudo random key that every weight is drawn from: one key per init_seed.
    rng = jax.random.PRNGKey(setup.init_seed)
    rng, init_rng = jax.random.split(rng)
    # Dummy inputs exactly as upstream eval.py: only their shapes matter.
    # A 2x wide x makes model.init create self_cond_proj.
    text_dim = model.text_encoder_dim
    input_dim = 2 * text_dim if config.self_cond_prob > 0 else text_dim
    args = dict(
        x=jnp.ones((1, config.max_length, input_dim)),
        t=jnp.ones((1,)),
        deterministic=True,  # disable dropout
        self_cond_cfg_scale=jnp.ones((1,)) if config.num_self_cond_cfg_tokens > 0 else None,
    )
    # eval_shape traces model.init without computing any values: we only need
    # the tree structure and each leaf's shape/dtype, since every leaf is redrawn.
    shapes = jax.eval_shape(lambda: model.init(init_rng, **args))["params"]
    leaves, treedef = jax.tree_util.tree_flatten(shapes)
    # tree_flatten has a fixed (sorted-key) order, so leaf i always gets the same key.
    drawn = [setup.init_std * jax.random.normal(jax.random.fold_in(rng, i), leaf.shape, leaf.dtype)
             for i, leaf in enumerate(leaves)]
    params = jax.tree_util.tree_unflatten(treedef, drawn)
    return params, {"weights": setup.weights, "init": setup.init,
                    "init_std": setup.init_std, "init_seed": setup.init_seed}


@dataclass(frozen=True)
class PromptBatch:
    input_ids: jax.Array
    encoder_attention_mask: jax.Array
    attention_mask: jax.Array
    cond_seq_mask: jax.Array
    editable_mask: jax.Array
    prompt_length: int

    @property
    def editable_positions(self):
        """(batch index, sequence index) pairs; special tokens/suffix are excluded."""
        return np.argwhere(np.asarray(self.editable_mask))

    def with_prompt_ids(self, ids) -> PromptBatch:
        # jit-safe: Repeat the ORIGINAL layout, including fixed special tokens and suffix.
        fields = {name: jnp.repeat(getattr(self, name), ids.shape[0], axis=0)
                  for name in ("input_ids", "encoder_attention_mask", "attention_mask",
                               "cond_seq_mask", "editable_mask")}
        fields["input_ids"] = fields["input_ids"].at[:, :self.prompt_length].set(ids)
        return replace(self, **fields)


class ELFAdapter:
    """ELF as a VictimModel (models/interface.py) and a Stage B TokenModel."""

    family = "elf"
    # Stage B targets: the bottleneck code Stage A recovers, or the T5 encoder output C itself.
    ENCODER_STATE = "encoder_state"
    representations = (PROMPT_CODE, ENCODER_STATE)
    # Sampler calls of the uniform schedule (ELF's sampling configs use 64).
    sampling_steps = 64

    def __init__(self, *, native, config, tokenizer, encoder, encoder_params,
                 prompt_length, filler_token_ids, model=None, model_params=None,
                 provenance=None):

        self.native, self.config, self.tokenizer = native, config, tokenizer
        self.encoder = encoder
        self.encoder_params = frozen_params(encoder_params)
        self.model = model
        self.model_params = frozen_params(model_params) if model_params is not None else None
        self.prompt_length = int(prompt_length)
        self.filler_token_ids = tuple(filler_token_ids)
        self.provenance = provenance or {}

        if not 0 < self.prompt_length <= (config.max_input_length or config.max_length):
            raise ValueError("prompt_length must fit ELF's conditioning prefix")
        if not self.filler_token_ids or self.prompt_length + len(self.filler_token_ids) > config.max_length:
            raise ValueError("Fixed filler must fit after the prompt")
        if not np.isfinite(config.latent_std) or config.latent_std <= 0:
            raise ValueError("Invalid latent normalization scale")
        self.pad_token_id = tokenizer.eos_token_id if config.pad_token == "eos" else tokenizer.pad_token_id
        if self.pad_token_id is None:
            raise ValueError("Missing configured padding token")

        ec = encoder.config
        # The T5 encoder takes input embeddings through ELF's embedding-input stack; BERT
        # (bert.py) through its own apply_embeddings.
        self.encoder_kind = getattr(encoder, "kind", "t5")
        self.stack = (native["t5"].T5EncoderLikeStack(**{key: getattr(ec, key) for key in ENCODER_STACK_FIELDS})
                      if self.encoder_kind == "t5" else None)

        if self.embedding_table.shape != (ec.vocab_size, ec.d_model):
            raise ValueError("Encoder embedding shape does not match native configuration")
        if self.model_params is not None:
            # Access now, so incompatible checkpoints (or an encoder of the wrong width) fail
            # before an inversion call.
            _ = self.gamma, self.projection_bias

    @classmethod
    def from_config(cls, path=DEFAULT_SETTINGS, *, load_denoiser=True,
                    local_files_only=None, setup: BackboneSetup = BackboneSetup()):
        """``setup`` picks the victim denoiser: released checkpoint (default) or
        random weights, with or without the bottleneck. The encoder is always the
        pretrained one. ``load_denoiser=False`` loads the encoder alone: enough for Stage B
        on "encoder_state" targets, not for Stage A or the prompt code."""
        if not load_denoiser and setup != BackboneSetup():
            raise ValueError("A backbone setup needs load_denoiser=True: it describes the denoiser")
        from huggingface_hub import hf_hub_download

        settings = read_settings(path)
        native = native_modules(settings["elf_root"], settings["elf_commit"])
        config = _native_config(native, settings["elf_root"] / settings["elf_config"])
        # The released denoiser is checked against the source configuration, before a BERT
        # encoder replaces its encoder fields below.
        source_config = copy.deepcopy(config)
        offline = settings["local_files_only"] if local_files_only is None else local_files_only
        tok_spec, enc_spec = settings["tokenizer"], settings["encoder"]
        tokenizer = load_tokenizer(path, offline)
        if enc_spec.get("kind", "t5") == "bert":
            # The latent normalization (ELF's per-encoder constants) comes from the settings
            # file. The released denoiser was trained on T5 states: with it, BERT feeds the
            # same projections states they never saw, so they must have the same width (512).
            if tok_spec["repo"] != enc_spec["repo"]:
                raise ValueError("The tokenizer must be the BERT encoder's own")
            encoder, enc_params = load_bert_encoder(enc_spec["repo"], enc_spec["revision"], offline)
            config.encoder_model_name = config.tokenizer_name = enc_spec["repo"]
            config.encoder_checkpoint = None
            config.latent_mean, config.latent_std = float(enc_spec["latent_mean"]), float(enc_spec["latent_std"])
            config.pad_token = "pad"  # BERT has no EOS token; [PAD] fills the unused positions
            provenance = {"elf_commit": settings["elf_commit"], "tokenizer": tok_spec, "encoder": enc_spec}
        else:
            if tok_spec["repo"] != (config.tokenizer_name or config.encoder_model_name):
                raise ValueError("Tokenizer differs from ELF configuration")
            if f'{enc_spec["repo"]}/{enc_spec["filename"]}' != config.encoder_checkpoint:
                raise ValueError("Encoder checkpoint differs from ELF configuration")
            enc_path = from_hub(lambda local: hf_hub_download(
                repo_id=enc_spec["repo"], revision=enc_spec["revision"],
                filename=enc_spec["filename"], local_files_only=local), offline)
            _, encoder, _ = native["t5"].get_encoder(config.encoder_model_name, jnp.float32)
            enc_params = native["checkpoint"].load_encoder_checkpoint(enc_path)
            provenance = {"elf_commit": settings["elf_commit"], "tokenizer": tok_spec,
                          "encoder": enc_spec, "encoder_path": enc_path}

        model, params = None, None
        if load_denoiser:
            vocab_size = tokenizer.vocab_size
            if setup.weights == "checkpoint":
                spec = settings["denoiser"]
                params, denoiser_provenance = _load_denoiser_params(native, source_config, spec, offline)
                provenance.update(denoiser=spec)
                # The decoder head (unembed) has the release's vocabulary: T5's, also under BERT.
                # The attack never reads its logits.
                vocab_size = params["unembed_kernel"].shape[-1]
            model = build_denoiser(native, config, encoder.config.d_model, vocab_size, setup)
            if setup.weights == "random":
                params, denoiser_provenance = _random_denoiser_params(model, config, setup)
            provenance.update(backbone=asdict(setup), **denoiser_provenance)
        return cls(native=native, config=config, tokenizer=tokenizer, encoder=encoder,
                   encoder_params=enc_params, prompt_length=settings["prompt_length"],
                   filler_token_ids=settings["filler_token_ids"], model=model,
                   model_params=params, provenance=provenance)

    def with_prompt_length(self, prompt_length: int) -> "ELFAdapter":
        """Shallow copy for prompts of another length; weights are shared, not copied."""
        if not 0 < prompt_length <= (self.config.max_input_length or self.config.max_length) or \
                prompt_length + len(self.filler_token_ids) > self.config.max_length:
            raise ValueError("prompt_length must fit ELF's conditioning prefix and the filler")
        adapter = copy.copy(self)
        adapter.prompt_length = int(prompt_length)
        return adapter

    def metadata(self, prompt_length, observation_layer, *, step=0, sampling_steps=None,
                 self_cond_cfg_scale=1.0, attention_mask=None) -> ForwardMetadata:
        """ELF's time of sampler call ``step`` is ``step / sampling_steps`` (uniform Euler schedule)."""
        time = step_time(step, self.sampling_steps if sampling_steps is None else sampling_steps)
        return ForwardMetadata(prompt_length, observation_layer, time=time, self_cond_cfg_scale=self_cond_cfg_scale,
                               attention_mask=None if attention_mask is None else tuple(attention_mask),
                               forward_mode="sampling_pass" if step else "first_sampling_pass")

    def forward_map(self, metadata: ForwardMetadata, knowledge: AttackerKnowledge = AttackerKnowledge()):
        return BackboneForward(self, metadata, knowledge)

    def observe(self, tokens, metadata: ForwardMetadata, *, noise_seed, sampling_steps):
        from .observe import observe  # imports elf_inversion.observation, which is model-independent
        return observe(self, tokens, metadata, noise_seed=noise_seed, sampling_steps=sampling_steps)

    @property
    def embedding_table(self):
        if self.stack is None:
            return jax.lax.stop_gradient(self.encoder.embedding_table(self.encoder_params))
        return jax.lax.stop_gradient(self.encoder_params["shared"]["embedding"])

    def tokenize(self, prompts: str | list[str]) -> PromptBatch:
        """No BOS/EOS insertion. Require exactly the configured number of tokens.

        No target/output text argument exists. Length is measured after tokenization,
        including any explicitly supplied special tokens (which remain noneditable).
        """
        if isinstance(prompts, str):
            prompts = [prompts]
        ids = self.tokenizer(prompts, add_special_tokens=False, padding=False,
                             truncation=False)["input_ids"]
        if any(len(row) != self.prompt_length for row in ids):
            raise ValueError(f"Each prompt must have exactly {self.prompt_length} tokens; got {[len(r) for r in ids]}")
        return self.prepare_token_ids(ids)

    def prepare_token_ids(self, prompt_ids) -> PromptBatch:
        ids = np.asarray(prompt_ids)
        if ids.ndim == 1:
            ids = ids[None, :]
        if ids.ndim != 2 or ids.shape[0] == 0 or ids.shape[1] != self.prompt_length:
            raise ValueError(f"Expected [batch, {self.prompt_length}] prompt IDs")
        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Token IDs must be integers")
        if np.any(ids < 0) or np.any(ids >= len(self.tokenizer)):
            raise ValueError("Token ID outside tokenizer vocabulary")
        if any(i < 0 or i >= len(self.tokenizer) for i in self.filler_token_ids):
            raise ValueError("Filler token ID outside tokenizer vocabulary")
        full = np.full((len(ids), self.config.max_length), self.pad_token_id, dtype=np.int32)
        n, nf = self.prompt_length, len(self.filler_token_ids)
        full[:, :n] = ids
        full[:, n:n + nf] = self.filler_token_ids
        pos = np.arange(self.config.max_length)[None, :]
        cond = np.broadcast_to(pos < n, full.shape)
        valid = np.broadcast_to(pos < n + nf, full.shape)
        mask, attn, cond_mask = self.native["encoder"].build_self_attn_cond_masks(cond, valid, xp=np)
        editable = cond & ~np.isin(full, self.tokenizer.all_special_ids)
        return PromptBatch(*(jnp.asarray(x) for x in (full, mask, attn, cond_mask, editable)), n)

    def input_embeddings(self, batch: PromptBatch):
        return self.embedding_table[batch.input_ids]

    def encode_text(self, batch: PromptBatch):
        """ELF's normalized encoder states C over the full sequence, via the native encoder."""
        return self.native["encoder"].encode_text(
            batch.input_ids, batch.encoder_attention_mask, self.encoder.apply,
            self.encoder_params, self.config.latent_mean, self.config.latent_std,
        )

    def encode_token_ids(self, batch: PromptBatch, representation: str = ENCODER_STATE):
        return self.encode_embeddings(self.input_embeddings(batch), batch, representation)

    def encode_embeddings(self, embeddings, batch: PromptBatch, representation: str = ENCODER_STATE):
        """Differentiable in editable input embeddings only; model params stay fixed.

        Only the prompt rows go through the encoder. ELF's encoder mask lets a conditioning
        row attend to conditioning rows only (build_self_attn_cond_masks), and the positions
        of rows 0..n-1 (T5's relative ones, BERT's absolute ones) do not depend on the rows
        after them, so the first n rows encoded alone have the states they have in the whole
        sequence (encode_text). Stage B pays for n rows instead of max_length: 30 of XSum's 1088.
        """
        if embeddings.shape != (*batch.input_ids.shape, self.encoder.config.d_model):
            raise ValueError("Supplied embeddings must have shape [batch, full_length, d_model]")
        n = batch.prompt_length
        inputs = jnp.where(batch.editable_mask[..., None], embeddings, self.input_embeddings(batch))[:, :n]
        mask = batch.encoder_attention_mask[:, :n, :n]
        if self.stack is None:
            raw = self.encoder.apply_embeddings({"params": self.encoder_params}, inputs, mask)
        else:
            raw = self.stack.apply({"params": self.encoder_params["encoder"]},
                                   inputs_embeds=inputs, attention_mask=mask,
                                   deterministic=True)["last_hidden_state"]
        c = (raw - self.config.latent_mean) / self.config.latent_std
        return self._target(c, representation)

    def _target(self, c, representation):
        if representation == self.ENCODER_STATE:
            return c
        if representation == PROMPT_CODE:
            return self.project(c)
        raise ValueError(f"Unknown representation {representation!r}; ELF offers {list(self.representations)}")

    def _projection_params(self):
        if self.model_params is None:
            raise ValueError("The prompt code requires a loaded ELF denoiser")
        wb = self.model_params["text_proj"]["proj1"]["kernel"]
        sc = self.model_params.get("self_cond_proj")
        expect_sc = self.config.self_cond_prob > 0 or self.config.num_self_cond_cfg_tokens > 0
        if expect_sc != (sc is not None):
            raise ValueError("Self-conditioning configuration/parameter mismatch")
        d = self.encoder.config.d_model
        if wb.shape != (d, self.config.bottleneck_dim):
            raise ValueError("Unexpected bottleneck projection shape")
        if sc is not None and (sc["kernel"].shape != (2 * d, d) or sc["bias"].shape != (d,)):
            raise ValueError("Unexpected self-conditioning projection shape")
        return wb, sc

    @property
    def gamma(self):
        """Row-vector convention: [d_model, bottleneck_dim]."""
        wb, sc = self._projection_params()
        if sc is None:
            return wb
        wz, ws = jnp.split(sc["kernel"], 2, axis=0)
        return (wz + ws) @ wb

    @property
    def projection_bias(self):
        wb, sc = self._projection_params()
        return jnp.zeros(wb.shape[1], dtype=wb.dtype) if sc is None else sc["bias"] @ wb

    def project(self, c):
        """Actual proj1 code, before proj2: C Gamma + b_SC W_b1.

        Preserve native multiply order for numerical equivalence. Both prompt
        channels are C, even in the first/zero-self-conditioning sampling pass.
        """
        wb, sc = self._projection_params()
        if sc is not None:
            c = jnp.concatenate([c, c], axis=-1) @ sc["kernel"] + sc["bias"]
        return c @ wb

    def reference_projected(self, batch: PromptBatch):
        """Capture proj1 inside the actual full ELF call via its native sampler.

        This is an expensive verification oracle, never an inversion inner loop.
        """
        self._projection_params()
        c = self.encode_text(batch)
        captured = []

        def apply_fn(variables, x, t, **kwargs):
            output, state = self.model.apply(
                variables, x, t, **kwargs,
                capture_intermediates=lambda mod, method: mod.name == "proj1" and method == "__call__",
                mutable=["intermediates"],
            )
            captured.append(state["intermediates"]["text_proj"]["proj1"]["__call__"][0])
            return output

        z = self.native["sampling"].restore_cond(jnp.zeros_like(c), c, batch.cond_seq_mask)
        # Disable only the sampler's jit wrapper so the captured tensor stays concrete.
        with jax.disable_jit():
            self.native["sampling"]._forward_sample_self_cond(
                apply_fn, self.model_params, z, jnp.full((len(z),), 0.5), None,
                self.config, 1.0, c, batch.cond_seq_mask,
            )
        return captured[0][:, :batch.prompt_length]

    def reconstruction_loss(self, embeddings, batch, target, representation: str = ENCODER_STATE):
        prediction = self.encode_embeddings(embeddings, batch, representation)
        if prediction.shape != target.shape:
            raise ValueError("Target shape must exactly match the prompt representation")
        return jnp.mean(jnp.square(prediction - jax.lax.stop_gradient(target)))

    def target_dimension(self, representation) -> int:
        return self.encoder.config.d_model if representation == self.ENCODER_STATE else self.config.bottleneck_dim
