"""Cola DLM as a victim model of the attack: weights, Stage B token model, Stage A forward map.

``ColaAdapter.from_config()`` loads the pinned Cola DLM release described by
``configs/models/cola.yaml`` (ByteDance-Seed/Cola-DLM on the Hugging Face Hub), after
checking the upstream checkout (a git submodule at models/cola/upstream). Upstream is
PyTorch: its own DiT and Text VAE run the sampler that produces observations
(observe.py), and forward.py ports the DiT forward pass and the VAE encoder to JAX.

Everything runs in float32. Upstream inference autocasts to bfloat16 (and its naive
attention autocasts even on a CPU); here the PyTorch models stay on the CPU with upstream's
"sdpa" attention backend, which computes in the input dtype, so the observation and the
JAX forward map agree to float32 precision.

The codes are the Text VAE's 16-dim latents. Stage B has one target representation, the
prompt code: the VAE encoder's posterior means of the prompt tokens.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from ...backbone.knowledge import AttackerKnowledge
from ...tokens.interface import PROMPT_CODE
from ..hub import from_hub
from ..schedule import step_time
from .forward import BackboneForward, ForwardMetadata, sinusoid_frequencies, vae_encode_embeddings
from .setup import BackboneSetup

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SETTINGS = REPO_ROOT / "configs" / "models" / "cola.yaml"
PACKAGE = "cola_dlm"
DIT_CONFIG_KEYS = ("block_size", "heads", "head_dim", "norm_eps", "num_layers", "txt_dim",
                   "txt_in_channels", "txt_out_channels", "patch_size")
VAE_CONFIG_KEYS = ("num_heads", "layer_norm_eps", "qk_bias", "bias", "rope_theta", "patch_size", "post_norm",
                   "use_variation", "encoder_last_ln", "act", "block_size", "block_causal",
                   "encoder_num_blocks", "latent_dim", "vocab_size", "qk_norm", "shared_heads_kv")


def upstream_modules(root: Path, expected_commit: str):
    """Import upstream's ``cola_dlm`` package read-only; reject a changed or unpinned checkout."""
    root = Path(root).resolve()
    if not (root / ".git").exists():
        raise FileNotFoundError("Cola DLM source missing, run 'git submodule update --init'")
    if not expected_commit:
        raise ValueError("expected commit required for consistency in experiments")
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != expected_commit:
        raise ValueError(f"Cola DLM commit mismatch: {commit} != {expected_commit}, use "
                         "'git submodule update --init' to reset the submodule commit")
    if subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--", PACKAGE], text=True):
        raise ValueError("Cola DLM tracked source differs from the pinned commit")
    package = root / PACKAGE
    loaded = sys.modules.get(PACKAGE)
    if loaded is None:
        sys.dont_write_bytecode = True  # Do not create __pycache__ in the checkout.
        spec = importlib.util.spec_from_file_location(PACKAGE, package / "__init__.py",
                                                      submodule_search_locations=[str(package)])
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE] = loaded
        spec.loader.exec_module(loaded)
    elif Path(loaded.__file__).resolve().parent != package:
        raise RuntimeError("Import name cola_dlm is already occupied by another Cola DLM or other code")
    modules = {name: importlib.import_module(f"{PACKAGE}.{name}")
               for name in ("modeling_cola_dit", "modeling_cola_vae", "attention_utils")}
    # float32 attention on the CPU: "naive" autocasts to bfloat16 even there.
    modules["modeling_cola_dit"].set_attn_backend("sdpa")
    return modules


def read_settings(path: str | Path = DEFAULT_SETTINGS):
    """Model settings, with ``cola_root`` resolved relative to the settings file."""
    path = Path(path)
    settings = yaml.safe_load(path.read_text())
    if settings.get("family") != "cola":
        raise ValueError(f"{path} is not a Cola DLM settings file (family: cola)")
    settings["cola_root"] = (path.parent / settings["cola_root"]).resolve()
    return settings


def snapshot(spec, offline, patterns):
    from huggingface_hub import snapshot_download

    return Path(from_hub(lambda local: snapshot_download(
        repo_id=spec["repo"], revision=spec["revision"], cache_dir=os.path.expanduser(spec["cache_dir"]),
        local_files_only=local, allow_patterns=patterns), offline))


def build_tokenizer(tokenizer_file):
    """The release's tokenizer.json (OLMo 2, no special tokens added on encode) as a fast tokenizer.

    Its added tokens marked special become all_special_ids, so they stay out of prompts and of
    Stage B's replacement vocabulary.
    """
    from transformers import PreTrainedTokenizerFast

    added = json.loads(Path(tokenizer_file).read_text())["added_tokens"]
    special = [token["content"] for token in added if token["special"]]
    return PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file), clean_up_tokenization_spaces=False,
                                   pad_token="<|pad|>", eos_token="<|endoftext|>",
                                   additional_special_tokens=special)


def load_tokenizer(path: str | Path = DEFAULT_SETTINGS, local_files_only=None):
    settings = read_settings(path)
    offline = settings["local_files_only"] if local_files_only is None else local_files_only
    spec = settings["checkpoint"]
    folder = snapshot(spec, offline, [spec["tokenizer"]])
    tokenizer = build_tokenizer(folder / spec["tokenizer"])
    tokenizer.name_or_path = f"{spec['repo']}@{spec['revision']}/{spec['tokenizer']}"
    return tokenizer


def load_pretrained(model_class, config_class, folder):
    """An upstream PreTrainedModel from its safetensors, built on the meta device and assigned.

    from_pretrained would first initialize every weight (the DiT has 1.8B), then copy the
    checkpoint over it; this keeps one float32 copy in memory.
    """
    import torch
    from safetensors.torch import load_file

    config = config_class.from_json_file(str(folder / "config.json"))
    with torch.device("meta"):
        model = model_class(config)
    index = folder / "model.safetensors.index.json"
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file() \
        else ["model.safetensors"]
    state = {}
    for name in files:
        state.update(load_file(str(folder / name)))
    state = {key: value.float() for key, value in state.items()}
    model.load_state_dict(state, strict=True, assign=True)
    # Non-persistent buffers built under the meta device (rotary caches) restart empty on the CPU.
    for module in model.modules():
        for name, buffer in list(module._buffers.items()):
            if buffer is not None and buffer.is_meta:
                if name not in ("cached_freqs", "dummy", "cached_scales"):
                    raise ValueError(f"Unexpected meta buffer {name} in {type(module).__name__}")
                module._buffers[name] = torch.zeros(buffer.shape, dtype=buffer.dtype)
    return model.eval()


class LazyParams:
    """Float32 JAX copies of a PyTorch state dict, made on first use of each name.

    A forward map at layer L only touches the first L DiT blocks, so their copies are all that
    is made; the attack never holds a second copy of the whole 1.8B-parameter DiT.
    """

    def __init__(self, state_dict, prefix=""):
        self._source = {name: value for name, value in state_dict.items()
                        if name.startswith(prefix) and value.is_floating_point()}
        self._arrays = {}

    def __contains__(self, name):
        return name in self._source

    def names(self):
        return tuple(self._source)

    def __getitem__(self, name):
        if name not in self._arrays:
            array = self._source[name].detach().cpu().numpy()
            # The first use may be inside a jit trace: the cached copy must be a concrete array.
            with jax.ensure_compile_time_eval():
                self._arrays[name] = jnp.asarray(array, dtype=jnp.float32)
        return self._arrays[name]

    def get(self, name, default=None):
        return self[name] if name in self._source else default


@dataclass(frozen=True)
class PromptBatch:
    """Stage B layout: the prompt tokens alone (the VAE encoder is causal; nothing follows them)."""

    input_ids: jax.Array       # [batch, prompt_length]
    editable_mask: jax.Array   # [batch, prompt_length]; special tokens stay fixed
    prompt_length: int

    def with_prompt_ids(self, ids) -> PromptBatch:
        return replace(self, input_ids=jnp.asarray(ids),
                       editable_mask=jnp.repeat(self.editable_mask[:1], ids.shape[0], axis=0))


class ColaAdapter:
    """Cola DLM as a VictimModel (models/interface.py) and a Stage B TokenModel."""

    family = "cola"
    representations = (PROMPT_CODE,)

    def __init__(self, *, upstream, dit, vae, tokenizer, prompt_length, sampling_steps=16,
                 guidance_scale=7.0, provenance=None):
        self.upstream, self.dit, self.vae = upstream, dit.eval(), vae.eval()
        self.tokenizer, self.prompt_length = tokenizer, int(prompt_length)
        self.sampling_steps, self.guidance_scale = int(sampling_steps), float(guidance_scale)
        self.provenance = provenance or {}
        self.dit_config = {key: getattr(dit.config, key) for key in DIT_CONFIG_KEYS}
        self.vae_config = {key: getattr(vae.config, key) for key in VAE_CONFIG_KEYS}
        if self.dit_config["patch_size"] != 1 or self.vae_config["patch_size"] != 1:
            raise ValueError("Only patch size 1 (one latent per token) is supported")
        if self.vae_config["shared_heads_kv"] != 1 or not self.vae_config["qk_norm"]:
            raise ValueError("Only the released Text VAE attention (plain MHA, QK norm) is ported")
        self.block_size = int(self.dit_config["block_size"])
        self.n_layers = int(self.dit_config["num_layers"])
        self.hidden_size = int(self.dit_config["txt_dim"])
        self.latent_dim = int(self.vae_config["latent_dim"])
        if self.dit_config["txt_in_channels"] != self.latent_dim:
            raise ValueError("DiT input width differs from the VAE latent width")
        self.dit_params = LazyParams(dit.state_dict())
        self.vae_params = LazyParams(vae.state_dict(), prefix="encoder.")
        self.timestep_freqs = sinusoid_frequencies()
        self.pad_token_id = int(tokenizer.pad_token_id)
        if self.prompt_length < 1:
            raise ValueError("prompt_length must be positive")

    @classmethod
    def from_config(cls, path=DEFAULT_SETTINGS, *, local_files_only=None, setup: BackboneSetup = BackboneSetup()):
        settings = read_settings(path)
        upstream = upstream_modules(settings["cola_root"], settings["cola_commit"])
        offline = settings["local_files_only"] if local_files_only is None else local_files_only
        spec = settings["checkpoint"]
        folder = snapshot(spec, offline, [spec["dit"] + "/*", spec["vae"] + "/*", spec["tokenizer"]])
        dit_module, vae_module = upstream["modeling_cola_dit"], upstream["modeling_cola_vae"]
        dit = load_pretrained(dit_module.ColaDiTModel, dit_module.ColaDiTConfig, folder / spec["dit"])
        vae = load_pretrained(vae_module.ColaTextVAEModel, vae_module.ColaTextVAEConfig, folder / spec["vae"])
        tokenizer = build_tokenizer(folder / spec["tokenizer"])
        sampler = settings["sampler"]
        provenance = {"cola_commit": settings["cola_commit"], "checkpoint": spec, "sampler": sampler,
                      "snapshot": str(folder), "backbone": asdict(setup)}
        return cls(upstream=upstream, dit=dit, vae=vae, tokenizer=tokenizer, prompt_length=settings["prompt_length"],
                   sampling_steps=sampler["timestep_num"], guidance_scale=sampler["guidance_scale"],
                   provenance=provenance)

    def with_prompt_length(self, prompt_length: int) -> ColaAdapter:
        """Shallow copy for prompts of another length; weights are shared, not copied."""
        if prompt_length < 1:
            raise ValueError("prompt_length must be positive")
        adapter = copy.copy(self)
        adapter.prompt_length = int(prompt_length)
        return adapter

    # --- VictimModel ---

    def metadata(self, prompt_length, observation_layer, *, step=0, sampling_steps=None):
        """Time of Euler step ``step`` of the first block: step / sampling_steps (model time 1000 (1 - time))."""
        sampling_steps = self.sampling_steps if sampling_steps is None else sampling_steps
        time = step_time(step, sampling_steps)
        return ForwardMetadata(prompt_length, observation_layer, time=time,
                               forward_mode="sampling_pass" if step else "first_sampling_pass")

    def forward_map(self, metadata: ForwardMetadata, knowledge: AttackerKnowledge = AttackerKnowledge()):
        return BackboneForward(self, metadata, knowledge)

    def observe(self, tokens, metadata: ForwardMetadata, *, noise_seed, sampling_steps):
        from .observe import observe  # imports elf_inversion.observation, which is model-independent
        return observe(self, tokens, metadata, noise_seed=noise_seed, sampling_steps=sampling_steps)

    # --- Stage B TokenModel ---

    @property
    def parameters(self):
        """The VAE encoder weights Stage B uses, for compiled code to take as an argument
        (tokens/interface.py); bind() computes with a given copy of them."""
        return {name: self.vae_params[name] for name in self.vae_params.names()}

    def bind(self, parameters) -> ColaAdapter:
        """Shallow copy whose Stage B encoder computes with ``parameters`` (e.g. jit arguments)."""
        adapter = copy.copy(self)
        adapter.vae_params = parameters
        return adapter

    @property
    def embedding_table(self):
        """encoder.wte, whole. It has one row more than the vocabulary; that row is no token, and
        Stage B never proposes it (its vocabulary stops at len(tokenizer)). Not sliced: a slice
        inside Stage B's jitted losses would copy the 616 MB table on every call."""
        return self.vae_params["encoder.wte.weight"]

    def prepare_token_ids(self, prompt_ids) -> PromptBatch:
        ids = np.asarray(prompt_ids)
        if ids.ndim == 1:
            ids = ids[None, :]
        if ids.ndim != 2 or ids.shape[0] == 0 or ids.shape[1] != self.prompt_length:
            raise ValueError(f"Expected [batch, {self.prompt_length}] prompt IDs")
        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Token IDs must be integers")
        if np.any(ids < 0) or np.any(ids >= min(len(self.tokenizer), self.vae_config["vocab_size"])):
            raise ValueError("Token ID outside tokenizer vocabulary")
        editable = ~np.isin(ids, self.tokenizer.all_special_ids)
        return PromptBatch(jnp.asarray(ids, dtype=jnp.int32), jnp.asarray(editable), self.prompt_length)

    def input_embeddings(self, batch: PromptBatch):
        return self.embedding_table[batch.input_ids]

    def encode_embeddings(self, embeddings, batch: PromptBatch, representation: str = PROMPT_CODE):
        """The prompt latents; differentiable in the editable input embeddings only."""
        if representation != PROMPT_CODE:
            raise ValueError(f"Unknown representation {representation!r}; Cola offers {list(self.representations)}")
        if embeddings.shape != (*batch.input_ids.shape, self.embedding_table.shape[1]):
            raise ValueError("Supplied embeddings must have shape [batch, prompt_length, embedding_dim]")
        inputs = jnp.where(batch.editable_mask[..., None], embeddings, self.input_embeddings(batch))
        return vae_encode_embeddings(self.vae_params, self.vae_config, inputs)

    def encode_token_ids(self, batch: PromptBatch, representation: str = PROMPT_CODE):
        return self.encode_embeddings(self.input_embeddings(batch), batch, representation)

    def target_dimension(self, representation) -> int:
        return self.latent_dim
