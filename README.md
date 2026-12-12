# elf-prompt-inversion

Recover the prompt given to a continuous diffusion / flow-matching language model from one
of its hidden states. The attack does not depend on the model; two victim models are
implemented: ELF (Embedded Language Flows) and [DiffuSeq](https://github.com/Shark-NLP/DiffuSeq).

1. **[Stage A](src/backbone/README.md)**: hidden state → codes of the prompt
   (ELF: bottleneck codes; DiffuSeq: token embeddings).
2. **[Stage B](src/tokens/README.md)**: codes → prompt tokens.

The attacker is assumed to know the model weights, the prompt length, the observed layer and
whether the observed sampler call is the first one. The time of the call, the noise scale and
the prompt rows of the hidden state can each be hidden ([attacker knowledge](#attacker-knowledge)).

## Setup

Python 3.10–3.12. ELF, DiffuSeq and Cola DLM are git submodules, pinned to the commits in
`configs/models/elf.yaml`, `configs/models/diffuseq.yaml` and `configs/models/cola.yaml`:

```bash
git clone --recursive <this repo>      # or, in an existing clone: git submodule update --init
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
```

| extra | adds | needed for |
|---|---|---|
| `test` | PyTorch (CPU), `datasets`, `rotary-embedding-torch` | the tests; it also covers DiffuSeq and Cola DLM |
| `diffuseq` | PyTorch | DiffuSeq without the tests (upstream is PyTorch) |
| `cola` | PyTorch, `rotary-embedding-torch`, `safetensors` | Cola DLM without the tests (upstream is PyTorch) |
| `cuda` | JAX's CUDA 12 plugin | an NVIDIA GPU (Linux) |

For a GPU, install the CPU build of `torch` first, because its CUDA build conflicts with
JAX's cuDNN:

```bash
.venv/bin/python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[cuda,test]'
```

Checkpoints are downloaded on first use. ELF's come from Hugging Face; its denoiser is large
and its cache defaults to `/tmp/stage-b-hf`: set `denoiser.cache_dir` in `configs/models/elf.yaml`
to a persistent path. DiffuSeq's QQP checkpoint is a zip on Google Drive (370 MB), verified
by its SHA-256 and cached in `~/.cache/elf-prompt-inversion/diffuseq`. Cola DLM's release
(9.3 GB, float32) comes from Hugging Face and is cached in `~/.cache/elf-prompt-inversion/cola`;
loading it takes about 10 GB of RAM.

## Run an experiment

```bash
python3 run_pipeline.py --config configs/pipeline/example.yaml \
    --dataset prompts/example.jsonl --output outputs/example
```

For every prompt in the dataset (JSONL lines with a string `id` and `text`), this runs the
victim model's own sampler, captures one hidden state, inverts it, and scores the result
against the prompt. The hidden state holds the prompt rows and the generated (noise) rows
only; a model's prefix or format rows (ELF's time/scale/mode tokens, DiffuSeq's
`[CLS]`/`[SEP]`) take part in the computation but are never observed. Rerun the same command to resume an interrupted run.
`--device cpu|gpu|auto` selects the device.

[`configs/pipeline/example.yaml`](configs/pipeline/example.yaml) lists **every option** with
its meaning and default: copy it and change what your experiment needs. In short:

```yaml
model: ../models/elf.yaml     # the victim: ELF, or ../models/diffuseq.yaml for DiffuSeq
stage_a: ../stage_a/levenberg_marquardt.yaml
stage_b: ../stage_b/k100.yaml
synthetic_observation:        # how each prompt's hidden state is generated
  observation_layer: 3        # state after 3 backbone blocks
  noise_seed: 100
  # step: 32                  # observe the 32nd sampler call instead of the first
attacker_knowledge:           # optional; the defaults mean "knows everything"
  observed_rows: all
  knows_time: true
  knows_noise_scale: true
  noise_scale_guess: 1.0
# backbone:                   # optional; default: the released checkpoint
#   weights: random
#   bottleneck: false
#   init: normal
repetitions: 5                # runs per prompt, each with its own seeds
```

Each repetition derives its noise, Stage A and Stage B seeds from
`(seed, prompt id, repetition)`, so no two runs share noise or random starts.

### Attacker knowledge

| flag | default | effect when changed |
|---|---|---|
| `observed_rows` | `all` | `generated`: the prompt rows of the hidden state are hidden |
| `knows_time` | `true` | `false`: Stage A recovers the time of the observed call too (needs `step` > 0) |
| `knows_noise_scale` | `true` | `false`: Stage A starts the generated rows from noise of std `noise_scale_guess` instead of the model's own scale |
| `noise_scale_guess` | `1.0` | the starting std used when `knows_noise_scale` is `false` |

The models' true noise scales are 2.0 (ELF) and 1.0 (DiffuSeq). The default guess of 1.0 is
therefore wrong for ELF but right for DiffuSeq: to hide the scale from a DiffuSeq attacker,
set a guess different from 1.0.

### Experiment grids

Two scripts run a whole grid of configurations, skip the finished ones and resume the rest;
each has a Slurm script that splits it over an array of GPU workers:

| grid | victims | Slurm |
|---|---|---|
| `scripts/run_elf_grid.py` | ELF-B-de-en: checkpoint, random, random without bottleneck | `scripts/slurm_elf_grid.sh` |
| `scripts/run_model_grid.py` | DiffuSeq, ELF-B-XSum, ELF-B-de-en with a BERT encoder, Cola DLM (all released checkpoints) | `scripts/slurm_model_grid.sh` |

The axes are in each script's docstring. `scripts/grid_runtimes.py <folder>` shows where
the time of a grid went (mean seconds per run, Stage A and Stage B).

On AAU AI Cloud (NVIDIA PyTorch container), `scripts/setup_cloud_venv.sh` creates a clone's
`.venv` and caches the checkpoints (usage in the script), and `scripts/in_container.sh` hides
the container's own PyTorch from the CPU build in `.venv`; the Slurm scripts use it. A grid
resumes only with the code it started with (the run identity hashes `src/`): run new code
from a second clone, with its own `.venv`, until the grid is done. To bring new code into a
half-done model grid instead, `git pull`, then `python3 scripts/run_model_grid.py --set-aside`
moves the started, unfinished experiments to `outputs/model_grid_set_aside/` (they start
again; finished ones are kept), then submit again.

### Results

The output folder holds:

| file | content |
|---|---|
| `results.jsonl` | one row per (prompt, repetition): recovered text and tokens, scores, Stage A diagnostics, seeds |
| `summary.json` | counts and averages over the whole run |
| `manifest.json` | every effective setting, hashes of the dataset and the code, and where the model weights came from (`model_provenance`) |
| `progress.jsonl` | live log; follow it with `tail -f` |

Scores in each row:

- `exact_recovery`, `token_accuracy`: the recovered tokens against the prompt's.
- `prompt_code_error`, `noise_code_error`: L2 distance between Stage A's codes and the true
  ones. The `*_relative_error` versions divide by the norm of the true code; use them to
  compare prompts of different lengths or models with different code widths.
- `true_time`: the time of the observed sampler call, as a fraction of the sampling
  trajectory (0 is the first call).
- `recovered_time`, `time_error`: only present when `knows_time` is `false`. Both models
  measure time as a fraction of the trajectory, so `time_error` can be compared across
  them; one call is 0.016 for ELF (64 calls) and 0.0005 for DiffuSeq (2000 calls).

How to read `summary.json`:

- `exact_recovery_rate`, `mean_token_accuracy`, `stage_a_convergence_rate` are averages over
  **completed** runs. Runs counted in `skipped` are not in them.
- A prompt is skipped when it cannot be used (empty, special tokens, too long); the reason is
  in `skipped_reasons`.
- Before Stage A starts, the JAX forward map is checked against the model's own sampler on
  the true codes. If they disagree, the noise is redrawn, up to 3 times; after that the run is
  skipped. Every rejected seed is kept in the row (`rejected_noise_seeds`) and counted in
  `forward_mismatches`. This should stay at 0: a nonzero value means the reported rates are
  conditional on the seeds where the two implementations agree.

## Victim models

The `model:` file of a pipeline config names the family (`family: elf`,
`family: diffuseq` or `family: cola`). Everything model-specific follows from it: the adapter, the forward map
Stage A inverts, the sampler that makes observations, what time value a sampler `step`
means, and the allowed `backbone:` and `synthetic_observation:` keys.

| | ELF (`configs/models/elf.yaml`) | DiffuSeq (`configs/models/diffuseq.yaml`) |
|---|---|---|
| release | ELF-B, de-en | QQP paraphrase |
| framework | JAX (the attack runs on the native modules) | PyTorch; `models/diffuseq/forward.py` ports the forward pass to JAX |
| prompt | conditioning prefix, T5 tokens | source sentence `[CLS] prompt [SEP] [SEP]`, BERT tokens |
| codes Stage A recovers | 128-dim bottleneck codes of the T5 encoding | the 128-dim token embeddings |
| backbone | 12 blocks, 768 wide | 12 BERT layers, 768 wide |
| sampler calls (`step`) | 64; step `k` is time `k/64` | 2000; step `k` is diffusion timestep `1999 − k` |
| noise scale | 2.0 | 1.0 |
| layer 0 | linear in the codes: closed-form solve | nonlinear (tanh MLP + LayerNorm): iterative |

DiffuSeq notes:

- The source rows keep their clean embeddings at every sampler call (upstream's partial
  noising). `[CLS]`/`[SEP]` are known to the attacker and their rows are not observed.
- `step: k` is the `k`-th call of upstream's default 2000-step decoder (one step takes
  about 0.2 s on a CPU). Upstream's DDIM decoder (`--step` < 2000) is not supported: it
  ignores the source.
- With `knows_time: false` the time enters through a sinusoidal embedding, so the loss
  oscillates in the time and local search rarely finds it.

ELF-B-XSum (`configs/models/elf-xsum.yaml`) is the same family with the summarization
release: same T5 tokenizer and encoder, but a 1088-row sequence (1024-row source prefix)
instead of 128 rows, so every forward pass, and with it Stage A, is much slower.

`configs/models/elf-bert.yaml` is the released ELF-B-de-en with a pretrained BERT-medium
(`google/bert_uncased_L-8_H-512_A-8`) as text encoder in place of T5-small: prompts are BERT
tokens and the codes are bottleneck projections of BERT states. The denoiser was trained on
T5 states, never on these; BERT-medium is 512 wide like T5-small, so the released projections
apply. BERT runs in JAX (`src/models/elf/bert.py`) because ELF's encoder mask is 3-D, which
`transformers`' Flax BERT cannot take; the latent normalization (`latent_std: 0.8`) follows
ELF's rule for T5, see the comments in the file. `backbone: weights: random` also works with it.

### Cola DLM

`configs/models/cola.yaml` is [Cola DLM](https://github.com/ByteDance-Seed/Cola-DLM)
(ByteDance Seed), the only released checkpoint. A Text VAE encodes every token (OLMo 2
tokenizer, no special tokens added) into a 16-dim latent: the posterior mean after a
LayerNorm without affine. These latents are the codes Stage A recovers and Stage B's target
(through a JAX port of the VAE encoder). A block-causal DiT (24 blocks, 2048 wide) generates
blocks of 16 latents with 16 Euler steps from model time 1000 to 0 and classifier-free
guidance 7.

- **What is observed.** With `n` prompt tokens, upstream puts the first `16·floor(n/16)`
  latents into the DiT's KV cache at time 0 (prefix) and pins the other prompt latents, at
  time 0, into the first generated block; the rest of that block is noise. Step `k` (time
  `k/16`) is the conditional DiT pass of Euler step `k` of that block. The observation is its
  hidden state after `L` blocks over the prefix rows (from the prefix pass) and the 16 block
  rows: one block-causal forward over the `n` prompt rows and the `16 − n mod 16` generated
  rows, which is what `models/cola/forward.py` computes.
- **float32.** Upstream autocasts to bfloat16 (its default attention even on a CPU, and the
  time itself is rounded to bfloat16). Here the PyTorch models run in float32 on the CPU with
  upstream's `sdpa` attention backend, so the observation and the JAX port agree to float32
  precision. Observations are therefore float32 runs of the upstream sampler, not bitwise
  copies of its bfloat16 default.
- **Guidance.** The trajectory up to step `k` uses CFG 7, or 1 when the prefix is empty
  (prompts shorter than 16 tokens), as upstream does for the first block. The observed pass
  is the conditional one.
- **Weights.** Only the checkpoint: `backbone:` accepts no random weights for Cola. The JAX
  copy of the DiT is made per block on first use, so a layer-`L` attack holds only `L` blocks.
  Its forward map and its Stage B encoder declare their weights (`parameters`), which the
  solver, the forward check and Stage B pass to compiled code as arguments: `jax.jit` would
  otherwise compile every closed-over weight in as a constant, gigabytes per compiled function
  (see `src/backbone/interface.py`). ELF and DiffuSeq declare none and are compiled as before.

### Random weights and the bottleneck

`backbone:` replaces the released checkpoint with random weights, with or without the
bottleneck (the low-dimensional projection in front of the backbone). Two things to keep in
mind when reading such results:

- **Use the right control.** There is no checkpoint without the bottleneck, so
  `bottleneck: false` needs `weights: random`. Comparing it with the checkpoint changes two
  things at once (trained → random, bottleneck → none). The comparison that isolates the
  bottleneck is random weights **with** against random weights **without** it.
- **The random model is not a standard initialization.** Every parameter is drawn from
  `N(0, init_std²)`, including the normalization scales (RMSNorm/LayerNorm weights, normally
  1) and the biases (normally 0). On the full-size ELF the blocks still transform the hidden
  state about as much as with upstream's initialization (relative change after 3 blocks:
  0.43 against 0.42 without the bottleneck, 0.81 against 0.57 with it), so the model is not
  degenerate, but results on it describe this particular random model.

## Datasets

Prompt length is counted in tokens of the victim model, so a dataset is built for one family:

```bash
.venv/bin/python -m elf_inversion.datasets.dolly --family elf --tokens 20 --count 50
.venv/bin/python -m elf_inversion.datasets.dolly --family diffuseq --tokens 20 --count 50
```

This writes `data/dolly/dolly-<family>-20-tokens-50.jsonl`: Dolly instructions that need no
context and have exactly 20 tokens under that family's tokenizer.

## Use it from Python

```python
from elf_inversion import AttackConfig, ELFAdapter, invert_prompt

adapter = ELFAdapter.from_config()
result = invert_prompt("The small bird flew over the quiet", adapter, observation_layer=3,
                       search=AttackConfig(k=100, restarts=3))
print(result.text, result.evaluation["stage_b_token_accuracy"])
```

`generate`, `save_observation`, `load_observation` and `invert_observation` keep a hidden
state on disk and invert it later (see `observation.py`). Importing the package sets JAX's
matmul precision to `highest`, so the Python API, the command and the tests compute alike.

## Layout

```text
run_pipeline.py          run an experiment: dataset → Stage A → Stage B → scores
configs/
  models/elf.yaml        ELF: pinned commit, tokenizer and checkpoints (family: elf)
  models/diffuseq.yaml   DiffuSeq: pinned commit and checkpoint (family: diffuseq)
  models/cola.yaml       Cola DLM: pinned commit and Hugging Face revision (family: cola)
  pipeline/example.yaml  an experiment, with every option explained
  stage_a/, stage_b/     solver / search settings (only values that differ from the defaults)
src/                     the Python package, imported as elf_inversion
  models/                victim models; interface.py is what the attack needs from one
    elf/                 ELF adapter and forward map; upstream/ is the ELF git submodule
    diffuseq/            DiffuSeq adapter and forward map; upstream/ is the DiffuSeq git submodule
    cola/                Cola DLM adapter, forward map and VAE encoder port; upstream/ is the Cola DLM git submodule
  backbone/              Stage A (model-independent)
  tokens/                Stage B (model-independent)
  pipeline.py            Stage A → Stage B for one prompt, and the scores
  observation.py         generate, save and load hidden states (any model)
  cli.py, runs.py        the experiment command and its resumable output folders
  datasets/              prompt datasets (Dolly)
tests/                   mirror src/: backbone/, tokens/, models/<family>/
```

To add a victim model, create `src/models/<name>/` with a `family.py` (see the docstring of
`src/models/__init__.py`), add the name to `FAMILIES`, and write its settings file in `configs/models/`.
Stage A, Stage B, the pipeline and the command need no change.

## Tests

```bash
.venv/bin/python -m unittest
```

The tests check that the code runs and that the forward maps match the models' own code;
they are not the experiment. They use a tiny random ELF and a tiny random DiffuSeq and need
no downloads. Set `ELF_CHECKPOINTS=1` or `DIFFUSEQ_CHECKPOINTS=1` to also check the real
checkpoints.
