#!/usr/bin/env python3
"""Why does Stage A fail? Diagnostics for one pipeline config (src/backbone/diagnostics.py).

For each prompt, the observation is generated exactly as run_pipeline.py does (same seeds,
repetition 0). Then, with the truth (diagnostics only):

  at the true coordinates x*:
    residual        the float32 floor of the forward map (should be ~1e-7)
    block scales    mean squared Jacobian column norm of the prompt and noise coordinates
    spectrum        singular values of J on the prompt block (up to --max-spectrum coordinates)
  four Levenberg-Marquardt solves with Stage A's own solver and a tight tolerance:
    stage_a         from Stage A's own first random start (what the pipeline does)
    oracle_prompt   from x* with the prompt coordinates perturbed by --eps (relative), noise true
    oracle_noise    true prompt coordinates, noise coordinates from Stage A's random start
    noise_first     Stage A's start, but first the noise alone (prompt fixed), then everything:
                    a candidate fix for a prompt that drifts while the noise is still wrong
  and at every end point: relative residual, prompt/noise code errors, stationarity and the
  Hessian's smallest Ritz value.

Reading (only generated rows observed):
  oracle_prompt back to error ~0 and residual at the floor  -> locally identifiable, a basin
  oracle_prompt at the floor but prompt error stays ~eps     -> flat directions: not identifiable
  any solve with residual well above the floor:
      stationarity ~0, no negative curvature  -> a genuine local minimum (landscape)
      stationarity not small                  -> the optimizer stopped early (conditioning)

    python3 scripts/stage_a_diagnostics.py \\
        --config configs/pipeline/elf_grid/layer-01_step-00_rows-generated_time-known_random.yaml \\
        --dataset prompts/elf-grid-10-tokens-25.jsonl --prompts 2 --output outputs/diagnostics/x.json

Re-runs itself with the repository's .venv, like run_pipeline.py. The output JSON is rewritten
after every prompt; prompts already in it are skipped, so an interrupted run resumes.
On a cluster: scripts/slurm_stage_a_diagnostics.sh.
"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"


def to_json(x):
    import numpy as np
    if isinstance(x, dict):
        return {k: to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def with_cache_dir(model_settings: Path, cache_dir: Path, where: Path) -> Path:
    """A copy of the model settings whose denoiser cache_dir is ``cache_dir`` (elf_root made
    absolute, since it is relative to the settings file). The default cache_dir is /tmp."""
    import yaml
    settings = yaml.safe_load(model_settings.read_text())
    settings["elf_root"] = str((model_settings.parent / settings["elf_root"]).resolve())
    settings["denoiser"]["cache_dir"] = str(cache_dir.expanduser().resolve())
    where.parent.mkdir(parents=True, exist_ok=True)
    where.write_text(yaml.safe_dump(settings, sort_keys=False))
    return where


class FixedPrompt:
    """The forward map over the noise coordinates only, with the prompt coordinates fixed."""

    def __init__(self, forward, x, split, end):
        import jax.numpy as jnp
        self.forward, self.jnp = forward, jnp
        self.head, self.tail = x[:split], x[end:]

    def __call__(self, noise):
        return self.forward(self.jnp.concatenate([self.head, noise, self.tail]))


def diagnose(adapter, tokens, config, seeds, *, eps, max_iterations, lanczos_steps, max_spectrum=4096,
             log=print):
    import time
    from dataclasses import replace
    import jax
    import jax.numpy as jnp
    import numpy as np
    from elf_inversion.backbone.diagnostics import block_scales, block_spectrum, endpoint_report, residual_function
    from elf_inversion.backbone.solver import levenberg_marquardt
    from elf_inversion.cli import generation_options
    from elf_inversion.observation import generate

    options = generation_options(config.synthetic_observation)
    options["noise_seed"] = seeds["noise"]
    observation, adapter = generate(adapter, tokens, **options)
    forward = adapter.forward_map(observation.metadata, config.attacker_knowledge)
    y = forward.select_rows(jnp.asarray(observation.hidden_state))
    residual = residual_function(forward, y)
    truth = observation.truth
    xs = forward.coordinates(jnp.asarray(truth["prompt_code"]), jnp.asarray(truth["noise_code"]))
    y_norm = float(jnp.linalg.norm(y))
    split, end = forward.split, forward.noise_end
    scales = block_scales(jax.jit(residual), xs, {"prompt": (0, split), "noise": (split, end)})
    out = {"prompt_length": len(tokens), "observation_shape": list(forward.observation_shape),
           "coordinates": {"prompt": split, "noise": end - split},
           "truth_relative_residual": float(jnp.linalg.norm(residual(xs))) / y_norm,
           "block_scales": scales,
           "prompt_to_noise_column_ratio": float(np.sqrt(scales["prompt"] / scales["noise"])),
           "solves": {}}
    log(f"   truth residual {out['truth_relative_residual']:.2e}; mean column norm prompt/noise "
        f"{out['prompt_to_noise_column_ratio']:.2e}")
    if split <= max_spectrum:
        t = time.time()
        sv = block_spectrum(jax.jit(residual), xs, 0, split)
        # A prompt-code change of relative size e moves the observation by at most ~sigma e ||p||;
        # below the float32 floor (~3e-7 ||y||) it is invisible.
        p_norm = float(np.linalg.norm(np.asarray(truth["prompt_code"])))
        visible = sv * p_norm / y_norm
        out["prompt_spectrum"] = {"singular_values": sv.tolist(),
                                  "ratio_min_max": float(sv[-1] / sv[0]),
                                  "count_below_1e-2_max": int((sv < 1e-2 * sv[0]).sum()),
                                  "count_below_1e-3_max": int((sv < 1e-3 * sv[0]).sum()),
                                  "observation_change_per_unit_relative_prompt_error": visible.tolist()}
        log(f"   prompt block of J ({split} coords): sigma max {sv[0]:.2e}, median {np.median(sv):.2e}, "
            f"min {sv[-1]:.2e}; below 1e-2 / 1e-3 of max: {out['prompt_spectrum']['count_below_1e-2_max']} / "
            f"{out['prompt_spectrum']['count_below_1e-3_max']}; a 1% prompt error along the weakest / median "
            f"direction moves the observation by {1e-2 * visible[-1]:.1e} / {1e-2 * np.median(visible):.1e} "
            f"(relative; float32 floor ~3e-7) ({time.time() - t:.0f}s)")

    solver = replace(config.solver, seed=seeds["stage_a"], residual_atol=0.0, residual_rtol=1e-7,
                     max_iterations=max_iterations)
    x_a = forward.initialize(solver.seed, solver.prompt_start_std)
    rng = np.random.default_rng(seeds["stage_a"])
    d = rng.standard_normal(split).astype(np.float32)
    x_p = xs.at[:split].add(jnp.asarray(eps * float(jnp.linalg.norm(xs[:split])) * d / np.linalg.norm(d)))
    x_n = xs.at[split:end].set(x_a[split:end])

    def report(name, x0, res, seconds, extra=None):
        rep = endpoint_report(forward, residual, res.coordinates, truth, y_norm,
                              lanczos_steps=lanczos_steps, seed=seeds["stage_a"])
        start = endpoint_report(forward, residual, x0, truth, y_norm, lanczos_steps=2)
        out["solves"][name] = {"start_relative_residual": start["relative_residual"],
                               "start_prompt_code_relative_error": start["prompt_code_relative_error"],
                               "stop_reason": res.stop_reason, "iterations": res.iterations,
                               "seconds": seconds, **(extra or {}), **rep}
        log(f"   {name:13s} residual {start['relative_residual']:.2e} -> {rep['relative_residual']:.2e}  "
            f"prompt err {start['prompt_code_relative_error']:.2e} -> {rep['prompt_code_relative_error']:.2e}  "
            f"noise err {rep['noise_code_relative_error']:.2e}  stat {rep['stationarity']:.1e}  "
            f"H_min/H_max {rep['hessian_min_relative']:.1e}  {res.stop_reason} after {res.iterations} it "
            f"({seconds:.0f}s)")

    for name, x0 in [("stage_a", x_a), ("oracle_prompt", x_p), ("oracle_noise", x_n)]:
        t = time.time()
        res = levenberg_marquardt(forward, y, x0, solver)
        report(name, x0, res, time.time() - t)

    t = time.time()                                       # noise first, then everything
    first = levenberg_marquardt(FixedPrompt(forward, x_a, split, end), y, x_a[split:end], solver)
    x_1 = jnp.concatenate([x_a[:split], first.coordinates, x_a[end:]])
    res = levenberg_marquardt(forward, y, x_1, solver)
    report("noise_first", x_a, res, time.time() - t, {
        "phase1_relative_residual": first.relative_residual, "phase1_stop_reason": first.stop_reason,
        "phase1_iterations": first.iterations})
    return out


def main():
    import argparse
    from dataclasses import asdict, replace
    import json
    import time

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--prompts", type=int, default=2, help="first N prompts of the dataset")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=None, help="model settings file replacing the config's")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="denoiser checkpoint cache (the model settings default to /tmp/stage-b-hf)")
    ap.add_argument("--device", default="auto", help="cpu, gpu or auto")
    ap.add_argument("--eps", type=float, default=1e-2, help="relative perturbation of the oracle_prompt start")
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--lanczos-steps", type=int, default=20)
    ap.add_argument("--max-spectrum", type=int, default=4096,
                    help="compute the prompt-block spectrum only up to this many prompt coordinates")
    args = ap.parse_args()

    from elf_inversion import models
    from elf_inversion.cli import load_config, read_dataset, repetition_seeds
    from elf_inversion.observation import prompt_tokens
    from elf_inversion.runtime import start_jax_backend

    print(f"JAX device: {start_jax_backend(args.device)}", flush=True)
    config = load_config(args.config)
    if args.model is not None:
        config = replace(config, model=args.model.resolve())
    if args.cache_dir is not None:
        config = replace(config, model=with_cache_dir(config.model, args.cache_dir,
                                                      args.output.with_name(f".{args.output.stem}.model.yaml")))
    done = {}
    if args.output.exists():
        done = {r["id"]: r for r in json.loads(args.output.read_text())["results"]}
    examples = read_dataset(args.dataset)[:args.prompts]
    if all(e["id"] in done for e in examples):
        print(f"-> {args.output}: all {len(examples)} prompts done", flush=True)
        return
    family = models.family(config.family)
    adapter = family.Adapter.from_config(config.model, setup=config.backbone)
    results = [done[e["id"]] for e in examples if e["id"] in done]
    for example in examples:
        if example["id"] in done:
            print(f"== {example['id']}: done", flush=True)
            continue
        tokens = prompt_tokens(adapter, prompt=example["text"])
        seeds = repetition_seeds(config, example["id"], 0)
        print(f"== {example['id']} ({len(tokens)} tokens): {example['text']!r}", flush=True)
        t = time.time()
        r = diagnose(adapter, tokens, config, seeds, eps=args.eps, max_iterations=args.max_iterations,
                     lanczos_steps=args.lanczos_steps, max_spectrum=args.max_spectrum,
                     log=lambda s: print(s, flush=True))
        results.append({"id": example["id"], "text": example["text"], "seconds": time.time() - t, **r})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(to_json({
            "config": str(args.config), "backbone": asdict(config.backbone),
            "knowledge": asdict(config.attacker_knowledge), "synthetic": config.synthetic_observation,
            "eps": args.eps, "max_iterations": args.max_iterations, "results": results}), indent=2) + "\n")
        tmp.replace(args.output)
    print(f"-> {args.output}", flush=True)


if __name__ == "__main__":
    venv_python = VENV / "bin/python"
    if venv_python.is_file() and Path(sys.prefix).resolve() != VENV.resolve():
        os.execv(venv_python, [str(venv_python), *sys.argv])     # as run_pipeline.py
    sys.path.insert(0, str(ROOT))
    main()
