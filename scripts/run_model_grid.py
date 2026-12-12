#!/usr/bin/env python3
"""Run the multi-model experiment grid, one configuration after the other, skipping the finished ones.

    python3 scripts/run_model_grid.py                       # run everything that is not done yet
    python3 scripts/run_model_grid.py --list                # only show which configurations are done
    python3 scripts/run_model_grid.py --models diffuseq     # only some victims
    python3 scripts/run_model_grid.py --shard 3/16          # one of 16 parallel workers, e.g. one per GPU

The grid (45 configurations per victim, 180 in all):

    victim           diffuseq                          DiffuSeq QQP, released checkpoint
                     elf-b-xsum                        ELF-B-XSum, released checkpoint
                     elf-b-deen-bert                   ELF-B-de-en, released checkpoint, with a pretrained
                                                       BERT-medium (8 layers, 512 wide like T5-small) as
                                                       text encoder in place of T5
                     cola                              Cola DLM (ByteDance Seed), released checkpoint
    prompt length    10, 20, 30 tokens                 of the victim's own tokenizer
    layer            1, 6 (middle), 12 (last)          ELF and DiffuSeq have 12 blocks;
                     1, 12, 24 for Cola                Cola's DiT has 24
    time of the call 0, 0.5, 0.9                       call round(time * sampling_steps) of the
                                                       sampler: ELF 0, 32, 58 of 64 (58/64 = 0.906),
                                                       DiffuSeq 0, 1000, 1800 of 2000,
                                                       Cola 0, 8, 14 of 16 Euler steps (14/16 = 0.875)
    time             known, unknown                    attacker_knowledge.knows_time
                                                       (at time 0 only known: the first call is
                                                       always at time 0, the pipeline rejects it)

Always: prompt rows observed (observed_rows: all), noise scale known, 25 prompts x 1 repetition.

Prompts are tracked in prompts/, so a fresh clone (e.g. on the cloud) needs no data folder:
prompts/<set>-grid-<length>-tokens-25.jsonl, a fixed subset (seed 0) of the Dolly dataset
of that length made with ``python -m elf_inversion.datasets.dolly --family <set>``. The set
follows the tokenizer: ELF-B-XSum (T5) uses the prompts of run_elf_grid.py, DiffuSeq and the
BERT-encoder ELF (both bert-base-uncased) use the same diffuseq set.

A configuration is written to configs/pipeline/model_grid/<victim>/<name>.yaml and its results
for one length go to <output>/<victim>/tokens-<length>_<name>/. It is done when its summary.json
reports every (prompt, repetition) as finished. Anything else (never started, interrupted,
crashed) is run with run_pipeline.py, which resumes from the rows already in results.jsonl. A
configuration that fails does not stop the grid: the script goes on and lists the failures at
the end.

Several GPUs: start N copies with --shard 0/N ... --shard N-1/N. The work left is dealt to
the workers by estimated cost (estimate_cost below, scaled to each experiment's unfinished
share; most expensive first, each to the least loaded worker), so the workers never share an
experiment and finish at about the same time. Give every worker the same --models. In a Slurm
array the deal is frozen by the first worker that starts (<output>/.deal-<array job>.json);
outside Slurm, start the workers together, as each one computes the deal from what it sees.

After a change of src/ (the resume identity of a run includes the source), set the started,
unfinished experiments aside before submitting again, or run_pipeline.py refuses them:

    python3 scripts/run_model_grid.py --set-aside           # moves them to <output>_set_aside
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "pipeline" / "model_grid"
PROMPT_DIR = ROOT / "prompts"

PROMPT_LENGTHS = (10, 20, 30)
TIMES = (0.0, 0.5, 0.9)
KNOWS_TIME = (True, False)
PROMPTS, REPETITIONS = 25, 1
STAGE_B = "k100.yaml"
# Rough seconds of one (prompt, repetition), only used to balance the --shard workers (see
# estimate_cost). From the first cloud run (job 1241652, 2026-12-11, layers 1 and 6): Stage A
# grows with the observed layer, Stage B with the prompt length; ELF's Stage B is the one after
# the encoder was cut to the prompt rows (it was 1088-row XSum: 4200 s at 20 tokens). An
# unknown time costs about 1.5x. Cola: guesses, not measured on the cloud yet.
STAGE_A_SECONDS_PER_LAYER = {"diffuseq": 25, "elf-b-xsum": 70, "elf-b-deen-bert": 12, "cola": 20}
STAGE_B_SECONDS_AT_20_TOKENS = {"diffuseq": 15, "elf-b-xsum": 150, "elf-b-deen-bert": 150, "cola": 120}
# DiffuSeq's observation runs upstream's PyTorch sampler on the CPU, one call per step.
DIFFUSEQ_SECONDS_PER_STEP = 0.2

# name -> model settings file, prompt set (by tokenizer), layers (first, middle, last), sampler
# calls, backbone section (None: the released checkpoint).
VICTIMS = {
    "diffuseq": {"model": "diffuseq.yaml", "prompts": "diffuseq", "layers": (1, 6, 12),
                 "sampling_steps": 2000, "backbone": None},
    "elf-b-xsum": {"model": "elf-xsum.yaml", "prompts": "elf", "layers": (1, 6, 12),
                   "sampling_steps": 64, "backbone": None},
    "elf-b-deen-bert": {"model": "elf-bert.yaml", "prompts": "diffuseq", "layers": (1, 6, 12),
                        "sampling_steps": 64, "backbone": None},
    # Cola: OLMo 2 tokens; the observed call is an Euler step of the first generated block.
    "cola": {"model": "cola.yaml", "prompts": "cola", "layers": (1, 12, 24), "sampling_steps": 16,
             "backbone": None},
}

TEMPLATE = """\
# Written by scripts/run_model_grid.py; edit the grid there, not this file.
model: ../../../models/{model}
stage_a: ../../../stage_a/levenberg_marquardt.yaml
stage_b: ../../../stage_b/{stage_b}
synthetic_observation:
  observation_layer: {layer}
  noise_seed: 100
  step: {step}
attacker_knowledge:
  observed_rows: all
  knows_time: {knows_time}
  knows_noise_scale: true
{backbone}repetitions: {repetitions}
"""


def grid(victim):
    """(name, config text, layer, step, knows_time) of every configuration of one victim."""
    spec = VICTIMS[victim]
    backbone = "" if spec["backbone"] is None else "backbone:\n" + "".join(
        f"  {key}: {value}\n" for key, value in spec["backbone"].items())
    for layer, time, knows_time in itertools.product(spec["layers"], TIMES, KNOWS_TIME):
        if time == 0 and not knows_time:
            continue  # the first call is always at time 0: there is no time to recover
        step = round(time * spec["sampling_steps"])
        name = f"layer-{layer:02d}_step-{step:04d}_time-{'known' if knows_time else 'unknown'}"
        yield name, TEMPLATE.format(model=spec["model"], stage_b=STAGE_B, layer=layer, step=step,
                                    knows_time="true" if knows_time else "false", backbone=backbone,
                                    repetitions=REPETITIONS), layer, step, knows_time


def prompts_of(prompt_set, length):
    """The tracked prompt subset of one set and length, checked for its size."""
    path = PROMPT_DIR / f"{prompt_set}-grid-{length}-tokens-{PROMPTS}.jsonl"
    if not path.is_file():
        sys.exit(f"{path} is missing; it is tracked in git, pull the repository")
    count = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if count != PROMPTS:
        sys.exit(f"{path} has {count} prompts, not {PROMPTS}")
    return path


def progress(output):
    """(finished runs, total runs) of one configuration, from its summary.json."""
    total = PROMPTS * REPETITIONS
    try:
        summary = json.loads((output / "summary.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return 0, total
    if summary.get("prompts") != PROMPTS or summary.get("repetitions") != REPETITIONS:
        sys.exit(f"{output}: holds a run of {summary.get('prompts')} prompts x {summary.get('repetitions')} "
                 f"repetitions, not {PROMPTS} x {REPETITIONS}; use another --output")
    return total - summary["pending"], total


def jobs(victims):
    """Every (victim, length, name, config text, estimated minutes), interleaved across victims
    and lengths, so that the experiments of one worker mix the victims also in time."""
    blocks = [[(victim, length, name, text, estimate_cost(victim, length, layer, step, knows_time))
               for name, text, layer, step, knows_time in grid(victim)]
              for victim in victims for length in PROMPT_LENGTHS]
    return [job for row in itertools.zip_longest(*blocks) for job in row if job is not None]


def estimate_cost(victim, length, layer, step, knows_time):
    """Estimated minutes of one experiment (all its prompts), for balancing the shards."""
    seconds = (STAGE_A_SECONDS_PER_LAYER[victim] * layer
               + STAGE_B_SECONDS_AT_20_TOKENS[victim] * (length / 20) ** 2) * (1.0 if knows_time else 1.5)
    if victim == "diffuseq":
        seconds += step * DIFFUSEQ_SECONDS_PER_STEP
    return seconds * PROMPTS * REPETITIONS / 60


def deal(todo, shards):
    """Worker of each experiment: longest first, each to the least loaded worker (ties: lowest)."""
    costs = [job[-1] for job in todo]
    load, owner = [0.0] * shards, [0] * len(todo)
    for index in sorted(range(len(todo)), key=lambda i: (-costs[i], i)):
        worker = min(range(shards), key=lambda w: (load[w], w))
        owner[index] = worker
        load[worker] += costs[index]
    return owner, load


def remaining(todo, output_root):
    """todo with each cost scaled to the share of its runs not finished yet (0 when done)."""
    left = []
    for victim, length, name, text, cost in todo:
        finished, total = progress(output_root / victim / f"tokens-{length:02d}_{name}")
        left.append((victim, length, name, text, cost * (total - finished) / total))
    return left


def frozen_deal(todo, shards, output_root, array_job):
    """The deal of the work left, the same for every worker of one Slurm array job.

    Workers of one array start at different times (queue, GPU quota) and would see different
    progress, hence different deals. The first one to start writes its deal to
    <output>/.deal-<array job>.json; every later one reads it.
    """
    path = output_root / f".deal-{array_job}.json"
    if not path.exists():
        owner, load = deal(remaining(todo, output_root), shards)
        output_root.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps({"shards": shards, "owner": owner, "load": load}))
        try:
            os.link(temporary, path)  # atomic: of two workers starting together, only one deal wins
        except FileExistsError:
            pass
        finally:
            temporary.unlink()
    frozen = json.loads(path.read_text())
    if frozen["shards"] != shards or len(frozen["owner"]) != len(todo):
        sys.exit(f"{path} deals another grid ({frozen['shards']} workers); was the array or --models changed?")
    return frozen["owner"], frozen["load"]


def set_aside(todo, output_root):
    """Move every started, unfinished experiment out of the grid, so that it starts afresh.

    Needed after a change of src/: such a folder's resume identity no longer matches and
    run_pipeline.py would refuse it. Finished experiments stay; they are not rerun.
    """
    destination = output_root.with_name(output_root.name + "_set_aside")
    moved = 0
    for victim, length, name, _, _ in todo:
        run = f"{victim}/tokens-{length:02d}_{name}"
        finished, total = progress(output_root / run)
        if (output_root / run).exists() and finished != total:
            target = destination / run
            if target.exists():
                sys.exit(f"{target} exists already; move it away first")
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(output_root / run, target)
            print(f"{run}: {finished}/{total} runs, moved to {target}", flush=True)
            moved += 1
    print(f"{moved} unfinished experiments set aside in {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run the multi-model grid; finished configurations are skipped.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "model_grid",
                        help="Folder with one folder per victim (default: outputs/model_grid)")
    parser.add_argument("--models", nargs="+", choices=tuple(VICTIMS), default=tuple(VICTIMS),
                        help="Victims to run (default: all). Changes the order, so give every worker the same list")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "gpu"))
    parser.add_argument("--shard", default="0/1", metavar="I/N",
                        help="Run only experiments I, I+N, I+2N, ... (I from 0 to N-1); default 0/1 = all")
    parser.add_argument("--list", action="store_true", help="Show the state of every configuration and exit")
    parser.add_argument("--set-aside", action="store_true",
                        help="Move started, unfinished experiments to <output>_set_aside and exit (after a src/ change)")
    args = parser.parse_args()

    try:
        shard, shards = (int(part) for part in args.shard.split("/"))
    except ValueError:
        parser.error("--shard must be I/N, e.g. 3/16")
    if not 0 <= shard < shards:
        parser.error("--shard I/N needs 0 <= I < N")
    output_root = args.output.resolve()
    victims = [victim for victim in VICTIMS if victim in args.models]
    datasets = {(prompt_set, length): prompts_of(prompt_set, length)
                for prompt_set in {VICTIMS[victim]["prompts"] for victim in victims} for length in PROMPT_LENGTHS}
    todo = jobs(victims)
    print(f"{len(todo)} experiments: victims {victims} x prompt lengths {list(PROMPT_LENGTHS)}, "
          f"{PROMPTS} prompts x {REPETITIONS} repetitions each\nresults: {output_root}", flush=True)
    if args.set_aside:
        set_aside(todo, output_root)
        return
    array_job = os.environ.get("SLURM_ARRAY_JOB_ID")
    if shards > 1 and array_job and not args.list:
        owner, load = frozen_deal(todo, shards, output_root, array_job)
    else:
        owner, load = deal(remaining(todo, output_root), shards)
    if shards > 1:
        print(f"shard {shard}/{shards}: {owner.count(shard)} of these experiments, about "
              f"{load[shard] / 60:.1f} of {sum(load) / 60:.1f} estimated GPU hours", flush=True)

    failed = []
    for number, (victim, length, name, text, _) in enumerate(todo, 1):
        if owner[number - 1] != shard:
            continue
        run = f"{victim}/tokens-{length:02d}_{name}"
        label = f"[{number}/{len(todo)}] {run}"
        output = output_root / run
        finished, total = progress(output)
        if finished == total:
            print(f"{label}: done", flush=True)
            continue
        if args.list:
            print(f"{label}: {finished}/{total} runs", flush=True)
            continue
        config = CONFIG_DIR / victim / f"{name}.yaml"
        config.parent.mkdir(parents=True, exist_ok=True)
        if not config.exists() or config.read_text() != text:
            config.write_text(text)
        print(f"\n{label}: {finished}/{total} runs, {'resuming' if finished else 'starting'}", flush=True)
        # run_pipeline.py switches to the repository's .venv by itself and resumes in --output.
        code = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), "--config", str(config),
                               "--dataset", str(datasets[VICTIMS[victim]["prompts"], length]),
                               "--output", str(output), "--device", args.device]).returncode
        if code or progress(output)[0] != total:
            failed.append(run)
            print(f"{label}: FAILED (exit code {code}); going on with the next one", flush=True)

    if failed:
        print(f"\n{len(failed)} experiments did not finish:\n  " + "\n  ".join(failed), flush=True)
        sys.exit(1)
    if not args.list:
        print("\nEvery experiment" + (f" of shard {shard}/{shards}" if shards > 1 else "") + " is done.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nInterrupted; rerun the same command to continue.")
