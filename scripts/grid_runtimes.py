#!/usr/bin/env python3
"""Where the time of a grid went: per experiment folder, the mean seconds of one run.

    python3 scripts/grid_runtimes.py outputs/elf_grid
    python3 scripts/grid_runtimes.py outputs/model_grid/diffuseq

Reads every results.jsonl below the folder (finished runs only). Columns: number of finished
runs; mean seconds of a whole run, of Stage A and of Stage B; mean Stage A iterations summed
over its restarts' last result; then the total hours of the folder. The rest of a run's time
(model loading is once per experiment; the observation, e.g. DiffuSeq's sampler) is
total - A - B.
"""
import json
from pathlib import Path
import sys


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    print(f"{'experiment':<70} {'runs':>4} {'total s':>8} {'A s':>8} {'B s':>8} {'A it':>5}")
    hours = 0.0
    for path in sorted(root.rglob("results.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        rows = [row for row in rows if row.get("status") == "done"]
        if not rows:
            continue
        total = [row["runtime_seconds"] for row in rows]
        stage_a = [row["stage_a"]["runtime_seconds"] for row in rows]
        stage_b = [sum(r["runtime_seconds"] for r in row.get("stage_b_restarts", ())) for row in rows]
        iterations = [row["stage_a"].get("iterations", 0) for row in rows]
        hours += sum(total) / 3600
        print(f"{str(path.parent.relative_to(root)):<70} {len(rows):>4} {mean(total):>8.0f} "
              f"{mean(stage_a):>8.0f} {mean(stage_b):>8.0f} {mean(iterations):>5.0f}")
    print(f"\n{hours:.1f} hours of finished runs in {root}")


if __name__ == "__main__":
    main()
