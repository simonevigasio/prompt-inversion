#!/usr/bin/env python3
"""Bar charts and box plots of the ELF experiment grid (scripts/run_elf_grid.py).

    .venv/bin/python scripts/plot_elf_grid_bars.py                       # reads outputs/elf_grid
    .venv/bin/python scripts/plot_elf_grid_bars.py --results outputs/elf_grid --output plots

It reads the same input as scripts/plot_elf_grid.py (<results>/<configuration>/results.jsonl
and manifest.json) and reuses its loading, statistics and style. Only the figures differ.

Every figure has one panel per victim model (rows) and layer (columns). One set of figures per
prompt length <n> and observed_rows setting <rows> (all or generated):

    bar charts: x = time of the observed sampler call, one bar per knowledge setting.
    Bar height: mean over prompts; vertical line: 95% bootstrap interval over prompts.

    <output>/bars_exact_recovery_tokens-<n>_rows-<rows>.png
    <output>/bars_token_accuracy_tokens-<n>_rows-<rows>.png
    <output>/bars_stage_a_convergence_tokens-<n>_rows-<rows>.png
    <output>/bars_runtime_tokens-<n>_rows-<rows>.png

    box plots: same panels and x axis, one box per knowledge setting, over the prompts
    (each prompt: the mean over its repetitions). Box: 25%-75%, line: median,
    whiskers: the furthest prompt within 1.5 box heights; dots: the single prompts.

    <output>/box_token_accuracy_tokens-<n>_rows-<rows>.png
    <output>/box_prompt_code_error_tokens-<n>_rows-<rows>.png    (log axis)
    <output>/box_time_error_tokens-<n>_rows-<rows>.png           (log axis, unknown time only)
    <output>/box_runtime_tokens-<n>_rows-<rows>.png

and, when there are several prompt lengths, x = prompt length with one bar/box per time of the
observed call (the attacker knows the time):

    <output>/bars_by_prompt_length_exact_recovery_rows-<rows>.png
    <output>/bars_by_prompt_length_token_accuracy_rows-<rows>.png
    <output>/box_by_prompt_length_token_accuracy_rows-<rows>.png

Exact recovery and Stage A convergence have no box plots: per prompt they are 0 or 1.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Importing it also sets the matplotlib style, so both scripts' figures look alike.
from plot_elf_grid import (AXIS, BACKBONES, INK, INK_SECONDARY, KNOWLEDGE, METRICS, MUTED, ROOT, SURFACE,
                           TIME_STYLES, axes_values, coverage_note, finish, knowledge_label, knowledge_present,
                           load, per_prompt, summarize, time_label)


def bar_value(c, metric, scale):
    """(center, low, high) of a configuration, or None: the statistic of plot_elf_grid.py."""
    return c["stats"][metric]


def box_values(c, metric, scale):
    """One value per prompt, or None. A log axis cannot show zeros, so they are left out."""
    values = per_prompt(c["rows"], METRICS[metric][0])
    if scale == "log":
        values = values[values > 0]
    return values if len(values) else None


def draw_bars(axis, x, width, cells):
    """cells: [(series, (center, low, high))], drawn side by side and centered on x."""
    for index, (series, (center, low, high)) in enumerate(cells):
        position = x + (index - (len(cells) - 1) / 2) * width
        # A surface-colored edge keeps a thin gap between neighbouring bars.
        axis.bar(position, center, width, color=series["color"], edgecolor=SURFACE, linewidth=1.5, zorder=2)
        axis.errorbar(position, center, yerr=[[center - low], [high - center]], color=INK_SECONDARY,
                      linewidth=1.2, capsize=0, zorder=3)


def draw_boxes(axis, x, width, cells, rng):
    """cells: [(series, values over prompts)], drawn side by side and centered on x."""
    for index, (series, values) in enumerate(cells):
        position = x + (index - (len(cells) - 1) / 2) * width
        color = series["color"]
        axis.boxplot([values], positions=[position], widths=width * 0.78, patch_artist=True, showfliers=False,
                     manage_ticks=False, zorder=2,
                     boxprops={"facecolor": color + "40", "edgecolor": color, "linewidth": 1.4},
                     medianprops={"color": INK, "linewidth": 1.8},
                     whiskerprops={"color": color, "linewidth": 1.4}, capprops={"color": color, "linewidth": 1.4})
        jitter = rng.uniform(-width * 0.22, width * 0.22, len(values))
        axis.scatter(position + jitter, values, s=9, color=color, alpha=0.65, edgecolors="none", zorder=3)


def plot_grid(configurations, kind, metric, categories, series, find, *, title, subtitle, ylabel, xlabel,
              scale, path, note=""):
    """Small multiples: rows = victim model, columns = layer.

    kind      "bar" or "box"
    categories [(key, tick label)] along the x axis
    series    [{"key", "label", "color"}]: the bars or boxes of one category
    find      (backbone, layer, category key, series key) -> configuration or None
    scale     "share": 0-100%. "log": log axis (errors). "linear": from zero (seconds).
    """
    layers = sorted({c["layer"] for c in configurations})
    height = 1.5 + 2.6 * len(BACKBONES)
    figure, axes = plt.subplots(len(BACKBONES), len(layers), figsize=(12.5, height), sharex=True, sharey=True,
                                squeeze=False)
    width = min(0.8 / len(series), 0.32)
    rng = np.random.default_rng(0)
    used = set()
    for row, (backbone, panel) in zip(axes, BACKBONES.items()):
        for axis, layer in zip(row, layers):
            any_data = False
            for x, (category, _) in enumerate(categories):
                cells = []
                for s in series:
                    c = find(backbone, layer, category, s["key"])
                    data = c and (bar_value if kind == "bar" else box_values)(c, metric, scale)
                    if data is not None:
                        cells.append((s, data))
                        used.add(s["key"])
                if not cells:
                    continue
                any_data = True
                if kind == "bar":
                    draw_bars(axis, x, width, cells)
                else:
                    draw_boxes(axis, x, width, cells, rng)
            if not any_data:
                axis.text(0.5, 0.5, "no results yet", transform=axis.transAxes, ha="center", va="center",
                          color=MUTED)
            axis.set_title(f"{panel} · layer {layer}", loc="left", color=INK, fontsize=9.5)
            axis.spines["bottom"].set_color(AXIS)
        row[0].set_ylabel(ylabel)
    axes[0, 0].set_xticks(range(len(categories)), [label for _, label in categories])
    axes[0, 0].set_xlim(-0.6, len(categories) - 0.4)
    for axis in axes[-1]:
        axis.set_xlabel(xlabel)
    if scale == "log":
        axes[0, 0].set_yscale("log")
        axes[0, 0].grid(True, which="major", axis="y")
    elif scale == "share":
        axes[0, 0].set_ylim(0, 1.06 if kind == "bar" else 1.04)
        axes[0, 0].set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    else:
        axes[0, 0].set_ylim(bottom=0)
    shown = [s for s in series if s["key"] in used]
    handles = [Patch(facecolor=s["color"] + ("40" if kind == "box" else ""), edgecolor=s["color"],
                     linewidth=1.4 if kind == "box" else 0) for s in shown]
    figure.legend(handles, [s["label"] for s in shown], loc="upper left", bbox_to_anchor=(0.015, 1 - 0.62 / height),
                  ncols=max(len(shown), 1), handlelength=1.6, columnspacing=1.8, fontsize=9.5)
    figure.subplots_adjust(left=0.07, right=0.985, top=1 - 1.3 / height, bottom=0.75 / height,
                           wspace=0.06, hspace=0.32)
    finish(figure, title, subtitle, note, path)


def by_time(configurations, kind, metric, title, subtitle, ylabel, path, *, scale, knowledge=None):
    """x = time of the observed call, one bar/box per knowledge setting."""
    table = {(c["weights"], c["bottleneck"], c["layer"], c["step"], c["knows_time"], c["knows_noise_scale"]): c
             for c in configurations}
    _, steps = axes_values(configurations)
    settings = knowledge_present(configurations)
    series = [{"key": k, "label": knowledge_label(k, settings), "color": KNOWLEDGE[k][1]}
              for k in settings if knowledge is None or k in knowledge]
    plot_grid(configurations, kind, metric, [(step, time_label(time)) for step, time in steps], series,
              lambda backbone, layer, step, key: table.get((*backbone, layer, step, *key)),
              title=title, subtitle=subtitle, ylabel=ylabel, xlabel="time of the observed sampler call",
              scale=scale, path=path, note=coverage_note(configurations))


def by_length(configurations, kind, metric, title, subtitle, ylabel, path):
    """x = prompt length, one bar/box per time of the observed call. Known time only, so that every
    time has a bar."""
    known = [c for c in configurations if c["knows_time"]]
    table = {(c["weights"], c["bottleneck"], c["layer"], c["step"], c["prompt_tokens"]): c for c in known}
    _, steps = axes_values(known)
    lengths = sorted({c["prompt_tokens"] for c in known})
    series = [{"key": step, "label": f"time {time_label(time)}", "color": TIME_STYLES[i % len(TIME_STYLES)][0]}
              for i, (step, time) in enumerate(steps)]
    plot_grid(known, kind, metric, [(length, str(length)) for length in lengths], series,
              lambda backbone, layer, length, step: table.get((*backbone, layer, step, length)),
              title=title, subtitle=subtitle, ylabel=ylabel, xlabel="prompt length (tokens)", scale="share",
              path=path)


def main():
    parser = argparse.ArgumentParser(description="Bar charts and box plots of the ELF experiment grid.")
    parser.add_argument("--results", type=Path, default=ROOT / "outputs" / "elf_grid",
                        help="Folder written by scripts/run_elf_grid.py (default: outputs/elf_grid)")
    parser.add_argument("--output", type=Path, help="Folder for the figures (default: <results>/plots_bars)")
    args = parser.parse_args()
    output = args.output or args.results / "plots_bars"

    configurations = load(args.results)
    if not configurations:
        raise SystemExit(f"No <configuration>/results.jsonl with a manifest.json in {args.results}")
    output.mkdir(parents=True, exist_ok=True)
    summarize(configurations)

    bars = "Bars: mean over prompts; vertical lines: 95% bootstrap interval."
    boxes = "Box: middle half of the prompts; line: median; dots: single prompts."
    lengths = sorted({c["prompt_tokens"] for c in configurations if c["prompt_tokens"] is not None})
    for rows in sorted({c["observed_rows"] for c in configurations}):
        same_rows = [c for c in configurations if c["observed_rows"] == rows]
        for tokens in lengths:
            subset = [c for c in same_rows if c["prompt_tokens"] == tokens]
            if not subset:
                continue
            observed = f"{tokens}-token prompts, {'all' if rows == 'all' else 'only generated'} rows observed"
            name = f"tokens-{tokens}_rows-{rows}.png"
            by_time(subset, "bar", "exact_recovery", f"Exact prompt recovery ({observed})",
                    f"Share of runs whose recovered tokens equal the prompt. {bars}",
                    "share of runs", output / f"bars_exact_recovery_{name}", scale="share")
            by_time(subset, "bar", "token_accuracy", f"Token accuracy ({observed})",
                    f"Share of prompt tokens recovered at the right position. {bars}",
                    "share of tokens", output / f"bars_token_accuracy_{name}", scale="share")
            by_time(subset, "bar", "stage_a_convergence", f"Stage A convergence ({observed})",
                    f"Share of runs where Stage A reached its residual tolerance. {bars}",
                    "share of runs", output / f"bars_stage_a_convergence_{name}", scale="share")
            by_time(subset, "bar", "runtime", f"Runtime per run ({observed})",
                    f"Seconds for one (prompt, repetition): observation, Stage A and Stage B. {bars}",
                    "seconds", output / f"bars_runtime_{name}", scale="linear")
            by_time(subset, "box", "token_accuracy", f"Token accuracy over prompts ({observed})",
                    f"Share of prompt tokens recovered at the right position. {boxes}",
                    "share of tokens", output / f"box_token_accuracy_{name}", scale="share")
            by_time(subset, "box", "prompt_code_error", f"Prompt code error after Stage A ({observed})",
                    f"Distance between recovered and true prompt codes / norm of the true codes. {boxes} Log axis.",
                    "relative error", output / f"box_prompt_code_error_{name}", scale="log")
            if any(c["stats"]["time_error"] for c in subset):
                by_time(subset, "box", "time_error", f"Error of the recovered time ({observed})",
                        f"Absolute error of the time Stage A recovered (one sampler call = 0.016). {boxes} "
                        "Log axis; exact (zero) errors are left out.",
                        "time error", output / f"box_time_error_{name}", scale="log",
                        knowledge=[k for k in KNOWLEDGE if not k[0]])
            by_time(subset, "box", "runtime", f"Runtime per run ({observed})",
                    f"Seconds for one (prompt, repetition): observation, Stage A and Stage B. {boxes}",
                    "seconds", output / f"box_runtime_{name}", scale="linear")
        if len(lengths) > 1 and any(c["knows_time"] for c in same_rows):
            which = "all rows observed" if rows == "all" else "only generated rows observed"
            known = "The attacker knows the time."
            by_length(same_rows, "bar", "exact_recovery", f"Exact prompt recovery by prompt length ({which})",
                      f"Share of runs whose recovered tokens equal the prompt. {known} {bars}",
                      "share of runs", output / f"bars_by_prompt_length_exact_recovery_rows-{rows}.png")
            by_length(same_rows, "bar", "token_accuracy", f"Token accuracy by prompt length ({which})",
                      f"Share of prompt tokens recovered at the right position. {known} {bars}",
                      "share of tokens", output / f"bars_by_prompt_length_token_accuracy_rows-{rows}.png")
            by_length(same_rows, "box", "token_accuracy", f"Token accuracy over prompts, by prompt length ({which})",
                      f"Share of prompt tokens recovered at the right position. {known} {boxes}",
                      "share of tokens", output / f"box_by_prompt_length_token_accuracy_rows-{rows}.png")


if __name__ == "__main__":
    main()
