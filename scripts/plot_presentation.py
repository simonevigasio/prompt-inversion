#!/usr/bin/env python3
"""Slide-ready figures of the main results of the ELF experiment grid (scripts/run_elf_grid.py).

    .venv/bin/python scripts/plot_presentation.py                      # reads outputs/elf_grid
    .venv/bin/python scripts/plot_presentation.py --results outputs/elf_grid --output slides/figures
    .venv/bin/python scripts/plot_presentation.py --tokens 30 --layer 6 --step 61
    sbatch scripts/slurm_plot_presentation.sh                           # the same, on AAU AI Cloud

Needs matplotlib:  .venv/bin/python -m pip install -e '.[plot]'

It reads the same input as scripts/plot_elf_grid.py (<results>/<configuration>/results.jsonl and
manifest.json) and reuses its loading and statistics. The figures are made for an AAU Beamer deck
(16:9): AAU colours, the Barlow font, no titles (the slide title is the title), sized so that
\\includegraphics[width=\\textwidth]{...} shows the text at its real size (8-9 pt). Each figure is
written as a vector PDF (for LaTeX) and a PNG (to look at):

    <output>/observed_rows      exact recovery and token accuracy, prompt rows observed or hidden
    <output>/layer              the same against the layer of the observation
    <output>/prompt_length      the same against the prompt length
    <output>/unknown_time       known vs unknown time (one dot per configuration), and the error
                                of the recovered time
    <output>/failure_stage      where each run ends: exact recovery, wrong tokens although Stage A
                                converged, Stage A did not converge
    <output>/grid_exact_recovery, grid_token_accuracy
                                heatmap of the whole grid (prompt rows observed, time known)
    <output>/captions.txt       what each figure keeps fixed and how many prompts it averages

Most figures show one slice of the grid: --tokens, --layer and --step choose it (default: the
middle prompt length, the first layer and the middle sampler call present in the results).
Rates are means over prompts (each prompt: the mean over its repetitions) with a 95% bootstrap
interval over prompts, as in scripts/plot_elf_grid.py.

Font: Barlow, the font of the AAU theme, is looked for in --fonts, <repo>/fonts and
~/.cache/elf-prompt-inversion/fonts; if it is missing it is downloaded there from Google Fonts
(checked by sha256). Without network the figures fall back to DejaVu Sans.
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_elf_grid import ROOT, load, summarize, time_label  # noqa: E402  (also sets its style; replaced below)

# AAU visual identity (the colours of beamerthemeAAU.sty).
AAU_BLUE, SAPPHIRE, PETROLEUM = "#211A52", "#007FA3", "#0E8563"
ORANGE, WATERMELON, GRAY, LIGHT = "#BB5B17", "#CC445B", "#6E6E78", "#EEEDF4"
INK = "#262626"  # black!85, the text colour of the slides
CM = 1 / 2.54
FULL = (14.0 * CM, 5.8 * CM)  # a 16:9 Beamer frame is 16 cm x 9 cm; this fits under a frame title

# Victim models: (weights, bottleneck) -> (label, colour, marker). Same style in every figure.
VICTIMS = {("checkpoint", True): ("released checkpoint", AAU_BLUE, "o"),
           ("random", True): ("random weights", ORANGE, "s"),
           ("random", False): ("random weights, no bottleneck", PETROLEUM, "^")}
SHORT = {("checkpoint", True): "released\ncheckpoint", ("random", True): "random\nweights",
         ("random", False): "random, no\nbottleneck"}
# Observed rows: value of attacker_knowledge.observed_rows -> (label, colour).
OBSERVED = {"all": ("prompt + generated rows observed", AAU_BLUE),
            "generated": ("only generated rows observed", WATERMELON)}
SCORES = (("exact_recovery", "exact recovery"), ("token_accuracy", "token accuracy"))

BARLOW = {"Regular": "95aa02c7c43096e0dd44d787ba6216864a67157e402adab59b35572e0c1577ea",
          "SemiBold": "86577cb32f8abe3673db53ca0f4221e6856751a4f6730c867e00f720f8bb1fc5"}
BARLOW_URL = "https://github.com/google/fonts/raw/main/ofl/barlow/Barlow-{}.ttf"
FONT_CACHE = Path.home() / ".cache" / "elf-prompt-inversion" / "fonts"


def find_barlow(folders, download):
    """Path of every Barlow file found (or downloaded), or None."""
    for folder in folders:
        paths = [folder / f"Barlow-{weight}.ttf" for weight in BARLOW]
        if all(p.is_file() for p in paths):
            return paths
    if not download:
        return None
    FONT_CACHE.mkdir(parents=True, exist_ok=True)
    paths = []
    for weight, sha256 in BARLOW.items():
        path = FONT_CACHE / f"Barlow-{weight}.ttf"
        try:
            data = urllib.request.urlopen(BARLOW_URL.format(weight), timeout=20).read()
        except OSError as error:
            print(f"could not download Barlow ({error}); using DejaVu Sans")
            return None
        if hashlib.sha256(data).hexdigest() != sha256:
            print(f"downloaded Barlow-{weight}.ttf has an unexpected sha256; using DejaVu Sans")
            return None
        path.write_bytes(data)
        paths.append(path)
    print(f"downloaded Barlow to {FONT_CACHE}")
    return paths


def set_style(font_paths):
    family = "DejaVu Sans"
    if font_paths:
        for path in font_paths:
            font_manager.fontManager.addfont(str(path))
        family = "Barlow"
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": family, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "font.weight": "normal", "axes.titleweight": "semibold",
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": AAU_BLUE,
        "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.edgecolor": GRAY, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#DCDBE6", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 2.5,
        "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "savefig.dpi": 300,  # 42: the font is embedded, text stays text
        "errorbar.capsize": 0, "lines.linewidth": 1.6, "lines.markersize": 5,
    })
    return family


def pick(configurations, **factors):
    """The one configuration with these settings (the attacker always knows the noise scale), or None."""
    factors.setdefault("knows_noise_scale", True)
    for c in configurations:
        if all(c[key] == value for key, value in factors.items()):
            return c
    return None


def stat(c, metric):
    return c and c["stats"][metric]


def victim_factors(victim):
    return {"weights": victim[0], "bottleneck": victim[1]}


def share_axis(axis, top=1.0):
    axis.set_ylim(0, top * 1.08)
    ticks = [t for t in (0, 0.25, 0.5, 0.75, 1.0) if t <= top + 1e-9]
    axis.set_yticks(ticks, [f"{t:.0%}" for t in ticks])


def save(figure, output, name, captions, caption):
    for suffix in (".pdf", ".png"):
        figure.savefig(output / f"{name}{suffix}")
    plt.close(figure)
    captions.append(f"{name}: {caption}")
    print(f"wrote {output / name}.pdf (+ .png)")


def prompts_note(used):
    """'25 prompts' or '24-25 prompts': completed prompts behind the plotted configurations."""
    counts = sorted({len({r["example_id"] for r in c["rows"] if r["status"] == "done"}) for c in used if c})
    if not counts:
        return "no results"
    return f"{counts[0]} prompts" if len(counts) == 1 else f"{counts[0]}-{counts[-1]} prompts"


def plot_observed_rows(configurations, s, output, captions):
    """Grouped bars: x = victim model, one bar per observed-rows setting; one panel per score."""
    figure, axes = plt.subplots(1, 2, figsize=FULL, sharey=True, layout="constrained")
    used = []
    width = 0.36
    for axis, (metric, name) in zip(axes, SCORES):
        for i, victim in enumerate(VICTIMS):
            for j, (rows, (label, color)) in enumerate(OBSERVED.items()):
                c = pick(configurations, prompt_tokens=s.tokens, layer=s.layer, step=s.step, knows_time=True,
                         observed_rows=rows, **victim_factors(victim))
                used.append(c)
                x = i + (j - 0.5) * width
                value = stat(c, metric)
                if not value:
                    axis.text(x, 0.02, "n/a", ha="center", va="bottom", fontsize=7, color=GRAY)
                    continue
                center, low, high = value
                axis.bar(x, center, width * 0.92, color=color, label=label)
                axis.errorbar(x, center, yerr=[[center - low], [high - center]], color=INK, linewidth=0.8)
                axis.text(x, high + 0.025, f"{center:.0%}", ha="center", va="bottom", fontsize=7.5,
                          color=color if center > 0 else WATERMELON)
        axis.set_xticks(range(len(VICTIMS)), [SHORT[v] for v in VICTIMS])
        axis.set_title(name, loc="left")
        share_axis(axis)
    handles = [Patch(color=color, label=label) for label, color in OBSERVED.values()]
    figure.legend(handles=handles, loc="outside upper right", ncols=2)
    save(figure, output, "observed_rows", captions,
         f"{s.tokens}-token prompts, layer {s.layer}, time {time_label(s.time)}, time known; "
         f"bars: mean over {prompts_note(used)}, lines: 95% bootstrap interval.")


def plot_lines(configurations, output, captions, name, x_key, x_values, x_labels, x_label, fixed, caption):
    """Two panels (exact recovery, token accuracy): x = x_key, one line per victim model."""
    figure, axes = plt.subplots(1, 2, figsize=FULL, sharex=True, sharey=True, layout="constrained")
    used = []
    spread = 0.025 * (len(x_values) - 1 or 1)  # small shift so the intervals do not hide each other
    for axis, (metric, title) in zip(axes, SCORES):
        for index, (victim, (label, color, marker)) in enumerate(VICTIMS.items()):
            xs, centers, lows, highs = [], [], [], []
            for position, value in enumerate(x_values):
                c = pick(configurations, **fixed, **{x_key: value}, **victim_factors(victim))
                used.append(c)
                if stat(c, metric):
                    center, low, high = stat(c, metric)
                    xs.append(position + (index - 1) * spread)
                    centers.append(center), lows.append(center - low), highs.append(high - center)
            if xs:
                axis.errorbar(xs, centers, yerr=[lows, highs], color=color, marker=marker, label=label,
                              markeredgecolor="white", markeredgewidth=0.6, elinewidth=0.9)
        axis.set_xticks(range(len(x_values)), x_labels)
        axis.set_xlim(-0.3, len(x_values) - 0.7)
        axis.set_xlabel(x_label)
        axis.set_title(title, loc="left")
        share_axis(axis)
    handles = [Line2D([], [], color=color, marker=marker, label=label, markeredgecolor="white")
               for label, color, marker in VICTIMS.values()]
    figure.legend(handles=handles, loc="outside upper right", ncols=3)
    save(figure, output, name, captions,
         f"{caption}; markers: mean over {prompts_note(used)}, lines: 95% bootstrap interval.")


def plot_unknown_time(configurations, s, output, captions):
    """Left: token accuracy with the time known vs unknown, one dot per matching pair of
    configurations (prompt rows observed). Right: error of the recovered time against the layer."""
    observed = [c for c in configurations if c["observed_rows"] == "all"]
    figure, (left, right) = plt.subplots(1, 2, figsize=FULL, layout="constrained",
                                         gridspec_kw={"width_ratios": [1, 1.25]})
    used = []
    for victim, (label, color, marker) in VICTIMS.items():
        known_values, unknown_values = [], []
        for c in observed:
            if c["knows_time"] or (c["weights"], c["bottleneck"]) != victim:
                continue
            twin = pick(observed, prompt_tokens=c["prompt_tokens"], layer=c["layer"], step=c["step"],
                        knows_time=True, **victim_factors(victim))
            if stat(c, "token_accuracy") and stat(twin, "token_accuracy"):
                used += [c, twin]
                known_values.append(stat(twin, "token_accuracy")[0])
                unknown_values.append(stat(c, "token_accuracy")[0])
        left.scatter(known_values, unknown_values, s=22, color=color, marker=marker, alpha=0.8,
                     edgecolors="white", linewidths=0.5, label=label, zorder=3)
    left.plot([0, 1], [0, 1], color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=2)
    left.text(0.1, 0.13, "same accuracy", rotation=45, ha="left", va="bottom", fontsize=7, color=GRAY,
              rotation_mode="anchor")
    for setter in (left.set_xlim, left.set_ylim):
        setter(-0.03, 1.03)
    ticks = [0, 0.5, 1.0]
    left.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    left.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
    left.set_aspect("equal")
    left.grid(True, axis="both")
    left.set_xlabel("token accuracy, time known")
    left.set_ylabel("token accuracy, time unknown")

    # Right: median error of the recovered time over prompts, 25%-75% range, against the layer.
    layers = sorted({c["layer"] for c in observed})
    floor = 1e-4  # a log axis cannot show 0
    for index, (victim, (label, color, marker)) in enumerate(VICTIMS.items()):
        xs, centers, lows, highs = [], [], [], []
        for position, layer in enumerate(layers):
            c = pick(observed, prompt_tokens=s.tokens, layer=layer, step=s.time_step, knows_time=False,
                     **victim_factors(victim))
            used.append(c)
            if stat(c, "time_error"):
                center, low, high = (max(v, floor) for v in stat(c, "time_error"))
                xs.append(position + (index - 1) * 0.12)
                centers.append(center), lows.append(center - low), highs.append(high - center)
        if xs:
            right.errorbar(xs, centers, yerr=[lows, highs], color=color, marker=marker, linestyle="none",
                           markeredgecolor="white", markeredgewidth=0.6, elinewidth=0.9, markersize=6)
    one_call = 1 / s.sampling_steps
    right.axhline(one_call, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)))
    right.text(len(layers) - 0.55, one_call * 1.25, "one sampler step", ha="right", va="bottom", fontsize=7,
               color=GRAY)
    right.set_yscale("log")
    right.set_ylim(floor * 0.7, 1.2)
    right.set_xticks(range(len(layers)), [str(layer) for layer in layers])
    right.set_xlim(-0.5, len(layers) - 0.5)
    right.set_xlabel("layer of the observation")
    right.set_ylabel("error of the recovered time")
    handles = [Line2D([], [], color=color, marker=marker, linestyle="none", label=label, markeredgecolor="white")
               for label, color, marker in VICTIMS.values()]
    figure.legend(handles=handles, loc="outside upper right", ncols=3)
    save(figure, output, "unknown_time", captions,
         "prompt rows observed. Left: one dot per (victim, prompt length, layer, time) with time > 0, "
         "mean token accuracy over prompts with the time known vs unknown. Right: "
         f"{s.tokens}-token prompts, true time {time_label(s.time_value)}; median error over prompts, "
         "lines: 25%-75% range; values below 1e-4 drawn at 1e-4.")


OUTCOMES = (("exact recovery", PETROLEUM),
            ("Stage A converged, wrong tokens", ORANGE),
            ("Stage A did not converge", WATERMELON))


def outcome_shares(c):
    """Share of runs in each OUTCOMES class: mean over the repetitions of a prompt, then over prompts."""
    by_prompt = {}
    for row in c["rows"]:
        if row["status"] != "done":
            continue
        exact, converged = bool(row["exact_recovery"]), bool(row["stage_a"]["converged"])
        outcome = 0 if exact else 1 if converged else 2
        by_prompt.setdefault(row["example_id"], []).append(np.eye(3)[outcome])
    if not by_prompt:
        return None
    return np.mean([np.mean(values, axis=0) for values in by_prompt.values()], axis=0)


def plot_failure_stage(configurations, s, output, captions):
    """Stacked bars: where each run ends, for every victim model and layer; one panel per
    observed-rows setting."""
    layers = sorted({c["layer"] for c in configurations})
    figure, axes = plt.subplots(1, 2, figsize=FULL, sharey=True, layout="constrained")
    used = []
    gap = len(layers) + 1
    for axis, (rows, (title, _)) in zip(axes, OBSERVED.items()):
        positions = []
        for i, victim in enumerate(VICTIMS):
            for j, layer in enumerate(layers):
                x = i * gap + j
                positions.append(x)
                c = pick(configurations, prompt_tokens=s.tokens, layer=layer, step=s.step, knows_time=True,
                         observed_rows=rows, **victim_factors(victim))
                used.append(c)
                shares = c and outcome_shares(c)
                if shares is None:
                    axis.text(x, 0.02, "n/a", ha="center", va="bottom", fontsize=7, color=GRAY)
                    continue
                bottom = 0.0
                for share, (_, color) in zip(shares, OUTCOMES):
                    axis.bar(x, share, 0.8, bottom=bottom, color=color, edgecolor="white", linewidth=0.5)
                    bottom += share
        axis.set_xticks(positions, [f"L{layer}" for layer in layers] * len(VICTIMS), fontsize=7)
        groups = axis.secondary_xaxis("bottom")
        groups.set_xticks([i * gap + (len(layers) - 1) / 2 for i in range(len(VICTIMS))],
                          ["\n\n" + SHORT[v] for v in VICTIMS])
        groups.tick_params(length=0)
        groups.spines["bottom"].set_visible(False)
        axis.set_title(title, loc="left")
        share_axis(axis)
    handles = [Patch(color=color, label=label) for label, color in OUTCOMES]
    figure.legend(handles=handles, loc="outside upper right", ncols=3)
    save(figure, output, "failure_stage", captions,
         f"{s.tokens}-token prompts, time {time_label(s.time)}, time known; L = layer of the observation; "
         f"share of runs, mean over {prompts_note(used)}.")


def plot_grid(configurations, metric, name, output, captions):
    """Heatmap: rows = victim model x prompt length, columns = layer x time of the observed call
    (prompt rows observed, time known)."""
    subset = [c for c in configurations if c["observed_rows"] == "all" and c["knows_time"]]
    lengths = sorted({c["prompt_tokens"] for c in subset})
    layers = sorted({c["layer"] for c in subset})
    steps = sorted({(c["step"], c["time"]) for c in subset})
    rows = [(victim, length) for victim in VICTIMS for length in lengths]
    columns = [(layer, step, time) for layer in layers for step, time in steps]
    grid = np.full((len(rows), len(columns)), np.nan)
    used = []
    for i, (victim, length) in enumerate(rows):
        for j, (layer, step, _) in enumerate(columns):
            c = pick(subset, prompt_tokens=length, layer=layer, step=step, **victim_factors(victim))
            used.append(c)
            value = stat(c, metric)
            if value:
                grid[i, j] = value[0]
    colormap = LinearSegmentedColormap.from_list("aau", [LIGHT, SAPPHIRE, AAU_BLUE])
    colormap.set_bad("#F6F6F8")
    figure = plt.figure(figsize=(14.0 * CM, 6.6 * CM))
    width, height = figure.get_size_inches()
    axis = figure.add_axes([3.3 * CM / width, 1.0 * CM / height, 1 - 5.2 * CM / width, 1 - 1.7 * CM / height])
    image = axis.imshow(np.ma.masked_invalid(grid), cmap=colormap, vmin=0, vmax=1, aspect="auto",
                        interpolation="nearest")
    for i in range(len(rows)):
        for j in range(len(columns)):
            value = grid[i, j]
            axis.text(j, i, "–" if np.isnan(value) else f"{value:.0%}", ha="center", va="center", fontsize=7,
                      color=GRAY if np.isnan(value) else "white" if value > 0.45 else INK)
    axis.set_xticks(range(len(columns)), [time_label(time) for _, _, time in columns])
    axis.set_yticks(range(len(rows)), [f"{length} tokens" for _, length in rows], fontsize=7)
    axis.set_xlabel("time of the observed sampler call", fontsize=8)
    axis.grid(False)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for boundary in range(len(lengths), len(rows), len(lengths)):
        axis.axhline(boundary - 0.5, color="white", linewidth=4, clip_on=False)
    for index, layer in enumerate(layers):
        if index:
            axis.axvline(index * len(steps) - 0.5, color="white", linewidth=4, clip_on=False)
        axis.text((index + 0.5) * len(steps) - 0.5, -0.65, f"layer {layer}", ha="center", va="bottom",
                  fontsize=8, fontweight="semibold", color=AAU_BLUE)
    for index, victim in enumerate(VICTIMS):
        axis.annotate(SHORT[victim], xy=(0.15 * CM / width, (index + 0.5) * len(lengths) - 0.5),
                      xycoords=("figure fraction", "data"), ha="left", va="center", fontsize=8,
                      fontweight="semibold", color=VICTIMS[victim][1], annotation_clip=False)
    bar = figure.colorbar(image, cax=figure.add_axes([1 - 1.35 * CM / width, 0.3, 0.22 * CM / width, 0.5]),
                          ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0%", "50%", "100%"], fontsize=7)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    save(figure, output, name, captions,
         f"{dict(SCORES)[metric]}, mean over {prompts_note(used)}; "
         "prompt rows observed, time known; '–' = no results.")


class Slice:
    """The slice of the grid most figures show."""

    def __init__(self, configurations, tokens, layer, step):
        lengths = sorted({c["prompt_tokens"] for c in configurations if c["prompt_tokens"] is not None})
        layers = sorted({c["layer"] for c in configurations})
        steps = sorted({c["step"] for c in configurations})
        self.tokens = tokens if tokens is not None else lengths[len(lengths) // 2]
        self.layer = layer if layer is not None else layers[0]
        self.step = step if step is not None else steps[len(steps) // 2]
        for value, present, flag in ((self.tokens, lengths, "--tokens"), (self.layer, layers, "--layer"),
                                     (self.step, steps, "--step")):
            if value not in present:
                raise SystemExit(f"{flag} {value} is not in the results (present: {present})")
        self.sampling_steps = configurations[0]["sampling_steps"]
        self.time = self.step / self.sampling_steps
        # The unknown-time panel needs a time > 0: the first call has no time to recover.
        self.time_step = self.step if self.step > 0 else next((s for s in steps if s > 0), self.step)
        self.time_value = self.time_step / self.sampling_steps


def main():
    parser = argparse.ArgumentParser(description="Slide-ready figures of the ELF experiment grid.")
    parser.add_argument("--results", type=Path, default=ROOT / "outputs" / "elf_grid",
                        help="Folder written by scripts/run_elf_grid.py (default: outputs/elf_grid)")
    parser.add_argument("--output", type=Path, help="Folder for the figures (default: <results>/presentation)")
    parser.add_argument("--tokens", type=int, help="Prompt length of the slice (default: the middle one)")
    parser.add_argument("--layer", type=int, help="Layer of the slice (default: the first one)")
    parser.add_argument("--step", type=int, help="Observed sampler call of the slice (default: the middle one)")
    parser.add_argument("--fonts", type=Path, help="Folder with Barlow-Regular.ttf and Barlow-SemiBold.ttf")
    parser.add_argument("--no-download", action="store_true", help="Do not download Barlow when it is missing")
    args = parser.parse_args()
    output = args.output or args.results / "presentation"

    family = set_style(find_barlow([p for p in (args.fonts, ROOT / "fonts", FONT_CACHE) if p],
                                   download=not args.no_download))
    configurations = load(args.results)
    if not configurations:
        raise SystemExit(f"No <configuration>/results.jsonl with a manifest.json in {args.results}")
    summarize(configurations)
    unfinished = sum(c["pending"] != 0 for c in configurations)
    print(f"{len(configurations)} configurations ({unfinished} unfinished), font {family}")
    s = Slice(configurations, args.tokens, args.layer, args.step)
    output.mkdir(parents=True, exist_ok=True)

    captions = []
    plot_observed_rows(configurations, s, output, captions)
    lengths = sorted({c["prompt_tokens"] for c in configurations if c["prompt_tokens"] is not None})
    layers = sorted({c["layer"] for c in configurations})
    plot_lines(configurations, output, captions, "layer", "layer", layers, [str(x) for x in layers],
               "layer of the observation",
               {"prompt_tokens": s.tokens, "step": s.step, "knows_time": True, "observed_rows": "all"},
               f"{s.tokens}-token prompts, time {time_label(s.time)}, prompt rows observed, time known")
    if len(lengths) > 1:
        plot_lines(configurations, output, captions, "prompt_length", "prompt_tokens", lengths,
                   [str(x) for x in lengths], "prompt length (tokens)",
                   {"layer": s.layer, "step": s.step, "knows_time": True, "observed_rows": "all"},
                   f"layer {s.layer}, time {time_label(s.time)}, prompt rows observed, time known")
    if any(not c["knows_time"] for c in configurations):
        plot_unknown_time(configurations, s, output, captions)
    plot_failure_stage(configurations, s, output, captions)
    plot_grid(configurations, "exact_recovery", "grid_exact_recovery", output, captions)
    plot_grid(configurations, "token_accuracy", "grid_token_accuracy", output, captions)
    if unfinished:
        captions.append(f"NOTE: {unfinished} configurations unfinished; plotted with the runs completed so far.")
    (output / "captions.txt").write_text("\n".join(captions) + "\n", encoding="utf-8")
    print(f"wrote {output / 'captions.txt'}")


if __name__ == "__main__":
    main()
