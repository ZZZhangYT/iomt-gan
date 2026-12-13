"""Result figures exported for Scientific Reports.

The journal asks for line art in a vector format, a sans-serif typeface, lower-case bold panel
letters and labels with only the first letter capitalised. Every figure is written as vector PDF
and EPS for the manuscript and the figure upload, and as a 600 dpi RGB TIFF and PNG preview.
The schematic of Fig. 1 is drawn in the manuscript itself.
"""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

DPI = 600
INK = "#000000"
POINT = "#2a6fbb"
REFERENCE = "#8a8a8a"
LIGHT = "#9cc3e8"   # solid fill instead of transparency, which EPS cannot store
# One hue, stopped before dark blue so the required black labels stay readable.
SEQUENTIAL = LinearSegmentedColormap.from_list("cmc_blue", ["#ffffff", "#cfe2f3", "#8fbce6", "#5b9bd5"])


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.6,
            # Keep text as text in vector output, and use Type 42 fonts, which journals accept.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _panel_letter(ax, letter: str) -> None:
    """Lower-case bold panel letter in the upper left, as the journal specifies."""
    ax.text(-0.14, 1.04, letter, transform=ax.transAxes, va="bottom", ha="left", fontsize=10, fontweight="bold")


def _seed_points(ax, x: float, values, colour: str, width: float = 0.18) -> None:
    """Individual seeds as points with a deterministic jitter, so small samples stay visible."""
    values = np.asarray(values, float)
    offsets = np.linspace(-width, width, len(values)) if len(values) > 1 else np.zeros(1)
    ax.scatter(x + offsets, values, s=9, color=colour, linewidths=0, zorder=3)


def encoding_figure(data: dict, folder: Path, stem: str, is_smoke: bool) -> None:
    """The four views of the encoding analysis, one panel each.

    `data` holds per-seed values: "ablation" {label: values} for the proposed detector,
    "dose" {bins: values} for the MLP, "recall" {variant: {class: values}} and
    "effect" {label: paired differences}. Bars and lines are means; points are seeds.
    """
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    (a, b), (c, d) = axes

    labels = list(data["ablation"])
    for i, label in enumerate(labels):
        values = np.asarray(data["ablation"][label], float)
        a.bar(i, values.mean(), 0.6, color=REFERENCE if i == 0 else LIGHT, zorder=1)
        _seed_points(a, i, values, INK)
    a.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    a.set_ylabel("Test macro-F1")
    a.set_ylim(0.0, 1.0)

    bins = sorted(data["dose"])
    means = [np.mean(data["dose"][k]) for k in bins]
    positions = np.arange(len(bins))
    b.plot(positions, means, color=POINT, linewidth=1.2, marker="o", markersize=4, zorder=2)
    for p, k in zip(positions, bins):
        _seed_points(b, p, data["dose"][k], INK, width=0.12)
    b.set_xticks(positions, ["None" if k == 0 else str(k) for k in bins])
    b.set_xlabel("Quantile bins per feature")
    b.set_ylabel("Test macro-F1")

    variants = list(data["recall"])
    classes = list(next(iter(data["recall"].values())))
    width = 0.8 / len(variants)
    shades = [INK, POINT, "#8fbce6", "#cfe2f3"]
    for k, variant in enumerate(variants):
        offset = (k - (len(variants) - 1) / 2) * width
        for j, name in enumerate(classes):
            values = np.asarray(data["recall"][variant][name], float)
            c.bar(j + offset, values.mean(), width, color=shades[k % len(shades)], edgecolor=INK, linewidth=0.4,
                  label=variant if j == 0 else None, zorder=1)
    c.set_xticks(range(len(classes)), classes)
    c.set_ylabel("Test recall")
    c.set_ylim(0.0, 1.05)
    c.legend(frameon=False, fontsize=7, loc="lower left")

    effects = list(data["effect"])
    for i, label in enumerate(effects):
        values = np.asarray(data["effect"][label], float)
        d.bar(i, values.mean(), 0.6, color=LIGHT, zorder=1)
        _seed_points(d, i, values, INK)
    d.axhline(0.0, color=REFERENCE, linewidth=0.8)
    d.set_xticks(range(len(effects)), effects, rotation=20, ha="right")
    d.set_ylabel("Macro-F1 gained by encoding")

    for ax, letter in zip((a, b, c, d), "abcd"):
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        _panel_letter(ax, letter)
    fig.tight_layout()
    _save(fig, folder, stem, is_smoke)


def clock_figure(data: dict, folder: Path, stem: str, is_smoke: bool) -> None:
    """Main result figure: what the capture clock and the numeric encoding each contribute.

    `data` holds per-seed values: "methods" {method: (with clock, without clock)}, "classes"
    {class: (with, without)} for the proposed detector, "recall" {variant: {class: values}} for
    the E5 localization and "effect" {label: paired differences}. Bars are means; points are seeds.
    """
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
    (a, b), (c, d) = axes

    def paired_bars(ax, groups: dict) -> None:
        for i, (with_clock, without_clock) in enumerate(groups.values()):
            for offset, values, fill, label in ((-0.2, with_clock, REFERENCE, "With iat column"),
                                                (0.2, without_clock, LIGHT, "Without iat column")):
                values = np.asarray(values, float)
                ax.bar(i + offset, values.mean(), 0.38, color=fill, label=label if i == 0 else None, zorder=1)
                _seed_points(ax, i + offset, values, INK, width=0.1)
        ax.set_xticks(range(len(groups)), list(groups), rotation=25, ha="right")

    paired_bars(a, data["methods"])
    a.set_ylabel("Test macro-F1")
    a.set_ylim(0.0, 1.0)
    a.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)

    paired_bars(b, data["classes"])
    b.set_ylabel("Test recall, GAN detector")
    b.set_ylim(0.0, 1.05)

    variants = list(data["recall"])
    classes = list(next(iter(data["recall"].values())))
    width = 0.8 / len(variants)
    shades = [INK, POINT, "#8fbce6", "#ffffff"]
    for k, variant in enumerate(variants):
        offset = (k - (len(variants) - 1) / 2) * width
        for j, name in enumerate(classes):
            values = np.asarray(data["recall"][variant][name], float)
            c.bar(j + offset, values.mean(), width, color=shades[k % len(shades)], edgecolor=INK, linewidth=0.4,
                  label=variant if j == 0 else None, zorder=1)
    c.set_xticks(range(len(classes)), classes)
    c.set_ylabel("Test recall, MLP")
    c.set_ylim(0.0, 1.05)
    c.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)

    effects = list(data["effect"])
    for i, label in enumerate(effects):
        values = np.asarray(data["effect"][label], float)
        d.bar(i, values.mean(), 0.6, color=LIGHT, zorder=1)
        _seed_points(d, i, values, INK)
    d.axhline(0.0, color=REFERENCE, linewidth=0.8)
    d.set_xticks(range(len(effects)), effects, rotation=25, ha="right")
    d.set_ylabel("Macro-F1 gained by encoding")

    for ax, letter in zip((a, b, c, d), "abcd"):
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        _panel_letter(ax, letter)
    fig.tight_layout()
    _save(fig, folder, stem, is_smoke)


def _save(fig, folder: Path, stem: str, is_smoke: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if is_smoke:
        fig.text(0.5, 0.995, "PIPELINE TEST ON GENERATED DATA - NOT FOR PUBLICATION", ha="center", va="top", fontsize=8, color="#b00020")
    for vector in ("pdf", "eps"):
        fig.savefig(folder / f"{stem}.{vector}", format=vector, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB")      # flattens the alpha channel
    image.save(folder / f"{stem}.tif", dpi=(DPI, DPI), compression="tiff_lzw")
    preview = image.copy()
    preview.thumbnail((1400, 1400))
    preview.save(folder / f"{stem}_preview.png")


def confusion_figure(matrices: list[np.ndarray], class_names: list[str], folder: Path, stem: str, width_in: float, is_smoke: bool) -> None:
    """Row-normalised percentage after summing counts across seeds."""
    _style()
    total = np.sum(matrices, axis=0).astype(float)
    percent = 100.0 * total / np.maximum(total.sum(axis=1, keepdims=True), 1.0)
    fig, ax = plt.subplots(figsize=(width_in, width_in * 0.86))
    image = ax.imshow(percent, cmap=SEQUENTIAL, vmin=0, vmax=100)
    ax.set_xticks(range(len(class_names)), class_names, rotation=30 if len(class_names) > 2 else 0, ha="right" if len(class_names) > 2 else "center")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for i in range(percent.shape[0]):
        for j in range(percent.shape[1]):
            ax.text(j, i, f"{percent[i, j]:.1f}", ha="center", va="center", fontsize=8, color=INK)
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    bar.set_label("Share of true class (%)")
    bar.ax.tick_params(labelsize=8)
    bar.outline.set_linewidth(0.6)
    _save(fig, folder, stem, is_smoke)


def detection_comparison_figure(panels: list[dict], folder: Path, stem: str, is_smoke: bool) -> None:
    """Macro-F1 and false alarm rate per method, one column per dataset.

    Each panel is {"dataset": str, "labels": [...], "macro_f1": (mean, sd), "far": (mean, sd),
    "highlight": index}. Points are means over seeds and bars are one standard deviation.
    """
    _style()
    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(3.3 * n, 5.0), squeeze=False)
    for column, panel in enumerate(panels):
        labels = panel["labels"]
        x = np.arange(len(labels))
        for row, (key, name) in enumerate((("macro_f1", "Macro-F1"), ("far", "False alarm rate"))):
            ax = axes[row][column]
            mean, sd = (np.asarray(v, float) for v in panel[key])
            colours = [POINT] * len(labels)
            if panel.get("highlight") is not None:
                colours[panel["highlight"]] = INK
            ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=REFERENCE, elinewidth=0.9, capsize=2.5, zorder=1)
            ax.scatter(x, mean, s=26, c=colours, zorder=2, linewidths=0)
            ax.set_xticks(x, labels, rotation=30, ha="right")
            ax.set_ylabel(name)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(panel["dataset"], fontsize=9)
    fig.tight_layout()
    _save(fig, folder, stem, is_smoke)


def ablation_figure(labels: list[str], mean: list[float], sd: list[float], deltas: list, folder: Path, stem: str, is_smoke: bool) -> None:
    """Macro-F1 of the full model and each ablated variant. `deltas` is None for the full model."""
    _style()
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(6.0, 0.62 * len(labels) + 1.1))
    colours = [INK if d is None else POINT for d in deltas]
    ax.barh(y, mean, xerr=sd, height=0.55, color=colours, error_kw={"ecolor": REFERENCE, "elinewidth": 0.9, "capsize": 2.5})
    span = max(mean) - min(m - s for m, s in zip(mean, sd))
    for position, value, delta in zip(y, mean, deltas):
        text = f"{value:.4f}" if delta is None else f"{value:.4f} ({delta:+.4f})"
        ax.text(value + 0.06 * max(span, 1e-6), position, text, va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Macro-F1")
    ax.set_xlim(min(m - s for m, s in zip(mean, sd)) - 0.1 * span, max(mean) + 0.55 * max(span, 1e-6))
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, folder, stem, is_smoke)


def transmission_rmse_figure(groups: list[dict], mean_guess: float, folder: Path, stem: str, is_smoke: bool) -> None:
    """Decoder error for each method against the mean-guess level.

    Each group is {"label": str, "values": {series: (mean, sd)}}. The vertical axis is logarithmic
    because the wrong-key error is an order of magnitude above the others.
    """
    _style()
    series = list(groups[0]["values"])
    x = np.arange(len(groups))
    width = 0.8 / len(series)
    shades = [POINT, "#8fbce6", "#cfe2f3"]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for k, name in enumerate(series):
        offset = (k - (len(series) - 1) / 2) * width
        mean = [g["values"][name][0] for g in groups]
        sd = [g["values"][name][1] for g in groups]
        drawn = [m if m is not None else np.nan for m in mean]
        ax.bar(x + offset, drawn, width, label=name, color=shades[k % len(shades)], edgecolor=INK, linewidth=0.5,
               yerr=[s if s is not None else np.nan for s in sd], error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2.5})
        for position, value in zip(x + offset, drawn):
            if np.isnan(value):
                ax.text(position, ax.get_ylim()[0], "n/a", ha="center", va="bottom", fontsize=7, color=REFERENCE, rotation=90)
    ax.axhline(mean_guess, color=REFERENCE, linestyle="--", linewidth=1.0)
    ax.text(len(groups) - 0.5, mean_guess, " mean guess", va="center", ha="left", fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(x, [g["label"] for g in groups])
    ax.set_ylabel("RMSE in standardized units")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, folder, stem, is_smoke)


def latency_breakdown_figure(paths: list[dict], folder: Path, stem: str, is_smoke: bool) -> None:
    """Stacked median latency per record along each processing path.

    Each path is {"label": str, "parts": [(component, microseconds), ...]}.
    """
    _style()
    y = np.arange(len(paths))[::-1]
    names = [name for path in paths for name, _ in path["parts"]]
    order = list(dict.fromkeys(names))
    palette = [POINT, "#8fbce6", "#cfe2f3", "#5b9bd5", "#bcbcbc", "#e2e2e2"]
    colour = {name: palette[i % len(palette)] for i, name in enumerate(order)}
    fig, ax = plt.subplots(figsize=(6.4, 0.78 * len(paths) + 1.3))
    for position, path in zip(y, paths):
        left = 0.0
        for name, value in path["parts"]:
            ax.barh(position, value, left=left, height=0.5, color=colour[name], edgecolor=INK, linewidth=0.5,
                    label=name if position == y[0] and name not in ax.get_legend_handles_labels()[1] else None)
            if value > 4.0:
                ax.text(left + value / 2, position, f"{value:.0f}", ha="center", va="center", fontsize=7, color=INK)
            left += value
        ax.text(left * 1.01, position, f"  {left:.1f} $\\mu$s", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [p["label"] for p in paths])
    ax.set_xlabel("Median latency per record ($\\mu$s)")
    ax.set_xlim(0, max(sum(v for _, v in p["parts"]) for p in paths) * 1.28)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colour[n], edgecolor=INK, linewidth=0.5) for n in order]
    ax.legend(handles, order, frameon=False, fontsize=8, ncol=2, loc="lower right")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, folder, stem, is_smoke)


BIOMETRIC_LABELS = {"Heart_rate": "heart rate (beats min$^{-1}$)", "Pulse_Rate": "pulse rate (beats min$^{-1}$)",
                    "Temp": "temperature (°C)", "SpO2": "oxygen saturation (%)", "Resp_Rate": "respiration rate (breaths min$^{-1}$)"}


def reconstruction_figure(trace: dict, folder: Path, stem: str, is_smoke: bool) -> None:
    """True against recovered values for the receiver and the eavesdropper."""
    _style()
    true, bob, eve = np.array(trace["true"]), np.array(trace["bob"]), np.array(trace["eve"])
    low, high = min(true.min(), bob.min(), eve.min()), max(true.max(), bob.max(), eve.max())
    margin = 0.05 * (high - low)
    limits = (low - margin, high + margin)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.1), sharex=True, sharey=True)
    for ax, values, letter, label in zip(axes, (bob, eve), "ab", ("Receiver reconstruction", "Eavesdropper reconstruction")):
        ax.plot(limits, limits, color=REFERENCE, linewidth=1.0, zorder=1)
        ax.scatter(true, values, s=6, color=POINT, linewidths=0, zorder=2)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_aspect("equal")
        ax.set_xlabel(f"True {BIOMETRIC_LABELS.get(trace['feature'], trace['feature'])}")
        ax.set_ylabel(label)
        ax.text(0.02, 0.98, letter, transform=ax.transAxes, va="top", ha="left", fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, folder, stem, is_smoke)
