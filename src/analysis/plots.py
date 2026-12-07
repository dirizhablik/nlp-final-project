"""Figures for the report, built from results/*/*.json and prediction CSVs.

Usage: ``python -m src.analysis.plots`` writes PNGs to results/figures/. Models
missing from results/ are skipped, so this also runs before RoBERTa is trained.

Each model keeps one color in every figure (identity follows the model, never
its rank); baselines and reference lines are gray. Static print figures.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from src.utils import load_config, project_path, setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

MODELS: tuple[str, ...] = ("rule", "tfidf", "roberta")
# The rephrase-augmented variants share their base model's color and are drawn hatched,
# dashed or hollow (composite encoding), so five series still use three hues.
ALL_MODELS: tuple[str, ...] = ("rule", "tfidf", "tfidf_aug", "roberta", "roberta_aug")
VARIANTS = frozenset({"tfidf_aug", "roberta_aug"})
LABELS = {
    "majority": "Majority class",
    "always_sarcastic": "Always sarcastic",
    "rule": "Rule-based",
    "tfidf": "TF-IDF + LR",
    "roberta": "RoBERTa",
    "tfidf_aug": "TF-IDF + rephrases",
    "roberta_aug": "RoBERTa + rephrases",
}
# Slots 1-3 of the reference categorical palette (validated for all pairs).
COLORS = {"rule": "#257de0", "tfidf": "#f47230", "roberta": "#00b894"}
COLORS |= {"tfidf_aug": COLORS["tfidf"], "roberta_aug": COLORS["roberta"]}
GRAY, TEXT, TEXT_2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#257de0", "#0b3d78"])

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 10,
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _load(results_dir: Path, model: str, split: str = "test") -> dict[str, Any] | None:
    path = results_dir / model / f"{split}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _available(results_dir: Path, models: tuple[str, ...] = MODELS) -> list[str]:
    return [m for m in models if (results_dir / m / "test.json").exists()]


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    logger.info("wrote %s", path)
    return path


def _grouped_bars(ax: plt.Axes, groups: int, series: dict[str, list[float]]) -> None:
    """One bar per model inside each group, with a small value label on top."""
    width = 0.8 / len(series)
    for k, (name, values) in enumerate(series.items()):
        pos = np.arange(groups) - 0.4 + width * (k + 0.5)
        ax.bar(
            pos,
            values,
            width - 0.03,
            color=COLORS[name],
            hatch="////" if name in VARIANTS else None,
            edgecolor="white",
            linewidth=0,
            label=LABELS[name],
        )
        if len(series) <= 3:  # more labels collide; the exact values are in the tables
            for px, v in zip(pos, values, strict=True):
                ax.text(px, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT)


def _figure_legend(fig: plt.Figure, ax: plt.Axes, n: int) -> None:
    """One legend row above all panels, so it never covers data."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=n)


def plot_confusion_matrices(results_dir: Path, out_dir: Path) -> Path:
    """Test confusion matrices, one panel per model; color = share of the true class."""
    models = _available(results_dir)
    fig, axes = plt.subplots(
        1, len(models), figsize=(3.0 * len(models), 2.9), squeeze=False, sharey=True
    )
    for ax, name in zip(axes[0], models, strict=True):
        cm = np.array(_load(results_dir, name)["metrics"]["confusion_matrix"])
        rates = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rates, cmap=SEQUENTIAL, vmin=0, vmax=1)
        for (i, j), count in np.ndenumerate(cm):
            ink = "white" if rates[i, j] > 0.4 else TEXT
            ax.text(j, i, f"{count}\n{rates[i, j]:.0%}", ha="center", va="center", color=ink)
        ax.set_xticks([0, 1], ["non-sarc.", "sarcastic"])
        ax.set_yticks([0, 1], ["non-sarc.", "sarcastic"])
        ax.set_xlabel("predicted")
        ax.set_title(LABELS[name])
        ax.grid(False)
    axes[0][0].set_ylabel("true")
    fig.suptitle("Test confusion matrices (count and share of the true class)", color=TEXT)
    return _save(fig, out_dir, "confusion_matrices")


def plot_metric_comparison(results_dir: Path, out_dir: Path) -> Path:
    """Left: test F1 (sarcastic) with 95% CI for every model. Right: other metrics."""
    everyone = [m for m in ("majority", "always_sarcastic", *ALL_MODELS) if _load(results_dir, m)]
    models = _available(results_dir, ALL_MODELS)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.5]}
    )
    for y, name in enumerate(everyone):
        m = _load(results_dir, name)["metrics"]
        lo, hi = m["f1_sarcastic_ci95"]
        color = COLORS.get(name, GRAY)
        left.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
        hollow = name in VARIANTS
        left.plot(
            m["f1_sarcastic"],
            y,
            "o",
            color=color,
            markersize=8,
            mfc="white" if hollow else color,
            mec=color if hollow else "white",
            mew=2 if hollow else 1.5,
        )
        left.text(hi + 0.012, y, f"{m['f1_sarcastic']:.3f}", va="center", color=TEXT)
    human = results_dir / "human_comparison.json"
    if human.exists():
        f1 = json.loads(human.read_text(encoding="utf-8"))["human_majority"]["f1_sarcastic"]
        left.axvline(f1, color=TEXT_2, linestyle="--", linewidth=1)
        left.text(f1, len(everyone) - 0.45, f"human majority {f1:.3f} ", color=TEXT_2, ha="right")
    left.set_yticks(range(len(everyone)), [LABELS[m] for m in everyone])
    left.set_xlim(0, 0.72)
    left.set_ylim(-0.6, len(everyone) - 0.2)
    left.set_xlabel("F1, sarcastic class (95% bootstrap CI)")
    left.grid(axis="x")
    left.grid(axis="y", visible=False)
    left.set_title("Primary metric on test")

    keys = {
        "precision_sarcastic": "Precision",
        "recall_sarcastic": "Recall",
        "f1_macro": "Macro-F1",
        "roc_auc": "ROC-AUC",
    }
    _grouped_bars(
        right,
        len(keys),
        {n: [_load(results_dir, n)["metrics"][k] for k in keys] for n in models},
    )
    right.set_xticks(range(len(keys)), list(keys.values()))
    right.set_ylim(0, 1)
    _figure_legend(fig, right, len(models))
    right.set_title("Other test metrics (ROC-AUC chance = 0.5)")
    return _save(fig, out_dir, "metric_comparison")


def plot_runtime(results_dir: Path, out_dir: Path) -> Path:
    """Training time, inference time per 1k tweets and parameter count (log scales)."""
    models = _available(results_dir)

    def per_1k(name: str) -> float:
        record = _load(results_dir, name)
        return 1e6 * record["inference_seconds"] / record["metrics"]["n"]

    panels = [
        ("Training time (s)", lambda n: _load(results_dir, n, "val")["train_seconds"]),
        ("Inference, ms per 1,000 test tweets", per_1k),
        ("Parameters", lambda n: _load(results_dir, n)["n_parameters"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    for ax, (title, get) in zip(axes, panels, strict=True):
        values = [get(n) for n in models]
        ax.bar(range(len(models)), values, 0.6, color=[COLORS[n] for n in models])
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(range(len(models)), [LABELS[n] for n in models])
        for i, v in enumerate(values):
            label = f"{v:,.0f}" if v >= 10 else f"{v:.2g}"
            ax.text(i, v * 1.15, label, ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_ylim(min(values) / 5, max(values) * 8)
        ax.set_title(title)
    fig.suptitle("Computational cost (log scale)", color=TEXT, y=1.06)
    return _save(fig, out_dir, "runtime")


def plot_human_agreement(results_dir: Path, out_dir: Path) -> Path | None:
    """Share predicted sarcastic vs. number of human annotators (of 5) who said sarcastic."""
    path = results_dir / "human_comparison.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    models = [m for m in ALL_MODELS if m in data]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    titles = {1: "Sarcastic tweets (higher = better)", 0: "Non-sarcastic tweets (lower = better)"}
    for ax, label in zip(axes, (1, 0), strict=True):
        for name in models:
            rows = [r for r in data[name]["by_votes"] if r["label"] == label]
            ax.plot(
                [r["n_humans_sarcastic"] for r in rows],
                [r["pred_sarcastic_rate"] for r in rows],
                "--o" if name in VARIANTS else "-o",
                color=COLORS[name],
                linewidth=2,
                markersize=6,
                mec="white",
                mew=1.2,
                label=LABELS[name],
            )
        counts = {
            r["n_humans_sarcastic"]: r["n"]
            for r in data[models[0]]["by_votes"]
            if r["label"] == label
        }
        ax.set_xticks(range(6), [f"{v}\n(n={counts.get(v, 0)})" for v in range(6)])
        ax.set_xlabel("annotators (of 5) who judged the tweet sarcastic")
        ax.set_title(titles[label])
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("share predicted sarcastic")
    axes[0].legend(loc="upper left")
    return _save(fig, out_dir, "human_agreement")


def plot_rephrase(results_dir: Path, out_dir: Path) -> Path | None:
    """Pairwise accuracy on (sarcastic, rephrase) pairs, and flag rates on test pairs."""
    path = results_dir / "rephrase.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    models = [m for m in ALL_MODELS if m in data["test"]]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.3))

    splits = ("val", "test")
    _grouped_bars(
        left,
        len(splits),
        {n: [data[s][n]["overall"]["pairwise_accuracy"] for s in splits] for n in models},
    )
    left.axhline(0.5, color=TEXT_2, linestyle=":", linewidth=1)
    human = data["test"].get("human", {}).get("pairwise_accuracy")
    if human is not None:
        left.plot([0.6, 1.4], [human, human], color=TEXT_2, linestyle="--", linewidth=1)
        left.text(1.0, human - 0.02, f"humans {human:.2f}", color=TEXT_2, ha="center", va="top")
    n_pairs = [data[s][models[0]]["overall"]["n_pairs"] for s in splits]
    left.set_xticks(range(2), [f"val ({n_pairs[0]} pairs)", f"test, Task C ({n_pairs[1]} pairs)"])
    left.set_ylim(0, 1.08)
    left.set_ylabel("tweet scored above its rephrase\n(dotted line: chance)")
    left.set_title("Which of the two is sarcastic? (pairwise accuracy)")
    _figure_legend(fig, left, len(models))

    keys = {
        "sarcastic_flagged": "original sarcastic tweet",
        "rephrase_flagged": "author's rephrase",
    }
    _grouped_bars(
        right, len(keys), {n: [data["test"][n]["overall"][k] for k in keys] for n in models}
    )
    right.set_xticks(range(len(keys)), list(keys.values()))
    right.set_ylim(0, 1.08)
    right.set_ylabel("share predicted sarcastic")
    right.set_title("Test pairs flagged as sarcastic (at each model's threshold)")
    return _save(fig, out_dir, "rephrase")


def main() -> None:
    """Draw every figure from results/ into results/figures/."""
    setup_logging()
    results_dir = project_path(load_config(), "results_dir")
    out_dir = results_dir / "figures"
    plot_confusion_matrices(results_dir, out_dir)
    plot_metric_comparison(results_dir, out_dir)
    plot_runtime(results_dir, out_dir)
    plot_human_agreement(results_dir, out_dir)
    plot_rephrase(results_dir, out_dir)


if __name__ == "__main__":
    main()
