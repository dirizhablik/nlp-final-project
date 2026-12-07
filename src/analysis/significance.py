"""Is one model really better? Paired bootstrap tests and seed variation.

Usage: ``python -m src.analysis.significance`` after the test runs (and, for the
rephrase column, ``src.experiments.rephrase``). Writes results/significance.json
and prints a Markdown summary.

1. ``pairwise``: for every pair of models, F1(a) - F1(b) on test with a paired
   bootstrap CI (both models scored on the same resampled tweets).
2. ``seeds``: for models trained with extra seeds (``python -m src.run --model
   roberta --split val --seed 1`` -> results/roberta_seed1/), each seed's
   val/test F1, test ROC-AUC and rephrase pairwise accuracy, with mean and SD.
   The default run (results/roberta/) counts as the seed in configs/base.yaml.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluate import paired_f1_bootstrap
from src.utils import load_config, project_path, setup_logging

logger = logging.getLogger(__name__)

MODELS: tuple[str, ...] = ("rule", "tfidf", "tfidf_aug", "roberta", "roberta_aug")
SEEDED: tuple[str, ...] = ("roberta", "roberta_aug")
SEED_DIR = re.compile(r"^(?P<model>.+)_seed(?P<seed>\d+)$")
SEED_KEYS = ("val_f1", "test_f1", "test_roc_auc", "rephrase_test_pairwise")


def pairwise(results_dir: Path, seed: int) -> list[dict[str, Any]]:
    """Paired bootstrap of test F1 for every pair of models that has test predictions."""
    preds = {}
    for name in MODELS:
        path = results_dir / name / "test_predictions.csv"
        if path.exists():
            preds[name] = pd.read_csv(path, dtype={"id": str}).set_index("id").sort_index()
    rows = []
    for a, b in combinations(preds, 2):
        if not preds[a].index.equals(preds[b].index):
            raise ValueError(f"{a} and {b} were scored on different tweets")
        y = preds[a]["label"].to_numpy()
        res = paired_f1_bootstrap(y, preds[a]["pred"].to_numpy(), preds[b]["pred"].to_numpy(), seed)
        rows.append({"a": a, "b": b, **res})
    return rows


def seed_runs(results_dir: Path, base_seed: int) -> dict[str, Any]:
    """Per-seed metrics, mean and SD for each model in ``SEEDED`` that has results."""
    rephrase_path = results_dir / "rephrase.json"
    rephrase = json.loads(rephrase_path.read_text()) if rephrase_path.exists() else {}
    runs: dict[str, list[tuple[int, str]]] = {m: [] for m in SEEDED}
    for d in results_dir.iterdir():
        match = SEED_DIR.match(d.name)
        if d.name in runs:
            runs[d.name].append((base_seed, d.name))
        elif match and match["model"] in runs:
            runs[match["model"]].append((int(match["seed"]), d.name))
    out = {}
    for model, entries in runs.items():
        rows = []
        for seed, run in sorted(entries):
            val, test = (_metrics(results_dir / run / f"{s}.json") for s in ("val", "test"))
            if val is None or test is None:
                continue
            pairs = rephrase.get("test", {}).get(run, {}).get("overall", {})
            rows.append(
                {
                    "seed": seed,
                    "run": run,
                    "val_f1": val["f1_sarcastic"],
                    "test_f1": test["f1_sarcastic"],
                    "test_roc_auc": test["roc_auc"],
                    "rephrase_test_pairwise": pairs.get("pairwise_accuracy"),
                }
            )
        if rows:
            out[model] = {"runs": rows, "mean": _agg(rows, np.mean), "sd": _agg(rows, _sd)}
    return out


def _metrics(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text())["metrics"] if path.exists() else None


def _sd(values: list[float]) -> float | None:
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def _agg(rows: list[dict[str, Any]], fn: Callable[[list[float]], Any]) -> dict[str, Any]:
    out = {}
    for k in SEED_KEYS:
        values = [r[k] for r in rows if r[k] is not None]
        result = fn(values) if values else None
        out[k] = None if result is None else float(result)
    return out


def to_markdown(report: dict[str, Any]) -> str:
    """Render the pairwise tests and seed summaries as Markdown tables."""
    lines = [
        "| a | b | F1(a) - F1(b) | 95% CI | P(a not better) |",
        "|---|---|---|---|---|",
    ]
    for r in report["pairwise"]:
        lo, hi = r["f1_diff_ci95"]
        lines.append(
            f"| {r['a']} | {r['b']} | {r['f1_diff']:+.3f} | [{lo:+.3f}, {hi:+.3f}] "
            f"| {r['p_a_not_better']:.3f} |"
        )
    for model, s in report["seeds"].items():
        lines += ["", f"**{model}** over {len(s['runs'])} seeds:", ""]
        lines += ["| seed | val F1 | test F1 | test ROC-AUC | rephrase pairwise (test) |"]
        lines += ["|---|---|---|---|---|"]
        for r in [*s["runs"], {"seed": "mean", **s["mean"]}, {"seed": "SD", **s["sd"]}]:
            cells = ["–" if r[k] is None else f"{r[k]:.3f}" for k in SEED_KEYS]
            lines.append(f"| {r['seed']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    """Run the paired tests and seed summaries and write results/significance.json."""
    setup_logging()
    config = load_config()
    results_dir = project_path(config, "results_dir")
    report = {
        "pairwise": pairwise(results_dir, config["seed"]),
        "seeds": seed_runs(results_dir, config["seed"]),
    }
    path = results_dir / "significance.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote %s", path)
    print(to_markdown(report))


if __name__ == "__main__":
    main()
