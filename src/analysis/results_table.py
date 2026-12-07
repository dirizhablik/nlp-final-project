"""Collect results/*/*.json into one Markdown or LaTeX table for the report.

Usage: ``python -m src.analysis.results_table [--split test] [--format {markdown,latex}]``

One row per model: the headline metrics on the chosen split plus the efficiency
numbers. Training time comes from the val run (that is where models are fit);
inference time is for scoring the chosen split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils import load_config, project_path

MODEL_ORDER: tuple[str, ...] = (
    "majority",
    "always_sarcastic",
    "rule",
    "tfidf",
    "tfidf_aug",
    "roberta",
    "roberta_aug",
)
LABELS = {
    "majority": "Majority class",
    "always_sarcastic": "Always sarcastic",
    "rule": "Rule-based cues",
    "tfidf": "TF-IDF + LR",
    "roberta": "RoBERTa-base",
    "tfidf_aug": "TF-IDF + LR, + rephrases",
    "roberta_aug": "RoBERTa-base, + rephrases",
}
COLUMNS = {
    "f1": "F1 (sarc.)",
    "f1_ci": "F1 95% CI",
    "precision": "Precision",
    "recall": "Recall",
    "accuracy": "Accuracy",
    "f1_macro": "Macro-F1",
    "roc_auc": "ROC-AUC",
    "train_s": "Train (s)",
    "infer_ms_per_1k": "Inference (ms / 1k tweets)",
    "n_parameters": "Parameters",
}


def collect_results(results_dir: Path, split: str = "test") -> pd.DataFrame:
    """One row per model with the headline metrics on ``split`` and efficiency numbers."""
    rows = []
    for name in MODEL_ORDER:
        path = results_dir / name / f"{split}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        val_path = results_dir / name / "val.json"
        val = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else {}
        m = record["metrics"]
        rows.append(
            {
                "model": name,
                "f1": m["f1_sarcastic"],
                "f1_ci": m["f1_sarcastic_ci95"],
                "precision": m["precision_sarcastic"],
                "recall": m["recall_sarcastic"],
                "accuracy": m["accuracy"],
                "f1_macro": m["f1_macro"],
                "roc_auc": m.get("roc_auc"),
                "train_s": val.get("train_seconds"),
                "infer_ms_per_1k": 1e6 * record["inference_seconds"] / m["n"],
                "n_parameters": record.get("n_parameters"),
            }
        )
    return pd.DataFrame(rows)


def _cell(key: str, value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "–"
    if key == "f1_ci":
        return f"[{value[0]:.3f}, {value[1]:.3f}]"
    if key == "n_parameters":
        return f"{int(value):,}"
    if key in ("train_s", "infer_ms_per_1k"):
        return f"{value:,.1f}" if value >= 1 else f"{value:.3f}"
    return f"{value:.3f}"


def render(table: pd.DataFrame, fmt: str) -> str:
    """Format the collected table as "markdown" or "latex" (booktabs) text."""
    header = ["Model", *COLUMNS.values()]
    body = [
        [LABELS.get(row["model"], row["model"]), *(_cell(k, row[k]) for k in COLUMNS)]
        for _, row in table.iterrows()
    ]
    if fmt == "markdown":
        lines = [header, ["---"] * len(header), *body]
        return "\n".join("| " + " | ".join(r) + " |" for r in lines)
    if fmt == "latex":
        esc = [[c.replace("%", r"\%").replace("–", "--") for c in r] for r in [header, *body]]
        lines = [r"\begin{tabular}{l" + "r" * len(COLUMNS) + "}", r"\toprule"]
        lines.append(" & ".join(esc[0]) + r" \\")
        lines.append(r"\midrule")
        lines += [" & ".join(r) + r" \\" for r in esc[1:]]
        lines += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(lines)
    raise ValueError(f"unknown format {fmt!r}")


def main() -> None:
    """Print the results table for the chosen split and format."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--format", default="markdown", choices=("markdown", "latex"))
    args = parser.parse_args()
    table = collect_results(project_path(load_config(), "results_dir"), args.split)
    print(render(table, args.format))


if __name__ == "__main__":
    main()
