"""Tests for the results table, error analysis and plots (on small synthetic results)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.analysis import plots
from src.analysis.error_analysis import by_length, error_overlap
from src.analysis.results_table import collect_results, render

CM = [[8, 2], [1, 3]]


def _write_result(results_dir: Path, model: str, split: str, f1: float) -> None:
    out = results_dir / model
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "metrics": {
            "f1_sarcastic": f1,
            "f1_sarcastic_ci95": [f1 - 0.1, f1 + 0.1],
            "precision_sarcastic": 0.6,
            "recall_sarcastic": 0.75,
            "accuracy": 0.79,
            "f1_macro": 0.7,
            "roc_auc": 0.8,
            "confusion_matrix": CM,
            "n": 14,
        },
        "inference_seconds": 0.014,
        "train_seconds": 2.5,
        "n_parameters": 1234,
    }
    (out / f"{split}.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def results_dir(tmp_path: Path) -> Path:
    for model, f1 in (("rule", 0.3), ("tfidf", 0.28)):
        for split in ("val", "test"):
            _write_result(tmp_path, model, split, f1)
    return tmp_path


def test_collect_results_one_row_per_model_in_order(results_dir: Path) -> None:
    table = collect_results(results_dir, "test")
    assert table["model"].tolist() == ["rule", "tfidf"]
    assert table.loc[0, "train_s"] == 2.5  # taken from val.json
    assert table.loc[0, "infer_ms_per_1k"] == pytest.approx(1000.0)  # 14 ms for 14 tweets


def test_render_markdown_and_latex(results_dir: Path) -> None:
    table = collect_results(results_dir, "test")
    md = render(table, "markdown").splitlines()
    assert md[0].startswith("| Model | F1 (sarc.)")
    assert md[2].startswith("| Rule-based cues | 0.300 | [0.200, 0.400]")
    latex = render(table, "latex")
    assert r"95\% CI" in latex and latex.endswith(r"\end{tabular}")
    with pytest.raises(ValueError):
        render(table, "html")


def test_plots_write_pngs(results_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "figs"
    plots.plot_confusion_matrices(results_dir, out)
    plots.plot_metric_comparison(results_dir, out)
    plots.plot_runtime(results_dir, out)
    assert plots.plot_rephrase(results_dir, out) is None  # no rephrase.json yet
    assert {p.name for p in out.glob("*.png")} == {
        "confusion_matrices.png",
        "metric_comparison.png",
        "runtime.png",
    }


@pytest.fixture
def predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": list("abcdef"),
            "text": ["one two", "a b c d e f g h i j k", "x", "y y", "z", "w " * 31],
            "label": [1, 1, 1, 0, 0, 0],
            "pred_rule": [1, 1, 0, 1, 0, 1],
            "pred_tfidf": [1, 0, 0, 1, 0, 0],
        }
    )


def test_error_overlap_partitions_sarcastic_tweets(predictions: pd.DataFrame) -> None:
    ov = error_overlap(predictions)
    assert ov["sarcastic_caught_by_exactly"] == {
        "none": 1,
        "rule": 1,
        "tfidf": 0,
        "rule + tfidf": 1,
    }
    assert sum(ov["sarcastic_caught_by_exactly"].values()) == ov["n_sarcastic"]
    assert (ov["false_positive_by_all"], ov["false_positive_by_none"]) == (1, 1)


def test_by_length_bins(predictions: pd.DataFrame) -> None:
    rows = {r["words"]: r for r in by_length(predictions)}
    assert set(rows) == {"0-9", "10-19", "30+"}
    assert rows["10-19"]["recall_rule"] == 1.0 and rows["10-19"]["recall_tfidf"] == 0.0
    assert rows["30+"]["fpr_rule"] == 1.0
