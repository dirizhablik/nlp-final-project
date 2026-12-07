"""Tests for rephrase augmentation, the paired bootstrap, and extra-seed runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.analysis.significance import seed_runs
from src.data import with_rephrases
from src.evaluate import paired_f1_bootstrap
from src.experiments.rephrase import runs
from src.models.tfidf_lr import TfidfAugModel
from src.run import run_name
from src.utils import load_config
from tests.helpers import frame


def test_with_rephrases_adds_one_non_sarcastic_row_per_rephrase() -> None:
    train = frame(["oh great", "plain", "wow nice"], [1, 0, 1], ["this is bad", "", "not nice"])
    out = with_rephrases(train)
    assert len(out) == 5
    extra = out.iloc[3:]
    assert extra["text"].tolist() == ["this is bad", "not nice"]
    assert (extra["label"] == 0).all() and (extra["rephrase"] == "").all()
    assert extra["id"].tolist() == ["x-0-rephrase", "x-2-rephrase"]
    assert len(train) == 3  # the input is not modified


def test_tfidf_aug_learns_from_rephrases() -> None:
    cfg = load_config("tfidf_aug")["model"]
    cfg["vectorizer"]["min_df"] = 1
    cfg["grid"] = {"C": [10.0], "class_weight": ["balanced"]}
    rephrases = ["zebra quiet"] * 4 + [""] * 4
    train = frame(["love mondays"] * 4 + ["nice walk"] * 4, [1] * 4 + [0] * 4, rephrases)
    model = TfidfAugModel(cfg, seed=0)
    model.fit(train, frame(["love mondays", "nice walk"], [1, 0]))
    vocab = model.pipeline.named_steps["tfidf"].vocabulary_
    assert "zebra" in vocab  # only reachable through the rephrases
    assert model.predict_scores(["zebra quiet"])[0] < 0.5


def test_paired_bootstrap() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    good = y.copy()
    bad = np.array([1, 0, 0, 1, 1, 0, 0, 0])
    same = paired_f1_bootstrap(y, bad, bad, seed=0, n_resamples=200)
    assert same["f1_diff"] == 0 and same["f1_diff_ci95"] == [0.0, 0.0]
    assert same["p_a_not_better"] == 1.0  # diff <= 0 on every resample
    better = paired_f1_bootstrap(y, good, bad, seed=0, n_resamples=200)
    assert better["f1_diff"] > 0 and better["p_a_not_better"] < 0.05


def test_run_name() -> None:
    assert run_name("roberta", None) == "roberta"
    assert run_name("roberta", 3) == "roberta_seed3"


def test_rephrase_runs_include_extra_seeds(tmp_path: Path) -> None:
    for d in ("roberta_seed1", "roberta_seed2", "roberta_aug_seed1", "roberta_seedx"):
        (tmp_path / d).mkdir()
    found = runs(tmp_path)
    assert ("roberta", "roberta_seed1") in found and ("roberta", "roberta_seed2") in found
    assert ("roberta_aug", "roberta_aug_seed1") in found
    assert ("roberta", "roberta_aug_seed1") not in found  # belongs to roberta_aug only
    assert all(run != "roberta_seedx" for _, run in found)


def _result(directory: Path, split: str, f1: float) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    record = {"metrics": {"f1_sarcastic": f1, "roc_auc": 0.7}}
    (directory / f"{split}.json").write_text(json.dumps(record))


def test_seed_runs_summarize_mean_and_sd(tmp_path: Path) -> None:
    for run, f1 in (("roberta", 0.30), ("roberta_seed1", 0.40), ("roberta_seed2", 0.35)):
        _result(tmp_path / run, "val", f1 + 0.1)
        _result(tmp_path / run, "test", f1)
    out = seed_runs(tmp_path, base_seed=42)
    assert [r["seed"] for r in out["roberta"]["runs"]] == [1, 2, 42]
    assert out["roberta"]["mean"]["test_f1"] == pytest.approx(0.35)
    assert out["roberta"]["sd"]["test_f1"] == pytest.approx(0.05)
    assert out["roberta"]["mean"]["rephrase_test_pairwise"] is None  # no rephrase.json
    assert "roberta_aug" not in out
