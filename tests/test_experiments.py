"""Tests for the rephrasing experiment and the human comparison."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from src.experiments.human_comparison import compare, human_metrics, load_human_labels
from src.experiments.rephrase import flip_rate, load_pairs, pair_metrics
from src.models.base import SarcasmModel
from src.utils import load_config, project_path


class _KeywordModel(SarcasmModel):
    """Scores 1.0 for texts containing 'oh great', else 0.0."""

    name = "keyword"

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        pass

    def predict_scores(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([float("oh great" in t) for t in texts])

    def size(self) -> dict[str, int]:
        return {"n_parameters": 0}


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


# --- rephrase ----------------------------------------------------------------


def test_pair_metrics_counts_flips_and_ties() -> None:
    s = np.array([0.9, 0.9, 0.2, 0.5])
    r = np.array([0.1, 0.8, 0.6, 0.5])
    m = pair_metrics(s, r, threshold=0.5)
    assert m["sarcastic_flagged"] == 0.75  # 0.9, 0.9, 0.5
    assert m["rephrase_flagged"] == 0.75  # 0.8, 0.6, 0.5
    assert m["flip_rate"] == 0.25  # only the first pair is 1 -> 0
    assert m["pairwise_accuracy"] == (1 + 1 + 0 + 0.5) / 4  # the tie counts half


def test_flip_rate_on_minimal_pairs() -> None:
    pairs = pd.DataFrame(
        {
            "pair_id": ["a", "b"],
            "sarcastic": ["oh great, rain again", "lovely day"],
            "rephrase": ["I hate the rain", "nice day"],
            "human_correct": [True, False],
        }
    )
    res = flip_rate(_KeywordModel({}, seed=0), pairs)
    assert res["overall"]["flip_rate"] == 0.5
    assert res["human_correct"]["flip_rate"] == 1.0
    assert res["human_wrong"]["flip_rate"] == 0.0
    assert res["scores"]["sarcastic"].tolist() == [1.0, 0.0]


def test_load_pairs_val_and_test(config: dict) -> None:
    val, test = load_pairs("val", config), load_pairs("test", config)
    assert len(val) == 129 and len(test) == 200
    for pairs in (val, test):
        assert (pairs["sarcastic"] != pairs["rephrase"]).all()
        assert not pairs["sarcastic"].str.contains("@", regex=False).any()  # mentions masked
    assert set(test["human_votes"]) <= {3, 4, 5}
    with pytest.raises(ValueError):
        load_pairs("train", config)


# --- human comparison --------------------------------------------------------


def test_human_labels_line_up_with_processed_test(config: dict) -> None:
    human = load_human_labels(project_path(config, "raw_dir"))
    test = pd.read_csv(project_path(config, "processed_dir") / "test.csv", dtype={"id": str})
    assert human["id"].tolist() == test["id"].tolist()
    assert (human["label"].to_numpy() == test["label"].to_numpy()).all()
    assert human["n_humans_sarcastic"].between(0, 5).all()


def test_human_majority_f1_matches_the_eda(config: dict) -> None:
    human = load_human_labels(project_path(config, "raw_dir"))
    assert human_metrics(human, seed=0)["f1_sarcastic"] == pytest.approx(0.613, abs=0.001)


def test_compare_buckets_by_human_votes() -> None:
    human = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "label": [1, 1, 0, 0],
            "human_aggregated": [1, 0, 1, 0],
            "n_humans_sarcastic": [5, 1, 4, 0],
        }
    )
    preds = human[["id", "label"]].assign(pred=[1, 0, 1, 0], score=[0.9, 0.2, 0.8, 0.1])
    res = compare(preds, human)
    assert res["recall_by_bucket"]["easy"] == {"n": 1, "pred_sarcastic_rate": 1.0}
    assert res["recall_by_bucket"]["hard"] == {"n": 1, "pred_sarcastic_rate": 0.0}
    assert res["false_positive_rate_by_bucket"]["misleads_humans"]["pred_sarcastic_rate"] == 1.0
    assert res["agreement_with_humans"]["share_agree"] == 1.0
    assert res["score_vote_correlation"] == pytest.approx(1.0)


def test_compare_rejects_unknown_ids() -> None:
    human = pd.DataFrame(
        {"id": ["a"], "label": [1], "human_aggregated": [1], "n_humans_sarcastic": [5]}
    )
    preds = pd.DataFrame({"id": ["a", "z"], "label": [1, 0], "pred": [1, 0], "score": [1.0, 0.0]})
    with pytest.raises(ValueError):
        compare(preds, human)
