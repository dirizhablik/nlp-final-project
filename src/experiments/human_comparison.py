"""Compare model predictions on test with third-party human annotations.

data/raw/human_task_A_En.csv lists, per test tweet, how many of 5 annotators
judged it sarcastic. That allows splitting test into "easy" and "hard"
examples for humans and checking whether models struggle in the same places.

A sarcastic tweet is "easy" when a majority (3+ of 5) of annotators recognized
it and "hard" otherwise. A non-sarcastic tweet "misleads humans" when 3+ of 5
annotators called it sarcastic.

Usage: ``python -m src.experiments.human_comparison`` (reads
results/{model}/test_predictions.csv, writes results/human_comparison.json).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.evaluate import compute_metrics
from src.utils import load_config, project_path, setup_logging

logger = logging.getLogger(__name__)

MODELS: tuple[str, ...] = ("rule", "tfidf", "tfidf_aug", "roberta", "roberta_aug")
MAJORITY = 3  # of 5 annotators


def load_human_labels(raw_dir: Path) -> pd.DataFrame:
    """Return test ids aligned with human_aggregated and n_humans_sarcastic.

    The annotation file has the same rows in the same order as the Task A test
    file (a few texts differ only in whitespace), so rows are matched by
    position, which is also how test ids are assigned (``test-00042``). The gold
    labels of both files are checked to agree.
    """
    human = pd.read_csv(raw_dir / "human_task_A_En.csv")
    test = pd.read_csv(raw_dir / "task_A_En_test.csv")
    if len(human) != len(test) or not (human["sarcasm_ref"] == test["sarcastic"]).all():
        raise ValueError("human_task_A_En.csv does not line up with task_A_En_test.csv")
    return pd.DataFrame(
        {
            "id": [f"test-{i:05d}" for i in range(len(human))],
            "label": human["sarcasm_ref"].astype(int),
            "human_aggregated": human["human_aggregated"].astype(int),
            "n_humans_sarcastic": human["#humans_sarcasm"].astype(int),
        }
    )


def compare(predictions: pd.DataFrame, human: pd.DataFrame) -> dict[str, Any]:
    """Model metrics by human-agreement bucket, and model vs. human agreement.

    ``predictions`` has the evaluate.py columns (id, label, pred, score).
    Returns:
    - recall_by_bucket: share predicted sarcastic among sarcastic tweets humans
      found easy / hard
    - false_positive_rate_by_bucket: the same among non-sarcastic tweets that did
      / did not mislead the human majority
    - by_votes: for every (label, number of sarcastic votes 0-5): n and the share
      the model predicted sarcastic
    - agreement_with_humans: share of tweets where model and human majority agree,
      and Cohen's kappa
    - score_vote_correlation: Spearman correlation of the model score with the
      number of sarcastic votes (does the model rank tweets like people do?)
    """
    df = predictions[["id", "label", "pred", "score"]].merge(
        human.drop(columns="label"), on="id", validate="one_to_one"
    )
    if len(df) != len(predictions):
        raise ValueError("some prediction ids have no human annotation")
    sarc, plain = df[df["label"] == 1], df[df["label"] == 0]
    easy = sarc["n_humans_sarcastic"] >= MAJORITY
    misleading = plain["n_humans_sarcastic"] >= MAJORITY

    def rate(frame: pd.DataFrame) -> dict[str, Any]:
        return {"n": int(len(frame)), "pred_sarcastic_rate": float(frame["pred"].mean())}

    return {
        "recall_by_bucket": {"easy": rate(sarc[easy]), "hard": rate(sarc[~easy])},
        "false_positive_rate_by_bucket": {
            "misleads_humans": rate(plain[misleading]),
            "clear_to_humans": rate(plain[~misleading]),
        },
        "by_votes": [
            {"label": int(label), "n_humans_sarcastic": int(votes), **rate(group)}
            for (label, votes), group in df.groupby(["label", "n_humans_sarcastic"])
        ],
        "agreement_with_humans": {
            "share_agree": float((df["pred"] == df["human_aggregated"]).mean()),
            "cohen_kappa": float(cohen_kappa_score(df["pred"], df["human_aggregated"])),
        },
        "score_vote_correlation": float(df["score"].rank().corr(df["n_humans_sarcastic"].rank())),
    }


def human_metrics(human: pd.DataFrame, seed: int) -> dict[str, Any]:
    """The human majority vote scored like a model (score = share of sarcastic votes)."""
    return compute_metrics(
        human["label"].to_numpy(),
        human["human_aggregated"].to_numpy(),
        scores=human["n_humans_sarcastic"].to_numpy() / 5,
        seed=seed,
    )


def main() -> None:
    """Compare each model's test predictions with the human annotations and write the JSON."""
    setup_logging()
    config = load_config()
    results_dir = project_path(config, "results_dir")
    human = load_human_labels(project_path(config, "raw_dir"))
    sarcastic = human["label"] == 1
    easy = human["n_humans_sarcastic"] >= MAJORITY
    out: dict[str, Any] = {
        "human_majority": human_metrics(human, config["seed"]),
        "n_sarcastic_easy": int((sarcastic & easy).sum()),
        "n_sarcastic_hard": int((sarcastic & ~easy).sum()),
    }
    for name in MODELS:
        path = results_dir / name / "test_predictions.csv"
        if not path.exists():
            logger.warning("skipping %s: %s not found", name, path)
            continue
        out[name] = compare(pd.read_csv(path, dtype={"id": str}), human)
        logger.info("%-7s recall easy/hard: %s", name, out[name]["recall_by_bucket"])
    out_path = results_dir / "human_comparison.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote %s", out_path)


if __name__ == "__main__":
    main()
