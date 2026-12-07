"""Rephrasing experiment: does a model still flag sarcasm once the surface cues are removed?

For each (sarcastic tweet, author's non-sarcastic rephrase) pair, a model that
understands the meaning should predict 1 for the tweet and 0 for the rephrase.
Pairs come from the validation split (train file) and Task C test pairs. The
rephrase says the same thing as the tweet, so topic and vocabulary are mostly
held fixed and only the sarcastic framing changes (minimal pairs).

Usage: ``python -m src.experiments.rephrase`` (after the models are trained with
``python -m src.run --model <name> --split val``). Writes results/rephrase.json
and results/rephrase/{split}_pairs.csv with one score column per model.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data import clean_text, read_split
from src.models.base import SarcasmModel
from src.run import load_trained_model
from src.utils import load_config, project_path, setup_logging

logger = logging.getLogger(__name__)

# The baselines ignore the text. Extra-seed runs (roberta_seed1, ...) are found in checkpoints/.
MODELS: tuple[str, ...] = ("rule", "tfidf", "tfidf_aug", "roberta", "roberta_aug")


def load_pairs(split: str, config: dict[str, Any]) -> pd.DataFrame:
    """Return columns pair_id, sarcastic, rephrase for 'val' or 'test' (Task C).

    Both texts are cleaned like the model inputs (``config['cleaning']``). Test
    pairs also get ``human_correct`` (the 5-annotator majority picked the
    sarcastic text) and ``human_votes`` (annotators in that majority, 3-5).
    """
    if split == "val":
        val = read_split(project_path(config, "processed_dir") / "val.csv")
        val = val[(val["label"] == 1) & (val["rephrase"] != "")]
        pairs = pd.DataFrame(
            {
                "pair_id": val["id"].to_numpy(),
                "sarcastic": val["text"].to_numpy(),
                "rephrase": val["rephrase"].to_numpy(),
            }
        )
    elif split == "test":
        raw_dir = project_path(config, "raw_dir")
        task_c = pd.read_csv(raw_dir / "task_C_En_test.csv")
        human = pd.read_csv(raw_dir / "human_task_C_En.csv")
        if len(task_c) != len(human) or not task_c["text_0"].equals(human["text_0"]):
            raise ValueError("human_task_C_En.csv rows do not line up with task_C_En_test.csv")
        first = task_c["sarcastic_id"].to_numpy() == 0
        pairs = pd.DataFrame(
            {
                "pair_id": [f"taskC-{i:03d}" for i in range(len(task_c))],
                "sarcastic": np.where(first, task_c["text_0"], task_c["text_1"]),
                "rephrase": np.where(first, task_c["text_1"], task_c["text_0"]),
                "human_correct": (
                    human["human_aggregated"] == human["sarcastic_id_ref"]
                ).to_numpy(),
                "human_votes": human["human_votes"].to_numpy(),
            }
        )
    else:
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    for col in ("sarcastic", "rephrase"):
        pairs[col] = [clean_text(str(t), config["cleaning"]) for t in pairs[col]]
    return pairs.reset_index(drop=True)


def pair_metrics(s_score: np.ndarray, r_score: np.ndarray, threshold: float) -> dict[str, Any]:
    """Metrics for one model on aligned sarcastic / rephrase scores.

    - sarcastic_flagged: share of sarcastic tweets predicted sarcastic
    - rephrase_flagged: share of rephrases predicted sarcastic (ideally 0)
    - flip_rate: share of pairs with tweet -> 1 and rephrase -> 0 (both right)
    - pairwise_accuracy: share of pairs where the tweet scores higher than its
      rephrase, ties count half. This is Task C's question ("which one is
      sarcastic?"); it does not depend on the threshold, and 0.5 is chance.
    """
    s_pred, r_pred = s_score >= threshold, r_score >= threshold
    return {
        "n_pairs": int(len(s_score)),
        "sarcastic_flagged": float(s_pred.mean()),
        "rephrase_flagged": float(r_pred.mean()),
        "flip_rate": float((s_pred & ~r_pred).mean()),
        "pairwise_accuracy": float(((s_score > r_score) + 0.5 * (s_score == r_score)).mean()),
        "mean_score_drop": float((s_score - r_score).mean()),
    }


def flip_rate(model: SarcasmModel, pairs: pd.DataFrame) -> dict[str, Any]:
    """Share of pairs where the model predicts sarcastic=1 and rephrase=0, plus breakdowns.

    Returns ``pair_metrics`` under ``overall`` and, for test pairs, split by
    whether the human majority picked the right text (``human_correct`` /
    ``human_wrong``). The per-pair scores are under ``scores``.
    """
    s_score = model.predict_scores(pairs["sarcastic"].tolist())
    r_score = model.predict_scores(pairs["rephrase"].tolist())
    result: dict[str, Any] = {"overall": pair_metrics(s_score, r_score, model.threshold)}
    if "human_correct" in pairs:
        right = pairs["human_correct"].to_numpy(dtype=bool)
        for name, mask in (("human_correct", right), ("human_wrong", ~right)):
            if mask.any():
                result[name] = pair_metrics(s_score[mask], r_score[mask], model.threshold)
    result["scores"] = {"sarcastic": s_score, "rephrase": r_score}
    return result


def runs(checkpoints_dir: Path) -> list[tuple[str, str]]:
    """(model, run) for each model in MODELS and each of its extra-seed runs."""
    out = []
    for name in MODELS:
        out.append((name, name))
        seeded = sorted(checkpoints_dir.glob(f"{name}_seed*"), key=lambda d: d.name)
        out += [(name, d.name) for d in seeded if d.name.removeprefix(f"{name}_seed").isdigit()]
    return out


def main() -> None:
    """Score every trained run on the rephrase pairs and write results/rephrase.json."""
    setup_logging()
    base = load_config()
    results_dir = project_path(base, "results_dir")
    (results_dir / "rephrase").mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    for split in ("val", "test"):
        pairs = load_pairs(split, base)
        out[split] = {}
        if "human_correct" in pairs:
            out[split]["human"] = {"pairwise_accuracy": float(pairs["human_correct"].mean())}
        for name, run in runs(project_path(base, "checkpoints_dir")):
            try:
                model = load_trained_model(name, load_config(name), run)
            except FileNotFoundError as err:
                logger.warning("skipping %s: %s", run, err)
                continue
            res = flip_rate(model, pairs)
            del model  # free GPU memory before loading the next RoBERTa
            scores = res.pop("scores")
            pairs[f"{run}_sarcastic_score"] = scores["sarcastic"]
            pairs[f"{run}_rephrase_score"] = scores["rephrase"]
            out[split][run] = res
            logger.info("%s %-12s %s", split, run, res["overall"])
        pairs.to_csv(results_dir / "rephrase" / f"{split}_pairs.csv", index=False)
    path = results_dir / "rephrase.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote %s", path)


if __name__ == "__main__":
    main()
