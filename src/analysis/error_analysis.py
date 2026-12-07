"""Error analysis on the test set, written to results/error_analysis.md (+ .json).

Usage: ``python -m src.analysis.error_analysis`` after the models have test
predictions (and, for the rephrase examples, after ``src.experiments.rephrase``).

Sections:
1. Error overlap: which sarcastic tweets each combination of models catches,
   and false positives shared by every model.
2. Errors by human difficulty and by tweet length.
3. Rule-based cues on test: how often each fires per class, and its precision.
4. TF-IDF's most sarcastic / non-sarcastic n-grams.
5. Examples: sarcastic tweets every model misses, non-sarcastic tweets every
   model flags, and rephrase pairs every model ranks the wrong way round.
"""

from __future__ import annotations

import json
import logging
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.experiments.human_comparison import MAJORITY, load_human_labels
from src.run import load_trained_model
from src.utils import load_config, project_path, setup_logging

logger = logging.getLogger(__name__)

MODELS: tuple[str, ...] = ("rule", "tfidf", "roberta")
N_EXAMPLES = 8
LENGTH_BINS = (0, 10, 20, 30, 1000)  # words; the last bin is "30+"


def load_predictions(results_dir: Path) -> pd.DataFrame:
    """One row per test tweet: id, text, label and ``pred_<model>`` / ``score_<model>``."""
    merged: pd.DataFrame | None = None
    for name in MODELS:
        path = results_dir / name / "test_predictions.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
        df = df.rename(columns={"pred": f"pred_{name}", "score": f"score_{name}"})
        if merged is None:
            merged = df
        else:
            merged = merged.merge(df.drop(columns=["text", "label"]), on="id", validate="1:1")
    if merged is None:
        raise FileNotFoundError(f"no test predictions in {results_dir}")
    return merged


def model_names(df: pd.DataFrame) -> list[str]:
    """Model names in a merged predictions frame, read from its pred_<model> columns."""
    return [c.removeprefix("pred_") for c in df.columns if c.startswith("pred_")]


def error_overlap(df: pd.DataFrame) -> dict[str, Any]:
    """Counts of sarcastic tweets caught by exactly each subset of models, and shared FPs."""
    names = model_names(df)
    sarc, plain = df[df["label"] == 1], df[df["label"] == 0]
    caught = {n: sarc[f"pred_{n}"].to_numpy(dtype=bool) for n in names}
    subsets = {}
    for k in range(len(names) + 1):
        for combo in combinations(names, k):
            mask = np.ones(len(sarc), dtype=bool)
            for n in names:
                mask &= caught[n] == (n in combo)
            subsets[" + ".join(combo) or "none"] = int(mask.sum())
    flagged = plain[[f"pred_{n}" for n in names]].astype(bool)
    return {
        "n_sarcastic": int(len(sarc)),
        "sarcastic_caught_by_exactly": subsets,
        "n_non_sarcastic": int(len(plain)),
        "false_positive_by_all": int(flagged.all(axis=1).sum()),
        "false_positive_by_none": int((~flagged).all(axis=1).sum()),
    }


def by_length(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Recall and false-positive rate per tweet-length bin (words), per model."""
    words = df["text"].str.split().str.len()
    bins = pd.cut(words, LENGTH_BINS, right=False)
    rows = []
    for interval, group in df.groupby(bins, observed=True):
        last = interval.right == LENGTH_BINS[-1]
        row: dict[str, Any] = {
            "words": f"{interval.left}+" if last else f"{interval.left}-{interval.right - 1}",
            "n_sarcastic": int((group["label"] == 1).sum()),
            "n_non_sarcastic": int((group["label"] == 0).sum()),
        }
        for n in model_names(df):
            pred = group[f"pred_{n}"]
            row[f"recall_{n}"] = float(pred[group["label"] == 1].mean())
            row[f"fpr_{n}"] = float(pred[group["label"] == 0].mean())
        rows.append(row)
    return rows


def by_human_difficulty(df: pd.DataFrame, human: pd.DataFrame) -> list[dict[str, Any]]:
    """Recall per model on sarcastic tweets humans found easy (3+ of 5) vs hard."""
    merged = df.merge(human[["id", "n_humans_sarcastic"]], on="id", validate="1:1")
    sarc = merged[merged["label"] == 1]
    rows = []
    for bucket, mask in (
        ("easy (3-5 of 5 humans)", sarc["n_humans_sarcastic"] >= MAJORITY),
        ("hard (0-2 of 5 humans)", sarc["n_humans_sarcastic"] < MAJORITY),
    ):
        row: dict[str, Any] = {"bucket": bucket, "n": int(mask.sum())}
        for n in model_names(df):
            row[f"recall_{n}"] = float(sarc.loc[mask, f"pred_{n}"].mean())
        rows.append(row)
    return rows


def rule_cue_stats(df: pd.DataFrame) -> list[dict[str, Any]]:
    """For each rule-based cue on test: firing rate per class and precision when it fires."""
    model = load_trained_model("rule", load_config("rule"))
    fired = [model.cues.detect(t) for t in df["text"]]
    labels = df["label"].to_numpy()
    rows = []
    for cue, weight in model.weights.items():
        on = np.array([cue in f for f in fired])
        rows.append(
            {
                "cue": cue,
                "weight": weight,
                "fires_on_sarcastic": float(on[labels == 1].mean()),
                "fires_on_non_sarcastic": float(on[labels == 0].mean()),
                "precision_when_fired": float(labels[on].mean()) if on.any() else None,
            }
        )
    return rows


def tfidf_top_features(results_dir: Path, k: int = 12) -> dict[str, list]:
    """The k strongest TF-IDF features per class, from the saved test report ({} if missing)."""
    path = results_dir / "tfidf" / "test.json"
    if not path.exists():
        return {}
    feats = json.loads(path.read_text(encoding="utf-8"))["model_report"]["top_features"]
    return {side: feats[side][:k] for side in ("sarcastic", "non_sarcastic")}


def examples(df: pd.DataFrame, human: pd.DataFrame, seed: int) -> dict[str, list[dict]]:
    """Sarcastic tweets missed by every model and non-sarcastic tweets flagged by every model."""
    names = model_names(df)
    preds = df[[f"pred_{n}" for n in names]].astype(bool)
    merged = df.merge(human[["id", "n_humans_sarcastic"]], on="id", validate="1:1")
    cols = ["id", "text", "n_humans_sarcastic"] + [f"score_{n}" for n in names]

    def sample(mask: pd.Series) -> list[dict]:
        picked = merged[mask.to_numpy()]
        return picked.sample(min(N_EXAMPLES, len(picked)), random_state=seed)[cols].to_dict(
            "records"
        )

    return {
        "missed_by_all": sample((df["label"] == 1) & ~preds.any(axis=1)),
        "false_positive_by_all": sample((df["label"] == 0) & preds.all(axis=1)),
    }


def rephrase_failures(results_dir: Path, seed: int) -> dict[str, Any]:
    """Task C test pairs where every model scores the rephrase at least as high as the tweet."""
    path = results_dir / "rephrase" / "test_pairs.csv"
    if not path.exists():
        return {}
    pairs = pd.read_csv(path, keep_default_na=False)
    names = [n for n in MODELS if f"{n}_sarcastic_score" in pairs]
    wrong = np.ones(len(pairs), dtype=bool)
    for n in names:
        wrong &= (pairs[f"{n}_sarcastic_score"] <= pairs[f"{n}_rephrase_score"]).to_numpy()
    picked = pairs[wrong].sample(min(N_EXAMPLES, int(wrong.sum())), random_state=seed)
    return {
        "models": names,
        "n_all_wrong": int(wrong.sum()),
        "n_pairs": int(len(pairs)),
        "examples": picked[["pair_id", "sarcastic", "rephrase", "human_correct"]].to_dict(
            "records"
        ),
    }


# --- Markdown ----------------------------------------------------------------


def _table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_(none)_"
    keys = list(rows[0])

    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(lines)


def to_markdown(report: dict[str, Any]) -> str:
    """Render the error-analysis report as the Markdown in results/error_analysis.md."""
    ov = report["overlap"]
    subsets = ov["sarcastic_caught_by_exactly"]
    parts = [
        "# Error analysis (official test set)",
        "Generated by `python -m src.analysis.error_analysis`; do not edit by hand.",
        "## 1. Error overlap",
        f"Of the {ov['n_sarcastic']} sarcastic test tweets, the number caught by exactly "
        "each combination of models:",
        _table([{"caught by": k, "tweets": v} for k, v in subsets.items()]),
        f"Of the {ov['n_non_sarcastic']} non-sarcastic tweets, {ov['false_positive_by_all']} are "
        f"flagged by every model and {ov['false_positive_by_none']} by none.",
        "## 2. Errors by human difficulty and tweet length",
        "Recall on sarcastic tweets that the human majority did / did not recognize:",
        _table(report["by_human_difficulty"]),
        "Recall and false-positive rate (fpr) by tweet length in words:",
        _table(report["by_length"]),
        "## 3. Rule-based cues on test",
        "`precision_when_fired` is the share of tweets with that cue that are sarcastic "
        "(the test base rate is 0.143).",
        _table(report["rule_cues"]),
        "## 4. TF-IDF top n-grams (logistic-regression weight)",
    ]
    for side, terms in report["tfidf_top_features"].items():
        listed = ", ".join(f"`{t}` ({w:+.2f})" for t, w in terms)
        parts.append(f"- **{side.replace('_', '-')}:** {listed}")
    parts.append("## 5. Examples")
    for key, title in (
        ("missed_by_all", "Sarcastic tweets every model misses"),
        ("false_positive_by_all", "Non-sarcastic tweets every model flags"),
    ):
        parts.append(f"### {title} (random sample)")
        parts.append(_table(report["examples"][key]))
    rf = report["rephrase_failures"]
    if rf:
        parts.append(
            f"### Task C pairs every model ({', '.join(rf['models'])}) ranks the wrong way round "
            f"({rf['n_all_wrong']} of {rf['n_pairs']}; random sample)"
        )
        parts.append(_table(rf["examples"]))
    return "\n\n".join(parts) + "\n"


def main() -> None:
    """Analyze the saved predictions and write results/error_analysis.{md,json}."""
    setup_logging()
    config = load_config()
    results_dir = project_path(config, "results_dir")
    df = load_predictions(results_dir)
    human = load_human_labels(project_path(config, "raw_dir"))
    report = {
        "models": model_names(df),
        "overlap": error_overlap(df),
        "by_human_difficulty": by_human_difficulty(df, human),
        "by_length": by_length(df),
        "rule_cues": rule_cue_stats(df),
        "tfidf_top_features": tfidf_top_features(results_dir),
        "examples": examples(df, human, config["seed"]),
        "rephrase_failures": rephrase_failures(results_dir, config["seed"]),
    }
    (results_dir / "error_analysis.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (results_dir / "error_analysis.md").write_text(to_markdown(report), encoding="utf-8")
    logger.info("wrote %s", results_dir / "error_analysis.md")


if __name__ == "__main__":
    main()
