"""Single entry point: ``python -m src.run --model {rule,tfidf,roberta} --split {val,test}``.

``--split val`` trains on train, tunes on val, saves the model to
checkpoints/{model}/ and reports validation metrics.
``--split test`` loads that saved model and evaluates it once on test, so
nothing can be tuned on the test set.

``--seed N`` overrides the seed in configs/base.yaml and stores the run under
``{model}_seed{N}`` (checkpoint and results), so extra seeds sit next to the
default run instead of overwriting it.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import pandas as pd

from src.data import load_splits
from src.evaluate import Timer, evaluate
from src.models import MODEL_NAMES, get_model_class
from src.models.base import SarcasmModel
from src.utils import load_config, project_path, set_seed, setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Read --model, --split and the optional --seed from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--seed", type=int, help="override the seed; saves as <model>_seed<N>")
    return parser.parse_args()


def run_name(model: str, seed: int | None) -> str:
    """Where a run is stored: the model name, plus ``_seed<N>`` when the seed is overridden."""
    return model if seed is None else f"{model}_seed{seed}"


def train_model(
    name: str, config: dict[str, Any], splits: dict[str, pd.DataFrame], run: str | None = None
) -> tuple[SarcasmModel, float]:
    """Fit a fresh model on train (tuning on val) and save it; return it and the fit time."""
    model = get_model_class(name)(config["model"], seed=config["seed"])
    with Timer() as timer:
        model.fit(splits["train"], splits["val"])
    model.save(project_path(config, "checkpoints_dir") / (run or name))
    return model, timer.seconds


def load_trained_model(name: str, config: dict[str, Any], run: str | None = None) -> SarcasmModel:
    """Load the model saved by a previous ``--split val`` run (stored under ``run``)."""
    directory = project_path(config, "checkpoints_dir") / (run or name)
    if not directory.exists():
        raise FileNotFoundError(f"No trained {name!r} model in {directory}; run --split val first")
    return get_model_class(name).load(directory)


def predict_split(model: SarcasmModel, df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Score one split; return per-example predictions and the inference time."""
    texts = df["text"].tolist()
    with Timer() as timer:
        scores = model.predict_scores(texts)
    preds = df[["id", "text", "label"]].assign(
        score=scores, pred=(scores >= model.threshold).astype(int)
    )
    return preds, timer.seconds


def main() -> None:
    """Train on val (or load the saved model on test), evaluate, write results/<run>/."""
    setup_logging()
    args = parse_args()
    config = load_config(args.model)
    if args.seed is not None:
        config["seed"] = args.seed
    run = run_name(args.model, args.seed)
    set_seed(config["seed"])
    splits = load_splits(config)

    info: dict[str, Any] = {"seed": config["seed"]}
    if args.split == "val":
        model, info["train_seconds"] = train_model(args.model, config, splits, run)
    else:
        model = load_trained_model(args.model, config, run)

    preds, info["inference_seconds"] = predict_split(model, splits[args.split])
    info.update(model.size())
    info["model_report"] = model.report()
    metrics = evaluate(
        run,
        args.split,
        preds,
        info,
        project_path(config, "results_dir"),
        seed=config["seed"],
    )
    logger.info("%s on %s: F1(sarcastic)=%.4f", run, args.split, metrics["f1_sarcastic"])


if __name__ == "__main__":
    main()
