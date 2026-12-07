"""Tests for the parts of the RoBERTa model that do not need the pretrained weights."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.roberta import RobertaModel, class_weights
from src.utils import load_config


def test_balanced_class_weights_match_sklearn_formula() -> None:
    labels = np.array([0, 0, 0, 1])  # 3:1 like the training split
    weights = class_weights(labels, "balanced")
    assert torch.allclose(weights, torch.tensor([4 / 6, 4 / 2]))


def test_no_weighting_and_unknown_weighting() -> None:
    assert class_weights(np.array([0, 1]), "none") is None
    with pytest.raises(ValueError):
        class_weights(np.array([0, 1]), "inverse")


def test_config_lists_known_weightings_and_fixed_threshold() -> None:
    config = load_config("roberta")["model"]
    for weighting in config["loss_weighting"]:
        class_weights(np.array([0, 1]), weighting)  # raises if the config has a typo
    assert RobertaModel(config, seed=0).threshold == 0.5


def test_unfitted_model_refuses_to_predict() -> None:
    model = RobertaModel(load_config("roberta")["model"], seed=0)
    with pytest.raises(RuntimeError):
        model.predict_scores(["hello"])
