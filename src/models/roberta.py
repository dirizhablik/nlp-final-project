"""Fine-tuned ``roberta-base`` classifier (Hugging Face Transformers + PyTorch).

Config: configs/roberta.yaml.

``fit`` fine-tunes one model per entry of ``loss_weighting`` (plain cross-entropy
and class-weighted cross-entropy) for up to ``epochs`` epochs, scores validation
after every epoch, and keeps the single (weighting, epoch) with the best
sarcastic-class F1. The decision threshold on P(sarcastic) stays fixed at
``threshold`` (0.5), for the same reason as TF-IDF: a threshold tuned on the 25%
sarcastic validation split over-flags on the 14% sarcastic test set.

Batches are padded to their longest tweet (dynamic padding) and truncated at
``max_len`` tokens. Runs on CUDA, MPS or CPU via ``src.utils.get_device``. MPS
kernels are not bit-for-bit deterministic, so reruns on a Mac can differ slightly.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.data import with_rephrases
from src.evaluate import Timer, f1_sarcastic
from src.models.base import SarcasmModel
from src.utils import get_device

logger = logging.getLogger(__name__)

WEIGHTS_DIR = "weights"
EVAL_BATCH_SIZE = 32


def class_weights(labels: np.ndarray, weighting: str) -> torch.Tensor | None:
    """Cross-entropy class weights: None, or "balanced" (n / (2 * count), as in scikit-learn)."""
    if weighting == "none":
        return None
    if weighting != "balanced":
        raise ValueError(f"unknown loss_weighting {weighting!r}; use 'none' or 'balanced'")
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=2)
    return torch.tensor(len(labels) / (2 * counts), dtype=torch.float32)


class RobertaModel(SarcasmModel):
    """roberta-base with a binary classification head."""

    name = "roberta"
    state_attrs = ("best_params", "history")

    def __init__(self, config: dict[str, Any], seed: int) -> None:
        super().__init__(config, seed)
        self.device = get_device()
        self.tokenizer: Any = None
        self.model: torch.nn.Module | None = None
        self.best_params: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []

    # --- training ------------------------------------------------------------

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        """Fine-tune once per loss weighting; keep the (weighting, epoch) with the best val F1."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.config["pretrained"])
        y_val = val["label"].to_numpy()
        best_f1, best_state = -1.0, None
        self.history = []
        for weighting in self.config["loss_weighting"]:
            torch.manual_seed(self.seed)  # same head init and batch order for each weighting
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.config["pretrained"], num_labels=2
            ).to(self.device)
            for epoch, seconds in self._train_epochs(train, weighting):
                val_scores = self.predict_scores(val["text"].tolist())
                f1 = f1_sarcastic(y_val, val_scores >= self.threshold)
                self.history.append(
                    {
                        "loss_weighting": weighting,
                        "epoch": epoch,
                        "val_f1_sarcastic": f1,
                        "epoch_seconds": seconds,
                    }
                )
                logger.info("weighting=%-8s epoch %d  val F1=%.4f", weighting, epoch, f1)
                if f1 > best_f1:  # strict '>' keeps the earlier epoch on ties
                    best_f1 = f1
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in self._net().state_dict().items()
                    }
                    self.best_params = {"loss_weighting": weighting, "epoch": epoch}
        self._net().load_state_dict(best_state)
        logger.info("best: %s (val F1=%.4f)", self.best_params, best_f1)

    def _train_epochs(self, train: pd.DataFrame, weighting: str) -> Iterator[tuple[int, float]]:
        """Train the current ``self.model``, yielding (epoch, seconds) after each epoch."""
        cfg = self.config
        texts, labels = train["text"].tolist(), train["label"].to_numpy()
        weight = class_weights(labels, weighting)
        weight = None if weight is None else weight.to(self.device)
        net = self._net()
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=float(cfg["lr"]), weight_decay=cfg["weight_decay"]
        )
        total = -(-len(texts) // cfg["batch_size"]) * cfg["epochs"]
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(cfg["warmup_ratio"] * total), total
        )
        generator = torch.Generator().manual_seed(self.seed)
        for epoch in range(1, cfg["epochs"] + 1):
            net.train()
            order = torch.randperm(len(texts), generator=generator).tolist()
            with Timer() as timer:
                for start in range(0, len(texts), cfg["batch_size"]):
                    idx = order[start : start + cfg["batch_size"]]
                    batch = self._encode([texts[i] for i in idx])
                    target = torch.tensor(labels[idx], device=self.device)
                    loss = F.cross_entropy(net(**batch).logits, target, weight=weight)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
            yield epoch, timer.seconds

    def _encode(self, texts: list[str]) -> dict[str, torch.Tensor]:
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config["max_len"],
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in batch.items()}

    # --- prediction ----------------------------------------------------------

    @torch.no_grad()
    def predict_scores(self, texts: Sequence[str]) -> np.ndarray:
        """Softmax probability of the sarcastic class."""
        net = self._net()
        net.eval()
        texts = list(texts)
        order = np.argsort([len(t) for t in texts], kind="stable")  # similar lengths, less padding
        scores = np.zeros(len(texts))
        for i in range(0, len(texts), EVAL_BATCH_SIZE):
            idx = order[i : i + EVAL_BATCH_SIZE]
            logits = net(**self._encode([texts[j] for j in idx])).logits
            scores[idx] = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        return scores

    def report(self) -> dict[str, Any]:
        return {
            "best_params": self.best_params,
            "threshold": self.threshold,
            "history": self.history,
            "device": str(self.device),
        }

    def size(self) -> dict[str, int]:
        return {"n_parameters": int(sum(p.numel() for p in self._net().parameters()))}

    def _net(self) -> torch.nn.Module:
        if self.model is None:
            raise RuntimeError("RobertaModel is not fitted; call fit() or load() first")
        return self.model

    # --- persistence ---------------------------------------------------------

    def save(self, directory: Path) -> None:
        super().save(directory)
        self._net().save_pretrained(directory / WEIGHTS_DIR)
        self.tokenizer.save_pretrained(directory / WEIGHTS_DIR)

    @classmethod
    def load(cls, directory: Path) -> Self:
        model = super().load(directory)
        model.tokenizer = AutoTokenizer.from_pretrained(directory / WEIGHTS_DIR)
        model.model = AutoModelForSequenceClassification.from_pretrained(
            directory / WEIGHTS_DIR
        ).to(model.device)
        return model


class RobertaAugModel(RobertaModel):
    """RoBERTa trained on train plus the author rephrases as extra non-sarcastic examples."""

    name = "roberta_aug"

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        super().fit(with_rephrases(train), val)
