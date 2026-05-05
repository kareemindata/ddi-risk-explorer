"""Sequential trainer for the TwoSides side-effect head.

Loads the trained DrugBank checkpoint, freezes its GINE encoder, and trains a
multi-label sigmoid head on filtered TwoSides side effects. The encoder
weights — and therefore DrugBank top-1 — are guaranteed unchanged.

Saves the best head (by validation macro-AUROC) to
artifacts/checkpoints/twosides_head_th{threshold}.pt and the full evaluation
report to artifacts/metrics/twosides_th{threshold}.json.
"""

import json
import logging
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config import settings
from ..data.twosides_dataset import TwoSidesDataset, collate_twosides
from ..data.twosides_loader import TwoSidesSplits, load_twosides
from ..logging_config import setup_logging
from ..models.se_head import TwoSidesModel
from .twosides_metrics import compute_twosides_metrics

log = logging.getLogger(__name__)


@dataclass
class TwoSidesTrainConfig:
    threshold: int = 500
    epochs: int = 30
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    patience: int = 5
    grad_clip: float = 1.0
    num_workers: int = 0
    seed: int = 42
    pos_weight_clip: float = 50.0  # cap for class-imbalance loss weighting


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _warmup_cosine(epoch: int, warmup: int, total: int, base_lr: float) -> float:
    if epoch < warmup:
        return base_lr * (epoch + 1) / max(1, warmup)
    progress = (epoch - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def _compute_pos_weight(train_df: pd.DataFrame, num_labels: int, clip: float) -> torch.Tensor:
    """BCE pos_weight = (num_negatives / num_positives) per label, capped."""
    label_matrix = np.stack(train_df["labels"].values)  # (N, L)
    pos = label_matrix.sum(axis=0)
    neg = label_matrix.shape[0] - pos
    pos = np.maximum(pos, 1.0)  # avoid divide-by-zero
    pw = neg / pos
    pw = np.minimum(pw, clip)
    return torch.tensor(pw, dtype=torch.float)


@torch.no_grad()
def _collect_predictions(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_y_true, all_y_score = [], []
    for batch_a, batch_b, labels in loader:
        if batch_a is None:
            continue
        batch_a = batch_a.to(device)
        batch_b = batch_b.to(device)
        labels = labels.to(device)
        logits = model(batch_a, batch_b)
        probs = torch.sigmoid(logits)
        all_y_true.append(labels.cpu().numpy())
        all_y_score.append(probs.cpu().numpy())
    if not all_y_true:
        return np.zeros((0, 0)), np.zeros((0, 0))
    return np.concatenate(all_y_true, axis=0), np.concatenate(all_y_score, axis=0)


def train_twosides(
    train_cfg: Optional[TwoSidesTrainConfig] = None,
    splits: Optional[TwoSidesSplits] = None,
    drugbank_checkpoint: Optional[Path] = None,
    raw_twosides_df: Optional[pd.DataFrame] = None,
) -> dict:
    """Train the TwoSides head and return the test-set evaluation report."""
    setup_logging()
    cfg = train_cfg or TwoSidesTrainConfig()
    _set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    drugbank_checkpoint = Path(drugbank_checkpoint or settings.model_path)
    if not drugbank_checkpoint.exists():
        raise FileNotFoundError(
            f"DrugBank checkpoint not found at {drugbank_checkpoint}. "
            "Train Layer 1 first: `python scripts/train_model.py`"
        )

    if splits is None:
        splits = load_twosides(threshold=cfg.threshold, seed=cfg.seed, raw_df=raw_twosides_df)
    num_labels = len(splits.label_vocab)
    log.info("Threshold=%d -> %d labels", cfg.threshold, num_labels)

    smiles_cache: dict = {}
    train_ds = TwoSidesDataset(splits.train, smiles_cache=smiles_cache)
    valid_ds = TwoSidesDataset(splits.valid, smiles_cache=smiles_cache)
    test_ds = TwoSidesDataset(splits.test, smiles_cache=smiles_cache)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        collate_fn=collate_twosides, num_workers=cfg.num_workers,
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=cfg.batch_size * 2, shuffle=False,
        collate_fn=collate_twosides, num_workers=cfg.num_workers,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size * 2, shuffle=False,
        collate_fn=collate_twosides, num_workers=cfg.num_workers,
    )

    model = TwoSidesModel.from_drugbank_checkpoint(
        checkpoint_path=drugbank_checkpoint,
        num_labels=num_labels,
        device=device,
        freeze_encoder=True,
    )

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    log.info("Trainable params: %s / %s (encoder frozen)", f"{n_trainable:,}", f"{n_total:,}")

    pos_weight = _compute_pos_weight(splits.train, num_labels, cfg.pos_weight_clip).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )

    head_ckpt_path = settings.model_path.parent / f"twosides_head_th{cfg.threshold}.pt"
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    head_ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_macro_auroc = -1.0
    patience_counter = 0
    history: list[dict] = []

    for epoch in range(cfg.epochs):
        lr = _warmup_cosine(epoch, cfg.warmup_epochs, cfg.epochs, cfg.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        model.train()
        train_loss = 0.0
        n_batches = 0
        for batch_a, batch_b, labels in train_loader:
            if batch_a is None:
                continue
            batch_a = batch_a.to(device)
            batch_b = batch_b.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(batch_a, batch_b)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.grad_clip,
            )
            optimizer.step()
            train_loss += loss.item()
            n_batches += 1

        y_true, y_score = _collect_predictions(model, valid_loader, device)
        val_metrics = compute_twosides_metrics(y_true, y_score, splits.label_vocab)
        avg_train_loss = train_loss / max(n_batches, 1)
        log.info(
            "Epoch %2d/%d | lr=%.2e | train_loss=%.4f | val_macro_auroc=%.4f | "
            "val_macro_ap=%.4f | val_labels@0.95=%d (%.1f%%)",
            epoch + 1, cfg.epochs, lr, avg_train_loss,
            val_metrics["macro_auroc"], val_metrics["macro_ap"],
            val_metrics["labels_at_auroc_0.95"],
            100 * val_metrics["fraction_labels_at_auroc_0.95"],
        )
        history.append({
            "epoch": epoch + 1,
            "lr": lr,
            "train_loss": avg_train_loss,
            "val_macro_auroc": val_metrics["macro_auroc"],
            "val_macro_ap": val_metrics["macro_ap"],
            "val_labels_at_auroc_0.95": val_metrics["labels_at_auroc_0.95"],
            "val_fraction_at_auroc_0.95": val_metrics["fraction_labels_at_auroc_0.95"],
        })

        if val_metrics["macro_auroc"] > best_macro_auroc:
            best_macro_auroc = val_metrics["macro_auroc"]
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch + 1,
                    "head_state_dict": model.head.state_dict(),
                    "label_vocab": splits.label_vocab,
                    "threshold": cfg.threshold,
                    "drugbank_checkpoint": str(drugbank_checkpoint),
                    "val_metrics_summary": {
                        k: v for k, v in val_metrics.items() if k != "per_label"
                    },
                    "train_config": cfg.__dict__,
                },
                head_ckpt_path,
            )
            log.info("  [SAVED] best head (val_macro_auroc=%.4f) -> %s", best_macro_auroc, head_ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                log.info("Early stopping at epoch %d", epoch + 1)
                break

    # Reload best head and report TEST metrics
    ckpt = torch.load(head_ckpt_path, map_location=device, weights_only=False)
    model.head.load_state_dict(ckpt["head_state_dict"])
    y_true, y_score = _collect_predictions(model, test_loader, device)
    test_metrics = compute_twosides_metrics(y_true, y_score, splits.label_vocab)

    report = {
        "threshold": cfg.threshold,
        "num_labels": num_labels,
        "drugbank_checkpoint": str(drugbank_checkpoint),
        "head_checkpoint": str(head_ckpt_path),
        "test_metrics_summary": {k: v for k, v in test_metrics.items() if k != "per_label"},
        "test_per_label": test_metrics["per_label"],
        "history": history,
        "train_config": cfg.__dict__,
    }
    metrics_path = settings.metrics_dir / f"twosides_th{cfg.threshold}.json"
    with open(metrics_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info(
        "Test (threshold=%d) | macro_auroc=%.4f | labels>=0.95=%d/%d (%.1f%%) | gate=%s",
        cfg.threshold, test_metrics["macro_auroc"],
        test_metrics["labels_at_auroc_0.95"], test_metrics["n_evaluable_labels"],
        100 * test_metrics["fraction_labels_at_auroc_0.95"],
        "PASS" if test_metrics["passes_quality_gate"] else "FAIL",
    )
    return report
