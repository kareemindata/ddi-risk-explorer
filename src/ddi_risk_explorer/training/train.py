"""Training loop for the DDI GNN model (v2).

Defaults reflect the v2 architecture: edge-aware GINE + co-attention pair
head, AdamW + cosine LR with warmup, label smoothing, and unweighted
cross-entropy (class weighting is opt-in for macro-F1 runs).

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --quick
    python scripts/train_model.py --split cold
    python scripts/train_model.py --class-weighted
"""

import json
import logging
import math
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config import ModelConfig, TrainingConfig, settings
from ..data.dataset import DDIPairDataset, collate_ddi
from ..data.loaders import load_drugbank_ddi, load_drugbank_ddi_cold_drug
from ..logging_config import setup_logging
from ..models.ddi_model import DDIModel
from .metrics import compute_metrics, majority_class_baseline

log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(df, num_classes: int = 86) -> torch.Tensor:
    counts = np.bincount(df["Y"].astype(int) - 1, minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1)
    weights = 1.0 / counts
    weights /= weights.sum()
    return torch.tensor(weights * num_classes, dtype=torch.float)


def warmup_cosine_lr(epoch: int, warmup: int, total: int, base_lr: float) -> float:
    if epoch < warmup:
        return base_lr * (epoch + 1) / max(1, warmup)
    progress = (epoch - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, loader, device, criterion) -> dict:
    model.eval()
    total_loss = 0.0
    all_labels, all_preds, all_probs = [], [], []
    n_batches = 0

    for g1, g2, labels in loader:
        if g1 is None:
            continue
        g1, g2, labels = g1.to(device), g2.to(device), labels.to(device)
        logits = model(g1, g2)
        loss = criterion(logits, labels)
        total_loss += loss.item()
        n_batches += 1

        probs = torch.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())

    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics["loss"] = total_loss / max(n_batches, 1)
    return metrics


def train(
    model_cfg: Optional[ModelConfig] = None,
    train_cfg: Optional[TrainingConfig] = None,
    quick: bool = False,
    split: str = "warm",
    output_suffix: Optional[str] = None,
) -> dict:
    """Run training and return final test metrics.

    Args:
        split: "warm" (PyTDC random) or "cold" (cold-drug inductive).
        output_suffix: optional suffix appended to the checkpoint and metrics
            filenames so multiple runs (warm + cold) can coexist on disk.
            If None and split == "cold", defaults to "_cold". Default warm
            run still writes model.pt / results.json so the API/HF deployment
            picks up the warm model as before.
    """
    setup_logging()
    model_cfg = model_cfg or ModelConfig()
    train_cfg = train_cfg or TrainingConfig()

    set_seed(train_cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s | Split: %s", device, split)

    if split == "cold":
        splits = load_drugbank_ddi_cold_drug(seed=train_cfg.seed)
    else:
        splits = load_drugbank_ddi()
    train_df, valid_df, test_df = splits["train"], splits["valid"], splits["test"]

    if quick:
        train_df = train_df.sample(min(5000, len(train_df)), random_state=train_cfg.seed)
        valid_df = valid_df.sample(min(500, len(valid_df)), random_state=train_cfg.seed)
        test_df = test_df.sample(min(1000, len(test_df)), random_state=train_cfg.seed)
        train_cfg.epochs = 2
        train_cfg.warmup_epochs = 0
        log.info("Quick mode: 5k/500/1k, 2 epochs")

    shared_cache: dict = {}
    train_ds = DDIPairDataset(train_df, smiles_cache=shared_cache)
    valid_ds = DDIPairDataset(valid_df, smiles_cache=shared_cache)
    test_ds = DDIPairDataset(test_df, smiles_cache=shared_cache)

    train_loader = DataLoader(
        train_ds, batch_size=train_cfg.batch_size, shuffle=True,
        collate_fn=collate_ddi, num_workers=train_cfg.num_workers,
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=train_cfg.batch_size * 2, shuffle=False,
        collate_fn=collate_ddi, num_workers=train_cfg.num_workers,
    )
    test_loader = DataLoader(
        test_ds, batch_size=train_cfg.batch_size * 2, shuffle=False,
        collate_fn=collate_ddi, num_workers=train_cfg.num_workers,
    )

    model = DDIModel(
        node_features=model_cfg.node_features,
        edge_features=model_cfg.edge_features,
        hidden_dim=model_cfg.hidden_dim,
        embedding_dim=model_cfg.embedding_dim,
        num_classes=model_cfg.num_classes,
        num_layers=model_cfg.num_layers,
        dropout=model_cfg.dropout,
        head=model_cfg.head,
        readout=getattr(model_cfg, "readout", "multi"),
        use_edge_features=getattr(model_cfg, "use_edge_features", True),
        co_attention_pool=getattr(model_cfg, "co_attention_pool", "mean"),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Model parameters: %s | head=%s", f"{n_params:,}", model_cfg.head)

    if train_cfg.class_weighted:
        weights = compute_class_weights(train_df, model_cfg.num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=train_cfg.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=train_cfg.label_smoothing)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay,
    )

    train_labels = (train_df["Y"].astype(int) - 1).tolist()
    baseline = majority_class_baseline(train_labels, model_cfg.num_classes)
    log.info("Majority baseline: %.4f (class %d)", baseline["majority_accuracy"], baseline["majority_class"])

    # Resolve output paths -- cold runs default to a _cold suffix so they do
    # not overwrite the warm-split deployed checkpoint.
    if output_suffix is None:
        output_suffix = "_cold" if split == "cold" else ""
    ckpt_name = f"model{output_suffix}.pt"
    metrics_name = f"results{output_suffix}.json"
    ckpt_path = settings.model_path.parent / ckpt_name
    metrics_path = settings.metrics_dir / metrics_name

    settings.model_path.parent.mkdir(parents=True, exist_ok=True)
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0
    patience_counter = 0
    history = []

    for epoch in range(train_cfg.epochs):
        lr = warmup_cosine_lr(epoch, train_cfg.warmup_epochs, train_cfg.epochs, train_cfg.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        model.train()
        train_loss = 0.0
        n_train_batches = 0

        for g1, g2, labels in train_loader:
            if g1 is None:
                continue
            g1, g2, labels = g1.to(device), g2.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(g1, g2)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            train_loss += loss.item()
            n_train_batches += 1

        val_metrics = evaluate(model, valid_loader, device, criterion)
        avg_train_loss = train_loss / max(n_train_batches, 1)

        log.info(
            "Epoch %3d/%d | lr=%.2e | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f | val_top3=%.4f | val_f1=%.4f",
            epoch + 1, train_cfg.epochs, lr,
            avg_train_loss, val_metrics["loss"],
            val_metrics["accuracy"], val_metrics["top3_accuracy"], val_metrics["macro_f1"],
        )

        history.append({
            "epoch": epoch + 1,
            "lr": lr,
            "train_loss": avg_train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items() if k != "per_class_f1"},
        })

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "model_config": model_cfg.__dict__,
                    "train_config": train_cfg.__dict__,
                    "split": split,
                    "baseline": baseline,
                },
                ckpt_path,
            )
            log.info("  [SAVED] best val_acc=%.4f -> %s", best_val_acc, ckpt_path.name)
        else:
            patience_counter += 1
            if patience_counter >= train_cfg.patience:
                log.info("Early stopping at epoch %d", epoch + 1)
                break

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device, criterion)
    log.info(
        "Test | acc=%.4f | top3=%.4f | macro_f1=%.4f",
        test_metrics["accuracy"], test_metrics["top3_accuracy"], test_metrics["macro_f1"],
    )

    results = {
        "split": split,
        "baseline": baseline,
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "per_class_f1"},
        "per_class_f1": test_metrics["per_class_f1"],
        "history": history,
        "model_config": model_cfg.__dict__,
        "train_config": train_cfg.__dict__,
    }
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Saved metrics to %s", metrics_path)

    return results


if __name__ == "__main__":
    train()
