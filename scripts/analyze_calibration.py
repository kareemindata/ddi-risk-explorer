#!/usr/bin/env python
"""Calibration analysis for the Layer 1 (DrugBank) classifier.

Reports:
  - Expected Calibration Error (ECE, 15 equal-width bins on top-1 confidence).
  - Reliability diagram (PNG): predicted confidence vs. empirical accuracy
    per bin, with the perfect-calibration diagonal as reference.
  - Temperature scaling: fits a single scalar T on the validation split that
    minimizes NLL of softmax(logits / T) vs. labels, then re-reports ECE and
    test top-1 with the scaled logits.

Single fast pass over the test (and validation) split — no retraining.
Produces:
  artifacts/figures/calibration_reliability.png
  artifacts/metrics/calibration.json

Usage:
    python scripts/analyze_calibration.py
    python scripts/analyze_calibration.py --split cold
    python scripts/analyze_calibration.py --checkpoint artifacts/checkpoints/model_warm.pt
"""

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.ddi_risk_explorer.config import ModelConfig, settings
from src.ddi_risk_explorer.data.dataset import DDIPairDataset, collate_ddi
from src.ddi_risk_explorer.data.loaders import (
    load_drugbank_ddi,
    load_drugbank_ddi_cold_drug,
)
from src.ddi_risk_explorer.logging_config import setup_logging
from src.ddi_risk_explorer.models.ddi_model import DDIModel

log = logging.getLogger("calibration")
N_BINS = 15


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["warm", "cold"], default="warm")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=512)
    return p.parse_args()


def _build_model(model_cfg: ModelConfig, device: torch.device) -> DDIModel:
    return DDIModel(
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
    ).to(device)


@torch.no_grad()
def _collect_logits(model, loader, device):
    model.eval()
    all_logits, all_labels = [], []
    for g1, g2, labels in loader:
        if g1 is None:
            continue
        g1, g2, labels = g1.to(device), g2.to(device), labels.to(device)
        logits = model(g1, g2)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
    return torch.cat(all_logits, 0), torch.cat(all_labels, 0)


def ece_and_bins(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = N_BINS):
    """Top-1 confidence ECE with `n_bins` equal-width bins on [0, 1]."""
    conf, pred = probs.max(dim=-1)
    correct = (pred == labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    bin_acc = np.zeros(n_bins)
    bin_conf = np.zeros(n_bins)
    bin_count = np.zeros(n_bins, dtype=int)
    ece = 0.0
    total = labels.numel()
    for i in range(n_bins):
        lo, hi = edges[i].item(), edges[i + 1].item()
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        n = int(in_bin.sum().item())
        bin_count[i] = n
        if n == 0:
            continue
        acc = correct[in_bin].mean().item()
        c = conf[in_bin].mean().item()
        bin_acc[i] = acc
        bin_conf[i] = c
        ece += (n / total) * abs(acc - c)
    return ece, bin_acc, bin_conf, bin_count, edges.numpy()


def fit_temperature(val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
    """LBFGS on a single scalar T to minimize NLL of softmax(logits/T)."""
    T = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.05, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(val_logits / T.clamp(min=1e-3), val_labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(T.detach().clamp(min=1e-3).item())


def reliability_diagram(bin_acc, bin_conf, bin_count, edges, ece_pre, ece_post,
                        out_path: Path, title: str) -> None:
    fig, (ax, ax_h) = plt.subplots(
        2, 1, figsize=(7, 6.4),
        gridspec_kw={"height_ratios": [3, 1]}, sharex=True,
    )
    centers = (edges[:-1] + edges[1:]) / 2
    widths = (edges[1:] - edges[:-1]) * 0.92
    ax.bar(centers, bin_acc, width=widths, color="#7c3aed", alpha=0.85,
           edgecolor="white", label="empirical accuracy")
    ax.plot([0, 1], [0, 1], color="#0f172a", linestyle="--", linewidth=1,
            label="perfect calibration")
    ax.scatter(bin_conf, bin_acc, color="#dc2626", s=24, zorder=3,
               label="confidence vs accuracy")
    ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(
        f"{title}\nECE = {ece_pre*100:.2f}% (uncalibrated)" +
        (f" -> {ece_post*100:.2f}% (temp-scaled)" if ece_post is not None else "")
    )
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="upper left", frameon=False)

    ax_h.bar(centers, bin_count, width=widths, color="#94a3b8")
    ax_h.set_xlabel("predicted top-1 confidence")
    ax_h.set_ylabel("n samples")
    ax_h.grid(alpha=0.25, linestyle=":")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_logging()
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = args.checkpoint or settings.model_path
    log.info("Loading checkpoint: %s", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("model_config", {})
    valid_keys = ModelConfig().__dict__.keys()
    model_cfg = ModelConfig(**{k: v for k, v in cfg_dict.items() if k in valid_keys})
    model = _build_model(model_cfg, device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    log.info("Loading %s split", args.split)
    splits = (load_drugbank_ddi_cold_drug() if args.split == "cold"
              else load_drugbank_ddi())
    valid_loader = DataLoader(
        DDIPairDataset(splits["valid"]), batch_size=args.batch_size,
        shuffle=False, collate_fn=collate_ddi,
    )
    test_loader = DataLoader(
        DDIPairDataset(splits["test"]), batch_size=args.batch_size,
        shuffle=False, collate_fn=collate_ddi,
    )

    log.info("Collecting validation logits (for temperature fitting)...")
    val_logits, val_labels = _collect_logits(model, valid_loader, device)
    log.info("Collecting test logits...")
    test_logits, test_labels = _collect_logits(model, test_loader, device)

    test_probs = F.softmax(test_logits, dim=-1)
    ece_pre, acc_pre, conf_pre, count_pre, edges = ece_and_bins(test_probs, test_labels)
    log.info("Pre-calibration ECE on test: %.4f", ece_pre)

    T = fit_temperature(val_logits, val_labels)
    log.info("Fitted temperature T = %.4f", T)

    test_probs_post = F.softmax(test_logits / T, dim=-1)
    ece_post, acc_post, conf_post, count_post, _ = ece_and_bins(test_probs_post, test_labels)
    top1_post = float((test_probs_post.argmax(-1) == test_labels).float().mean().item())
    top1_pre = float((test_probs.argmax(-1) == test_labels).float().mean().item())
    log.info("Post-calibration ECE on test: %.4f | top-1 unchanged: %.4f", ece_post, top1_post)

    out_fig = settings.figures_dir / f"calibration_reliability_{args.split}.png"
    settings.figures_dir.mkdir(parents=True, exist_ok=True)
    reliability_diagram(
        acc_post, conf_post, count_post, edges, ece_pre, ece_post,
        out_fig, f"Reliability diagram ({args.split} split, temp-scaled)"
    )
    log.info("Reliability diagram -> %s", out_fig)

    report = {
        "split": args.split,
        "checkpoint": str(ckpt_path),
        "n_bins": N_BINS,
        "test_samples": int(test_labels.numel()),
        "valid_samples": int(val_labels.numel()),
        "temperature": T,
        "ece_uncalibrated": ece_pre,
        "ece_temp_scaled": ece_post,
        "top1_uncalibrated": top1_pre,
        "top1_temp_scaled": top1_post,  # equal — temperature does not change argmax
        "bin_edges": edges.tolist(),
        "bin_count_pre": count_pre.tolist(),
        "bin_acc_pre": acc_pre.tolist(),
        "bin_conf_pre": conf_pre.tolist(),
        "bin_count_post": count_post.tolist(),
        "bin_acc_post": acc_post.tolist(),
        "bin_conf_post": conf_post.tolist(),
    }
    out_path = settings.metrics_dir / f"calibration_{args.split}.json"
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    log.info("Calibration report -> %s", out_path)

    print()
    print(f"=== Calibration ({args.split}) ===")
    print(f"  Temperature T:        {T:.4f}")
    print(f"  ECE uncalibrated:     {ece_pre*100:.2f}%")
    print(f"  ECE temp-scaled:      {ece_post*100:.2f}%")
    print(f"  Top-1 (unchanged):    {top1_post*100:.2f}%")


if __name__ == "__main__":
    main()
