import argparse
import json
from pathlib import Path
import random
from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import average_precision_score, log_loss
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import PipelineConfig, load_config
from src.data.bidstream_dataset import generate_bidstream_splits
from src.models.factorization_machine import FactorizationMachineCTR


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            probs = torch.sigmoid(logits).cpu().numpy()
            targets = batch_y.cpu().numpy()

            bs = batch_y.shape[0]
            total_loss += float(loss.item()) * bs
            total_samples += bs
            all_probs.append(probs)
            all_targets.append(targets)

    avg_loss = total_loss / max(1, total_samples)
    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)

    pr_auc = float(average_precision_score(y_true, y_prob))
    logloss_val = float(log_loss(y_true, np.clip(y_prob, 1e-7, 1.0 - 1e-7)))
    return avg_loss, pr_auc, logloss_val


def run_training(cfg: PipelineConfig) -> Dict[str, object]:
    set_global_seed(cfg.project.seed)

    device = torch.device(
        cfg.training.device if (cfg.training.device == "cuda" and torch.cuda.is_available()) else "cpu"
    )

    splits = generate_bidstream_splits(
        num_samples=cfg.data.num_samples,
        feature_fields=cfg.data.feature_fields,
        train_split=cfg.data.train_split,
        val_split=cfg.data.val_split,
        base_ctr=cfg.data.base_ctr,
        seed=cfg.project.seed,
    )

    train_loader = DataLoader(
        splits.train_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
    )
    val_loader = DataLoader(
        splits.val_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )
    test_loader = DataLoader(
        splits.test_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )

    total_vocab_size = int(sum(splits.field_cardinalities))
    num_fields = len(splits.field_cardinalities)

    model = FactorizationMachineCTR(
        total_vocab_size=total_vocab_size,
        num_fields=num_fields,
        embedding_dim=cfg.model.embedding_dim,
        use_deep_branch=cfg.model.use_deep_branch,
        hidden_dims=cfg.model.hidden_dims,
        dropout=cfg.model.dropout,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )

    artifacts_dir = Path(cfg.project.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = artifacts_dir / "fm_ctr_best.pt"

    best_val_logloss = float("inf")
    history = []

    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()

            if cfg.training.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.training.grad_clip_norm)

            optimizer.step()

            bs = batch_y.shape[0]
            running_loss += float(loss.item()) * bs
            seen += bs

        train_loss = running_loss / max(1, seen)
        val_loss, val_pr_auc, val_logloss = evaluate_epoch(model, val_loader, criterion, device)

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_pr_auc": round(val_pr_auc, 6),
            "val_logloss": round(val_logloss, 6),
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch:02d}/{cfg.training.epochs:02d} | "
            f"train_loss={train_loss:.5f} | val_logloss={val_logloss:.5f} | val_pr_auc={val_pr_auc:.5f}"
        )

        if val_logloss < best_val_logloss:
            best_val_logloss = val_logloss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "total_vocab_size": total_vocab_size,
                    "num_fields": num_fields,
                    "field_names": splits.field_names,
                    "field_cardinalities": splits.field_cardinalities,
                    "offsets": splits.offsets,
                    "config": {
                        "embedding_dim": cfg.model.embedding_dim,
                        "use_deep_branch": cfg.model.use_deep_branch,
                        "hidden_dims": cfg.model.hidden_dims,
                        "dropout": cfg.model.dropout,
                    },
                },
                best_checkpoint_path,
            )

    # Load best checkpoint and evaluate on test split
    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_pr_auc, test_logloss = evaluate_epoch(model, test_loader, criterion, device)

    summary = {
        "checkpoint_path": str(best_checkpoint_path),
        "test_loss": round(test_loss, 6),
        "test_pr_auc": round(test_pr_auc, 6),
        "test_logloss": round(test_logloss, 6),
        "history": history,
    }

    metrics_path = artifacts_dir / "training_summary.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(
        f"Training complete. Best checkpoint: {best_checkpoint_path} | "
        f"Test PR-AUC={test_pr_auc:.5f} | Test LogLoss={test_logloss:.5f}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch Factorization Machine CTR model.")
    parser.add_argument("--config", type=str, default="config/pipeline_config.yaml", help="Path to YAML config")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_training(cfg)


if __name__ == "__main__":
    main()