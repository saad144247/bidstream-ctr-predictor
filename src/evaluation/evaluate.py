import argparse
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
import onnxruntime as ort
def log_loss(y_true, y_pred, eps=1e-15):
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_pred, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y_t * np.log(y_p) + (1.0 - y_t) * np.log(1.0 - y_p)))

def brier_score_loss(y_true, y_pred):
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean((y_p - y_t) ** 2))

def average_precision_score(y_true, y_score):
    y_t = np.asarray(y_true, dtype=np.float64)
    y_s = np.asarray(y_score, dtype=np.float64)
    pos = float(np.sum(y_t == 1.0))
    if pos == 0.0:
        return 0.0
    order = np.argsort(-y_s, kind="mergesort")
    y_sorted = y_t[order]
    tp = np.cumsum(y_sorted == 1.0)
    fp = np.cumsum(y_sorted == 0.0)
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / pos
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    return float(np.sum((rec - rec_prev) * prec))
import torch

from src.config import PipelineConfig, load_config
from src.data.bidstream_dataset import generate_bidstream_splits
from src.models.factorization_machine import FactorizationMachineCTR


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_bins: int = 15,
) -> Dict[str, object]:
    """
    Compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE),
    Brier score, and per-bin reliability statistics.
    """
    if num_bins < 2:
        raise ValueError("num_bins must be at least 2")

    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    total_count = len(y_true_arr)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_summary: List[Dict[str, object]] = []

    for idx in range(num_bins):
        low = bin_edges[idx]
        high = bin_edges[idx + 1]
        if idx == num_bins - 1:
            mask = (y_prob_arr >= low) & (y_prob_arr <= high)
        else:
            mask = (y_prob_arr >= low) & (y_prob_arr < high)

        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(y_prob_arr[mask]))
            avg_acc = float(np.mean(y_true_arr[mask]))
            gap = abs(avg_acc - avg_conf)
            ece += (count / total_count) * gap
            mce = max(mce, gap)
        else:
            avg_conf = 0.0
            avg_acc = 0.0
            gap = 0.0

        bins_summary.append(
            {
                "bin": idx,
                "range": [round(float(low), 4), round(float(high), 4)],
                "count": count,
                "avg_predicted_ctr": round(avg_conf, 6),
                "empirical_ctr": round(avg_acc, 6),
                "abs_gap": round(gap, 6),
            }
        )

    brier = float(brier_score_loss(y_true_arr, y_prob_arr))
    return {
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "brier_score": round(brier, 6),
        "bins": bins_summary,
    }


def _predict_with_pytorch(checkpoint_path: Path, x_test: np.ndarray) -> np.ndarray:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = FactorizationMachineCTR(
        total_vocab_size=int(ckpt["total_vocab_size"]),
        num_fields=int(ckpt["num_fields"]),
        embedding_dim=int(ckpt["config"]["embedding_dim"]),
        use_deep_branch=bool(ckpt["config"]["use_deep_branch"]),
        hidden_dims=list(ckpt["config"]["hidden_dims"]),
        dropout=float(ckpt["config"].get("dropout", 0.0)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x_test, dtype=torch.int64)).cpu().numpy()
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))


def _predict_with_onnx(onnx_path: Path, x_test: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    logits = sess.run(["ctr_logits"], {"sparse_features": x_test.astype(np.int64)})[0]
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))


def run_evaluation(cfg: PipelineConfig) -> Dict[str, object]:
    splits = generate_bidstream_splits(
        num_samples=cfg.data.num_samples,
        feature_fields=cfg.data.feature_fields,
        train_split=cfg.data.train_split,
        val_split=cfg.data.val_split,
        base_ctr=cfg.data.base_ctr,
        seed=cfg.project.seed,
    )

    x_test = splits.test_dataset.features.numpy()
    y_test = splits.test_dataset.labels.numpy()

    artifacts_dir = Path(cfg.project.artifacts_dir)
    checkpoint_path = artifacts_dir / "fm_ctr_best.pt"
    onnx_fp32_path = artifacts_dir / cfg.onnx_export.onnx_filename
    onnx_int8_path = artifacts_dir / cfg.onnx_export.quantized_filename

    candidates: Dict[str, np.ndarray] = {}
    if checkpoint_path.exists():
        candidates["pytorch_fm"] = _predict_with_pytorch(checkpoint_path, x_test)
    if onnx_fp32_path.exists():
        candidates["onnx_fp32"] = _predict_with_onnx(onnx_fp32_path, x_test)
    if onnx_int8_path.exists():
        candidates["onnx_int8"] = _predict_with_onnx(onnx_int8_path, x_test)

    if not candidates:
        raise RuntimeError(
            "No trained checkpoint or ONNX model artifacts found. Run training and export scripts first."
        )

    report: Dict[str, object] = {
        "test_samples": int(len(y_test)),
        "empirical_test_ctr": round(float(np.mean(y_test)), 6),
        "models": {},
    }

    for model_tag, probs in candidates.items():
        pr_auc = float(average_precision_score(y_test, probs))
        logloss_val = float(log_loss(y_test, np.clip(probs, 1e-7, 1.0 - 1e-7)))
        cal = compute_calibration_metrics(y_test, probs, num_bins=cfg.evaluation.num_calibration_bins)

        metrics_entry = {
            "pr_auc": round(pr_auc, 6),
            "logloss": round(logloss_val, 6),
            "mean_predicted_ctr": round(float(np.mean(probs)), 6),
            "calibration": cal,
        }
        report["models"][model_tag] = metrics_entry

        print(
            f"[{model_tag}] PR-AUC={pr_auc:.6f} | LogLoss={logloss_val:.6f} | "
            f"ECE={cal['ece']:.6f} | Brier={cal['brier_score']:.6f}"
        )

    report_path = artifacts_dir / "evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"Saved evaluation report to {report_path}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CTR models with PR-AUC, LogLoss, and Calibration.")
    parser.add_argument("--config", type=str, default="config/pipeline_config.yaml", help="Path to YAML config")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_evaluation(cfg)


if __name__ == "__main__":
    main()