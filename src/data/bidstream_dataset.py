from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset


class BidstreamCTRDataset(Dataset):
    """PyTorch Dataset for sparse categorical bidstream features and binary click labels."""

    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        if features.ndim != 2:
            raise ValueError(f"Expected 2D feature array, got shape {features.shape}")
        if labels.ndim != 1 or len(labels) != len(features):
            raise ValueError("Labels must be 1D with the same length as features")

        self.features = torch.tensor(features, dtype=torch.int64)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


@dataclass
class BidstreamDataSplits:
    train_dataset: BidstreamCTRDataset
    val_dataset: BidstreamCTRDataset
    test_dataset: BidstreamCTRDataset
    field_names: List[str]
    field_cardinalities: List[int]
    offsets: List[int]


def compute_field_offsets(field_cardinalities: List[int]) -> List[int]:
    """Compute cumulative index offsets so each field maps into a unified embedding table."""
    offsets: List[int] = []
    running = 0
    for cardinality in field_cardinalities:
        offsets.append(running)
        running += int(cardinality)
    return offsets


def generate_bidstream_splits(
    num_samples: int,
    feature_fields: Dict[str, int],
    train_split: float = 0.70,
    val_split: float = 0.15,
    base_ctr: float = 0.045,
    seed: int = 42,
) -> BidstreamDataSplits:
    """
    Generate synthetic realistic ad-tech bidstream impressions with structured
    first-order and second-order pairwise interaction signals for CTR modeling.
    """
    if num_samples < 100:
        raise ValueError("num_samples must be at least 100")
    if not (0.0 < train_split < 1.0) or not (0.0 < val_split < 1.0) or (train_split + val_split >= 0.99):
        raise ValueError("Invalid train_split and val_split ratios")

    rng = np.random.default_rng(seed)
    field_names = list(feature_fields.keys())
    field_cardinalities = [int(feature_fields[name]) for name in field_names]
    num_fields = len(field_names)

    # Local indices per field in [0, cardinality - 1], with index 0 treated as rare/default
    local_features = np.zeros((num_samples, num_fields), dtype=np.int64)
    for col_idx, card in enumerate(field_cardinalities):
        # Skewed zipf-like distribution typical of ad-tech entities
        weights = 1.0 / np.power(np.arange(1, card + 1, dtype=np.float64), 0.75)
        probs = weights / np.sum(weights)
        local_features[:, col_idx] = rng.choice(card, size=num_samples, p=probs)

    # Latent affinity weights per category in each field
    field_weights = [
        rng.normal(loc=0.0, scale=0.35, size=card).astype(np.float64)
        for card in field_cardinalities
    ]

    logits = np.full(num_samples, np.log(base_ctr / max(1e-6, 1.0 - base_ctr)), dtype=np.float64)

    # First-order linear contributions
    for col_idx in range(num_fields):
        logits += field_weights[col_idx][local_features[:, col_idx]]

    # Second-order cross-field interactions (e.g., advertiser x ad_slot, device_type x hour_of_day)
    if num_fields >= 4:
        f0 = local_features[:, 0] % 32
        f3 = local_features[:, 3] % 32
        logits += 0.65 * np.sin((f0 * 0.37) + (f3 * 0.53))

    if num_fields >= 9:
        f6 = local_features[:, 6] % 8
        f8 = local_features[:, 8] % 24
        logits += 0.45 * np.cos((f6 * 0.71) - (f8 * 0.26))

    probs_ctr = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))
    labels = rng.binomial(n=1, p=probs_ctr).astype(np.float32)

    # Convert local field indices to global offset indices for unified embedding table
    offsets = compute_field_offsets(field_cardinalities)
    global_features = local_features.copy()
    for col_idx, offset in enumerate(offsets):
        global_features[:, col_idx] = global_features[:, col_idx] + offset

    n_train = int(num_samples * train_split)
    n_val = int(num_samples * val_split)

    x_train, y_train = global_features[:n_train], labels[:n_train]
    x_val, y_val = global_features[n_train : n_train + n_val], labels[n_train : n_train + n_val]
    x_test, y_test = global_features[n_train + n_val :], labels[n_train + n_val :]

    return BidstreamDataSplits(
        train_dataset=BidstreamCTRDataset(x_train, y_train),
        val_dataset=BidstreamCTRDataset(x_val, y_val),
        test_dataset=BidstreamCTRDataset(x_test, y_test),
        field_names=field_names,
        field_cardinalities=field_cardinalities,
        offsets=offsets,
    )