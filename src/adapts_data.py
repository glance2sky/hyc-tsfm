"""AdaPTS-aligned dataset loader.

Matches Appendix C.1 splits from AdaPTS (ICML 2025, arxiv:2502.10235).
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class SplitSpec:
    train: int
    val: int
    test: int


SPLITS = {
    "etth1":        SplitSpec(8033,  2785,  2785),
    "etth2":        SplitSpec(8033,  2785,  2785),
    "ettm1":        SplitSpec(34560, 11520, 11520),
    "ettm2":        SplitSpec(34560, 11520, 11520),
    "weather":      SplitSpec(36280, 5175,  10444),
    "exchangerate": SplitSpec(4704,  665,   1422),
    "illness":      SplitSpec(69,    2,     98),
    "electricity":  SplitSpec(18112, 2608,  5216),
    "traffic":      SplitSpec(12184, 1736,  3472),
}

PATHS = {
    "etth1":        "data/autoformer/all_six_datasets/ETT-small/ETTh1.csv",
    "etth2":        "data/autoformer/all_six_datasets/ETT-small/ETTh2.csv",
    "ettm1":        "data/autoformer/all_six_datasets/ETT-small/ETTm1.csv",
    "ettm2":        "data/autoformer/all_six_datasets/ETT-small/ETTm2.csv",
    "weather":      "data/autoformer/all_six_datasets/weather/weather.csv",
    "exchangerate": "data/autoformer/all_six_datasets/exchange_rate/exchange_rate.csv",
    "illness":      "data/autoformer/all_six_datasets/illness/national_illness.csv",
    "electricity":  "data/autoformer/all_six_datasets/electricity/electricity.csv",
    "traffic":      "data/autoformer/all_six_datasets/traffic/traffic.csv",
}


def load_adapts_dataset(
    name: str,
    context_length: int,
    horizon: int,
    split: str = "train",
    stride: int = 1,
    data_dir: Optional[str] = None,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Load a dataset with AdaPTS-aligned split.

    Returns:
        (data, timestamps, n_features)
        data: (total_len, n_features) raw float values
        timestamps: (total_len,) string timestamps or integer indices
    """
    name = name.lower()
    if name not in PATHS:
        raise ValueError(f"Unknown dataset: {name}")

    if data_dir:
        path = Path(data_dir) / Path(PATHS[name]).name
    else:
        path = Path(PATHS[name])

    df = pd.read_csv(path)
    date_col = df.columns[0]
    timestamps = df[date_col].values
    data = df.drop(columns=[date_col]).values.astype(np.float32)

    # AdaPTS spec: trim to exact (train + val + test)
    spec = SPLITS[name]
    total = spec.train + spec.val + spec.test
    data = data[:total]
    timestamps = timestamps[:total]

    # For each split, include horizon lookahead (next split's first horizon rows)
    # This follows the Autoformer convention for train/val
    lookahead = horizon
    if split == "train":
        end = spec.train
        data = data[: end + lookahead]
        timestamps = timestamps[: end + lookahead]
    elif split == "val":
        start = spec.train
        end = spec.train + spec.val
        data = data[start : end + lookahead]
        timestamps = timestamps[start : end + lookahead]
    elif split == "test":
        start = spec.train + spec.val
        end = total
        data = data[start:end]
        timestamps = timestamps[start:end]
    else:
        raise ValueError(f"Unknown split: {split}")

    return data, timestamps, data.shape[1]


class SlidingWindowDataset(Dataset):
    """Creates sliding windows over multivariate time series.

    Each sample returns:
        context: (context_length, n_features)
        target:  (horizon, n_features)
    """

    def __init__(
        self,
        data: np.ndarray,
        context_length: int,
        horizon: int,
        stride: int = 1,
    ):
        self.data = data
        self.context_length = context_length
        self.horizon = horizon
        self.stride = stride
        total = data.shape[0]
        window = context_length + horizon
        if total < window:
            self.n_windows = 0
        else:
            self.n_windows = (total - window) // stride + 1

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> dict:
        start = idx * self.stride
        ctx = self.data[start : start + self.context_length]
        tgt = self.data[start + self.context_length : start + self.context_length + self.horizon]
        return {
            "context": torch.tensor(ctx, dtype=torch.float32),
            "target": torch.tensor(tgt, dtype=torch.float32),
        }

    @property
    def n_features(self) -> int:
        return self.data.shape[1]
