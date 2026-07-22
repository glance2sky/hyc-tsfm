"""Data loading for electricity and other time-series benchmarks.

Handles dataset loading, splitting, and tokenization for the Chronos backbone.
"""

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class ElectricityDataset(Dataset):
    """Electricity load dataset for multivariate forecasting.

    Expects a numpy array of shape (num_vars, total_len) or (total_len, num_vars).
    Creates sliding windows with context_length and horizon.
    """

    SPLIT_RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}

    def __init__(
        self,
        data: np.ndarray,
        split: str = "train",
        context_length: int = 1024,
        horizon: int = 336,
        normalize: bool = True,
        stride: int = 1,
    ):
        if data.shape[0] > data.shape[1]:
            data = data.T
        self.num_vars = data.shape[0]
        self.total_len = data.shape[1]
        self.context_length = context_length
        self.horizon = horizon
        self.split = split

        split_len = int(self.total_len * self.SPLIT_RATIOS.get(split, 0.7))
        if split == "train":
            offset = 0
        elif split == "val":
            offset = int(self.total_len * 0.7)
        else:
            offset = int(self.total_len * 0.85)

        self.data = data[:, offset : offset + split_len]

        if normalize and split == "train":
            self.mean = self.data.mean(axis=1, keepdims=True)
            self.std = self.data.std(axis=1, keepdims=True) + 1e-8
        elif normalize:
            train_end = int(self.total_len * 0.7)
            train_data = data[:, :train_end]
            self.mean = train_data.mean(axis=1, keepdims=True)
            self.std = train_data.std(axis=1, keepdims=True) + 1e-8
        else:
            self.mean = np.zeros((self.num_vars, 1))
            self.std = np.ones((self.num_vars, 1))

        self.data = (self.data - self.mean) / self.std

        self.stride = stride
        window = context_length + horizon
        self.n_windows = max(0, (self.data.shape[1] - window) // stride + 1)

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int):
        start = idx * self.stride
        context = self.data[:, start : start + self.context_length]
        target = self.data[:, start + self.context_length : start + self.context_length + self.horizon]

        context_tensor = torch.tensor(context, dtype=torch.float32)
        target_tensor = torch.tensor(target, dtype=torch.float32)

        return {
            "context": context_tensor,
            "target": target_tensor,
            "mean": torch.tensor(self.mean.squeeze(), dtype=torch.float32),
            "std": torch.tensor(self.std.squeeze(), dtype=torch.float32),
        }


class SyntheticElectricityDataset(Dataset):
    """Synthetic dataset for smoke testing the pipeline.

    Generates multivariate time series with known structure:
    - Periodic components (daily, weekly)
    - Cross-variable correlations
    - Gaussian noise
    """

    def __init__(
        self,
        num_vars: int = 20,
        total_len: int = 4000,
        split: str = "train",
        context_length: int = 96,
        horizon: int = 24,
        num_samples: int = 100,
    ):
        self.num_vars = num_vars
        self.context_length = context_length
        self.horizon = horizon
        self.split = split
        self.num_samples = num_samples

        rng = np.random.RandomState(42 if split == "train" else 123)
        t = np.arange(total_len, dtype=np.float32)

        daily = np.sin(2 * np.pi * t / 24)
        weekly = np.sin(2 * np.pi * t / 168)

        self.contexts = []
        self.targets = []
        for _ in range(num_samples):
            series = np.zeros((num_vars, total_len), dtype=np.float32)
            for v in range(num_vars):
                amp_d = rng.uniform(0.5, 2.0)
                amp_w = rng.uniform(0.3, 1.0)
                phase = rng.uniform(0, 2 * np.pi)
                series[v] = amp_d * daily + amp_w * weekly + phase + rng.randn(total_len) * 0.1

            start = rng.randint(0, total_len - context_length - horizon)
            self.contexts.append(series[:, start : start + context_length])
            self.targets.append(series[:, start + context_length : start + context_length + horizon])

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        return {
            "context": torch.tensor(self.contexts[idx], dtype=torch.float32),
            "target": torch.tensor(self.targets[idx], dtype=torch.float32),
            "mean": torch.zeros(self.num_vars, dtype=torch.float32),
            "std": torch.ones(self.num_vars, dtype=torch.float32),
        }


def load_electricity_csv(path: str, num_vars: int = 0) -> np.ndarray:
    """Load electricity data from CSV. Returns (num_vars, total_len)."""
    import pandas as pd

    df = pd.read_csv(path)
    if "date" in df.columns or "Date" in df.columns or "OT" in df.columns:
        date_cols = [c for c in df.columns if c.lower() in ("date", "time", "datetime", "ot")]
        df = df.drop(columns=date_cols, errors="ignore")

    data = df.values.T.astype(np.float32)
    if num_vars > 0 and data.shape[0] > num_vars:
        data = data[:num_vars]
    return data


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 4,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
