"""AdaPTS-aligned preprocessing.

StandardScaler + MinMaxScaler + RevIN, applied per feature.
"""
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class FeatureScaler:
    """Combined StandardScaler + MinMaxScaler per feature.

    Fits on train data, applies to any split. Inverse transforms predictions
    back to the original scale for evaluation.
    """

    def __init__(self, mode: str = "standard"):
        assert mode in ("standard", "minmax", "both")
        self.mode = mode
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.min_: Optional[np.ndarray] = None
        self.max_: Optional[np.ndarray] = None
        self.fitted = False

    def fit(self, data: np.ndarray) -> "FeatureScaler":
        """Fit on (n_samples, n_features) train data."""
        if self.mode in ("standard", "both"):
            self.mean_ = data.mean(axis=0)
            self.std_ = data.std(axis=0) + 1e-8
        if self.mode in ("minmax", "both"):
            self.min_ = data.min(axis=0)
            self.max_ = data.max(axis=0) + 1e-8
        self.fitted = True
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return data
        out = data
        if self.mode in ("standard", "both"):
            out = (out - self.mean_) / self.std_
        if self.mode in ("minmax", "both"):
            out = (out - self.min_) / (self.max_ - self.min_)
        return out

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return data
        out = data
        if self.mode in ("minmax", "both"):
            out = out * (self.max_ - self.min_) + self.min_
        if self.mode in ("standard", "both"):
            out = out * self.std_ + self.mean_
        return out


class RevIN(nn.Module):
    """Reversible Instance Normalization (Kim et al. 2022).

    Per-instance (per-window) normalization with affine parameters.
    Input: (batch, seq_len, n_features)
    """

    def __init__(self, n_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.n_features = n_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(n_features))
            self.beta = nn.Parameter(torch.zeros(n_features))
        else:
            self.register_buffer("gamma", torch.ones(n_features))
            self.register_buffer("beta", torch.zeros(n_features))

    def forward(self, x: torch.Tensor, mode: str = "norm") -> torch.Tensor:
        """
        mode="norm": normalize (apply before backbone)
        mode="denorm": denormalize (apply to predictions)
        """
        if mode == "norm":
            return self._normalize(x)
        elif mode == "denorm":
            return self._denormalize(x)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True) + self.eps
        x_norm = (x - mean) / std
        # Save for denormalization
        self._saved_mean = mean.detach()
        self._saved_std = std.detach()
        if self.affine:
            x_norm = self.gamma * x_norm + self.beta
        return x_norm

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            x = (x - self.beta) / (self.gamma + self.eps)
        x = x * self._saved_std + self._saved_mean
        return x
