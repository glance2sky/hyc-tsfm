"""AdaPTS-style adapters: feature-space transformations.

Definition 3.1 (AdaPTS): an adapter is a feature-space transformation
phi: R^D -> R^D' applied row-wise to input X in R^{L x D}.

Each adapter provides:
  - encoder: (L, D) -> (L, D')
  - decoder: (H, D') -> (H, D)
  - n_components: D'

The frozen foundation model processes each of the D' features independently
as a univariate time series: f_FM(x) -> R^{H x 1}.
"""
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseAdapter(nn.Module, ABC):
    """Abstract adapter with encoder/decoder interface."""

    def __init__(self, n_features: int, n_components: Optional[int] = None):
        super().__init__()
        self.n_features = n_features
        self.n_components = n_components if n_components else n_features

    @abstractmethod
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, seq_len, D) -> (batch, seq_len, D')"""
        ...

    @abstractmethod
    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, horizon, D') -> (batch, horizon, D)"""
        ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())


class NoAdapter(BaseAdapter):
    """Identity adapter: D' = D, no transformation."""

    def __init__(self, n_features: int):
        super().__init__(n_features, n_features)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return x


class PCAAdapter(BaseAdapter):
    """PCA adapter: linear encoder/decoder via SVD of train data.

    Not trainable via gradient descent — fit via SVD on train data,
    then wrap weights as non-trainable buffers.
    """

    def __init__(self, n_features: int, n_components: int):
        super().__init__(n_features, n_components)
        # Buffers set by fit()
        self.register_buffer("components", torch.zeros(n_components, n_features))
        self.register_buffer("mean", torch.zeros(n_features))

    def fit(self, train_data: np.ndarray) -> None:
        """Fit PCA on train data: (n_samples, n_features)."""
        data = train_data - train_data.mean(axis=0, keepdims=True)
        # SVD
        u, s, vt = np.linalg.svd(data, full_matrices=False)
        components = vt[: self.n_components].astype(np.float32)
        mean = train_data.mean(axis=0).astype(np.float32)
        self.components.data = torch.tensor(components)
        self.mean.data = torch.tensor(mean)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D) -> (B, L, D')
        return (x - self.mean) @ self.components.T

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        # (B, H, D') -> (B, H, D)
        return x @ self.components + self.mean


class LinearAEAdapter(BaseAdapter):
    """Linear autoencoder: two linear layers (encoder/decoder)."""

    def __init__(self, n_features: int, n_components: int):
        super().__init__(n_features, n_components)
        self.encoder = nn.Linear(n_features, n_components, bias=False)
        self.decoder = nn.Linear(n_components, n_features, bias=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


class DropoutLinearAEAdapter(BaseAdapter):
    """Linear AE with dropout on input for probabilistic approximation."""

    def __init__(self, n_features: int, n_components: int, dropout: float = 0.1):
        super().__init__(n_features, n_components)
        self.dropout = nn.Dropout(p=dropout)
        self.encoder = nn.Linear(n_features, n_components, bias=False)
        self.decoder = nn.Linear(n_components, n_features, bias=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.dropout(x))

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


class LinearVAEAdapter(BaseAdapter):
    """Linear Variational Autoencoder: mu/logvar from linear encoder,
    KL regularization with weight beta, stochastic sampling with sigma."""

    def __init__(
        self,
        n_features: int,
        n_components: int,
        beta: float = 0.5,
        sigma: float = 1.0,
    ):
        super().__init__(n_features, n_components)
        self.beta = beta
        self.sigma = sigma
        self.encoder = nn.Linear(n_features, n_components * 2, bias=False)
        self.decoder = nn.Linear(n_components, n_features, bias=False)
        self._last_kl = torch.tensor(0.0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        mu, logvar = h.chunk(2, dim=-1)
        if self.training:
            std = torch.exp(0.5 * logvar) * self.sigma
            z = mu + std * torch.randn_like(std)
            # KL divergence
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - std.pow(2), dim=-1)
            self._last_kl = kl.mean()
        else:
            z = mu
        return z

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)

    def kl_loss(self) -> torch.Tensor:
        return self.beta * self._last_kl


class VAEAdapter(BaseAdapter):
    """Non-linear VAE: 2-layer MLP encoder/decoder with tanh activation."""

    def __init__(
        self,
        n_features: int,
        n_components: int,
        hidden_dim: int = 128,
        n_layers: int = 2,
        beta: float = 0.5,
        sigma: float = 1.0,
        dropout: float = 0.1,
    ):
        super().__init__(n_features, n_components)
        self.beta = beta
        self.sigma = sigma
        self.dropout = nn.Dropout(dropout)

        # Encoder
        enc_layers = []
        in_dim = n_features
        for _ in range(n_layers - 1):
            enc_layers.extend([nn.Linear(in_dim, hidden_dim), nn.Tanh(), nn.Dropout(dropout)])
            in_dim = hidden_dim
        enc_layers.append(nn.Linear(in_dim, n_components * 2))
        self.encoder = nn.Sequential(*enc_layers)

        # Decoder
        dec_layers = []
        in_dim = n_components
        for _ in range(n_layers - 1):
            dec_layers.extend([nn.Linear(in_dim, hidden_dim), nn.Tanh(), nn.Dropout(dropout)])
            in_dim = hidden_dim
        dec_layers.append(nn.Linear(in_dim, n_features))
        self.decoder = nn.Sequential(*dec_layers)

        self._last_kl = torch.tensor(0.0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.dropout(x))
        mu, logvar = h.chunk(2, dim=-1)
        if self.training:
            std = torch.exp(0.5 * logvar) * self.sigma
            z = mu + std * torch.randn_like(std)
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - std.pow(2), dim=-1)
            self._last_kl = kl.mean()
        else:
            z = mu
        return z

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)

    def kl_loss(self) -> torch.Tensor:
        return self.beta * self._last_kl



class HyCLorentzAdapter(BaseAdapter):
    """Lorentz Hyperbolic Adapter.

    Flow:
    1. encoder: (B, L, D) -> (B, L, D')  [Euclidean to Euclidean, but trained
       with hyperbolic regularization]
    2. backbone processes each of D' features independently
    3. decoder: (B, H, D') -> (B, H, D)

    Hyperbolic component: The encoder's latent features are regularized to
    lie on the Lorentz hyperboloid via a curvature-aware loss term. This
    encourages the adapter to learn hyperbolic structure in the feature space.
    """

    def __init__(
        self,
        n_features: int,
        n_components: int,
        init_curvature: float = 1.0,
        dropout: float = 0.1,
        hyperbolic_weight: float = 0.1,
    ):
        super().__init__(n_features, n_components)
        from src.hyperbolic import LearnableCurvature, lorentz_inner, clamp_lorentz  # noqa
        self.hyperbolic_weight = hyperbolic_weight

        # Encoder with hyperbolic structure: 2 layers with curvature constraint
        self.encoder_layers = nn.ModuleList([
            nn.Linear(n_features, n_components * 2),
            nn.Linear(n_components * 2, n_components + 1),  # +1 for time dimension
        ])
        self.dropout = nn.Dropout(dropout)
        # Decoder: map back from hyperbolic (D'+1) to D
        self.decoder_layers = nn.ModuleList([
            nn.Linear(n_components + 1, n_components * 2),
            nn.Linear(n_components * 2, n_features),
        ])
        self.curvature = LearnableCurvature(init_curvature)
        self._last_hyp_loss = torch.tensor(0.0)

    def _to_hyperboloid(self, x: torch.Tensor) -> torch.Tensor:
        from src.hyperbolic import clamp_lorentz
        c = self.curvature()
        return clamp_lorentz(x, c)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.encoder_layers[0](x))
        h = self.dropout(h)
        h_raw = self.encoder_layers[1](h)  # (B, L, D'+1)
        # Project to hyperboloid
        h_hyp = self._to_hyperboloid(h_raw)
        # Save hyperbolic loss (encourage points to lie on hyperboloid)
        c = self.curvature()

        from src.hyperbolic import lorentz_inner
        self_inner = lorentz_inner(h_hyp, h_hyp)  # (B, L, 1)
        target = -1.0 / c
        self._last_hyp_loss = F.mse_loss(self_inner, target.expand_as(self_inner))
        # Return spatial components only (D') for backbone
        return h_hyp[..., 1:]

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        # Reconstruct time dim from spatial to form hyperboloid point
        c = self.curvature()
        time = torch.sqrt(1.0 / c + (x * x).sum(dim=-1, keepdim=True))
        x_hyp = torch.cat([time, x], dim=-1)  # (B, H, D'+1)
        h = torch.tanh(self.decoder_layers[0](x_hyp))
        h = self.dropout(h)
        return self.decoder_layers[1](h)  # (B, H, D)

    def hyperbolic_loss(self) -> torch.Tensor:
        return self.hyperbolic_weight * self._last_hyp_loss

ADAPTER_REGISTRY = {
    "no_adapter": NoAdapter,
    "pca": PCAAdapter,
    "linear_ae": LinearAEAdapter,
    "dropout_linear_ae": DropoutLinearAEAdapter,
    "linear_vae": LinearVAEAdapter,
    "vae": VAEAdapter,
    "hyc": HyCLorentzAdapter,
}


def build_adapter(name: str, n_features: int, n_components: Optional[int] = None, **kwargs) -> BaseAdapter:
    """Factory for AdaPTS-style adapters."""
    if name not in ADAPTER_REGISTRY:
        raise ValueError(f"Unknown adapter: {name}. Available: {list(ADAPTER_REGISTRY)}")
    cls = ADAPTER_REGISTRY[name]
    if name == "no_adapter":
        return cls(n_features)
    if n_components is None:
        n_components = n_features
    return cls(n_features, n_components, **kwargs)

