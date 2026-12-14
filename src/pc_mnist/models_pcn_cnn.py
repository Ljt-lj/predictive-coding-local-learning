from __future__ import annotations

from typing import Any

import torch
from torch import nn


class SmallCNNEncoder(nn.Module):
    """Tiny MNIST CNN front-end: 1x28x28 -> feature_dim vector.

    Architecture (LeNet-ish):
      Conv(1->16,5) + act + MaxPool
      Conv(16->32,5) + act + MaxPool
      Flatten (32*7*7=1568) -> Linear -> feature_dim + act
    """

    def __init__(
        self,
        feature_dim: int = 256,
        channels: list[int] | None = None,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        if channels is None:
            channels = [16, 32]
        if len(channels) != 2:
            raise ValueError(f"channels must have length 2, got {channels}")
        act_cls = nn.Tanh if activation == "tanh" else nn.ReLU
        c1, c2 = channels
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=5, padding=2),
            act_cls(),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=5, padding=2),
            act_cls(),
            nn.MaxPool2d(2),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 7 * 7, feature_dim),
            act_cls(),
        )
        self.feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.view(-1, 1, 28, 28)
        elif x.ndim == 3:
            x = x.unsqueeze(1)
        return self.proj(self.features(x))


class EncoderProbe(nn.Module):
    """CNN encoder + linear head for BP warmup / optional joint fine-tune."""

    def __init__(self, encoder: SmallCNNEncoder, num_classes: int = 10) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def build_cnn_encoder(cfg: dict[str, Any]) -> SmallCNNEncoder:
    return SmallCNNEncoder(
        feature_dim=int(cfg.get("feature_dim", 256)),
        channels=list(cfg.get("cnn_channels", [16, 32])),
        activation=str(cfg.get("activation", "tanh")),
    )


def build_pcn_on_features(
    feature_dim: int,
    hidden: list[int] | None = None,
    num_classes: int = 10,
    activation: str = "tanh",
) -> nn.Module:
    """Build a PCN whose bottom layer matches CNN feature width."""
    try:
        from pcn_torch import PredictiveCodingNetwork
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pcn-torch is required for PCN experiments. "
            "Install with: pip install pcn-torch"
        ) from exc

    if hidden is None:
        hidden = [128]
    dims = [feature_dim, *list(hidden)]
    return PredictiveCodingNetwork(
        dims=dims,
        output_dim=num_classes,
        activation=activation,
        mode="classification",
    )


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
