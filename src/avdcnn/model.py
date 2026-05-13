from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class AVDCNNConfig:
    audio_input_shape: tuple[int, int, int] = (1, 257, 5)
    visual_input_shape: tuple[int, int, int] = (3, 80, 24)
    audio_output_dim: int = 257
    visual_output_dim: int = 1152
    audio_conv1_filters: int = 10
    audio_conv1_kernel: tuple[int, int] = (12, 2)
    audio_pool_kernel: tuple[int, int] = (2, 1)
    audio_conv2_filters: int = 4
    audio_conv2_kernel: tuple[int, int] = (5, 1)
    visual_conv1_filters: int = 12
    visual_conv1_kernel: tuple[int, int] = (15, 2)
    visual_conv2_filters: int = 10
    visual_conv2_kernel: tuple[int, int] = (7, 2)
    visual_conv3_filters: int = 6
    visual_conv3_kernel: tuple[int, int] = (3, 2)
    visual_output_pool: tuple[int, int] = (10, 15)
    fc1: int = 1000
    fc2: int = 800
    dropout: float = 0.1

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AVDCNNConfig":
        audio_conv = raw.get("audio_conv", {})
        visual_conv = raw.get("visual_conv", {})
        fusion = raw.get("fusion", {})
        return cls(
            audio_input_shape=tuple(raw.get("audio_input_shape", (1, 257, 5))),
            visual_input_shape=tuple(raw.get("visual_input_shape", (3, 80, 24))),
            audio_output_dim=int(raw.get("audio_output_dim", 257)),
            visual_output_dim=int(raw.get("visual_output_dim", 1152)),
            audio_conv1_filters=int(audio_conv.get("conv1_filters", 10)),
            audio_conv1_kernel=tuple(audio_conv.get("conv1_kernel", (12, 2))),
            audio_pool_kernel=tuple(audio_conv.get("pool_kernel", (2, 1))),
            audio_conv2_filters=int(audio_conv.get("conv2_filters", 4)),
            audio_conv2_kernel=tuple(audio_conv.get("conv2_kernel", (5, 1))),
            visual_conv1_filters=int(visual_conv.get("conv1_filters", 12)),
            visual_conv1_kernel=tuple(visual_conv.get("conv1_kernel", (15, 2))),
            visual_conv2_filters=int(visual_conv.get("conv2_filters", 10)),
            visual_conv2_kernel=tuple(visual_conv.get("conv2_kernel", (7, 2))),
            visual_conv3_filters=int(visual_conv.get("conv3_filters", 6)),
            visual_conv3_kernel=tuple(visual_conv.get("conv3_kernel", (3, 2))),
            visual_output_pool=tuple(visual_conv.get("output_pool", (10, 15))),
            fc1=int(fusion.get("fc1", 1000)),
            fc2=int(fusion.get("fc2", 800)),
            dropout=float(fusion.get("dropout", 0.1)),
        )


class LinearConvBlock(nn.Module):
    """Convolution plus batch normalization, matching the paper's linear CNN layers."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple[int, int]) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(self.conv(x))


class AVDCNN(nn.Module):
    """Late-fusion audio-visual CNN with multitask audio and visual outputs."""

    def __init__(self, config: AVDCNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or AVDCNNConfig()

        audio_channels = self.config.audio_input_shape[0]
        visual_channels = self.config.visual_input_shape[0]

        self.audio_encoder = nn.Sequential(
            LinearConvBlock(audio_channels, self.config.audio_conv1_filters, self.config.audio_conv1_kernel),
            nn.MaxPool2d(self.config.audio_pool_kernel),
            LinearConvBlock(
                self.config.audio_conv1_filters,
                self.config.audio_conv2_filters,
                self.config.audio_conv2_kernel,
            ),
            nn.Flatten(),
        )
        self.visual_encoder = nn.Sequential(
            LinearConvBlock(visual_channels, self.config.visual_conv1_filters, self.config.visual_conv1_kernel),
            LinearConvBlock(
                self.config.visual_conv1_filters,
                self.config.visual_conv2_filters,
                self.config.visual_conv2_kernel,
            ),
            LinearConvBlock(
                self.config.visual_conv2_filters,
                self.config.visual_conv3_filters,
                self.config.visual_conv3_kernel,
            ),
            nn.AdaptiveAvgPool2d(self.config.visual_output_pool),
            nn.Flatten(),
        )

        merged_dim = self._infer_merged_dim()
        self.shared = nn.Sequential(
            nn.Linear(merged_dim, self.config.fc1),
            nn.BatchNorm1d(self.config.fc1),
            nn.Sigmoid(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.fc1, self.config.fc2),
            nn.BatchNorm1d(self.config.fc2),
            nn.Sigmoid(),
            nn.Dropout(self.config.dropout),
        )
        self.audio_head = nn.Linear(self.config.fc2, self.config.audio_output_dim)
        self.visual_head = nn.Linear(self.config.fc2, self.config.visual_output_dim)

    def _infer_merged_dim(self) -> int:
        was_training = self.training
        self.eval()
        with torch.no_grad():
            audio = torch.zeros(2, *self.config.audio_input_shape)
            visual = torch.zeros(2, *self.config.visual_input_shape)
            merged_dim = self.audio_encoder(audio).shape[1] + self.visual_encoder(visual).shape[1]
        self.train(was_training)
        return int(merged_dim)

    def forward(self, audio: Tensor, visual: Tensor) -> dict[str, Tensor]:
        audio_features = self.audio_encoder(audio)
        visual_features = self.visual_encoder(visual)
        fused = torch.cat([audio_features, visual_features], dim=1)
        shared = self.shared(fused)
        return {
            "audio": self.audio_head(shared),
            "visual": self.visual_head(shared),
        }


class ADCNN(nn.Module):
    """Audio-only baseline following the AVDCNN audio branch and shared audio head."""

    def __init__(self, config: AVDCNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or AVDCNNConfig()
        audio_channels = self.config.audio_input_shape[0]
        self.audio_encoder = nn.Sequential(
            LinearConvBlock(audio_channels, self.config.audio_conv1_filters, self.config.audio_conv1_kernel),
            nn.MaxPool2d(self.config.audio_pool_kernel),
            LinearConvBlock(
                self.config.audio_conv1_filters,
                self.config.audio_conv2_filters,
                self.config.audio_conv2_kernel,
            ),
            nn.Flatten(),
        )
        audio_dim = self._infer_audio_dim()
        self.head = nn.Sequential(
            nn.Linear(audio_dim, self.config.fc1),
            nn.BatchNorm1d(self.config.fc1),
            nn.Sigmoid(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.fc1, self.config.fc2),
            nn.BatchNorm1d(self.config.fc2),
            nn.Sigmoid(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.fc2, self.config.audio_output_dim),
        )

    def _infer_audio_dim(self) -> int:
        was_training = self.training
        self.eval()
        with torch.no_grad():
            audio = torch.zeros(2, *self.config.audio_input_shape)
            audio_dim = self.audio_encoder(audio).shape[1]
        self.train(was_training)
        return int(audio_dim)

    def forward(self, audio: Tensor) -> Tensor:
        return self.head(self.audio_encoder(audio))
