from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def avdcnn_loss(
    predictions: dict[str, Tensor],
    audio_target: Tensor,
    visual_target: Tensor,
    visual_weight: float = 1.0,
) -> tuple[Tensor, dict[str, float]]:
    audio_loss = F.mse_loss(predictions["audio"], audio_target)
    visual_loss = F.mse_loss(predictions["visual"], visual_target)
    total = audio_loss + visual_weight * visual_loss
    return total, {
        "loss": float(total.detach().cpu()),
        "audio_loss": float(audio_loss.detach().cpu()),
        "visual_loss": float(visual_loss.detach().cpu()),
    }
