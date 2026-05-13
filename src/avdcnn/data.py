from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


class FeatureManifestDataset(Dataset[dict[str, Tensor]]):
    """Loads frame-level AVDCNN features from a JSONL manifest."""

    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path)
        self.records = [json.loads(line) for line in self.manifest_path.read_text(encoding="utf-8").splitlines() if line]
        if not self.records:
            raise ValueError(f"Manifest is empty: {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        record = self.records[index]
        noisy_audio = np.load(record["noisy_audio"]).astype("float32")
        clean_audio = np.load(record["clean_audio"]).astype("float32")
        visual = np.load(record["visual"]).astype("float32")
        visual_target = (
            np.load(record["visual_target"]).astype("float32")
            if "visual_target" in record
            else _visual_center_frame_target(visual)
        )

        return {
            "audio": torch.from_numpy(_audio_to_channels_first(noisy_audio)),
            "audio_target": torch.from_numpy(clean_audio),
            "visual": torch.from_numpy(_visual_to_channels_first(visual)),
            "visual_target": torch.from_numpy(visual_target),
            "meta": record,
        }


def flatten_utterance_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Converts utterance-level arrays into one frame-level batch."""

    audio = torch.cat([item["audio"] for item in batch], dim=0)
    audio_target = torch.cat([item["audio_target"] for item in batch], dim=0)
    visual = torch.cat([item["visual"] for item in batch], dim=0)
    visual_target = torch.cat([item["visual_target"] for item in batch], dim=0)
    return {
        "audio": audio,
        "audio_target": audio_target,
        "visual": visual,
        "visual_target": visual_target,
        "meta": [item["meta"] for item in batch],
    }


def _audio_to_channels_first(audio: np.ndarray) -> np.ndarray:
    if audio.ndim != 3:
        raise ValueError(f"Expected audio shape [T, 257, 5], got {audio.shape}")
    return audio[:, None, :, :]


def _visual_to_channels_first(visual: np.ndarray) -> np.ndarray:
    if visual.ndim != 5:
        raise ValueError(f"Expected visual shape [T, 16, 24, 3, 5], got {visual.shape}")
    return visual.transpose(0, 3, 1, 4, 2).reshape(visual.shape[0], 3, visual.shape[1] * visual.shape[4], visual.shape[2])


def _visual_center_frame_target(visual: np.ndarray) -> np.ndarray:
    if visual.ndim != 5:
        raise ValueError(f"Expected visual shape [T, 16, 24, 3, 5], got {visual.shape}")
    center = visual.shape[-1] // 2
    return visual[..., center].reshape(visual.shape[0], -1)
