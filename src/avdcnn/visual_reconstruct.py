from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import _audio_to_channels_first, _visual_center_frame_target, _visual_to_channels_first
from .model import AVDCNN, AVDCNNConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize AVDCNN mouth-frame reconstruction for one manifest record.")
    parser.add_argument("--checkpoint", required=True, help="AVDCNN checkpoint path.")
    parser.add_argument("--manifest-record", required=True, help="JSONL/JSON file path or a JSON object.")
    parser.add_argument("--record-index", type=int, default=0, help="Line index used when --manifest-record is a JSONL file.")
    parser.add_argument("--output", required=True, help="Output comparison image path.")
    parser.add_argument("--metrics-csv", help="Optional CSV path for visual reconstruction metrics.")
    parser.add_argument("--num-frames", type=int, default=6, help="Number of frames to display.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    record = load_record(args.manifest_record, args.record_index)
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    if checkpoint.get("model_type") != "avdcnn":
        raise ValueError(f"Visual reconstruction requires an AVDCNN checkpoint, got {checkpoint.get('model_type')!r}.")

    model_config = AVDCNNConfig.from_dict(checkpoint["config"]["model"])
    preprocess_config = checkpoint["config"].get("preprocess", {})
    mouth_height = int(preprocess_config.get("mouth_height", 16))
    mouth_width = int(preprocess_config.get("mouth_width", 24))
    channels = 3
    expected_dim = mouth_height * mouth_width * channels
    if model_config.visual_output_dim != expected_dim:
        raise ValueError(
            f"Visual output dim {model_config.visual_output_dim} does not match "
            f"{mouth_height}x{mouth_width}x{channels}={expected_dim}."
        )

    model = AVDCNN(model_config).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    audio = torch.from_numpy(_audio_to_channels_first(np.load(record["noisy_audio"]).astype("float32"))).to(args.device)
    visual_np = np.load(record["visual"]).astype("float32")
    visual = torch.from_numpy(_visual_to_channels_first(visual_np)).to(args.device)
    visual_target = load_visual_target(record, visual_np).astype("float32")

    with torch.no_grad():
        prediction = model(audio, visual)["visual"].cpu().numpy().astype("float32")

    frame_count = min(len(prediction), len(visual_target))
    if frame_count == 0:
        raise ValueError("No visual frames available for reconstruction.")
    prediction = prediction[:frame_count]
    visual_target = visual_target[:frame_count]
    mse = float(np.mean((prediction - visual_target) ** 2))
    mae = float(np.mean(np.abs(prediction - visual_target)))

    target_images = visual_target.reshape(frame_count, mouth_height, mouth_width, channels)
    predicted_images = prediction.reshape(frame_count, mouth_height, mouth_width, channels)
    output_path = Path(args.output)
    plot_reconstruction(target_images, predicted_images, output_path, args.num_frames, record.get("utterance_id", ""))

    if args.metrics_csv:
        write_metrics(Path(args.metrics_csv), record.get("utterance_id", ""), args.record_index, mse, mae, frame_count)
    print({"utterance_id": record.get("utterance_id", ""), "visual_mse": mse, "visual_mae": mae, "frames": frame_count})


def load_record(value: str, record_index: int = 0) -> dict[str, str]:
    path = Path(value)
    if path.exists():
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"Manifest file is empty: {path}")
        if record_index >= len(lines):
            raise IndexError(f"Record index {record_index} is out of range for {path} with {len(lines)} records")
        return json.loads(lines[record_index])
    return json.loads(value)


def load_visual_target(record: dict[str, str], visual: np.ndarray) -> np.ndarray:
    if "visual_target" in record:
        return np.load(record["visual_target"])
    return _visual_center_frame_target(visual)


def plot_reconstruction(
    target_images: np.ndarray,
    predicted_images: np.ndarray,
    output_path: Path,
    num_frames: int,
    utterance_id: str,
) -> None:
    import matplotlib.pyplot as plt

    frame_count = len(target_images)
    indices = np.linspace(0, frame_count - 1, min(num_frames, frame_count), dtype=int)
    fig, axes = plt.subplots(3, len(indices), figsize=(2.2 * len(indices), 4.8), constrained_layout=True)
    if len(indices) == 1:
        axes = axes.reshape(3, 1)

    for column, frame_index in enumerate(indices):
        target = target_images[frame_index]
        predicted = predicted_images[frame_index]
        error = np.mean(np.abs(predicted - target), axis=-1)
        for row, image, title, cmap in [
            (0, display_rgb(target, predicted), f"Target\n#{frame_index}", None),
            (1, display_rgb(predicted, target), f"Reconstructed\n#{frame_index}", None),
            (2, display_error(error), f"Abs error\n#{frame_index}", "magma"),
        ]:
            axis = axes[row, column]
            axis.imshow(image, cmap=cmap, interpolation="nearest")
            axis.set_title(title, fontsize=9)
            axis.axis("off")

    if utterance_id:
        fig.suptitle(f"Visual reconstruction: {utterance_id}", fontsize=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def display_rgb(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    combined_min = float(min(np.min(image), np.min(reference)))
    combined_max = float(max(np.max(image), np.max(reference)))
    if combined_max - combined_min < 1.0e-8:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - combined_min) / (combined_max - combined_min), 0.0, 1.0)


def display_error(error: np.ndarray) -> np.ndarray:
    max_value = float(np.max(error))
    if max_value < 1.0e-8:
        return np.zeros_like(error, dtype=np.float32)
    return np.clip(error / max_value, 0.0, 1.0)


def write_metrics(path: Path, utterance_id: str, record_index: int, mse: float, mae: float, frames: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["utterance_id", "record_index", "visual_mse", "visual_mae", "frames"])
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "utterance_id": utterance_id,
                "record_index": record_index,
                "visual_mse": mse,
                "visual_mae": mae,
                "frames": frames,
            }
        )


if __name__ == "__main__":
    main()
