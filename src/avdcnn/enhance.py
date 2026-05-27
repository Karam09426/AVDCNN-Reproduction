from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .data import _audio_to_channels_first, _visual_to_channels_first
from .model import ADCNN, AVDCNN, AVDCNNConfig
from .preprocess import PreprocessConfig, reconstruct_waveform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AVDCNN inference on precomputed features.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-record", help="A JSON object or path to a JSONL/JSON file containing one record.")
    parser.add_argument("--record-index", type=int, default=0, help="Line index used when --manifest-record is a JSONL file.")
    parser.add_argument("--noisy-audio")
    parser.add_argument("--visual")
    parser.add_argument("--output", required=True)
    parser.add_argument("--wav-output", help="Optional enhanced wav output path.")
    parser.add_argument("--noisy-phase", help="Noisy phase .npy, needed for --wav-output.")
    parser.add_argument("--noisy-log-mean", help="Noisy log spectrum mean .npy, used to denormalize model output.")
    parser.add_argument("--noisy-log-std", help="Noisy log spectrum std .npy, used to denormalize model output.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    record = load_record(args.manifest_record, args.record_index) if args.manifest_record else {}
    noisy_audio_path = args.noisy_audio or record.get("noisy_audio")
    visual_path = args.visual or record.get("visual")
    if not noisy_audio_path or not visual_path:
        raise ValueError("Provide --noisy-audio and --visual, or provide --manifest-record with those fields.")

    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model_type = checkpoint.get("model_type", "avdcnn")
    model_config = AVDCNNConfig.from_dict(checkpoint["config"]["model"])
    model = (ADCNN(model_config) if model_type == "adcnn" else AVDCNN(model_config)).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    audio = torch.from_numpy(_audio_to_channels_first(np.load(noisy_audio_path).astype("float32"))).to(args.device)
    visual = torch.from_numpy(_visual_to_channels_first(np.load(visual_path).astype("float32"))).to(args.device)
    with torch.no_grad():
        if model_type == "adcnn":
            enhanced = model(audio).cpu().numpy()
        else:
            enhanced = model(audio, visual)["audio"].cpu().numpy()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, enhanced)
    print(f"Saved enhanced spectrum: {Path(args.output).resolve()}")

    if args.wav_output:
        noisy_phase_path = args.noisy_phase or record.get("noisy_phase")
        noisy_mean_path = args.noisy_log_mean or record.get("noisy_log_mean")
        noisy_std_path = args.noisy_log_std or record.get("noisy_log_std")
        if not noisy_phase_path or not noisy_mean_path or not noisy_std_path:
            raise ValueError("--wav-output requires noisy_phase, noisy_log_mean, and noisy_log_std.")
        noisy_phase = np.load(noisy_phase_path).astype("float32")
        noisy_mean = np.load(noisy_mean_path).astype("float32")
        noisy_std = np.load(noisy_std_path).astype("float32")
        frame_count = min(len(enhanced), len(noisy_phase))
        enhanced_log_power = enhanced[:frame_count] * (noisy_std + 1.0e-8) + noisy_mean
        waveform = reconstruct_waveform(enhanced_log_power, noisy_phase[:frame_count], PreprocessConfig())
        Path(args.wav_output).parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.wav_output, waveform, PreprocessConfig().sample_rate)
        print(f"Saved enhanced wav: {Path(args.wav_output).resolve()}")


def load_record(value: str, record_index: int = 0) -> dict[str, str]:
    path = Path(value)
    if path.exists():
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"Manifest file is empty: {path}")
        return json.loads(lines[record_index])
    return json.loads(value)


if __name__ == "__main__":
    main()
