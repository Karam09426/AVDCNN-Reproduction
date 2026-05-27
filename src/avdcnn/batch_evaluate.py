from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from .data import _audio_to_channels_first, _visual_to_channels_first
from .evaluate import align_waveforms
from .metrics import mse, perceptual_metrics, si_sdr
from .model import ADCNN, AVDCNN, AVDCNNConfig
from .preprocess import PreprocessConfig, reconstruct_waveform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-evaluate ADCNN and AVDCNN on a manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--adcnn-checkpoint", required=True)
    parser.add_argument("--avdcnn-checkpoint", required=True)
    parser.add_argument("--output-dir", default="generated_sp01/eval")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = read_manifest(Path(args.manifest))

    adcnn_model = load_model(Path(args.adcnn_checkpoint), args.device)
    avdcnn_model = load_model(Path(args.avdcnn_checkpoint), args.device)

    rows: list[dict[str, float | str]] = []
    warn_once: set[str] = set()
    for index, record in enumerate(tqdm(records, desc="batch evaluate")):
        utterance_id = record.get("utterance_id", f"record_{index:04d}")
        adcnn_prefix = output_dir / f"{utterance_id}_adcnn"
        avdcnn_prefix = output_dir / f"{utterance_id}_avdcnn"

        adcnn_spectrum, adcnn_wav = run_one(adcnn_model, record, adcnn_prefix, args.device)
        avdcnn_spectrum, avdcnn_wav = run_one(avdcnn_model, record, avdcnn_prefix, args.device)

        clean, clean_sr = sf.read(record["clean_wav"], dtype="float32")
        noisy, noisy_sr = sf.read(record["noisy_wav"], dtype="float32")
        if clean_sr != noisy_sr:
            raise ValueError(f"Sample-rate mismatch for {utterance_id}: clean={clean_sr} noisy={noisy_sr}")
        clean, noisy, adcnn_wav, avdcnn_wav = align_waveforms(clean, noisy, adcnn_wav, avdcnn_wav)

        clean_spectrum = np.load(record["clean_audio"]).astype("float32")
        row: dict[str, float | str] = {
            "utterance_id": utterance_id,
            "noisy_si_sdr": si_sdr(noisy, clean),
            "adcnn_si_sdr": si_sdr(adcnn_wav, clean),
            "avdcnn_si_sdr": si_sdr(avdcnn_wav, clean),
            "noisy_wave_mse": mse(noisy, clean),
            "adcnn_wave_mse": mse(adcnn_wav, clean),
            "avdcnn_wave_mse": mse(avdcnn_wav, clean),
            "adcnn_log_spectrum_mse": spectrum_mse(adcnn_spectrum, clean_spectrum),
            "avdcnn_log_spectrum_mse": spectrum_mse(avdcnn_spectrum, clean_spectrum),
        }
        row.update(perceptual_metrics(noisy, clean, clean_sr, "noisy", warn_once))
        row.update(perceptual_metrics(adcnn_wav, clean, clean_sr, "adcnn", warn_once))
        row.update(perceptual_metrics(avdcnn_wav, clean, clean_sr, "avdcnn", warn_once))
        rows.append(row)

    summary = summarize(rows)
    write_csv(output_dir / "per_utterance_metrics.csv", rows)
    write_csv(output_dir / "summary_metrics.csv", [summary])
    print(summary)


def read_manifest(path: Path) -> list[dict[str, str]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"Manifest is empty: {path}")
    return records


def load_model(checkpoint_path: Path, device: str) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_type = checkpoint.get("model_type", "avdcnn")
    config = AVDCNNConfig.from_dict(checkpoint["config"]["model"])
    model = ADCNN(config) if model_type == "adcnn" else AVDCNN(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def run_one(
    model: torch.nn.Module,
    record: dict[str, str],
    output_prefix: Path,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    audio = torch.from_numpy(_audio_to_channels_first(np.load(record["noisy_audio"]).astype("float32"))).to(device)
    with torch.no_grad():
        if isinstance(model, ADCNN):
            enhanced = model(audio).cpu().numpy()
        else:
            visual = torch.from_numpy(_visual_to_channels_first(np.load(record["visual"]).astype("float32"))).to(device)
            enhanced = model(audio, visual)["audio"].cpu().numpy()

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    spectrum_path = output_prefix.with_suffix(".npy")
    wav_path = output_prefix.with_suffix(".wav")
    np.save(spectrum_path, enhanced)

    noisy_phase = np.load(record["noisy_phase"]).astype("float32")
    noisy_mean = np.load(record["noisy_log_mean"]).astype("float32")
    noisy_std = np.load(record["noisy_log_std"]).astype("float32")
    frame_count = min(len(enhanced), len(noisy_phase))
    enhanced_log_power = enhanced[:frame_count] * (noisy_std + 1.0e-8) + noisy_mean
    waveform = reconstruct_waveform(enhanced_log_power, noisy_phase[:frame_count], PreprocessConfig())
    sf.write(wav_path, waveform, PreprocessConfig().sample_rate)
    return enhanced, waveform


def spectrum_mse(estimate: np.ndarray, target: np.ndarray) -> float:
    frame_count = min(len(estimate), len(target))
    return mse(estimate[:frame_count], target[:frame_count])


def summarize(rows: list[dict[str, float | str]]) -> dict[str, float | str]:
    summary: dict[str, float | str] = {"utterance_id": "mean"}
    numeric_keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    for key in numeric_keys:
        summary[key] = float(np.nanmean([float(row[key]) for row in rows]))
    return summary


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
