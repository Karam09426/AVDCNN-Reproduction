from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .preprocess import PreprocessConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one enhanced output against a manifest record.")
    parser.add_argument("--manifest-record", required=True, help="JSONL/JSON file path or a JSON object.")
    parser.add_argument("--record-index", type=int, default=0)
    parser.add_argument("--enhanced-wav", required=True)
    parser.add_argument("--enhanced-spectrum")
    parser.add_argument("--output-csv", default="generated/metrics.csv")
    parser.add_argument("--plot-output", default="generated/spectrogram_compare.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    record = load_record(args.manifest_record, args.record_index)
    clean, clean_sr = sf.read(record["clean_wav"], dtype="float32")
    noisy, noisy_sr = sf.read(record["noisy_wav"], dtype="float32")
    enhanced, enhanced_sr = sf.read(args.enhanced_wav, dtype="float32")
    if len({clean_sr, noisy_sr, enhanced_sr}) != 1:
        raise ValueError(f"Sample-rate mismatch: clean={clean_sr} noisy={noisy_sr} enhanced={enhanced_sr}")

    clean, noisy, enhanced = align_waveforms(clean, noisy, enhanced)
    metrics = {
        "utterance_id": record.get("utterance_id", ""),
        "noisy_si_sdr": si_sdr(noisy, clean),
        "enhanced_si_sdr": si_sdr(enhanced, clean),
        "noisy_wave_mse": mse(noisy, clean),
        "enhanced_wave_mse": mse(enhanced, clean),
    }
    if args.enhanced_spectrum:
        clean_spectrum = np.load(record["clean_audio"]).astype("float32")
        enhanced_spectrum = np.load(args.enhanced_spectrum).astype("float32")
        frame_count = min(len(clean_spectrum), len(enhanced_spectrum))
        metrics["enhanced_log_spectrum_mse"] = mse(enhanced_spectrum[:frame_count], clean_spectrum[:frame_count])

    write_metrics(Path(args.output_csv), metrics)
    plot_spectrograms(clean, noisy, enhanced, clean_sr, Path(args.plot_output))
    print(metrics)


def load_record(value: str, record_index: int = 0) -> dict[str, str]:
    path = Path(value)
    if path.exists():
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"Manifest file is empty: {path}")
        return json.loads(lines[record_index])
    return json.loads(value)


def align_waveforms(*waveforms: np.ndarray) -> tuple[np.ndarray, ...]:
    min_len = min(len(waveform) for waveform in waveforms)
    return tuple(np.asarray(waveform[:min_len], dtype=np.float32) for waveform in waveforms)


def si_sdr(estimate: np.ndarray, reference: np.ndarray, eps: float = 1.0e-8) -> float:
    estimate = estimate - estimate.mean()
    reference = reference - reference.mean()
    projection = np.dot(estimate, reference) * reference / (np.dot(reference, reference) + eps)
    noise = estimate - projection
    ratio = (np.sum(projection**2) + eps) / (np.sum(noise**2) + eps)
    return float(10.0 * np.log10(ratio))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def write_metrics(path: Path, metrics: dict[str, float | str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(metrics)


def plot_spectrograms(clean: np.ndarray, noisy: np.ndarray, enhanced: np.ndarray, sample_rate: int, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    config = PreprocessConfig(sample_rate=sample_rate)
    series = [("Noisy", noisy), ("Enhanced", enhanced), ("Clean", clean)]
    fig, axes = plt.subplots(len(series), 1, figsize=(10, 7), constrained_layout=True)
    for axis, (title, waveform) in zip(axes, series, strict=True):
        _, _, stft = signal.stft(
            waveform,
            fs=config.sample_rate,
            window="hann",
            nperseg=config.window_length,
            noverlap=config.window_length - config.hop_length,
            nfft=config.n_fft,
            boundary="zeros",
            padded=True,
        )
        log_power = np.log(np.abs(stft) ** 2 + config.eps)
        axis.imshow(log_power, origin="lower", aspect="auto", interpolation="nearest")
        axis.set_title(title)
        axis.set_ylabel("Freq bin")
    axes[-1].set_xlabel("Frame")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
