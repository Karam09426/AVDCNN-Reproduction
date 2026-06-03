from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from .metrics import optional_metric_status
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from avdcnn.metrics import optional_metric_status


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    st.set_page_config(page_title="AVDCNN Control Panel", layout="wide")
    st.title("AVDCNN Reproduction Control Panel")

    with st.sidebar:
        st.header("Paths")
        data_root = st.text_input("Data root", "Data")
        output_dir = st.text_input("Feature output dir", "generated_sp01")
        checkpoint_dir = st.text_input("Checkpoint dir", "checkpoints")
        eval_dir = st.text_input("Eval output dir", f"{output_dir}/eval_dashboard")

        st.header("Preprocess")
        speakers_text = st.text_input("Speakers", "SP01")
        limit_text = st.text_input("Limit per speaker", "", help="Leave empty for all utterances.")
        snr_db_text = st.text_input("SNR dB values", "0", help="Space-separated values, e.g. 5 0 -5.")
        noise_dir = st.text_input("Noise dir", "Noise/train", help="Optional. Leave empty to use white noise.")
        available_noise_files = list_noise_files(noise_dir)
        noise_type_options = ["All noise types", *list_noise_types(available_noise_files)]
        selected_noise_type = st.selectbox("Noise type", noise_type_options, index=0)
        filtered_noise_files = filter_noise_files(available_noise_files, selected_noise_type)
        if noise_dir.strip():
            st.caption(f"Available noise files: {len(filtered_noise_files)} / {len(available_noise_files)}")
        noise_mode = st.selectbox("Noise mode", ["Random from selected type", "Selected noise file"], index=0)
        noise_file = ""
        if noise_mode == "Selected noise file":
            if filtered_noise_files:
                noise_file = st.selectbox("Noise file", filtered_noise_files, format_func=format_noise_file_option)
            else:
                st.info("No noise files found. Fill Noise dir first, or select All noise types.")
        mouth_crop = st.selectbox("Mouth crop", ["auto", "fixed"], index=0)
        overwrite = st.checkbox("Overwrite generated features", value=False)

        st.header("Training")
        train_adcnn = st.checkbox("Train ADCNN", value=True)
        train_avdcnn = st.checkbox("Train AVDCNN", value=True)
        epochs = st.number_input("Epochs", min_value=1, max_value=500, value=10, step=1)
        batch_size = st.number_input("Batch size", min_value=1, max_value=256, value=2, step=1)
        learning_rate = st.number_input("Learning rate", min_value=1.0e-6, max_value=1.0, value=0.001, step=0.0001, format="%.6f")
        visual_loss_weight = st.number_input("Visual loss weight", min_value=0.0, max_value=10.0, value=0.01, step=0.001, format="%.4f")

    config_path = PROJECT_ROOT / "configs" / "avdcnn.yaml"
    manifest_dir = PROJECT_ROOT / output_dir / "manifests"
    train_manifest = manifest_dir / "train.jsonl"
    valid_manifest = manifest_dir / "valid.jsonl"
    test_manifest = manifest_dir / "test.jsonl"

    st.subheader("One-Click Pipeline")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        preprocess_clicked = st.button("1. Preprocess", use_container_width=True)
    with col2:
        train_clicked = st.button("2. Train", use_container_width=True)
    with col3:
        evaluate_clicked = st.button("3. Batch Evaluate", use_container_width=True)
    with col4:
        all_clicked = st.button("Run All", type="primary", use_container_width=True)

    st.subheader("Dashboard Utilities")
    util_col1, util_col2, util_col3 = st.columns(3)
    with util_col1:
        clear_clicked = st.button("Clear Dashboard Results", use_container_width=True)
    with util_col2:
        plot_model = st.selectbox("Spectrogram model", ["avdcnn", "adcnn"], index=0)
    with util_col3:
        plot_record_index = st.number_input("Test record index", min_value=0, value=0, step=1)

    plot_col1, plot_col2, plot_col3 = st.columns(3)
    with plot_col1:
        plot_clicked = st.button("Draw Selected Test Spectrogram", use_container_width=True)
    with plot_col2:
        visual_reconstruct_clicked = st.button("Draw Visual Reconstruction", use_container_width=True)
    with plot_col3:
        metric_bar_clicked = st.button("Draw Metric Comparison Bars", use_container_width=True)

    runtime_config = {
        "train.batch_size": int(batch_size),
        "train.epochs": int(epochs),
        "train.learning_rate": float(learning_rate),
        "train.visual_loss_weight": float(visual_loss_weight),
        "train.checkpoint_dir": checkpoint_dir,
    }

    if preprocess_clicked or all_clicked:
        run_preprocess(data_root, output_dir, speakers_text, limit_text, snr_db_text, noise_dir, selected_noise_type, noise_file, mouth_crop, overwrite)

    if train_clicked or all_clicked:
        patch_config(config_path, runtime_config)
        if train_adcnn:
            run_train("adcnn", config_path, train_manifest, valid_manifest)
        if train_avdcnn:
            run_train("avdcnn", config_path, train_manifest, valid_manifest)

    if evaluate_clicked or all_clicked:
        run_batch_evaluate(test_manifest, checkpoint_dir, eval_dir, int(epochs))
        plot_histories(checkpoint_dir, output_dir)

    if clear_clicked:
        clear_dashboard_results(output_dir, eval_dir)

    if plot_clicked:
        run_single_spectrogram(test_manifest, checkpoint_dir, output_dir, plot_model, int(plot_record_index), int(epochs))

    if visual_reconstruct_clicked:
        run_visual_reconstruction(test_manifest, checkpoint_dir, output_dir, int(plot_record_index), int(epochs))

    if metric_bar_clicked:
        draw_metric_comparison_bars(eval_dir)

    show_metric_status()
    show_status(output_dir, checkpoint_dir, eval_dir)


def run_preprocess(
    data_root: str,
    output_dir: str,
    speakers_text: str,
    limit_text: str,
    snr_db_text: str,
    noise_dir: str,
    noise_type: str,
    noise_file: str,
    mouth_crop: str,
    overwrite: bool,
) -> None:
    speakers = [speaker.strip() for speaker in speakers_text.split() if speaker.strip()]
    snr_values = [value.strip() for value in snr_db_text.split() if value.strip()]
    if not snr_values:
        snr_values = ["0"]
    command = [
        sys.executable,
        "-m",
        "avdcnn.prepare_tmsv",
        "--data-root",
        data_root,
        "--output-dir",
        output_dir,
        "--speakers",
        *speakers,
        "--snr-db",
        *snr_values,
        "--mouth-crop",
        mouth_crop,
    ]
    if noise_file.strip():
        command += ["--noise-file", noise_file.strip()]
    elif noise_dir.strip():
        command += ["--noise-dir", noise_dir.strip()]
        if noise_type != "All noise types":
            command += ["--noise-type", noise_type]
    if limit_text.strip():
        command += ["--limit", limit_text.strip()]
    if overwrite:
        command.append("--overwrite")
    run_command(command, "Preprocessing")


def list_noise_files(noise_dir: str) -> list[str]:
    if not noise_dir.strip():
        return []
    root = Path(noise_dir.strip())
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    if not root.exists():
        return []
    extensions = {".wav", ".flac", ".ogg", ".mp3"}
    return [str(path) for path in sorted(root.rglob("*")) if path.is_file() and path.suffix.lower() in extensions]


def list_noise_types(noise_files: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    for file_name in noise_files:
        noise_type = noise_type_from_file(Path(file_name))
        counts[noise_type] = counts.get(noise_type, 0) + 1
    return [name for name, _ in sorted(counts.items())]


def filter_noise_files(noise_files: list[str], selected_noise_type: str) -> list[str]:
    if selected_noise_type == "All noise types":
        return noise_files
    return [file_name for file_name in noise_files if noise_type_from_file(Path(file_name)) == selected_noise_type]


def noise_type_from_file(path: Path) -> str:
    head, separator, tail = path.stem.rpartition("_")
    if separator and tail.isdigit():
        return head
    return path.stem


def format_noise_file_option(value: str) -> str:
    path = Path(value)
    try:
        relative = path.relative_to(PROJECT_ROOT)
    except ValueError:
        relative = path
    return f"{noise_type_from_file(path)} | {relative}"


def run_train(model_type: str, config_path: Path, train_manifest: Path, valid_manifest: Path) -> None:
    command = [
        sys.executable,
        "-m",
        "avdcnn.train",
        "--config",
        str(config_path),
        "--train-manifest",
        str(train_manifest),
        "--valid-manifest",
        str(valid_manifest),
        "--model",
        model_type,
    ]
    run_command(command, f"Training {model_type.upper()}")


def run_batch_evaluate(test_manifest: Path, checkpoint_dir: str, eval_dir: str, epochs: int) -> None:
    adcnn = find_checkpoint(PROJECT_ROOT / checkpoint_dir / "adcnn", "adcnn", epochs)
    avdcnn = find_checkpoint(PROJECT_ROOT / checkpoint_dir / "avdcnn", "avdcnn", epochs)
    st.info(f"Using ADCNN checkpoint: {adcnn}")
    st.info(f"Using AVDCNN checkpoint: {avdcnn}")
    command = [
        sys.executable,
        "-m",
        "avdcnn.batch_evaluate",
        "--manifest",
        str(test_manifest),
        "--adcnn-checkpoint",
        str(adcnn),
        "--avdcnn-checkpoint",
        str(avdcnn),
        "--output-dir",
        eval_dir,
    ]
    run_command(command, "Batch evaluation")


def run_single_spectrogram(
    test_manifest: Path,
    checkpoint_dir: str,
    output_dir: str,
    model_type: str,
    record_index: int,
    epochs: int,
) -> None:
    checkpoint = find_checkpoint(PROJECT_ROOT / checkpoint_dir / model_type, model_type, epochs)
    record = read_manifest_record(test_manifest, record_index)
    utterance_id = record.get("utterance_id", f"record_{record_index:04d}")
    single_dir = PROJECT_ROOT / output_dir / "dashboard_single"
    single_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = single_dir / f"{utterance_id}_{model_type}"
    spectrum_path = output_prefix.with_suffix(".npy")
    wav_path = output_prefix.with_suffix(".wav")
    metrics_path = output_prefix.with_name(f"{output_prefix.name}_metrics.csv")
    plot_path = output_prefix.with_name(f"{output_prefix.name}_spectrogram.png")

    st.info(f"Using {model_type.upper()} checkpoint: {checkpoint}")
    run_command(
        [
            sys.executable,
            "-m",
            "avdcnn.enhance",
            "--checkpoint",
            str(checkpoint),
            "--manifest-record",
            str(test_manifest),
            "--record-index",
            str(record_index),
            "--output",
            str(spectrum_path),
            "--wav-output",
            str(wav_path),
        ],
        f"Enhancing {utterance_id} with {model_type.upper()}",
    )
    run_command(
        [
            sys.executable,
            "-m",
            "avdcnn.evaluate",
            "--manifest-record",
            str(test_manifest),
            "--record-index",
            str(record_index),
            "--enhanced-wav",
            str(wav_path),
            "--enhanced-spectrum",
            str(spectrum_path),
            "--output-csv",
            str(metrics_path),
            "--plot-output",
            str(plot_path),
        ],
        f"Drawing spectrogram for {utterance_id}",
    )
    if plot_path.exists():
        st.image(str(plot_path), caption=f"{utterance_id} {model_type.upper()} spectrogram")


def run_visual_reconstruction(
    test_manifest: Path,
    checkpoint_dir: str,
    output_dir: str,
    record_index: int,
    epochs: int,
) -> None:
    checkpoint = find_checkpoint(PROJECT_ROOT / checkpoint_dir / "avdcnn", "avdcnn", epochs)
    record = read_manifest_record(test_manifest, record_index)
    utterance_id = record.get("utterance_id", f"record_{record_index:04d}")
    single_dir = PROJECT_ROOT / output_dir / "dashboard_single"
    single_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = single_dir / f"{utterance_id}_avdcnn_visual"
    plot_path = output_prefix.with_name(f"{output_prefix.name}_reconstruction.png")
    metrics_path = output_prefix.with_name(f"{output_prefix.name}_metrics.csv")

    st.info(f"Using AVDCNN checkpoint: {checkpoint}")
    run_command(
        [
            sys.executable,
            "-m",
            "avdcnn.visual_reconstruct",
            "--checkpoint",
            str(checkpoint),
            "--manifest-record",
            str(test_manifest),
            "--record-index",
            str(record_index),
            "--output",
            str(plot_path),
            "--metrics-csv",
            str(metrics_path),
        ],
        f"Drawing visual reconstruction for {utterance_id}",
    )
    if plot_path.exists():
        st.image(str(plot_path), caption=f"{utterance_id} AVDCNN visual reconstruction")
    if metrics_path.exists():
        st.write("Visual reconstruction metrics")
        st.dataframe(pd.read_csv(metrics_path).tail(5), use_container_width=True)


def read_manifest_record(manifest_path: Path, record_index: int) -> dict[str, str]:
    import json

    lines = [line for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Manifest is empty: {manifest_path}")
    if record_index >= len(lines):
        raise IndexError(f"Record index {record_index} is out of range for {manifest_path} with {len(lines)} records")
    return json.loads(lines[record_index])


def find_checkpoint(directory: Path, model_type: str, preferred_epoch: int) -> Path:
    preferred = directory / f"{model_type}_epoch_{preferred_epoch:03d}.pt"
    if preferred.exists():
        return preferred

    candidates = sorted(directory.glob(f"{model_type}_epoch_*.pt"), key=checkpoint_epoch)
    if not candidates:
        raise FileNotFoundError(f"No {model_type.upper()} checkpoints found in {directory}")

    latest = candidates[-1]
    st.warning(f"{preferred.name} was not found. Falling back to latest checkpoint: {latest.name}")
    return latest


def checkpoint_epoch(path: Path) -> int:
    try:
        return int(path.stem.rsplit("_", 1)[-1])
    except ValueError:
        return -1


def plot_histories(checkpoint_dir: str, output_dir: str) -> None:
    for model_type in ["adcnn", "avdcnn"]:
        history = PROJECT_ROOT / checkpoint_dir / model_type / "history.csv"
        if not history.exists():
            continue
        output = PROJECT_ROOT / output_dir / f"{model_type}_loss_curve.png"
        command = [
            sys.executable,
            "-m",
            "avdcnn.plot_history",
            "--history",
            str(history),
            "--output",
            str(output),
        ]
        run_command(command, f"Plotting {model_type.upper()} history")


def draw_metric_comparison_bars(eval_dir: str) -> None:
    metrics_path = PROJECT_ROOT / eval_dir / "summary_metrics.csv"
    if not metrics_path.exists():
        st.error(f"No summary metrics found: {metrics_path}. Run Batch Evaluate first.")
        return
    summary = pd.read_csv(metrics_path)
    if summary.empty:
        st.error(f"Summary metrics is empty: {metrics_path}")
        return

    output_path = PROJECT_ROOT / eval_dir / "metric_comparison_bars.png"
    plot_metric_bars(summary.iloc[0].to_dict(), output_path)
    st.success(f"Metric comparison bars saved: {output_path.relative_to(PROJECT_ROOT)}")
    st.image(str(output_path), caption="Noisy / ADCNN / AVDCNN metric comparison")


def plot_metric_bars(summary: dict[str, object], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    metric_groups = [
        (
            "SI-SDR (dB, higher is better)",
            [("Noisy", "noisy_si_sdr"), ("ADCNN", "adcnn_si_sdr"), ("AVDCNN", "avdcnn_si_sdr")],
        ),
        (
            "Waveform MSE (lower is better)",
            [("Noisy", "noisy_wave_mse"), ("ADCNN", "adcnn_wave_mse"), ("AVDCNN", "avdcnn_wave_mse")],
        ),
        (
            "Log-spectrum MSE (lower is better)",
            [("ADCNN", "adcnn_log_spectrum_mse"), ("AVDCNN", "avdcnn_log_spectrum_mse")],
        ),
        (
            "STOI (higher is better)",
            [("Noisy", "noisy_stoi"), ("ADCNN", "adcnn_stoi"), ("AVDCNN", "avdcnn_stoi")],
        ),
        (
            "PESQ (higher is better)",
            [("Noisy", "noisy_pesq"), ("ADCNN", "adcnn_pesq"), ("AVDCNN", "avdcnn_pesq")],
        ),
    ]
    available_groups = []
    for title, items in metric_groups:
        values = [(label, float(summary[key])) for label, key in items if key in summary and pd.notna(summary[key])]
        if values:
            available_groups.append((title, values))
    if not available_groups:
        raise ValueError("No supported metric columns found in summary_metrics.csv")

    fig, axes = plt.subplots(1, len(available_groups), figsize=(4.2 * len(available_groups), 4.4), constrained_layout=True)
    if len(available_groups) == 1:
        axes = [axes]
    colors = {"Noisy": "#8a8f98", "ADCNN": "#2d73b9", "AVDCNN": "#d95f02"}
    for axis, (title, values) in zip(axes, available_groups):
        labels = [label for label, _ in values]
        numbers = [number for _, number in values]
        axis.bar(labels, numbers, color=[colors.get(label, "#4c78a8") for label in labels])
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        for index, number in enumerate(numbers):
            axis.text(index, number, f"{number:.4g}", ha="center", va="bottom" if number >= 0 else "top", fontsize=9)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def clear_dashboard_results(output_dir: str, eval_dir: str) -> None:
    targets = [
        PROJECT_ROOT / eval_dir,
        PROJECT_ROOT / output_dir / "dashboard_single",
        PROJECT_ROOT / output_dir / "adcnn_loss_curve.png",
        PROJECT_ROOT / output_dir / "avdcnn_loss_curve.png",
    ]
    removed: list[str] = []
    for target in targets:
        if not is_safe_dashboard_target(target):
            st.warning(f"Skipped unsafe cleanup target: {target}")
            continue
        if target.is_dir():
            shutil.rmtree(target)
            removed.append(str(target.relative_to(PROJECT_ROOT)))
        elif target.is_file():
            target.unlink()
            removed.append(str(target.relative_to(PROJECT_ROOT)))
    if removed:
        st.success("Cleared dashboard results: " + ", ".join(removed))
    else:
        st.info("No dashboard result files were found to clear.")


def is_safe_dashboard_target(path: Path) -> bool:
    resolved = path.resolve()
    project = PROJECT_ROOT.resolve()
    if not resolved.is_relative_to(project):
        return False
    forbidden_names = {"Data", "features", "manifests", "checkpoints", "src", "tests", "configs"}
    relative_parts = resolved.relative_to(project).parts
    return not any(part in forbidden_names for part in relative_parts)


def patch_config(config_path: Path, updates: dict[str, int | float | str]) -> None:
    import yaml

    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for dotted_key, value in updates.items():
        current = config
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            current = current[part]
        current[parts[-1]] = value
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
    st.info(f"Updated config: {config_path}")


def run_command(command: list[str], label: str) -> None:
    st.write(f"Running: `{format_command(command)}`")
    placeholder = st.empty()
    process = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")},
    )
    output = "\n".join(part for part in [process.stdout, process.stderr] if part)
    placeholder.code(output or "(no output)")
    if process.returncode != 0:
        st.error(f"{label} failed with exit code {process.returncode}.")
        st.stop()
    st.success(f"{label} finished.")


def format_command(command: list[str]) -> str:
    return " ".join(f'"{part}"' if " " in part else part for part in command)


def show_status(output_dir: str, checkpoint_dir: str, eval_dir: str) -> None:
    st.subheader("Current Results")
    metrics_path = PROJECT_ROOT / eval_dir / "summary_metrics.csv"
    if metrics_path.exists():
        st.write("Summary metrics")
        summary_df = pd.read_csv(metrics_path)
        st.dataframe(summary_df, use_container_width=True)
        perceptual_cols = [column for column in summary_df.columns if column.endswith("_pesq") or column.endswith("_stoi")]
        if perceptual_cols:
            st.write("PESQ / STOI metrics")
            st.dataframe(summary_df[["utterance_id", *perceptual_cols]], use_container_width=True)
        else:
            st.info("No PESQ/STOI columns found yet. Run Batch Evaluate after installing optional metric packages.")
        metric_bar_image = PROJECT_ROOT / eval_dir / "metric_comparison_bars.png"
        if metric_bar_image.exists():
            st.image(str(metric_bar_image), caption="Noisy / ADCNN / AVDCNN metric comparison")
    else:
        st.info("No summary metrics found yet.")

    col1, col2 = st.columns(2)
    for model_type, column in [("adcnn", col1), ("avdcnn", col2)]:
        history = PROJECT_ROOT / checkpoint_dir / model_type / "history.csv"
        with column:
            st.write(f"{model_type.upper()} history")
            if history.exists():
                df = pd.read_csv(history)
                st.dataframe(df.tail(10), use_container_width=True)
                loss_image = PROJECT_ROOT / output_dir / f"{model_type}_loss_curve.png"
                if loss_image.exists():
                    st.image(str(loss_image))
            else:
                st.info("No history found.")

    st.write("Recent artifacts")
    files = sorted((PROJECT_ROOT / output_dir).rglob("*"), key=lambda path: path.stat().st_mtime if path.is_file() else 0, reverse=True)
    rows = [{"path": str(path.relative_to(PROJECT_ROOT)), "size": path.stat().st_size} for path in files if path.is_file()][:20]
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


def show_metric_status() -> None:
    st.subheader("Metric Availability")
    status = optional_metric_status()
    rows = [
        {
            "metric": "PESQ",
            "available": status["pesq"],
            "notes": "Requires package 'pesq'. On Windows/Python 3.13 it may need Microsoft C++ Build Tools.",
        },
        {
            "metric": "STOI",
            "available": status["pystoi"],
            "notes": "Requires package 'pystoi'.",
        },
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)


if __name__ == "__main__":
    main()
