from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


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
        snr_db = st.number_input("SNR dB", value=0.0, step=1.0)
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

    runtime_config = {
        "train.batch_size": int(batch_size),
        "train.epochs": int(epochs),
        "train.learning_rate": float(learning_rate),
        "train.visual_loss_weight": float(visual_loss_weight),
        "train.checkpoint_dir": checkpoint_dir,
    }

    if preprocess_clicked or all_clicked:
        run_preprocess(data_root, output_dir, speakers_text, limit_text, snr_db, mouth_crop, overwrite)

    if train_clicked or all_clicked:
        patch_config(config_path, runtime_config)
        if train_adcnn:
            run_train("adcnn", config_path, train_manifest, valid_manifest)
        if train_avdcnn:
            run_train("avdcnn", config_path, train_manifest, valid_manifest)

    if evaluate_clicked or all_clicked:
        run_batch_evaluate(test_manifest, checkpoint_dir, eval_dir, int(epochs))
        plot_histories(checkpoint_dir, output_dir)

    show_status(output_dir, checkpoint_dir, eval_dir)


def run_preprocess(
    data_root: str,
    output_dir: str,
    speakers_text: str,
    limit_text: str,
    snr_db: float,
    mouth_crop: str,
    overwrite: bool,
) -> None:
    speakers = [speaker.strip() for speaker in speakers_text.split() if speaker.strip()]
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
        str(snr_db),
        "--mouth-crop",
        mouth_crop,
    ]
    if limit_text.strip():
        command += ["--limit", limit_text.strip()]
    if overwrite:
        command.append("--overwrite")
    run_command(command, "Preprocessing")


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
        st.dataframe(pd.read_csv(metrics_path), use_container_width=True)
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


if __name__ == "__main__":
    main()
