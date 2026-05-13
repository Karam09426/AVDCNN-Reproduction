from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import FeatureManifestDataset, flatten_utterance_batch
from .losses import avdcnn_loss
from .model import ADCNN, AVDCNN, AVDCNNConfig
from .utils import load_yaml, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AVDCNN.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--valid-manifest")
    parser.add_argument("--model", choices=["avdcnn", "adcnn"], default="avdcnn")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    seed_everything(int(config.get("seed", 1337)))
    train_cfg = config["train"]

    model_config = AVDCNNConfig.from_dict(config["model"])
    model = build_model(args.model, model_config).to(args.device)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=float(train_cfg["learning_rate"]))

    train_loader = DataLoader(
        FeatureManifestDataset(args.train_manifest),
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=flatten_utterance_batch,
    )
    valid_loader = (
        DataLoader(
            FeatureManifestDataset(args.valid_manifest),
            batch_size=int(train_cfg["batch_size"]),
            shuffle=False,
            num_workers=int(train_cfg.get("num_workers", 0)),
            collate_fn=flatten_utterance_batch,
        )
        if args.valid_manifest
        else None
    )

    checkpoint_dir = Path(train_cfg["checkpoint_dir"]) / args.model
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = checkpoint_dir / "history.csv"
    visual_weight = float(train_cfg.get("visual_loss_weight", 1.0))
    write_history_header(log_path)

    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        progress = tqdm(train_loader, desc=f"epoch {epoch}")
        running = empty_metrics()
        for batch in progress:
            audio = batch["audio"].to(args.device)
            visual = batch["visual"].to(args.device)
            audio_target = batch["audio_target"].to(args.device)
            visual_target = batch["visual_target"].to(args.device)

            optimizer.zero_grad(set_to_none=True)
            loss, metrics = compute_loss(args.model, model, audio, visual, audio_target, visual_target, visual_weight)
            loss.backward()
            optimizer.step()

            accumulate(running, metrics)
            progress.set_postfix(loss=f"{metrics['loss']:.4f}")

        train_metrics = average_metrics(running, len(train_loader))
        valid_metrics = evaluate(args.model, model, valid_loader, args.device, visual_weight) if valid_loader else {}
        append_history(log_path, epoch, train_metrics, valid_metrics)
        torch.save(
            {
                "epoch": epoch,
                "model_type": args.model,
                "model": model.state_dict(),
                "config": config,
                "train_loss": train_metrics["loss"],
                "valid_loss": valid_metrics.get("loss"),
            },
            checkpoint_dir / f"{args.model}_epoch_{epoch:03d}.pt",
        )


def build_model(model_type: str, config: AVDCNNConfig) -> torch.nn.Module:
    if model_type == "adcnn":
        return ADCNN(config)
    return AVDCNN(config)


def compute_loss(
    model_type: str,
    model: torch.nn.Module,
    audio: torch.Tensor,
    visual: torch.Tensor,
    audio_target: torch.Tensor,
    visual_target: torch.Tensor,
    visual_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    if model_type == "adcnn":
        prediction = model(audio)
        audio_loss = F.mse_loss(prediction, audio_target)
        return audio_loss, {
            "loss": float(audio_loss.detach().cpu()),
            "audio_loss": float(audio_loss.detach().cpu()),
            "visual_loss": 0.0,
        }
    predictions = model(audio, visual)
    return avdcnn_loss(predictions, audio_target, visual_target, visual_weight)


def evaluate(
    model_type: str,
    model: torch.nn.Module,
    loader: DataLoader | None,
    device: str,
    visual_weight: float,
) -> dict[str, float]:
    if loader is None:
        return {}
    model.eval()
    running = empty_metrics()
    with torch.no_grad():
        for batch in loader:
            audio = batch["audio"].to(device)
            visual = batch["visual"].to(device)
            audio_target = batch["audio_target"].to(device)
            visual_target = batch["visual_target"].to(device)
            _, metrics = compute_loss(model_type, model, audio, visual, audio_target, visual_target, visual_weight)
            accumulate(running, metrics)
    return average_metrics(running, len(loader))


def empty_metrics() -> dict[str, float]:
    return {"loss": 0.0, "audio_loss": 0.0, "visual_loss": 0.0}


def accumulate(total: dict[str, float], metrics: dict[str, float]) -> None:
    for key in total:
        total[key] += metrics.get(key, 0.0)


def average_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    divisor = max(count, 1)
    return {key: value / divisor for key, value in total.items()}


def write_history_header(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "train_audio_loss", "train_visual_loss", "valid_loss", "valid_audio_loss", "valid_visual_loss"])


def append_history(path: Path, epoch: int, train: dict[str, float], valid: dict[str, float]) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                epoch,
                train.get("loss"),
                train.get("audio_loss"),
                train.get("visual_loss"),
                valid.get("loss"),
                valid.get("audio_loss"),
                valid.get("visual_loss"),
            ]
        )


if __name__ == "__main__":
    main()
