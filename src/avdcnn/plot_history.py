from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot training and validation loss curves.")
    parser.add_argument("--history", required=True)
    parser.add_argument("--output", default="generated/loss_curve.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_history(Path(args.history))
    plot_history(rows, Path(args.output))


def read_history(path: Path) -> list[dict[str, float]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, float]] = []
        for row in reader:
            rows.append({key: float(value) for key, value in row.items() if value not in ("", None)})
    return rows


def plot_history(rows: list[dict[str, float]], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    if not rows:
        raise ValueError("History file has no rows.")
    epochs = [row["epoch"] for row in rows]
    fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for key, label in [
        ("train_loss", "Train total"),
        ("train_audio_loss", "Train audio"),
        ("train_visual_loss", "Train visual"),
        ("valid_loss", "Valid total"),
        ("valid_audio_loss", "Valid audio"),
        ("valid_visual_loss", "Valid visual"),
    ]:
        values = [row.get(key) for row in rows]
        if any(value is not None for value in values):
            axis.plot(epochs, values, marker="o", label=label)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.legend()
    axis.grid(True, alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
