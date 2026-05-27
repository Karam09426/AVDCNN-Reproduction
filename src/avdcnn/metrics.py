from __future__ import annotations

import warnings
from importlib.util import find_spec

import numpy as np


def si_sdr(estimate: np.ndarray, reference: np.ndarray, eps: float = 1.0e-8) -> float:
    estimate = estimate - estimate.mean()
    reference = reference - reference.mean()
    projection = np.dot(estimate, reference) * reference / (np.dot(reference, reference) + eps)
    noise = estimate - projection
    ratio = (np.sum(projection**2) + eps) / (np.sum(noise**2) + eps)
    return float(10.0 * np.log10(ratio))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def pesq_score(estimate: np.ndarray, reference: np.ndarray, sample_rate: int) -> float:
    try:
        from pesq import pesq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OptionalMetricUnavailable("PESQ requires the optional package 'pesq'. Install it with: pip install pesq") from exc

    if sample_rate == 8000:
        mode = "nb"
    elif sample_rate == 16000:
        mode = "wb"
    else:
        raise ValueError(f"PESQ supports 8000 Hz or 16000 Hz audio, got {sample_rate} Hz.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(pesq(sample_rate, reference.astype(np.float32), estimate.astype(np.float32), mode))


def stoi_score(estimate: np.ndarray, reference: np.ndarray, sample_rate: int) -> float:
    try:
        from pystoi import stoi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OptionalMetricUnavailable("STOI requires the optional package 'pystoi'. Install it with: pip install pystoi") from exc
    return float(stoi(reference.astype(np.float32), estimate.astype(np.float32), sample_rate, extended=False))


def perceptual_metrics(
    estimate: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    prefix: str,
    warn_once: set[str] | None = None,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for metric_name, scorer in [("pesq", pesq_score), ("stoi", stoi_score)]:
        key = f"{prefix}_{metric_name}"
        try:
            metrics[key] = scorer(estimate, reference, sample_rate)
        except OptionalMetricUnavailable as exc:
            if warn_once is None or metric_name not in warn_once:
                print(f"Skipping {metric_name.upper()}: {exc}")
                if warn_once is not None:
                    warn_once.add(metric_name)
        except Exception as exc:
            metrics[key] = float("nan")
            print(f"{metric_name.upper()} failed for {prefix}: {exc}")
    return metrics


class OptionalMetricUnavailable(RuntimeError):
    pass


def optional_metric_status() -> dict[str, bool]:
    return {
        "pesq": find_spec("pesq") is not None,
        "pystoi": find_spec("pystoi") is not None,
    }
