from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from scipy import signal
from tqdm import tqdm

from .preprocess import PreprocessConfig, build_context, log_power_spectrum_with_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare TMSV features and manifests for the AVDCNN MVP.")
    parser.add_argument("--data-root", default="Data", help="Root containing TMSV speaker folders or zip extracts.")
    parser.add_argument("--output-dir", default="generated", help="Directory for features and manifests.")
    parser.add_argument("--speakers", nargs="*", default=["SP01"], help="Speaker IDs to process, e.g. SP01 SP02.")
    parser.add_argument("--limit", type=int, help="Optional max utterances per speaker for quick smoke runs.")
    parser.add_argument("--snr-db", type=float, nargs="+", default=[0.0], help="SNR value(s) used to create noisy speech, e.g. --snr-db 5 0 -5.")
    parser.add_argument("--noise-dir", help="Optional directory of external noise audio files. If omitted, white noise is used.")
    parser.add_argument("--noise-file", help="Optional single external noise audio file. Takes precedence over --noise-dir.")
    parser.add_argument("--noise-type", help="Optional noise type prefix to select from --noise-dir, e.g. Babble or AirConditioner.")
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--mouth-crop", choices=["auto", "fixed"], default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    config = PreprocessConfig()
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    feature_dir = output_dir / "features"
    manifest_dir = output_dir / "manifests"
    feature_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    cropper = MouthCropper(config, args.mouth_crop)
    noise_files = resolve_noise_files(args.noise_file, args.noise_dir, args.noise_type)
    if args.noise_file:
        print(f"noise_files=1 source={args.noise_file}")
    elif args.noise_dir:
        noise_type_msg = f" noise_type={args.noise_type}" if args.noise_type else ""
        print(f"noise_files={len(noise_files)} source={args.noise_dir}{noise_type_msg}")

    records: list[dict[str, str]] = []
    for speaker in args.speakers:
        speaker_dir = find_speaker_dir(data_root, speaker)
        pairs = list_media_pairs(speaker_dir)
        if args.limit is not None:
            pairs = pairs[: args.limit]
        for utterance_id, wav_path, video_path in tqdm(pairs, desc=f"prepare {speaker}"):
            for snr_db in args.snr_db:
                noise_path = choose_noise_file(noise_files, rng)
                record = prepare_pair(
                    speaker=speaker,
                    utterance_id=utterance_id,
                    wav_path=wav_path,
                    video_path=video_path,
                    feature_dir=feature_dir,
                    config=config,
                    cropper=cropper,
                    snr_db=snr_db,
                    noise_path=noise_path,
                    rng=rng,
                    overwrite=args.overwrite,
                )
                records.append(record)

    if not records:
        raise RuntimeError("No utterances were prepared. Check --data-root and --speakers.")

    train, valid, test = split_records(records, args.valid_ratio, args.test_ratio, rng)
    write_jsonl(manifest_dir / "train.jsonl", train)
    write_jsonl(manifest_dir / "valid.jsonl", valid)
    write_jsonl(manifest_dir / "test.jsonl", test)
    print(f"prepared={len(records)} train={len(train)} valid={len(valid)} test={len(test)}")
    print(f"manifests={manifest_dir}")


def find_speaker_dir(data_root: Path, speaker: str) -> Path:
    direct = data_root / speaker
    if direct.is_dir():
        return direct
    matches = sorted(path for path in data_root.rglob(speaker) if path.is_dir())
    if not matches:
        raise FileNotFoundError(f"Could not find speaker directory {speaker!r} under {data_root}")
    return matches[0]


def list_media_pairs(speaker_dir: Path) -> list[tuple[str, Path, Path]]:
    audio_dir = speaker_dir / "audio"
    video_dir = speaker_dir / "video"
    pairs: list[tuple[str, Path, Path]] = []
    for wav_path in sorted(audio_dir.glob("*.wav")):
        utterance_id = wav_path.stem
        video_path = video_dir / f"{utterance_id}.mp4"
        if video_path.exists():
            pairs.append((utterance_id, wav_path, video_path))
    return pairs


def prepare_pair(
    speaker: str,
    utterance_id: str,
    wav_path: Path,
    video_path: Path,
    feature_dir: Path,
    config: PreprocessConfig,
    cropper: "MouthCropper",
    snr_db: float,
    noise_path: Path | None,
    rng: np.random.Generator,
    overwrite: bool,
) -> dict[str, str]:
    noise_id = sanitize_name(noise_path.stem) if noise_path else "white"
    prefix = feature_dir / f"{utterance_id}_{noise_id}_snr{snr_db:g}"
    noisy_audio_path = prefix.with_name(f"{prefix.name}_noisy_audio.npy")
    clean_audio_path = prefix.with_name(f"{prefix.name}_clean_audio.npy")
    visual_path = prefix.with_name(f"{prefix.name}_visual.npy")
    visual_target_path = prefix.with_name(f"{prefix.name}_visual_target.npy")
    noisy_phase_path = prefix.with_name(f"{prefix.name}_noisy_phase.npy")
    noisy_mean_path = prefix.with_name(f"{prefix.name}_noisy_log_mean.npy")
    noisy_std_path = prefix.with_name(f"{prefix.name}_noisy_log_std.npy")
    clean_mean_path = prefix.with_name(f"{prefix.name}_clean_log_mean.npy")
    clean_std_path = prefix.with_name(f"{prefix.name}_clean_log_std.npy")
    noisy_wav_path = prefix.with_name(f"{prefix.name}_noisy.wav")
    clean_wav_path = prefix.with_name(f"{prefix.name}_clean.wav")

    expected_paths = [
        noisy_audio_path,
        clean_audio_path,
        visual_path,
        visual_target_path,
        noisy_phase_path,
        noisy_mean_path,
        noisy_std_path,
        clean_mean_path,
        clean_std_path,
        noisy_wav_path,
        clean_wav_path,
    ]
    if overwrite or not all(path.exists() for path in expected_paths):
        waveform, sample_rate = sf.read(wav_path, dtype="float32", always_2d=False)
        waveform = ensure_mono(waveform)
        if sample_rate != config.sample_rate:
            raise ValueError(f"{wav_path} has sample rate {sample_rate}, expected {config.sample_rate}")

        noisy_waveform = mix_noise(waveform, snr_db, rng, noise_path, config.sample_rate)
        _, _, clean_mean, clean_std, clean_log_power = log_power_spectrum_with_stats(waveform, config)
        noisy_log, noisy_phase, noisy_mean, noisy_std, _ = log_power_spectrum_with_stats(noisy_waveform, config)

        mouth_frames = load_mouth_frames(video_path, cropper)
        frame_count = min(len(clean_log_power), len(noisy_log), len(mouth_frames))
        if frame_count == 0:
            raise ValueError(f"No aligned frames for {utterance_id}")

        clean_target = ((clean_log_power[:frame_count] - noisy_mean) / (noisy_std + config.eps)).astype("float32")
        noisy_context = build_context(noisy_log[:frame_count], config.context_frames).astype("float32")
        visual_base = mouth_frames[:frame_count].astype("float32")
        visual_context = build_context(visual_base, config.context_frames).astype("float32")
        visual_target = visual_base.reshape(frame_count, -1).astype("float32")

        np.save(noisy_audio_path, noisy_context)
        np.save(clean_audio_path, clean_target)
        np.save(visual_path, visual_context)
        np.save(visual_target_path, visual_target)
        np.save(noisy_phase_path, noisy_phase[:frame_count].astype("float32"))
        np.save(noisy_mean_path, noisy_mean.astype("float32"))
        np.save(noisy_std_path, noisy_std.astype("float32"))
        np.save(clean_mean_path, clean_mean.astype("float32"))
        np.save(clean_std_path, clean_std.astype("float32"))
        sf.write(noisy_wav_path, noisy_waveform, config.sample_rate)
        sf.write(clean_wav_path, waveform, config.sample_rate)

    return {
        "speaker": speaker,
        "utterance_id": utterance_id,
        "noisy_audio": str(noisy_audio_path.resolve()),
        "clean_audio": str(clean_audio_path.resolve()),
        "visual": str(visual_path.resolve()),
        "visual_target": str(visual_target_path.resolve()),
        "noisy_phase": str(noisy_phase_path.resolve()),
        "noisy_log_mean": str(noisy_mean_path.resolve()),
        "noisy_log_std": str(noisy_std_path.resolve()),
        "clean_log_mean": str(clean_mean_path.resolve()),
        "clean_log_std": str(clean_std_path.resolve()),
        "noise_type": noise_id,
        "noise_path": str(noise_path.resolve()) if noise_path else "",
        "snr_db": snr_db,
        "audio_target_norm": "clean_log_power_normalized_by_noisy_stats",
        "noisy_wav": str(noisy_wav_path.resolve()),
        "clean_wav": str(clean_wav_path.resolve()),
    }


def ensure_mono(waveform: np.ndarray) -> np.ndarray:
    if waveform.ndim == 1:
        return waveform
    return waveform.mean(axis=1)


def find_noise_files(noise_dir: Path) -> list[Path]:
    if not noise_dir.exists():
        raise FileNotFoundError(f"Noise directory does not exist: {noise_dir}")
    extensions = {".wav", ".flac", ".ogg", ".mp3"}
    files = sorted(path for path in noise_dir.rglob("*") if path.is_file() and path.suffix.lower() in extensions)
    if not files:
        raise FileNotFoundError(f"No noise audio files found under {noise_dir}. Expected one of: {sorted(extensions)}")
    return files


def resolve_noise_files(noise_file: str | None, noise_dir: str | None, noise_type: str | None) -> list[Path]:
    if noise_file:
        path = Path(noise_file)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Noise file does not exist: {path}")
        return [path]
    if noise_dir:
        files = find_noise_files(Path(noise_dir))
        if noise_type:
            selected_type = noise_type.strip().lower()
            files = [path for path in files if noise_type_from_path(path).lower() == selected_type]
            if not files:
                raise FileNotFoundError(f"No noise files of type {noise_type!r} found under {noise_dir}.")
        return files
    return []


def noise_type_from_path(path: Path) -> str:
    stem = path.stem
    head, separator, tail = stem.rpartition("_")
    if separator and tail.isdigit():
        return head
    return stem


def choose_noise_file(noise_files: list[Path], rng: np.random.Generator) -> Path | None:
    if not noise_files:
        return None
    return noise_files[int(rng.integers(0, len(noise_files)))]


def mix_noise(
    waveform: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    noise_path: Path | None,
    sample_rate: int,
) -> np.ndarray:
    if noise_path is None:
        return mix_white_noise(waveform, snr_db, rng)
    noise, noise_sample_rate = sf.read(noise_path, dtype="float32", always_2d=False)
    noise = ensure_mono(noise)
    if noise_sample_rate != sample_rate:
        noise = resample_audio(noise, noise_sample_rate, sample_rate)
    noise = fit_noise_length(noise, len(waveform), rng)
    return mix_with_snr(waveform, noise, snr_db)


def mix_white_noise(waveform: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(len(waveform)).astype("float32")
    return mix_with_snr(waveform, noise, snr_db)


def mix_with_snr(waveform: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    signal_power = np.mean(waveform**2) + 1.0e-12
    noise_power = np.mean(noise**2) + 1.0e-12
    target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise * np.sqrt(target_noise_power / noise_power)
    return (waveform + scaled_noise).astype("float32")


def fit_noise_length(noise: np.ndarray, target_length: int, rng: np.random.Generator) -> np.ndarray:
    if len(noise) == 0:
        raise ValueError("Noise waveform is empty.")
    if len(noise) >= target_length:
        start = int(rng.integers(0, len(noise) - target_length + 1))
        return noise[start : start + target_length].astype("float32")
    repeats = int(np.ceil(target_length / len(noise)))
    return np.tile(noise, repeats)[:target_length].astype("float32")


def resample_audio(waveform: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    gcd = np.gcd(source_rate, target_rate)
    up = target_rate // gcd
    down = source_rate // gcd
    return signal.resample_poly(waveform, up, down).astype("float32")


def sanitize_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)[:80]


class MouthCropper:
    def __init__(self, config: PreprocessConfig, mode: str = "auto") -> None:
        self.config = config
        self.face_mesh = None
        self.face_cascade = None
        self.last_face_box: tuple[int, int, int, int] | None = None
        self.frame_index = 0
        self.face_detect_interval = 12
        self.method = "fixed"
        if mode == "auto":
            try:
                import mediapipe as mp  # type: ignore[import-not-found]

                self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self.method = "mediapipe"
            except Exception as exc:
                print(f"MediaPipe mouth crop unavailable ({exc}); falling back to fixed crop.")
                self.face_mesh = None
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(str(cascade_path))
            if not cascade.empty():
                self.face_cascade = cascade
                if self.method == "fixed":
                    self.method = "opencv_haar"

    def crop(self, frame_bgr: np.ndarray) -> np.ndarray:
        self.frame_index += 1
        if self.face_mesh is not None:
            crop = self._crop_with_face_mesh(frame_bgr)
            if crop is not None:
                return crop
        if self.face_cascade is not None:
            crop = self._crop_with_opencv_face(frame_bgr)
            if crop is not None:
                return crop
        return crop_lower_face(frame_bgr, self.config)

    def _crop_with_face_mesh(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        height, width = frame_bgr.shape[:2]
        mouth_indices = [0, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415]
        points = result.multi_face_landmarks[0].landmark
        xs = np.array([points[index].x * width for index in mouth_indices])
        ys = np.array([points[index].y * height for index in mouth_indices])
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        pad_x = int((x1 - x0) * 0.35)
        pad_y = int((y1 - y0) * 0.55)
        x0 = max(0, x0 - pad_x)
        x1 = min(width, x1 + pad_x)
        y0 = max(0, y0 - pad_y)
        y1 = min(height, y1 + pad_y)
        if x1 <= x0 or y1 <= y0:
            return None
        return resize_mouth_crop(frame_bgr[y0:y1, x0:x1], self.config)

    def _crop_with_opencv_face(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        if self.face_cascade is None:
            return None
        height, width = frame_bgr.shape[:2]
        should_detect = self.last_face_box is None or self.frame_index % self.face_detect_interval == 1
        if should_detect:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            scale = min(1.0, 640.0 / width)
            if scale < 1.0:
                gray_for_detection = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            else:
                gray_for_detection = gray
            detect_height, detect_width = gray_for_detection.shape[:2]
            min_size = (max(40, detect_width // 8), max(40, detect_height // 8))
            faces = self.face_cascade.detectMultiScale(gray_for_detection, scaleFactor=1.1, minNeighbors=5, minSize=min_size)
            if len(faces):
                x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
                if scale < 1.0:
                    inv_scale = 1.0 / scale
                    x, y, w, h = int(x * inv_scale), int(y * inv_scale), int(w * inv_scale), int(h * inv_scale)
                self.last_face_box = (int(x), int(y), int(w), int(h))

        if self.last_face_box is not None:
            x, y, w, h = self.last_face_box
        else:
            return None

        # The TMSV videos are frontal face recordings. Crop the lower-middle face
        # relative to the detected face box so the fallback captures lips instead
        # of the eyes/nose when MediaPipe is unavailable.
        x0 = int(x + w * 0.24)
        x1 = int(x + w * 0.78)
        y0 = int(y + h * 0.58)
        y1 = int(y + h * 0.90)
        x0 = max(0, min(width - 1, x0))
        x1 = max(x0 + 1, min(width, x1))
        y0 = max(0, min(height - 1, y0))
        y1 = max(y0 + 1, min(height, y1))
        return resize_mouth_crop(frame_bgr[y0:y1, x0:x1], self.config)


def load_mouth_frames(video_path: Path, cropper: MouthCropper) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    crops: list[np.ndarray] = []
    ok, frame = capture.read()
    while ok:
        crops.append(cropper.crop(frame))
        ok, frame = capture.read()
    capture.release()

    if not crops:
        raise ValueError(f"No frames decoded from {video_path}")
    return np.stack(crops, axis=0)


def crop_lower_face(frame_bgr: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    height, width = frame_bgr.shape[:2]
    x0 = int(width * 0.24)
    x1 = int(width * 0.78)
    y0 = int(height * 0.58)
    y1 = int(height * 0.90)
    crop = frame_bgr[y0:y1, x0:x1]
    return resize_mouth_crop(crop, config)


def resize_mouth_crop(crop: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    resized = cv2.resize(crop, (config.mouth_width, config.mouth_height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb.astype("float32") / 255.0


def split_records(
    records: list[dict[str, str]],
    valid_ratio: float,
    test_ratio: float,
    rng: np.random.Generator,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    order = rng.permutation(len(records))
    shuffled = [records[int(index)] for index in order]
    test_count = int(round(len(shuffled) * test_ratio))
    valid_count = int(round(len(shuffled) * valid_ratio))
    test = shuffled[:test_count]
    valid = shuffled[test_count : test_count + valid_count]
    train = shuffled[test_count + valid_count :]
    if not train and shuffled:
        train, valid = shuffled[:1], shuffled[1:]
    return train, valid, test


def write_jsonl(path: Path, records: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
