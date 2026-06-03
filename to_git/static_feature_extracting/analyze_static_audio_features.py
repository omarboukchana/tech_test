#!/usr/bin/env python3
"""
Extract static per-segment audio features and summarize them by class.

Each datapoint is one annotated segment:
  start_time<tab>end_time<tab>class

Outputs:
  - static_audio_features/per_datapoint_static_features.csv
  - static_audio_features/class_static_feature_summary.csv
  - static_audio_features/class_static_feature_summary.md
  - static_audio_features/*.png diagnostic plots
"""
from __future__ import annotations

import argparse
import inspect
import math
from pathlib import Path

import librosa
import librosa.feature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aiff", ".aif")
EPS = 1e-12
PRE_EMPHASIS_COEFF = 0.97
FRAME_SECONDS = 0.025
HOP_SECONDS = 0.010
N_MFCC = 13
N_MELS = 40
N_CONTRAST_BANDS = 6


def find_pairs(audio_dir: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for ann_path in sorted(audio_dir.rglob("*.txt")):
        audio_path = None
        for ext in AUDIO_EXTS:
            candidate = ann_path.with_suffix(ext)
            if candidate.exists():
                audio_path = candidate
                break
        if audio_path is not None:
            pairs.append((audio_path, ann_path))
    if not pairs:
        raise FileNotFoundError(f"No annotation/audio pairs found in {audio_dir.resolve()}")
    return pairs


def read_annotations(audio_path: Path, ann_path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with ann_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 3:
                continue
            try:
                start = float(parts[0])
                end = float(parts[1])
            except ValueError:
                continue
            label = parts[2].strip()
            if end <= start:
                continue
            rows.append(
                {
                    "audio_id": audio_path.stem,
                    "audio_path": str(audio_path),
                    "annotation_path": str(ann_path),
                    "annotation_line": line_no,
                    "start_time_s": start,
                    "end_time_s": end,
                    "label": label,
                    "duration_s": end - start,
                }
            )
    return rows


def safe_scalar(value: np.ndarray | float) -> float:
    value = float(np.asarray(value).squeeze())
    return value if math.isfinite(value) else np.nan


def dominant_frequency(y: np.ndarray, sr: int) -> float:
    if len(y) < 2 or np.max(np.abs(y)) <= EPS:
        return np.nan
    windowed = y * np.hanning(len(y))
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(windowed), d=1.0 / sr)
    if len(spectrum) <= 1:
        return np.nan
    spectrum[0] = 0.0
    peak_idx = int(np.argmax(spectrum))
    if spectrum[peak_idx] <= EPS:
        return np.nan
    return float(freqs[peak_idx])


def spectral_entropy(y: np.ndarray) -> float:
    if len(y) < 2 or np.max(np.abs(y)) <= EPS:
        return np.nan
    power = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    total = float(power.sum())
    if total <= EPS:
        return np.nan
    p = power / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)) / np.log2(len(power)))


def pre_emphasis(signal: np.ndarray, coeff: float = PRE_EMPHASIS_COEFF) -> np.ndarray:
    if len(signal) == 0:
        return signal
    return np.append(signal[0], signal[1:] - coeff * signal[:-1]).astype(np.float32)


def frame_params(sr: int) -> tuple[int, int]:
    n_fft = max(16, int(round(FRAME_SECONDS * sr)))
    hop_length = max(1, int(round(HOP_SECONDS * sr)))
    return n_fft, hop_length


def pad_for_frames(y: np.ndarray, n_fft: int) -> np.ndarray:
    if len(y) >= n_fft:
        return y
    return np.pad(y, (0, n_fft - len(y)))


def stat_pair(prefix: str, values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {f"{prefix}_mean": np.nan, f"{prefix}_std": np.nan}
    return {f"{prefix}_mean": float(np.nanmean(values)), f"{prefix}_std": float(np.nanstd(values))}


def delta_width(frame_count: int) -> int | None:
    if frame_count < 3:
        return None
    return min(9, frame_count if frame_count % 2 == 1 else frame_count - 1)


def extract_mfcc_features(y: np.ndarray, sr: int, n_fft: int, hop_length: int) -> dict[str, float]:
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=n_fft,
        hop_length=hop_length,
        window="hamming",
    )
    mfcc = mfcc - (np.mean(mfcc, axis=1, keepdims=True) + 1e-8)
    width = delta_width(mfcc.shape[1])
    if width is None:
        mfcc_delta = np.zeros_like(mfcc)
        mfcc_dd = np.zeros_like(mfcc)
    else:
        mfcc_delta = librosa.feature.delta(mfcc, width=width, mode="nearest")
        mfcc_dd = librosa.feature.delta(mfcc, order=2, width=width, mode="nearest")

    features: dict[str, float] = {}
    for i in range(N_MFCC):
        features |= stat_pair(f"mfcc_{i}", mfcc[i])
        features |= stat_pair(f"mfcc_d_{i}", mfcc_delta[i])
        features |= stat_pair(f"mfcc_dd_{i}", mfcc_dd[i])
    return features


def extract_mel_features(y: np.ndarray, sr: int, n_fft: int, hop_length: int) -> dict[str, float]:
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        window="hamming",
        n_mels=N_MELS,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    features: dict[str, float] = {}
    for i in range(N_MELS):
        features |= stat_pair(f"mel_{i}", mel_db[i])
    return features


def extract_spectral_flux(y: np.ndarray, n_fft: int, hop_length: int) -> dict[str, float]:
    stft = np.abs(librosa.stft(y=y, n_fft=n_fft, hop_length=hop_length, window="hamming"))
    if stft.shape[1] < 2:
        flux = np.array([0.0])
    else:
        flux = np.sqrt(np.sum(np.diff(stft, axis=1) ** 2, axis=0))
    return stat_pair("spectral_flux", flux)


def extract_spectral_contrast(y: np.ndarray, sr: int, n_fft: int, hop_length: int) -> dict[str, float]:
    contrast = librosa.feature.spectral_contrast(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_bands=N_CONTRAST_BANDS,
    )
    features: dict[str, float] = {}
    for i in range(N_CONTRAST_BANDS + 1):
        features |= stat_pair(f"spectral_contrast_{i}", contrast[i])
    return features


def extract_f0_features(y: np.ndarray, sr: int, hop_length: int) -> dict[str, float]:
    f0 = librosa.yin(y, fmin=50, fmax=min(2000, sr / 2 - 1), sr=sr, hop_length=hop_length)
    voiced_mask = np.isfinite(f0) & (f0 > 0) & (f0 < min(2000, sr / 2 - 1))
    voiced = f0[voiced_mask]
    return {
        "f0_mean": float(np.mean(voiced)) if len(voiced) else 0.0,
        "f0_std": float(np.std(voiced)) if len(voiced) else 0.0,
        "voiced_ratio": float(np.mean(voiced_mask)) if len(f0) else 0.0,
    }


def extract_rms_temporal(y: np.ndarray, n_fft: int, hop_length: int) -> dict[str, float]:
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    return {
        "rms_frame_std": float(np.std(rms)) if len(rms) else np.nan,
        "rms_frame_min": float(np.min(rms)) if len(rms) else np.nan,
        "rms_frame_max": float(np.max(rms)) if len(rms) else np.nan,
    }


def extract_features(y: np.ndarray, sr: int, prefix: dict[str, object]) -> dict[str, object]:
    y = np.asarray(y, dtype=np.float32)
    y = pre_emphasis(y)
    nonzero = y[np.abs(y) > EPS]

    peak_abs = float(np.max(np.abs(y))) if len(y) else np.nan
    n_fft, hop_length = frame_params(sr)
    y_framed = pad_for_frames(y, n_fft)
    rms = safe_scalar(librosa.feature.rms(y=y_framed, frame_length=n_fft, hop_length=hop_length).mean()) if len(y) else np.nan
    mean_abs = float(np.mean(np.abs(y))) if len(y) else np.nan
    std = float(np.std(y)) if len(y) else np.nan
    crest_factor = peak_abs / (rms + EPS) if math.isfinite(peak_abs) and math.isfinite(rms) else np.nan

    features = {
        **prefix,
        "sample_count": int(len(y)),
        "amplitude_peak_abs": peak_abs,
        "amplitude_peak_to_peak": float(np.ptp(y)) if len(y) else np.nan,
        "amplitude_mean_abs": mean_abs,
        "amplitude_rms": rms,
        "amplitude_std": std,
        "amplitude_median_abs": float(np.median(np.abs(y))) if len(y) else np.nan,
        "amplitude_dynamic_range_db": 20.0 * np.log10((peak_abs + EPS) / (float(np.median(np.abs(nonzero))) + EPS)) if len(nonzero) else np.nan,
        "energy_sum": float(np.sum(y**2)) if len(y) else np.nan,
        "energy_per_second": float(np.sum(y**2) / max(float(prefix["duration_s"]), EPS)) if len(y) else np.nan,
        "crest_factor": crest_factor,
        "zero_crossing_rate": safe_scalar(librosa.feature.zero_crossing_rate(y_framed, frame_length=n_fft, hop_length=hop_length).mean()) if len(y) else np.nan,
        "dominant_frequency_hz": dominant_frequency(y, sr),
        "spectral_centroid_hz": safe_scalar(librosa.feature.spectral_centroid(y=y_framed, sr=sr, n_fft=n_fft, hop_length=hop_length, window="hamming").mean()),
        "spectral_bandwidth_hz": safe_scalar(librosa.feature.spectral_bandwidth(y=y_framed, sr=sr, n_fft=n_fft, hop_length=hop_length, window="hamming").mean()),
        "spectral_rolloff_85_hz": safe_scalar(librosa.feature.spectral_rolloff(y=y_framed, sr=sr, n_fft=n_fft, hop_length=hop_length, roll_percent=0.85, window="hamming").mean()),
        "spectral_rolloff_95_hz": safe_scalar(librosa.feature.spectral_rolloff(y=y_framed, sr=sr, n_fft=n_fft, hop_length=hop_length, roll_percent=0.95, window="hamming").mean()),
        "spectral_flatness": safe_scalar(librosa.feature.spectral_flatness(y=y_framed, n_fft=n_fft, hop_length=hop_length, window="hamming").mean()),
        "spectral_entropy": spectral_entropy(y),
    }
    features |= extract_mfcc_features(y_framed, sr, n_fft, hop_length)
    features |= extract_mel_features(y_framed, sr, n_fft, hop_length)
    features |= extract_spectral_flux(y_framed, n_fft, hop_length)
    features |= extract_spectral_contrast(y_framed, sr, n_fft, hop_length)
    features |= extract_f0_features(y_framed, sr, hop_length)
    features |= extract_rms_temporal(y_framed, n_fft, hop_length)
    return features


def summarize_by_class(features_df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [
        c
        for c in features_df.columns
        if c
        not in {
            "audio_id",
            "audio_path",
            "annotation_path",
            "annotation_line",
            "label",
            "start_time_s",
            "end_time_s",
        }
    ]
    grouped = features_df.groupby("label", dropna=False)[feature_cols]
    summary = grouped.agg(["count", "mean", "std", "median", "min", "max"])
    summary.columns = [f"{feature}_{stat}" for feature, stat in summary.columns]
    return summary.reset_index()


def write_markdown_summary(summary: pd.DataFrame, out_path: Path) -> None:
    compact_cols = [
        "label",
        "duration_s_count",
        "duration_s_mean",
        "duration_s_median",
        "amplitude_rms_mean",
        "amplitude_peak_abs_mean",
        "dominant_frequency_hz_mean",
        "spectral_centroid_hz_mean",
        "spectral_bandwidth_hz_mean",
        "zero_crossing_rate_mean",
    ]
    compact = summary[[c for c in compact_cols if c in summary.columns]].copy()
    numeric_cols = compact.select_dtypes(include=[np.number]).columns
    compact[numeric_cols] = compact[numeric_cols].round(4)
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write("# Static Audio Feature Summary by Class\n\n")
        handle.write("One row is one annotated audio segment. Amplitude features use the loaded waveform scale from librosa.\n\n")
        handle.write(compact.to_markdown(index=False))
        handle.write("\n")


def plot_feature_distributions(features_df: pd.DataFrame, out_dir: Path) -> None:
    plot_features = [
        "duration_s",
        "amplitude_rms",
        "amplitude_peak_abs",
        "dominant_frequency_hz",
        "spectral_centroid_hz",
        "spectral_bandwidth_hz",
        "zero_crossing_rate",
    ]
    labels = sorted(features_df["label"].dropna().unique())
    for feature in plot_features:
        if feature not in features_df.columns:
            continue
        plt.figure(figsize=(10, 5))
        data = [features_df.loc[features_df["label"] == label, feature].dropna().values for label in labels]
        if not any(len(values) for values in data):
            plt.close()
            continue
        boxplot_kwargs = {"tick_labels": labels} if "tick_labels" in inspect.signature(plt.boxplot).parameters else {"labels": labels}
        plt.boxplot(data, showfliers=False, **boxplot_kwargs)
        plt.title(f"{feature} by class")
        plt.xlabel("Class")
        plt.ylabel(feature)
        plt.tight_layout()
        plt.savefig(out_dir / f"{feature}_by_class.png", dpi=150)
        plt.close()

    plt.figure(figsize=(8, 6))
    for label in labels:
        subset = features_df[features_df["label"] == label]
        plt.scatter(
            subset["duration_s"],
            subset["spectral_centroid_hz"],
            s=18,
            alpha=0.65,
            label=label,
        )
    plt.xlabel("duration_s")
    plt.ylabel("spectral_centroid_hz")
    plt.title("Duration vs spectral centroid")
    plt.legend(title="Class", markerscale=1.4)
    plt.tight_layout()
    plt.savefig(out_dir / "duration_vs_spectral_centroid_by_class.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract static audio features for annotated datapoints by class.")
    parser.add_argument("--audio-dir", type=Path, default=Path("OneDrive_1_5-21-2026"), help="Directory containing .wav and .txt annotation files.")
    parser.add_argument("--out-dir", type=Path, default=Path("analysis_outputs/static_audio_features"), help="Output directory.")
    parser.add_argument("--sr", type=int, default=22050, help="Sample rate used for loading audio.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pairs = find_pairs(args.audio_dir)

    rows: list[dict[str, object]] = []
    for audio_path, ann_path in pairs:
        annotations = read_annotations(audio_path, ann_path)
        y_full, sr = librosa.load(audio_path, sr=args.sr, mono=True)
        for annotation in annotations:
            start = int(round(float(annotation["start_time_s"]) * sr))
            end = int(round(float(annotation["end_time_s"]) * sr))
            segment = y_full[max(0, start) : min(len(y_full), end)]
            if len(segment) == 0:
                continue
            rows.append(extract_features(segment, sr, annotation))

    if not rows:
        raise RuntimeError("No valid annotated segments were extracted.")

    features_df = pd.DataFrame(rows).sort_values(["label", "audio_id", "start_time_s"]).reset_index(drop=True)
    summary = summarize_by_class(features_df)

    per_datapoint_path = args.out_dir / "per_datapoint_static_features.csv"
    summary_path = args.out_dir / "class_static_feature_summary.csv"
    markdown_path = args.out_dir / "class_static_feature_summary.md"
    features_df.to_csv(per_datapoint_path, index=False)
    summary.to_csv(summary_path, index=False)
    write_markdown_summary(summary, markdown_path)
    plot_feature_distributions(features_df, args.out_dir)

    print(f"Extracted {len(features_df)} datapoints from {len(pairs)} audio file(s).")
    print(f"Classes: {', '.join(map(str, sorted(features_df['label'].unique())))}")
    print(f"Wrote: {per_datapoint_path}")
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {markdown_path}")
    print(f"Wrote plots to: {args.out_dir}")


if __name__ == "__main__":
    main()
