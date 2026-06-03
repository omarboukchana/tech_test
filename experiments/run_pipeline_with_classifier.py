#!/usr/bin/env python3
"""
Run the CRNN segmenter and a static-feature classifier on reserved test intervals.
Loads the CRNN checkpoint at `segmentation/crnn_segmenter.pt` and a classifier
joblib saved by `train_classifier_smote_on_splits.py` (or other classifier), then
writes `pipeline_results.csv` into the experiment folder.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import librosa

import crnn_train
from crnn_train import CRNN
from typing import List, Tuple


def load_classifier_for_prediction(artifact_path: Path):
    art = joblib.load(artifact_path)
    model = art.get("model")
    feature_columns = art.get("feature_columns")

    # If the model is an imblearn Pipeline including a sampler, drop the sampler for prediction
    try:
        named = getattr(model, "named_steps", None)
        if named and "borderline_smote" in named:
            # Rebuild a pipeline without the sampler step
            steps = []
            for name, step in named.items():
                if name == "borderline_smote":
                    continue
                steps.append((name, step))
            from sklearn.pipeline import Pipeline

            pred_pipeline = Pipeline(steps)
            # fit is not required; the model step already fitted in-place
            return pred_pipeline, feature_columns
    except Exception:
        pass

    return model, feature_columns


def _smooth_probs_ma(probs: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return probs
    w = np.ones(window, dtype=float) / float(window)
    return np.convolve(probs, w, mode="same")


def _hysteresis_events(probs: np.ndarray, start_th: float, end_th: float, hop: int, sr: int, t0: float) -> List[Tuple[float, float, float]]:
    events: List[Tuple[float, float, float]] = []
    n = len(probs)
    state = 0
    start_idx = 0
    i = 0
    while i < n:
        p = float(probs[i])
        if state == 0:
            if p >= start_th:
                start_idx = i
                state = 1
        else:
            if p < end_th:
                end_idx = i - 1
                s = start_idx * hop / sr + t0
                e = (end_idx + 1) * hop / sr + t0
                mean_prob = float(probs[start_idx : end_idx + 1].mean())
                events.append((s, e, mean_prob))
                state = 0
        i += 1
    if state == 1:
        end_idx = n - 1
        s = start_idx * hop / sr + t0
        e = (end_idx + 1) * hop / sr + t0
        mean_prob = float(probs[start_idx : end_idx + 1].mean())
        events.append((s, e, mean_prob))
    return events


def _merge_events(events: List[Tuple[float, float, float]], merge_gap_s: float) -> List[Tuple[float, float, float]]:
    if not events or merge_gap_s <= 0:
        return events
    merged: List[Tuple[float, float, float]] = []
    cur_s, cur_e, cur_p = events[0]
    for s, e, p in events[1:]:
        if s - cur_e <= merge_gap_s:
            # merge
            total_dur = (cur_e - cur_s) + (e - s)
            if total_dur > 0:
                # weighted mean by duration
                cur_p = (cur_p * (cur_e - cur_s) + p * (e - s)) / total_dur
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e, cur_p))
            cur_s, cur_e, cur_p = s, e, p
    merged.append((cur_s, cur_e, cur_p))
    return merged


def _postprocess_probs_to_events(probs: np.ndarray, hop: int, sr: int, t0: float, *, start_th: float, end_th: float, smooth_window: int = 1, min_duration_s: float = 0.0, merge_gap_s: float = 0.0) -> List[Tuple[float, float, float]]:
    # smoothing (moving average)
    if smooth_window and smooth_window > 1:
        probs_proc = _smooth_probs_ma(probs, smooth_window)
    else:
        probs_proc = probs

    events = _hysteresis_events(probs_proc, start_th, end_th, hop, sr, t0)

    # filter by min duration
    if min_duration_s and min_duration_s > 0:
        events = [(s, e, p) for (s, e, p) in events if (e - s) >= float(min_duration_s)]

    # merge close events
    if merge_gap_s and merge_gap_s > 0:
        events = _merge_events(events, float(merge_gap_s))

    return events


def run(exp_dir: Path, classifier_artifact: Path, ckpt_path: Path, perdatapoint_csv: Path, audio_dir: Path, device: torch.device, threshold: float = 0.5, start_threshold: float | None = None, end_threshold: float | None = None, smooth_window: int = 1, min_duration: float = 0.0, merge_gap: float = 0.0):
    if start_threshold is None:
        start_threshold = threshold
    if end_threshold is None:
        end_threshold = threshold
    classifier, feature_cols = load_classifier_for_prediction(classifier_artifact)
    classifier, feature_cols = load_classifier_for_prediction(classifier_artifact)

    # load per_datapoint to map audio ids to paths
    df = pd.read_csv(perdatapoint_csv)
    if "audio_id" not in df.columns:
        df["audio_id"] = df["audio_path"].apply(lambda p: Path(p).stem)

    # load crnn
    ckpt = torch.load(str(ckpt_path), map_location=device)
    cfg = ckpt.get("cfg", crnn_train.CFG)
    model = CRNN(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    # load test intervals
    test_intervals = []
    ti_csv = exp_dir / "test_intervals.csv"
    if ti_csv.exists():
        ti_df = pd.read_csv(ti_csv)
        for _, r in ti_df.iterrows():
            test_intervals.append((str(r["audio_id"]), float(r["start_time"]), float(r["end_time"])))
    else:
        # fallback: use last fraction of each audio from perdatapoint
        for audio_id in sorted(df["audio_id"].unique()):
            # find audio length
            row = df.loc[df["audio_id"] == audio_id].iloc[0]
            audio_path = Path(row["audio_path"]) if Path(row["audio_path"]).is_absolute() else (audio_dir / Path(row["audio_path"]).name)
            dur = librosa.get_duration(filename=str(audio_path))
            test_intervals.append((audio_id, max(0.0, dur - 10.0), dur))

    results = []
    for audio_id, t0, t1 in test_intervals:
        row = df.loc[df["audio_id"] == audio_id].iloc[0]
        audio_path = Path(row["audio_path"]) if Path(row["audio_path"]).is_absolute() else (audio_dir / Path(row["audio_path"]).name)
        y_full, sr = librosa.load(str(audio_path), sr=cfg.get("sr", 16000), mono=True)
        start_sample = int(round(t0 * sr))
        end_sample = int(round(min(len(y_full), t1 * sr)))
        y_seg = y_full[start_sample:end_sample]
        if y_seg.size == 0:
            continue

        spec = crnn_train.extract_melspec(y_seg, sr, cfg)
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)
        x = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()

        hop = cfg.get("hop_length", 160)
        segs = _postprocess_probs_to_events(probs, hop, sr, t0, start_th=float(start_threshold), end_th=float(end_threshold), smooth_window=int(smooth_window), min_duration_s=float(min_duration), merge_gap_s=float(merge_gap))

        # classify each predicted segment
        from analyze_static_audio_features import extract_features

        for s, e, mean_prob in segs:
            start_sample_seg = int(round((s - t0) * sr))
            end_sample_seg = int(round((e - t0) * sr))
            y_piece = y_seg[start_sample_seg:end_sample_seg]
            prefix = {"audio_id": audio_id, "audio_path": str(audio_path), "annotation_path": "", "annotation_line": -1, "start_time_s": float(s), "end_time_s": float(e), "duration_s": float(e - s)}
            feat_dict = extract_features(y_piece, sr, prefix)
            feat_df = pd.DataFrame([feat_dict])
            if feature_cols is not None:
                for c in feature_cols:
                    if c not in feat_df.columns:
                        feat_df[c] = np.nan
                x_in = feat_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
            else:
                x_in = feat_df.select_dtypes(include=["number"]).replace([np.inf, -np.inf], np.nan).fillna(0)

            try:
                if hasattr(classifier, "predict_proba"):
                    probs_cls = classifier.predict_proba(x_in)
                    pred_label = classifier.predict(x_in)[0]
                    pred_score = float(np.max(probs_cls))
                else:
                    pred_label = classifier.predict(x_in)[0]
                    pred_score = 1.0
            except Exception:
                pred_label = ""
                pred_score = 0.0

            results.append({"audio_id": audio_id, "audio_path": str(audio_path), "pred_start": s, "pred_end": e, "mean_prob_frame": mean_prob, "pred_label": str(pred_label), "pred_score": pred_score})

    out_csv = exp_dir / "pipeline_results.csv"
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"Wrote pipeline results: {out_csv}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-dir", type=Path, required=True)
    p.add_argument("--classifier", type=Path, help="Path to classifier joblib; default is classification_borderline_smote/best_model.joblib")
    p.add_argument("--ckpt", type=Path, help="Path to CRNN checkpoint; default is segmentation/crnn_segmenter.pt")
    p.add_argument("--perdatapoint-csv", type=Path, default=Path("analysis_outputs/static_audio_features/per_datapoint_static_features.csv"))
    p.add_argument("--audio-dir", type=Path, default=Path("OneDrive_1_5-21-2026"))
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--start-threshold", type=float, default=None, help="Hysteresis start threshold (if omitted uses --threshold)")
    p.add_argument("--end-threshold", type=float, default=None, help="Hysteresis end threshold (if omitted uses --threshold)")
    p.add_argument("--smooth-window", type=int, default=1, help="Moving-average smoothing window (frames). 1=no smoothing")
    p.add_argument("--min-duration", type=float, default=0.0, help="Minimum event duration in seconds to keep predicted events")
    p.add_argument("--merge-gap", type=float, default=0.0, help="Merge predicted events separated by <= merge-gap seconds")
    p.add_argument("--no-gpu", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    exp_dir = args.exp_dir
    classifier_path = args.classifier or (exp_dir / "classification_borderline_smote" / "best_model.joblib")
    ckpt_path = args.ckpt or (exp_dir / "segmentation" / "crnn_segmenter.pt")
    device = torch.device("cpu") if args.no_gpu or not torch.cuda.is_available() else torch.device("cuda")
    run(
        exp_dir,
        classifier_path,
        ckpt_path,
        args.perdatapoint_csv,
        args.audio_dir,
        device,
        threshold=args.threshold,
        start_threshold=args.start_threshold,
        end_threshold=args.end_threshold,
        smooth_window=args.smooth_window,
        min_duration=args.min_duration,
        merge_gap=args.merge_gap,
    )


if __name__ == "__main__":
    main()
