#!/usr/bin/env python3
"""
Evaluate an experiment's segmentation and classification outputs.

Produces:
- evaluation/matched_pairs.csv
- evaluation/confusion_matrix.csv
- evaluation/confusion_matrix.png
- evaluation/classification_metrics.json
- evaluation/segmentation_metrics.json
- evaluation/pipeline_summary.json

Matching strategy: greedy global matching by IoU (intersection over union)
with a user-provided IoU threshold (default 0.5). Classification metrics are
computed on matched pairs only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score


def find_col(df: pd.DataFrame, candidates: List[str]):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def iou_interval(a0, a1, b0, b1):
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(1e-12, (a1 - a0) + (b1 - b0) - inter)
    return inter / union


def greedy_match(preds: List[Tuple[float, float]], gts: List[Tuple[float, float]], thresh: float):
    """Return list of (pred_idx, gt_idx, iou) matches using greedy global max IoU."""
    P = len(preds)
    G = len(gts)
    if P == 0 or G == 0:
        return [], list(range(P)), list(range(G))

    M = np.zeros((P, G), dtype=float)
    for i, (ps, pe) in enumerate(preds):
        for j, (gs, ge) in enumerate(gts):
            M[i, j] = iou_interval(ps, pe, gs, ge)

    matches = []
    matched_p = set()
    matched_g = set()
    while True:
        idx = np.unravel_index(np.argmax(M), M.shape)
        maxv = M[idx]
        if maxv < thresh:
            break
        pi, gi = int(idx[0]), int(idx[1])
        matches.append((pi, gi, float(maxv)))
        matched_p.add(pi)
        matched_g.add(gi)
        M[pi, :] = -1.0
        M[:, gi] = -1.0

    unmatched_p = [i for i in range(P) if i not in matched_p]
    unmatched_g = [j for j in range(G) if j not in matched_g]
    return matches, unmatched_p, unmatched_g


def plot_confusion(cm, labels, out_png: Path):
    fig, ax = plt.subplots(figsize=(max(4, len(labels) * 0.6), max(3, len(labels) * 0.4)))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)), xticklabels=labels, yticklabels=labels, ylabel="True label", xlabel="Predicted label")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color=("white" if cm[i, j] > thresh else "black"))
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-dir", type=Path, required=True, help="Experiment directory (analysis_outputs/experiments/<exp>)")
    p.add_argument("--iou-threshold", type=float, default=0.5)
    p.add_argument("--force", action="store_true", help="Recompute even if evaluation outputs exist")
    args = p.parse_args()

    exp_dir = args.exp_dir
    eval_dir = exp_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    summary_file = eval_dir / "pipeline_summary.json"
    if summary_file.exists() and not args.force:
        print("Evaluation already exists. Paths:")
        for f in sorted(eval_dir.iterdir()):
            print(f" - {f}")
        return

    pred_csv = exp_dir / "pipeline_results.csv"
    if not pred_csv.exists():
        raise FileNotFoundError(f"Missing predictions: {pred_csv}")
    df_pred = pd.read_csv(pred_csv)

    gt_csv = exp_dir / "classification" / "per_datapoint_test.csv"
    if not gt_csv.exists():
        raise FileNotFoundError(f"Missing ground-truth per-datapoint test set: {gt_csv}")
    df_gt = pd.read_csv(gt_csv)

    # find columns
    gt_start_col = find_col(df_gt, ["start_time_s", "start_time", "start", "start_sec"]) or "start_time_s"
    gt_end_col = find_col(df_gt, ["end_time_s", "end_time", "end", "end_sec"]) or "end_time_s"
    gt_label_col = find_col(df_gt, ["label", "class", "event_label"]) or "label"
    gt_audio_col = find_col(df_gt, ["audio_id", "audio_path", "filename"]) or "audio_path"

    pred_start_col = find_col(df_pred, ["pred_start", "start_time", "start_time_s"]) or "pred_start"
    pred_end_col = find_col(df_pred, ["pred_end", "end_time", "end_time_s"]) or "pred_end"
    pred_label_col = find_col(df_pred, ["pred_label", "label"]) or "pred_label"

    # normalize audio id
    def audio_id_from_row(row, col):
        if col in row and pd.notna(row[col]):
            val = row[col]
            if col == "audio_path" or str(val).endswith(".wav") or str(val).endswith(".mp3"):
                return Path(str(val)).stem
            return str(val)
        return ""

    df_gt = df_gt.copy()
    if "audio_id" not in df_gt.columns:
        df_gt["audio_id"] = df_gt.apply(lambda r: audio_id_from_row(r, gt_audio_col), axis=1)

    df_pred = df_pred.copy()
    if "audio_id" not in df_pred.columns:
        if "audio_path" in df_pred.columns:
            df_pred["audio_id"] = df_pred["audio_path"].apply(lambda p: Path(str(p)).stem)
        else:
            df_pred["audio_id"] = df_pred.apply(lambda r: audio_id_from_row(r, gt_audio_col), axis=1)

    # Convert numeric
    df_gt[gt_start_col] = df_gt[gt_start_col].astype(float)
    df_gt[gt_end_col] = df_gt[gt_end_col].astype(float)
    df_pred[pred_start_col] = df_pred[pred_start_col].astype(float)
    df_pred[pred_end_col] = df_pred[pred_end_col].astype(float)

    matches_rows = []
    y_true = []
    y_pred = []

    tp = 0
    total_preds = 0
    total_gts = 0

    iou_thresh = float(args.iou_threshold)

    # process per-audio
    audios = sorted(set(df_gt["audio_id"]).union(set(df_pred["audio_id"])))
    for audio in audios:
        gsub = df_gt[df_gt["audio_id"] == audio]
        psub = df_pred[df_pred["audio_id"] == audio]

        gts = list(zip(gsub[gt_start_col].values, gsub[gt_end_col].values))
        g_labels = list(gsub[gt_label_col].astype(str).values)
        preds = list(zip(psub[pred_start_col].values, psub[pred_end_col].values))
        p_labels = list(psub[pred_label_col].astype(str).values) if pred_label_col in psub.columns else ["" for _ in preds]
        p_scores = list(psub["pred_score"].values) if "pred_score" in psub.columns else [0.0 for _ in preds]

        total_preds += len(preds)
        total_gts += len(gts)

        if len(preds) == 0 and len(gts) == 0:
            continue

        matches, unmatched_p, unmatched_g = greedy_match(preds, gts, iou_thresh)

        tp += len(matches)

        for pi, gi, iou in matches:
            matches_rows.append({
                "audio_id": audio,
                "pred_start": float(preds[pi][0]),
                "pred_end": float(preds[pi][1]),
                "gt_start": float(gts[gi][0]),
                "gt_end": float(gts[gi][1]),
                "iou": float(iou),
                "pred_label": str(p_labels[pi]) if pi < len(p_labels) else "",
                "pred_score": float(p_scores[pi]) if pi < len(p_scores) else 0.0,
                "gt_label": str(g_labels[gi]) if gi < len(g_labels) else "",
            })
            y_true.append(str(g_labels[gi]))
            y_pred.append(str(p_labels[pi]))

        # also record unmatched preds for logging
        for pi in unmatched_p:
            matches_rows.append({
                "audio_id": audio,
                "pred_start": float(preds[pi][0]),
                "pred_end": float(preds[pi][1]),
                "gt_start": None,
                "gt_end": None,
                "iou": 0.0,
                "pred_label": str(p_labels[pi]) if pi < len(p_labels) else "",
                "pred_score": float(p_scores[pi]) if pi < len(p_scores) else 0.0,
                "gt_label": None,
            })

    # compute segmentation metrics
    TP = tp
    FP = total_preds - TP
    FN = total_gts - TP
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    seg_f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    segmentation_metrics = {
        "iou_threshold": iou_thresh,
        "TP": int(TP),
        "FP": int(FP),
        "FN": int(FN),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(seg_f1),
        "total_predictions": int(total_preds),
        "total_ground_truths": int(total_gts),
    }

    # classification metrics on matched pairs
    classification_metrics = {}
    if len(y_true) > 0:
        labels = sorted(list(set(y_true) | set(y_pred)))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        acc = accuracy_score(y_true, y_pred)
        macro = f1_score(y_true, y_pred, average="macro")
        micro = f1_score(y_true, y_pred, average="micro")
        classification_metrics = {
            "labels": labels,
            "accuracy": float(acc),
            "macro_f1": float(macro),
            "micro_f1": float(micro),
        }

        # save confusion matrix csv and png
        cm_df = pd.DataFrame(cm, index=labels, columns=labels)
        cm_df.to_csv(eval_dir / "confusion_matrix.csv")
        plot_confusion(cm, labels, eval_dir / "confusion_matrix.png")
    else:
        cm = np.zeros((0, 0), dtype=int)

    # save matched pairs
    pd.DataFrame(matches_rows).to_csv(eval_dir / "matched_pairs.csv", index=False)

    # write metrics
    with open(eval_dir / "segmentation_metrics.json", "w") as f:
        json.dump(segmentation_metrics, f, indent=2)
    with open(eval_dir / "classification_metrics.json", "w") as f:
        json.dump(classification_metrics, f, indent=2)

    pipeline_summary = {"segmentation": segmentation_metrics, "classification": classification_metrics}
    with open(summary_file, "w") as f:
        json.dump(pipeline_summary, f, indent=2)

    print("Evaluation saved to:")
    for f in sorted(eval_dir.iterdir()):
        print(f" - {f}")


if __name__ == "__main__":
    main()
