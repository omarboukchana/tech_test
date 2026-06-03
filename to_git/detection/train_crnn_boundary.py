#!/usr/bin/env python3
"""
Wrapper to run `crnn_train.py` with CLI-friendly arguments.

This script updates the `CFG` in `crnn_train` and calls its `main()`.

Usage:
  python train_crnn_boundary.py --audio-dir OneDrive_1_5-21-2026 --annot-csv data/annotations.csv
"""
import argparse
from pathlib import Path
import crnn_train


def parse_args():
    p = argparse.ArgumentParser(description='Train CRNN for boundary detection (wrapper)')
    p.add_argument('--audio-dir', type=str, help='Directory containing audio files (used as CFG["audio_dir"])')
    p.add_argument('--annot-csv', type=str, help='CSV of annotations (used as CFG["annot_csv"])')
    p.add_argument('--ckpt', type=str, help='Checkpoint output path (used as CFG["ckpt_path"])')
    p.add_argument('--epochs', type=int, help='Number of epochs to train')
    p.add_argument('--batch-size', type=int, help='Batch size')
    p.add_argument('--lr', type=float, help='Learning rate')
    p.add_argument('--pos-weight', type=float, help='Positive class weight for BCEWithLogitsLoss')
    return p.parse_args()


def main():
    args = parse_args()

    updates = {}
    if args.audio_dir:
        updates['audio_dir'] = args.audio_dir
    if args.annot_csv:
        updates['annot_csv'] = args.annot_csv
    if args.ckpt:
        updates['ckpt_path'] = args.ckpt
    if args.epochs:
        updates['epochs'] = args.epochs
    if args.batch_size:
        updates['batch_size'] = args.batch_size
    if args.lr:
        updates['lr'] = args.lr
    if args.pos_weight:
        updates['pos_weight'] = args.pos_weight

    if updates:
        print('Updating crnn_train.CFG with:', updates)
        crnn_train.CFG.update(updates)

    # Delegate to the existing trainer
    crnn_train.main()


if __name__ == '__main__':
    main()
