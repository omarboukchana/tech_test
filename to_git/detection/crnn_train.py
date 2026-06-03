"""
CRNN Training Script — Binary Sound Event Segmentation
Target: frame-level labels  0 = silence  1 = sound event
Input:  annotated WAV files + a CSV of segment timestamps
Output: trained CRNN checkpoint (crnn_segmenter.pt)
"""

import os
import json
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ──────────────────────────────────────────────
# 1. CONFIG
# ──────────────────────────────────────────────

CFG = {
    # Audio
    "sr":           16000,
    "n_mels":       64,
    "n_fft":        400,       # 25 ms at 16 kHz
    "hop_length":   160,       # 10 ms at 16 kHz
    "fmin":         20,
    "fmax":         8000,

    # Sequence
    "seq_len":      128,       # frames per training chunk (~1.28 s)
    "stride":       64,        # overlap stride for chunking

    # Model
    "cnn_channels": [1, 32, 64],
    "lstm_hidden":  128,
    "lstm_layers":  2,
    "dropout":      0.3,

    # Training
    "epochs":       50,
    "batch_size":   64,
    "lr":           1e-3,
    "weight_decay": 1e-4,
    "pos_weight":   2.0,       # upweight event frames (handles imbalance)
    "patience":     8,         # early stopping patience

    # Paths
    "audio_dir":    "data/audio",
    "annot_csv":    "data/annotations.csv",
    "ckpt_path":    "crnn_segmenter.pt",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ──────────────────────────────────────────────
# 2. ANNOTATION FORMAT (expected CSV columns)
# ──────────────────────────────────────────────
#
# filename  | start_time | end_time | label
# rec01.wav | 0.340      | 0.480    | b
# rec01.wav | 1.200      | 1.650    | mb
# ...
#
# All classes (b, mb, sb, h, v, n) map to label=1 (event).
# Gaps between annotations map to label=0 (silence).


# ──────────────────────────────────────────────
# 3. FEATURE EXTRACTION
# ──────────────────────────────────────────────

def extract_melspec(signal: np.ndarray, sr: int, cfg: dict) -> np.ndarray:
    """
    Returns log-Mel spectrogram of shape (n_mels, T).
    Applies pre-emphasis before computing the spectrogram.
    """
    # Pre-emphasis
    signal = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sr,
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"],
        fmin=cfg["fmin"],
        fmax=cfg["fmax"],
        window="hamming",
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)  # shape: (n_mels, T)
    return log_mel


def build_frame_labels(duration_s: float, annotations: pd.DataFrame, hop_length: int, sr: int) -> np.ndarray:
    """
    Converts segment-level annotations into a frame-level binary array.

    duration_s  : total duration of the audio file in seconds
    annotations : rows belonging to one file (start_time, end_time)
    Returns     : 1-D array of shape (T,) with values in {0, 1}
    """
    n_frames = int(np.ceil(duration_s * sr / hop_length))
    labels   = np.zeros(n_frames, dtype=np.float32)

    for _, row in annotations.iterrows():
        start_frame = int(row["start_time"] * sr / hop_length)
        end_frame   = int(row["end_time"]   * sr / hop_length)
        start_frame = max(0, start_frame)
        end_frame   = min(n_frames, end_frame)
        labels[start_frame:end_frame] = 1.0

    return labels


# ──────────────────────────────────────────────
# 4. DATASET
# ──────────────────────────────────────────────

class SegmentationDataset(Dataset):
    """
    Chunks each recording into overlapping windows of seq_len frames.
    Each sample: (1, n_mels, seq_len) float32 spectrogram chunk
                 (seq_len,)           float32 binary frame labels
    """

    def __init__(self, file_list: list, annot_df: pd.DataFrame, cfg: dict, augment: bool = False):
        self.cfg     = cfg
        self.augment = augment
        self.chunks  = []  # list of (spec_chunk, label_chunk)

        for fname in file_list:
            path = os.path.join(cfg["audio_dir"], fname)
            signal, sr = librosa.load(path, sr=cfg["sr"], mono=True)

            spec   = extract_melspec(signal, sr, cfg)          # (n_mels, T)
            annots = annot_df[annot_df["filename"] == fname]
            labels = build_frame_labels(len(signal)/sr, annots, cfg["hop_length"], sr)

            T = min(spec.shape[1], len(labels))
            spec, labels = spec[:, :T], labels[:T]

            # Normalise per recording (zero mean, unit std)
            spec = (spec - spec.mean()) / (spec.std() + 1e-6)

            # Chunk into overlapping windows
            for start in range(0, T - cfg["seq_len"], cfg["stride"]):
                end = start + cfg["seq_len"]
                self.chunks.append((
                    spec[:, start:end].copy(),
                    labels[start:end].copy(),
                ))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        spec, label = self.chunks[idx]
        spec_t  = torch.tensor(spec,  dtype=torch.float32).unsqueeze(0)  # (1, n_mels, seq_len)
        label_t = torch.tensor(label, dtype=torch.float32)               # (seq_len,)

        if self.augment:
            spec_t = self._augment(spec_t)

        return spec_t, label_t

    def _augment(self, spec: torch.Tensor) -> torch.Tensor:
        """Lightweight spectrogram augmentation."""
        # SpecAugment — time mask
        t_start = torch.randint(0, self.cfg["seq_len"] - 10, (1,)).item()
        t_width = torch.randint(5, 20, (1,)).item()
        spec[:, :, t_start:t_start + t_width] = spec.mean()

        # SpecAugment — frequency mask
        f_start = torch.randint(0, self.cfg["n_mels"] - 5, (1,)).item()
        f_width = torch.randint(2, 10, (1,)).item()
        spec[:, f_start:f_start + f_width, :] = spec.mean()

        return spec


# ──────────────────────────────────────────────
# 5. MODEL ARCHITECTURE
# ──────────────────────────────────────────────

class CRNN(nn.Module):
    """
    Small CRNN for frame-level binary sound event detection.

    CNN  : extracts local spectro-temporal patterns (burst shapes)
    BiLSTM: captures long-range temporal context (event duration)
    Head : per-frame sigmoid probability
    """

    def __init__(self, cfg: dict):
        super().__init__()
        n_mels  = cfg["n_mels"]
        dropout = cfg["dropout"]

        # ── CNN block ──────────────────────────────
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),  # halve frequency axis only, keep time
            nn.Dropout2d(p=0.2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),  # halve frequency axis again
            nn.Dropout2d(p=0.2),
        )

        # After 2× frequency pooling: n_mels // 4 frequency bins
        cnn_out_size = 64 * (n_mels // 4)

        # ── BiLSTM block ───────────────────────────
        self.lstm = nn.LSTM(
            input_size=cnn_out_size,
            hidden_size=cfg["lstm_hidden"],
            num_layers=cfg["lstm_layers"],
            batch_first=True,
            bidirectional=True,
            dropout=dropout if cfg["lstm_layers"] > 1 else 0.0,
        )

        # ── Frame-level head ───────────────────────
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(cfg["lstm_hidden"] * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            # No sigmoid here — BCEWithLogitsLoss is numerically more stable
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x    : (B, 1, n_mels, T)
        returns: (B, T) logits
        """
        B, C, F, T = x.shape

        # CNN: (B, 1, F, T) → (B, 64, F//4, T)
        x = self.cnn(x)

        # Reshape for LSTM: (B, 64, F//4, T) → (B, T, 64 * F//4)
        _, C2, F2, T2 = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(B, T2, C2 * F2)

        # BiLSTM: (B, T, features) → (B, T, lstm_hidden * 2)
        x, _ = self.lstm(x)

        # Head: (B, T, lstm_hidden*2) → (B, T)
        x = self.head(x).squeeze(-1)

        return x  # raw logits


# ──────────────────────────────────────────────
# 6. TRAINING LOOP
# ──────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, n_batches = 0.0, 0

    for spec, labels in tqdm(loader, desc="  train", leave=False):
        spec, labels = spec.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        logits = model(spec)          # (B, T)
        loss   = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / n_batches


def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for spec, labels in tqdm(loader, desc="  val  ", leave=False):
            spec, labels = spec.to(DEVICE), labels.to(DEVICE)
            logits = model(spec)
            loss   = criterion(logits, labels)
            total_loss += loss.item()

            preds = (torch.sigmoid(logits) > 0.5).float()
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

    all_preds  = torch.cat(all_preds).numpy().flatten()
    all_labels = torch.cat(all_labels).numpy().flatten()

    tp = ((all_preds == 1) & (all_labels == 1)).sum()
    fp = ((all_preds == 1) & (all_labels == 0)).sum()
    fn = ((all_preds == 0) & (all_labels == 1)).sum()

    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)

    return total_loss / len(loader), float(f1), float(precision), float(recall)


# ──────────────────────────────────────────────
# 7. MAIN
# ──────────────────────────────────────────────

def main():
    # ── Load annotations ──────────────────────
    annot_df  = pd.read_csv(CFG["annot_csv"])
    all_files = annot_df["filename"].unique().tolist()

    train_files, val_files = train_test_split(
        all_files, test_size=0.15, random_state=42
    )
    print(f"Files — train: {len(train_files)}  val: {len(val_files)}")

    # ── Build datasets ────────────────────────
    train_ds = SegmentationDataset(train_files, annot_df, CFG, augment=True)
    val_ds   = SegmentationDataset(val_files,   annot_df, CFG, augment=False)
    print(f"Chunks — train: {len(train_ds)}  val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"], shuffle=False, num_workers=2, pin_memory=True)

    # ── Model, loss, optimiser ────────────────
    model = CRNN(CFG).to(DEVICE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # pos_weight upweights event frames to compensate for silence dominance
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(CFG["pos_weight"]).to(DEVICE)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, verbose=True
    )

    # ── Training loop ─────────────────────────
    best_f1    = 0.0
    no_improve = 0

    for epoch in range(1, CFG["epochs"] + 1):
        train_loss              = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, f1, prec, rec = eval_epoch(model, val_loader, criterion)
        scheduler.step(f1)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"F1={f1:.4f}  P={prec:.4f}  R={rec:.4f}"
        )

        if f1 > best_f1:
            best_f1    = f1
            no_improve = 0
            torch.save({
                "epoch":      epoch,
                "model_state": model.state_dict(),
                "cfg":         CFG,
                "best_f1":    best_f1,
            }, CFG["ckpt_path"])
            print(f"  ✓ checkpoint saved  (best F1={best_f1:.4f})")
        else:
            no_improve += 1
            if no_improve >= CFG["patience"]:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"\nTraining complete. Best val F1 = {best_f1:.4f}")
    print(f"Checkpoint saved to: {CFG['ckpt_path']}")


if __name__ == "__main__":
    main()