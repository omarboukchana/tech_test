# crnn_train.py (Core Trainer) & train_crnn_boundary.py (CLI Wrapper)

## Overview

These two files work together as a single system for training a **Convolutional Recurrent Neural Network (CRNN)** to perform **binary frame-level sound event segmentation**. The core script (`crnn_train.py`) contains the full implementation — configuration, data pipeline, model architecture, and training loop — while the wrapper (`train_crnn_boundary.py`) provides a convenient command-line interface to override configuration parameters without editing code.

| File | Role |
|------|------|
| `crnn_train.py` | Core training engine: CFG dictionary, dataset, CRNN model, training/evaluation loops |
| `train_crnn_boundary.py` | CLI wrapper: parses arguments, updates `crnn_train.CFG`, delegates to `crnn_train.main()` |

**Typical usage:** Run `train_crnn_boundary.py` with desired flags — it configures and launches `crnn_train.py` automatically.

---

## Purpose

Train a CRNN to detect sound events at the **frame level** from audio spectrograms. The model processes log-Mel spectrogram chunks through a CNN (local pattern extraction) + bidirectional LSTM (temporal context) architecture and outputs a binary decision per time frame: **0 = silence**, **1 = sound event**. This is suitable for detecting boundaries of acoustic events such as bowel sounds, heart sounds, or any annotated bioacoustic signal.

---

## Expected Input

### Audio Files
- WAV files located in the directory specified by `audio_dir` (default: `data/audio/`)
- Loaded at `sr=16000 Hz`, mono

### Annotation CSV
- File path specified by `annot_csv` (default: `data/annotations.csv`)
- Must contain at minimum these columns:

| Column | Type | Description |
|--------|------|-------------|
| `filename` | string | Name of the audio file the segment belongs to |
| `start_time` | float | Segment start time in seconds |
| `end_time` | float | Segment end time in seconds |
| `label` | string | Original class label (e.g., `b`, `mb`, `h`, etc.) |

> **Note:** All annotated segments (regardless of class label) are treated as **positive frames** (`label=1`). Gaps between annotations become **negative frames** (`label=0`). This converts a multi-class annotation problem into a binary segmentation task.

### Example Annotation CSV
```csv
filename,start_time,end_time,label
rec01.wav,0.340,0.480,b
rec01.wav,1.200,1.650,mb
rec02.wav,0.100,0.550,h
```

---

## Configuration (CFG Dictionary)

Parameters are defined in `crnn_train.CFG` and can be overridden via the wrapper's CLI:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sr` | `16000` | Target sample rate (Hz) |
| `n_mels` | `64` | Number of Mel filterbank channels |
| `n_fft` | `400` | FFT window size (25 ms at 16 kHz) |
| `hop_length` | `160` | STFT hop length (10 ms at 16 kHz) |
| `fmin` | `20` | Minimum frequency for Mel filterbank |
| `fmax` | `8000` | Maximum frequency for Mel filterbank |
| `seq_len` | `128` | Frames per training chunk (~1.28 s) |
| `stride` | `64` | Frame overlap stride for chunking |
| `cnn_channels` | `[1, 32, 64]` | CNN channel progression |
| `lstm_hidden` | `128` | BiLSTM hidden dimension |
| `lstm_layers` | `2` | Number of BiLSTM layers |
| `dropout` | `0.3` | Dropout rate |
| `epochs` | `50` | Maximum training epochs |
| `batch_size` | `64` | Training batch size |
| `lr` | `1e-3` | Learning rate (AdamW) |
| `weight_decay` | `1e-4` | AdamW weight decay |
| `pos_weight` | `2.0` | Positive class weight for BCEWithLogitsLoss (handles class imbalance) |
| `patience` | `8` | Early stopping patience (epochs without F1 improvement) |
| `audio_dir` | `data/audio` | Directory containing audio files |
| `annot_csv` | `data/annotations.csv` | Path to annotation CSV |
| `ckpt_path` | `crnn_segmenter.pt` | Output checkpoint path |

---

## CLI Wrapper Arguments (`train_crnn_boundary.py`)

| Argument | Maps to CFG Key | Description |
|----------|----------------|-------------|
| `--audio-dir` | `audio_dir` | Directory containing WAV files |
| `--annot-csv` | `annot_csv` | Path to annotation CSV file |
| `--ckpt` | `ckpt_path` | Output checkpoint file path |
| `--epochs` | `epochs` | Number of training epochs |
| `--batch-size` | `batch_size` | Batch size for training |
| `--lr` | `lr` | Learning rate |
| `--pos-weight` | `pos_weight` | Positive class weight for loss function |

### Usage Example
```bash
python train_crnn_boundary.py \
  --audio-dir OneDrive_1_5-21-2026 \
  --annot-csv data/annotations.csv \
  --ckpt outputs/bowel_crnn.pt \
  --epochs 30 \
  --pos-weight 3.0
```

---

## CRNN Model Architecture

```
Input: (B, 1, 64, 128)  [batch, channel, n_mels, seq_len frames]

CNN Block:
  Conv2d(1→32) → BN → ReLU → Conv2d(32→32) → BN → ReLU → MaxPool2d(frequency/2)
  Conv2d(32→64) → BN → ReLU → Conv2d(64→64) → BN → ReLU → MaxPool2d(frequency/2)
  Output: (B, 64, 16, 128)  [channels, n_mels//4, time]

Reshape: (B, 128, 1024)  [time, features]

BiLSTM: 2-layer, hidden=128, bidirectional
  Output: (B, 128, 256)  [time, hidden*2]

Frame Head:
  Linear(256→64) → ReLU → Linear(64→1)
  Output: (B, 128) logits  [per-frame binary scores]

Loss: BCEWithLogitsLoss (pos_weight handles silence/event imbalance)
```

---

## Output

| File | Description |
|------|-------------|
| `crnn_segmenter.pt` (or `--ckpt` path) | PyTorch checkpoint containing model weights, epoch, CFG, and best validation F1 |

### Checkpoint Contents
```python
{
    "epoch": <int>,           # Epoch when best F1 was achieved
    "model_state": <dict>,    # model.state_dict()
    "cfg": <dict>,            # Full configuration used
    "best_f1": <float>,       # Best validation F1 score
}
```

### Console Output
- Training progress per epoch: `train_loss`, `val_loss`, `F1`, `Precision`, `Recall`
- Checkpoint save notifications when a new best F1 is reached
- Early stopping message if validation F1 plateaus
- Final best F1 summary

---

## Data Processing Pipeline

1. **Audio Loading**: WAV files loaded at 16 kHz mono via `librosa`
2. **Pre-emphasis**: High-frequency emphasis filter (coefficient 0.97)
3. **Log-Mel Spectrogram**: `librosa.feature.melspectrogram` → power-to-dB conversion → shape `(n_mels, T)`
4. **Per-recording Normalization**: Zero mean, unit standard deviation
5. **Frame Label Construction**: Annotations converted to binary frame array (1 = within any annotated segment, 0 = gap)
6. **Chunking**: Overlapping windows of `seq_len` frames with `stride` overlap
7. **Augmentation** (training only): SpecAugment time and frequency masking

---

## Training Details

| Detail | Configuration |
|--------|--------------|
| Optimizer | AdamW |
| LR Scheduler | ReduceLROnPlateau (mode=max, factor=0.5, patience=3) |
| Gradient Clipping | Max norm 5.0 |
| Loss | BCEWithLogitsLoss with configurable `pos_weight` |
| Validation Metric | F1 score (primary), Precision, Recall |
| Early Stopping | 8 epochs without F1 improvement |
| Device | CUDA if available, else CPU |
| Split | File-level: 85% train / 15% validation (random_state=42) |

---

## What It Could Be Used For

- **Sound event boundary detection** — identify start/end frames of acoustic events in long recordings (e.g., bowel sounds, heart sounds, respiratory sounds)
- **Frame-level segmentation** — as a precursor to full multi-class classification; first detect *where* events occur, then classify *what* they are
- **Audio activity detection** — binary speech/music/silence detection or any domain where separating event from non-event is the primary task
- **Medical bioacoustic analysis** — automated detection of gastrointestinal, cardiac, or pulmonary sound events in clinical recordings
- **Baseline for comparison** — the simple CRNN architecture serves as a strong, lightweight baseline against more complex segmentation models like U-Net or transformer-based approaches
