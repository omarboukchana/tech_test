# analyze_static_audio_features.py

## Purpose

This script extracts **comprehensive static audio features** from annotated audio segments and summarizes them by class. For each annotated segment, it computes a rich set of acoustic descriptors (amplitude, spectral, MFCC, mel, pitch, and temporal features), aggregates statistics across frames, and produces both per-datapoint and per-class summary outputs with diagnostic visualizations.

The script is designed for **audio dataset characterization** and **feature engineering** prior to machine learning model training, enabling quantitative comparison of acoustic properties across sound categories.

## Expected Input

### File Structure
Audio files and their corresponding annotation `.txt` files should reside in the same directory (annotations are matched by replacing `.txt` with audio extensions):

```
data/
  recording_001.wav
  recording_001.txt
  recording_002.wav
  recording_002.txt
  ...
```

### Audio File Formats
Supported extensions: `.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, `.aiff`, `.aif`

### Annotation File Format
Each `.txt` file contains whitespace-separated rows:

```
0.00	0.45	b
0.52	1.10	mb
1.25	1.80	h
```

| Column | Type | Description |
|--------|------|-------------|
| `start_time` | float | Segment start in seconds |
| `end_time` | float | Segment end in seconds |
| `class` | string | Label/class identifier for the segment |

Lines starting with `#` (comments), empty lines, and malformed rows are skipped. Segments with `end <= start` are discarded.

### Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--audio-dir` | `OneDrive_1_5-21-2026` | Directory containing paired audio and annotation files |
| `--out-dir` | `analysis_outputs/static_audio_features` | Output directory for all results |
| `--sr` | `22050` | Target sample rate for audio loading (librosa resamples if needed) |

### Feature Extraction Parameters (Hardcoded)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `FRAME_SECONDS` | `0.025` | STFT frame length (25 ms) |
| `HOP_SECONDS` | `0.010` | STFT hop length (10 ms) |
| `N_MFCC` | `13` | Number of MFCC coefficients |
| `N_MELS` | `40` | Number of Mel filterbank channels |
| `N_CONTRAST_BANDS` | `6` | Number of spectral contrast bands |
| `PRE_EMPHASIS_COEFF` | `0.97` | Pre-emphasis filter coefficient |

## Output

All outputs are written to the specified `--out-dir`:

### Data Files

| File | Description |
|------|-------------|
| `per_datapoint_static_features.csv` | One row per annotated segment with all extracted features |
| `class_static_feature_summary.csv` | Per-class aggregate statistics (count, mean, std, median, min, max) for every feature |
| `class_static_feature_summary.md` | Markdown report with a compact subset of key class-level statistics |

### Diagnostic Plots (PNG, 150 DPI)

| File | Description |
|------|-------------|
| `duration_s_by_class.png` | Boxplot of segment durations per class |
| `amplitude_rms_by_class.png` | Boxplot of RMS amplitude per class |
| `amplitude_peak_abs_by_class.png` | Boxplot of peak absolute amplitude per class |
| `dominant_frequency_hz_by_class.png` | Boxplot of dominant frequency per class |
| `spectral_centroid_hz_by_class.png` | Boxplot of spectral centroid per class |
| `spectral_bandwidth_hz_by_class.png` | Boxplot of spectral bandwidth per class |
| `zero_crossing_rate_by_class.png` | Boxplot of zero-crossing rate per class |
| `duration_vs_spectral_centroid_by_class.png` | Scatter plot comparing duration vs. spectral centroid, colored by class |

### Extracted Feature Categories

| Category | Features Extracted |
|----------|-------------------|
| **Amplitude** | peak_abs, peak_to_peak, mean_abs, RMS, std, median_abs, dynamic_range_dB, crest_factor |
| **Energy** | sum, per_second |
| **Spectral** | centroid, bandwidth, rolloff (85%/95%), flatness, entropy, flux, contrast (7 bands) |
| **MFCC** | 13 coefficients + delta + delta-delta (mean and std for each) |
| **Mel** | 40 Mel band energies in dB (mean and std for each) |
| **Pitch** | F0 mean, F0 std, voiced ratio (via YIN algorithm) |
| **Temporal** | Zero-crossing rate, RMS frame std/min/max |
| **Frequency** | Dominant frequency (FFT peak) |

## What It Could Be Used For

- **Feature engineering for audio classification** — produces a structured feature matrix ready for traditional ML classifiers (SVM, Random Forest, XGBoost, etc.) without requiring deep learning
- **Acoustic biomarker discovery** — quantifies differences between sound categories (e.g., bowel sound types) through statistical comparison of spectral and temporal properties
- **Dataset quality profiling** — identifies outliers, class separability, and feature distributions before model training
- **Research reproducibility** — generates a comprehensive, auditable feature summary in both CSV and Markdown formats for publication supplementary materials
- **Diagnostic comparison** — the per-class summary statistics and boxplots enable quick assessment of which acoustic dimensions distinguish between classes most effectively
- **Downstream pipeline input** — the `per_datapoint_static_features.csv` can be directly fed into statistical analysis tools, dimensionality reduction, or classifier training pipelines
