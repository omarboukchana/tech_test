# analyze_bowel_sounds.py

## Purpose

This script performs **exploratory data analysis (EDA) and multi-model feature-space visualization** on annotated bowel sound recordings. It ingests WAV audio files paired with time-aligned annotation files, extracts acoustic features using five different neural network architectures, and produces publication-ready visualizations along with a quantitative summary report.

The core goal is to assess:
- Dataset structure and class balance (for machine learning readiness)
- Duration distributions of annotated sound segments
- How well different audio embedding models separate the target classes in 2D space

## Expected Input

### File Structure
All input data should reside in a single directory (default: `OneDrive_1_5-21-2026/`):

```
OneDrive_1_5-21-2026/
  audio_001.wav
  audio_001.tsv          # or .txt
  audio_002.wav
  audio_002.tsv
  ...
```

### Input Files

| File Type | Format | Description |
|-----------|--------|-------------|
| **Audio** | `.wav` | Mono or stereo audio recordings of bowel sounds |
| **Annotations** | `.tsv` or `.txt` | Tab-separated files with 3 columns: `start_time`, `end_time`, `label` |

### Annotation Format (TSV/TXT)
```
0.00	0.45	b
0.52	1.10	mb
1.25	1.80	h
...
```
- `start_time`: Segment start in seconds (float)
- `end_time`: Segment end in seconds (float)
- `label`: Class label string (target classes: `b`, `mb`, `h`)

### Target Classes
| Label | Description |
|-------|-------------|
| `b`   | Bowel sound (type B) |
| `mb`  | Modified bowel sound |
| `h`   | High-pitched / other relevant bowel sound |

### Optional Requirements (for full functionality)
- **PANNs CNN14**: Pre-trained model weights at `~/panns_data/Cnn14_mAP=0.431.pth` (auto-falls back to handcrafted features if missing)
- **Wav2Vec2**: Hugging Face `facebook/wav2vec2-base` (downloads on first run or falls back)
- **YAMNet**: TensorFlow Hub model `google/yamnet/1` (downloads on first run or falls back)
- **UMAP**: `umap-learn` package (falls back to t-SNE, then PCA)

## Output

All outputs are written to the `analysis_outputs/` directory:

### Figures (PNG, 150 DPI)
| File | Description |
|------|-------------|
| `class_segment_counts.png` | Bar chart of segment counts per class |
| `duration_boxplot_by_class.png` | Box plots showing duration distributions per class |
| `target_duration_histograms.png` | Histograms of duration for the three target classes |
| `feature_space_cnn_features.png` | 2D embedding visualization (SmallCNN) |
| `feature_space_crnn_features.png` | 2D embedding visualization (SmallCRNN) |
| `feature_space_panns_features.png` | 2D embedding visualization (PANNs CNN14) |
| `feature_space_wav2vec2_features.png` | 2D embedding visualization (Wav2Vec2) |
| `feature_space_yamnet_features.png` | 2D embedding visualization (YAMNet) |

### Data Files
| File | Description |
|------|-------------|
| `segments_with_durations.csv` | All parsed segments with metadata |
| `duration_stats_by_class.csv` | Aggregate duration statistics per class |
| `feature_space_notes.json` | Quantitative metrics for each embedding model |
| `summary_report.md` | Complete Markdown report with all findings and recommendations |

### Console Output
The script also prints the full Markdown summary report to stdout upon completion.

## What It Could Be Used For

- **Dataset quality assessment** before training bowel sound classifiers — identifies class imbalance, annotation coverage gaps, and outliers in segment durations
- **Embedding model comparison** — determines which pre-trained audio model (PANNs, Wav2Vec2, YAMNet) or custom architecture (CNN, CRNN) produces the most class-separable feature representations for your specific dataset
- **Medical bioacoustics research** — exploratory analysis of gastrointestinal sound recordings to understand acoustic patterns across different bowel sound categories
- **Preprocessing pipeline validation** — verifies that annotations align correctly with audio files and quantifies how much of the total recording time is actually labeled
- **Research publication support** — generates figures and summary statistics suitable for inclusion in academic papers or technical reports on automated bowel sound detection
