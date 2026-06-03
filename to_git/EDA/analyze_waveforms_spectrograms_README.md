# analyze_waveforms_spectrograms.py

## Purpose

This script generates **waveform and spectrogram visualizations** for annotated audio segments. It ingests audio files alongside time-aligned annotation files, extracts each defined segment, and produces both individual per-segment plots and stacked per-class summary images. It serves as a visual inspection and dataset exploration tool for bioacoustic or audio classification workflows.

## Expected Input

### File Structure
Audio files and annotation `.txt` files should be co-located within the input directory (subdirectories are recursively searched):

```
data/
  recording_001.wav
  recording_001.txt
  recording_002.flac
  recording_002.txt
  subfolder/
    recording_003.mp3
    recording_003.txt
```

### Audio File Formats
Supported extensions: `.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, `.aiff`, `.aif`

### Annotation File Format
Each annotation file must share the same **stem** (base filename) as its corresponding audio file, with a `.txt` extension. Format is tab or whitespace-separated:

```
0.00	0.45	b
0.52	1.10	mb
1.25	1.80	h
```

| Column | Type | Description |
|--------|------|-------------|
| `start_time` | float | Segment start time in seconds |
| `end_time` | float | Segment end time in seconds |
| `class` | string | Class label for the segment |

Empty lines are skipped. Lines with fewer than 3 columns or unparseable floats are silently ignored.

### Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--audio-dir` | *required* | Directory containing audio and annotation files |
| `--out-dir` | `analysis_outputs` | Directory for all generated PNG outputs |
| `--sr` | `22050` | Target sample rate in Hz (librosa resamples if different) |
| `--n-mels` | `128` | Number of Mel frequency bands for spectrograms |
| `--hop-length` | `512` | Hop length (samples) for STFT/Mel spectrogram computation |

## Output

All outputs are organized under the specified `--out-dir`:

```
analysis_outputs/
  waveforms/
    items/
      recording_001_0.000_0.450.png     # Individual segment waveform
      recording_001_0.520_1.100.png
      ...
    classes/
      b.png                              # Stacked waveforms for class 'b'
      mb.png
      h.png
  spectrograms/
    items/
      recording_001_0.000_0.450.png     # Individual segment spectrogram
      recording_001_0.520_1.100.png
      ...
    classes/
      b.png                              # Stacked spectrograms for class 'b'
      mb.png
      h.png
  done.txt                              # Completion marker
```

### Output Types

| Output | Location | Description |
|--------|----------|-------------|
| **Individual waveforms** | `waveforms/items/` | One PNG per segment showing amplitude vs. time |
| **Individual spectrograms** | `spectrograms/items/` | One PNG per segment showing Mel spectrogram (dB scale) |
| **Stacked class waveforms** | `waveforms/classes/` | Vertically offset normalized waveforms for all segments of each class |
| **Stacked class spectrograms** | `spectrograms/classes/` | Subplot grid of spectrograms for all segments of each class |

All images are saved at **150 DPI**. Existing files are preserved (not overwritten) on subsequent runs.

## What It Could Be Used For

- **Dataset quality inspection** — visually validate that annotations align with actual audio events and verify segment boundaries are correct
- **Acoustic pattern discovery** — compare spectrograms across classes to identify distinguishing frequency or temporal characteristics
- **Annotation validation** — detect mislabeled segments or timing errors by examining waveforms and their corresponding spectrograms
- **Research publication figures** — generate high-quality waveform and spectrogram plots for academic papers or technical reports in bioacoustics or medical audio analysis
- **Preprocessing pipeline verification** — confirm that audio loading, resampling, and segment extraction behave correctly before feeding data into machine learning models
- **Class balance assessment** — the stacked class visualizations give an immediate qualitative sense of how many samples exist per class and how they vary acoustically
