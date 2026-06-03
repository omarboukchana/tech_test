#!/usr/bin/env python3
"""
Generate waveform and spectrogram images for audio segments defined in annotation files.

Each item is a segment (start_time, end_time) from an annotation file.
Each class is a set of segments with the same label.

Usage:
  python analyze_waveforms_spectrograms.py --audio-dir ./OneDrive_1_5-21-2026/ --out-dir analysis_outputs

Annotation files should be .txt with format:
  start_time<tab>end_time<tab>class

Outputs (PNG) are written to --out-dir under:
  - waveforms/items/   (individual segment waveforms)
  - spectrograms/items/ (individual segment spectrograms)
  - spectrograms/classes/ (stacked spectrograms per class)
"""
from pathlib import Path
import argparse
import librosa
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
from collections import defaultdict


AUDIO_EXTS = {'.wav', '.flac', '.mp3', '.ogg', '.m4a', '.aiff', '.aif'}
ANNOT_EXT = '.txt'


def find_annotation_files(audio_dir: Path):
    """Find all annotation .txt files."""
    files = []
    for p in audio_dir.rglob(f'*{ANNOT_EXT}'):
        if p.is_file():
            files.append(p)
    return sorted(files)


def find_audio_for_annotation(annot_path: Path, audio_dir: Path):
    """Find audio file matching the annotation stem."""
    stem = annot_path.stem
    for ext in AUDIO_EXTS:
        candidate = audio_dir / (stem + ext)
        if candidate.exists():
            return candidate
    # Also check subdirectories
    for ext in AUDIO_EXTS:
        for p in audio_dir.rglob(f'{stem}{ext}'):
            return p
    return None


def parse_annotations(annot_path: Path):
    """Parse annotation file. Returns list of (start, end, class) tuples."""
    segments = []
    with annot_path.open('r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    start = float(parts[0])
                    end = float(parts[1])
                    cls = parts[2]
                    segments.append((start, end, cls))
                except ValueError:
                    pass
    return segments


def ensure_dirs(out_dir: Path):
    for sub in ['waveforms/items', 'waveforms/classes', 'spectrograms/items', 'spectrograms/classes']:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)


def plot_item_waveform(y, sr, out_path: Path, title=None):
    """Plot waveform for a single segment."""
    times = np.arange(len(y)) / float(sr)
    plt.figure(figsize=(10, 3))
    plt.plot(times, y, linewidth=0.5)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_item_spectrogram(y, sr, out_path: Path, n_mels=128, hop_length=512, title=None):
    """Plot spectrogram for a single segment."""
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length)
    S_db = librosa.power_to_db(S, ref=np.max)
    plt.figure(figsize=(10, 3))
    librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_class_spectrograms_stacked(segments_data, sr, out_path: Path, n_mels=128, hop_length=512, title=None):
    """
    Create stacked spectrograms for a class (multiple subplots).
    segments_data: list of (y, label) tuples where y is audio signal
    """
    n = len(segments_data)
    if n == 0:
        return
    
    fig, axes = plt.subplots(nrows=n, ncols=1, figsize=(12, max(3, 1.2 * n)), sharex=True)
    if n == 1:
        axes = [axes]
    
    imgs = []
    for ax, (y, label) in zip(axes, segments_data):
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length)
        S_db = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='mel', ax=ax, cmap='viridis')
        ax.set_ylabel(label, fontsize=8)
        imgs.append(img)
    
    # Add single colorbar
    cbar = fig.colorbar(imgs[-1], ax=axes, format='%+2.0f dB')
    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close()


def plot_class_waveforms_stacked(segments_data, sr, out_path: Path, title=None):
    """
    Create stacked waveforms for a class with vertical offsets.
    segments_data: list of (y, label) tuples where y is audio signal
    """
    n = len(segments_data)
    if n == 0:
        return
    
    # Pad all to same length
    maxlen = max(len(y) for y, _ in segments_data)
    padded = []
    for y, _ in segments_data:
        if len(y) < maxlen:
            y = np.pad(y, (0, maxlen - len(y)))
        padded.append(y)
    
    # Normalize each for visibility
    normalized = []
    for y in padded:
        norm = np.max(np.abs(y))
        if norm > 0:
            y = y / norm
        normalized.append(y)
    
    # Plot stacked with offsets
    plt.figure(figsize=(12, max(3, 0.7 * n)))
    offset = 1.5
    times_base = np.arange(maxlen) / float(sr)
    for i, (y, label) in enumerate(zip(normalized, segments_data)):
        plt.plot(times_base, y + i * offset, linewidth=0.7, label=label[1])
    
    plt.xlabel('Time (s)')
    plt.ylabel('Segment')
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate waveforms and spectrograms from audio segments (annotation-driven)')
    parser.add_argument('--audio-dir', type=Path, required=True, help='Directory containing audio files and annotation .txt files')
    parser.add_argument('--out-dir', type=Path, default=Path('analysis_outputs'), help='Output directory')
    parser.add_argument('--sr', type=int, default=22050, help='Sample rate')
    parser.add_argument('--n-mels', type=int, default=128, help='Number of mel bands')
    parser.add_argument('--hop-length', type=int, default=512, help='Hop length for spectrogram')
    args = parser.parse_args()

    audio_dir = args.audio_dir
    out_dir = args.out_dir
    ensure_dirs(out_dir)

    # Find annotation files
    annot_files = find_annotation_files(audio_dir)
    if not annot_files:
        print(f'No annotation files found in {audio_dir}')
        return

    print(f'Found {len(annot_files)} annotation file(s)')

    # Collect all segments: (annot_file, audio_file, start, end, class)
    all_segments = []
    for annot_path in annot_files:
        audio_path = find_audio_for_annotation(annot_path, audio_dir)
        if not audio_path:
            print(f'Warning: No audio file found for {annot_path.name}')
            continue
        
        segments = parse_annotations(annot_path)
        for start, end, cls in segments:
            all_segments.append((annot_path, audio_path, start, end, cls))

    if not all_segments:
        print('No segments found in annotations')
        return

    print(f'Found {len(all_segments)} total segments')

    items_dir_wave = out_dir / 'waveforms' / 'items'
    items_dir_spec = out_dir / 'spectrograms' / 'items'
    class_dir_spec = out_dir / 'spectrograms' / 'classes'
    class_dir_wave = out_dir / 'waveforms' / 'classes'

    # Per-item: generate waveform and spectrogram
    print('Generating per-item images...')
    for annot_path, audio_path, start, end, cls in tqdm(all_segments):
        try:
            y_full, sr = librosa.load(audio_path, sr=args.sr, mono=True)
        except Exception as e:
            print(f'Failed to load {audio_path}: {e}')
            continue

        # Extract segment
        start_sample = int(start * sr)
        end_sample = int(end * sr)
        y = y_full[start_sample:end_sample]

        if len(y) == 0:
            continue

        # Generate unique filename for this segment
        seg_id = f'{audio_path.stem}_{start:.3f}_{end:.3f}'
        wf_out = items_dir_wave / f'{seg_id}.png'
        sp_out = items_dir_spec / f'{seg_id}.png'

        title = f'{seg_id} ({cls})'
        # Skip writing if files already exist to avoid overwriting
        if not wf_out.exists():
            plot_item_waveform(y, sr, wf_out, title=title)
        if not sp_out.exists():
            plot_item_spectrogram(y, sr, sp_out, n_mels=args.n_mels, hop_length=args.hop_length, title=title)

    # Per-class: collect and stack spectrograms/waveforms
    print('Generating per-class stacked images...')
    class_segments = defaultdict(list)
    for annot_path, audio_path, start, end, cls in all_segments:
        class_segments[cls].append((audio_path, start, end))

    for cls, seg_list in sorted(class_segments.items()):
        # Load all segments for this class
        waveforms_data = []
        for audio_path, start, end in seg_list:
            try:
                y_full, sr = librosa.load(audio_path, sr=args.sr, mono=True)
                start_sample = int(start * sr)
                end_sample = int(end * sr)
                y = y_full[start_sample:end_sample]
                if len(y) > 0:
                    # Create label: filename + timerange
                    label = f'{audio_path.stem}[{start:.2f}-{end:.2f}]'
                    waveforms_data.append((y, label))
            except Exception as e:
                print(f'Error loading segment from {audio_path}: {e}')
                continue

        if waveforms_data:
            # Create stacked spectrogram
            sp_out = class_dir_spec / f'{cls}.png'
            # Only create stacked class images if they don't already exist
            if not sp_out.exists():
                plot_class_spectrograms_stacked(waveforms_data, sr=args.sr, out_path=sp_out,
                                                n_mels=args.n_mels, hop_length=args.hop_length,
                                                title=f'Class: {cls} (n={len(waveforms_data)})')
            
            # Create stacked waveform
            wf_out = class_dir_wave / f'{cls}.png'
            if not wf_out.exists():
                plot_class_waveforms_stacked(waveforms_data, sr=args.sr, out_path=wf_out,
                                             title=f'Class: {cls} (n={len(waveforms_data)})')

    # Create a non-overwritable done marker file
    done_file = out_dir / 'done.txt'
    if not done_file.exists():
        try:
            with done_file.open('w') as f:
                f.write(f'Done. Images saved under {out_dir}\n')
        except Exception:
            # Fallback to printing if writing marker fails
            print(f'Done. Images saved under {out_dir}')
    else:
        print(f'Done. Images saved under {out_dir} (existing marker preserved)')


if __name__ == '__main__':
    main()
