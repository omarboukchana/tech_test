# Bowel-sounds CRNN + Static-Feature Classifier Pipeline

This repository contains code to train a CRNN segmenter, train static-feature
classifiers (including Borderline-SMOTE variants), run an end-to-end
segmentation→classification pipeline, and evaluate the results.

Quick overview
- `crnn_train.py` — CRNN model, dataset, train/eval loops, `extract_melspec()`.
- `analyze_static_audio_features.py` — feature extraction for classifiers.
- `tools/txt_to_csv_annotations.py` — convert `.txt` annotations to CSV.
- `experiments/exp_resplit_and_run.py` — orchestration to re-split, train, infer.
- `experiments/train_classifier_smote_on_splits.py` — Borderline-SMOTE classifier training.
- `experiments/run_pipeline_with_classifier.py` — run CRNN inference + classify segments.
- `experiments/evaluate_experiment.py` — compute event-level segmentation & classification metrics.
- `experiments/plot_pipeline_timeline.py` — per-audio timeline visualizations.

Requirements

Install dependencies (use your preferred virtualenv):

```bash
python3 -m pip install -r requirements.txt
```

Run environment notes
- Many scripts assume local imports — run with `PYTHONPATH=.` from the repo root.
- GPU is used automatically when available.

Common commands

1) Prepare annotations (example):
```bash
PYTHONPATH=. python3 tools/txt_to_csv_annotations.py --audio-dir OneDrive_1_5-21-2026 --out data/annotations.csv
```

2) Train CRNN (standalone):
```bash
PYTHONPATH=. python3 crnn_train.py --audio_dir OneDrive_1_5-21-2026 --annot_csv data/annotations.csv --epochs 50 --batch_size 64
```

3) Run the experiment orchestrator (resplit → train classifier → train CRNN → pipeline):
```bash
PYTHONPATH=. python3 experiments/exp_resplit_and_run.py \
  --audio-dir OneDrive_1_5-21-2026 \
  --exp-name exp_resplit_v1_20260602 \
  --test-fraction 0.2 --val-size 0.15 \
  --crnn-epochs 50 --crnn-batch-size 64 --resume
```

4) Train Borderline-SMOTE classifier on experiment splits (if needed separately):
```bash
PYTHONPATH=. python3 experiments/train_classifier_smote_on_splits.py \
  --exp-dir analysis_outputs/experiments/exp_resplit_v1_20260602 \
  --smote-kind borderline-1 --k-neighbors 5 --m-neighbors 10 --random-state 42
```

5) Run the inference pipeline (CRNN -> classifier):
```bash
PYTHONPATH=. python3 experiments/run_pipeline_with_classifier.py \
  --exp-dir analysis_outputs/experiments/exp_resplit_v1_20260602
```

Optional postprocessing flags supported by `run_pipeline_with_classifier.py`:
- `--threshold` (default 0.5)
- `--start-threshold`, `--end-threshold` — hysteresis thresholds (start/end)
- `--smooth-window` — moving-average smoothing window (frames), default 1 (disabled)
- `--min-duration` — minimum predicted event duration (seconds)
- `--merge-gap` — merge predicted events separated by <= this many seconds

Example (use hysteresis + smoothing):
```bash
PYTHONPATH=. python3 experiments/run_pipeline_with_classifier.py \
  --exp-dir analysis_outputs/experiments/exp_resplit_v1_20260602 \
  --start-threshold 0.6 --end-threshold 0.4 --smooth-window 7 --merge-gap 0.05
```

6) Evaluate pipeline results (event-level IoU matching + classification metrics):
```bash
PYTHONPATH=. python3 experiments/evaluate_experiment.py --exp-dir analysis_outputs/experiments/exp_resplit_v1_20260602 --iou-threshold 0.5
```

7) Plot per-audio timelines (waveform + GT + predictions):
```bash
PYTHONPATH=. python3 experiments/plot_pipeline_timeline.py --exp-dir analysis_outputs/experiments/exp_resplit_v1_20260602
```

Primary artifact locations (experiment `exp_resplit_v1_20260602` example)
- CRNN checkpoint: `analysis_outputs/experiments/exp_resplit_v1_20260602/segmentation/crnn_segmenter.pt`
- Classifier (SMOTE): `analysis_outputs/experiments/exp_resplit_v1_20260602/classification_borderline_smote/best_model.joblib`
- Pipeline predictions: `analysis_outputs/experiments/exp_resplit_v1_20260602/pipeline_results.csv`
- Evaluation outputs: `analysis_outputs/experiments/exp_resplit_v1_20260602/evaluation/` (contains `segmentation_metrics.json`, `classification_metrics.json`, `matched_pairs.csv`, `confusion_matrix.png`, timelines/)

Git / publishing recommendations
- Do **not** commit large data or model artifacts directly. Add a `.gitignore` containing at least:
  ```text
  data/
  analysis_outputs/
  logs/
  *.pt
  *.joblib
  *.wav
  ```
- To track model files use Git LFS:
  ```bash
  git lfs install
  git lfs track "*.pt" "*.joblib"
  git add .gitattributes
  ```

Suggested files to include in the repository (minimum):
- `crnn_train.py`, `analyze_static_audio_features.py`, `requirements.txt`, `tools/txt_to_csv_annotations.py`,
- `experiments/exp_resplit_and_run.py`, `experiments/train_classifier_smote_on_splits.py`,
- `experiments/run_pipeline_with_classifier.py`, `experiments/evaluate_experiment.py`, `experiments/plot_pipeline_timeline.py`,
- `README.md`, `.gitignore`.

Notes
- Run all commands from the repository root with `PYTHONPATH=. ` to ensure local imports work.
- If you want, I can create a small `run_example.sh` and `.gitattributes` (LFS) and/or initialize a GitHub repo and push the recommended files. Tell me which.
