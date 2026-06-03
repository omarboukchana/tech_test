# train_static_feature_classifiers.py (Version 1) & train_static_feature_classifiers_borderline_smote.py (Version 2)

## Overview

These two scripts train and compare multiple traditional machine learning classifiers on **static audio features** extracted from annotated audio segments. They share an identical core workflow — data preparation, stratified train/validation/test splitting, multi-model training, evaluation, and result serialization — but differ in how they handle **class imbalance**.

| Aspect | **Version 1** (`train_static_feature_classifiers.py`) | **Version 2** (`train_static_feature_classifiers_borderline_smote.py`) |
|--------|------------------------------------------------------|----------------------------------------------------------------------|
| **Imbalance Strategy** | Class weights (`class_weight="balanced"` or `"balanced_subsample"`) | Borderline-SMOTE synthetic oversampling on the training set |
| **Pipeline** | `sklearn.pipeline.Pipeline` | `imblearn.pipeline.Pipeline` (SMOTE-aware) |
| **Model Names** | Clean names (e.g., `random_forest`) | Prefixed with `borderline_smote_` |
| **SMOTE Parameters** | N/A | Configurable `--smote-kind`, `--k-neighbors`, `--m-neighbors` |
| **Resampled Counts** | Not reported | Estimated and reported in outputs |
| **Summary Report** | JSON + CSV | JSON + CSV + **Markdown comparison table** |
| **Purpose** | Baseline benchmark | Imbalanced-dataset improvement experiment |

The two scripts are designed to be run **side-by-side** so their results can be directly compared to determine whether Borderline-SMOTE improves classification performance on your specific dataset.

---

## Purpose

Train and compare a suite of multiclass classifiers (Logistic Regression, SVM, Random Forest, Gradient Boosting, KNN, Naive Bayes, and optionally XGBoost) on a static feature matrix derived from audio segment annotations. The scripts perform stratified train/validation/test splitting, rank models by validation macro F1, and produce comprehensive evaluation artifacts including confusion matrices, metric tables, and a serialized best model for downstream use.

---

## Expected Input

### Input File

Both scripts consume the **per-datapoint static feature CSV** produced by `analyze_static_audio_features.py`:

| Parameter | Default Path | Description |
|-----------|-------------|-------------|
| `--csv` | `analysis_outputs/static_audio_features/per_datapoint_static_features.csv` | One row per annotated segment, one column per extracted numeric feature, plus metadata columns |

### Required Columns

The CSV must contain at minimum:
- A **`label`** column (the target class to predict)
- Numeric feature columns (all numeric columns except those in `DROP_COLUMNS` are used as features)

### Excluded (Metadata) Columns

These columns are automatically excluded from the feature matrix:
`label`, `audio_id`, `audio_path`, `annotation_path`, `annotation_line`, `start_time_s`, `end_time_s`, `sample_count`

### Class Filtering

Classes with fewer than `--min-class-count` samples (default: `3`) are excluded from training entirely. This prevents models from failing on singleton or near-singleton classes.

### Command-Line Arguments (Both Versions)

| Argument | Default | Description |
|----------|---------|-------------|
| `--csv` | See above | Path to the per-datapoint static feature CSV |
| `--out-dir` | `analysis_outputs/static_audio_features/classification` (V1) / `classification_borderline_smote` (V2) | Output directory |
| `--test-size` | `0.15` | Fraction of data held out as the final test set |
| `--val-size` | `0.15` | Fraction of data held out as the validation set |
| `--min-class-count` | `3` | Minimum samples required for a class to be included |
| `--random-state` | `42` | Random seed for reproducible splits |

### Version 2 Additional Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--smote-kind` | `borderline-1` | Borderline-SMOTE variant: `borderline-1` (synthetic samples toward minority neighbors) or `borderline-2` (toward any neighbor) |
| `--k-neighbors` | `5` | Number of nearest neighbors for SMOTE sample generation |
| `--m-neighbors` | `10` | Number of neighbors for borderline detection |

---

## Classifiers Trained

Both versions train the same set of classifiers:

| Classifier | Scaling | Class Balancing (V1) |
|-----------|---------|---------------------|
| Logistic Regression (multinomial) | StandardScaler | `class_weight="balanced"` |
| Linear SVM (One-vs-Rest) | StandardScaler | `class_weight="balanced"` |
| Logistic Regression (OvR) | StandardScaler | `class_weight="balanced"` |
| Random Forest | None | `class_weight="balanced_subsample"` |
| Gradient Boosting | None | None |
| K-Nearest Neighbors (k=7) | StandardScaler | None |
| Gaussian Naive Bayes | None | None |
| XGBoost | None | N/A (uses encoded labels) |

> **Note:** In Version 2, `class_weight` parameters are removed because Borderline-SMOTE handles class balancing through synthetic oversampling instead.

---

## Output

### Version 1 Output Structure (`classification/`)

| File | Description |
|------|-------------|
| `split_assignments.csv` | Which row went to train/validation/test |
| `validation_metrics.csv` | All models ranked by validation macro F1 |
| `test_metrics_ranked_by_validation.csv` | Test metrics for all models, in validation-rank order |
| `best_model_test_classification_report.txt` | sklearn `classification_report` for the best model on test set |
| `best_model_test_confusion_matrix.png` | Normalized confusion matrix for best model |
| `best_model.joblib` | Serialized best model, feature columns, and label encoder |
| `run_summary.json` | Complete JSON summary of the run |
| `test_confusion_matrices/` | Per-model normalized confusion matrices (PNG) |

### Version 2 Output Structure (`classification_borderline_smote/`)

| File | Description |
|------|-------------|
| `borderline_smote_split_assignments.csv` | Train/validation/test split assignments |
| `borderline_smote_validation_metrics.csv` | All SMOTE-enhanced models ranked by validation macro F1 |
| `borderline_smote_test_metrics_ranked_by_validation.csv` | Test metrics in validation-rank order |
| `borderline_smote_best_model_test_classification_report.txt` | Classification report for best SMOTE model |
| `borderline_smote_best_model_normalized_test_confusion_matrix.png` | Confusion matrix for best SMOTE model |
| `borderline_smote_best_model.joblib` | Serialized best SMOTE model + oversampling config |
| `borderline_smote_run_summary.json` | JSON summary with oversampling metadata |
| `borderline_smote_model_comparison_summary.md` | **Markdown report with before/after class counts and model comparison tables** |
| `borderline_smote_test_confusion_matrices/` | Per-model normalized confusion matrices (PNG) |

### Evaluation Metrics

For each model, the following metrics are computed on both validation and test sets:
- **Accuracy** — overall correct prediction rate
- **Balanced Accuracy** — average of per-class recall rates
- **Macro F1** — unweighted average of per-class F1 scores (primary ranking criterion)
- **Weighted F1** — F1 weighted by class support

---

## What It Could Be Used For

- **Baseline classifier benchmarking** — quickly determine which traditional ML algorithm performs best on your handcrafted audio features before investing in deep learning
- **Class imbalance experimentation** — compare class-weighting (V1) vs. synthetic oversampling (V2) to find the optimal strategy for skewed audio datasets
- **Feature validation** — if no classifier achieves reasonable performance, your static features may lack discriminative power, signaling a need for different features or a deep learning approach
- **Production model selection** — the serialized best model (`best_model.joblib`) can be loaded directly for inference on new audio segments
- **Research reproducibility** — stratified splits, fixed random seeds, and complete metric reporting ensure experiments are fully reproducible and auditable
- **Medical/bioacoustic classification** — specifically designed for bowel sound and similar bioacoustic classification tasks where datasets are small and class-imbalanced

---

## Recommended Workflow

1. Run **Version 1** to establish a baseline with class-weight balancing
2. Run **Version 2** with default Borderline-SMOTE parameters
3. Compare `validation_metrics.csv` and `test_metrics_ranked_by_validation.csv` from both runs
4. Check `borderline_smote_model_comparison_summary.md` for a side-by-side view of class distribution changes
5. Select the best-performing model/approach for deployment or further tuning
