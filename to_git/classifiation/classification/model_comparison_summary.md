# Static Feature Classification Summary

Source: `analysis_outputs/static_audio_features/per_datapoint_static_features.csv`

Feature reference: `/home/omar/Desktop/audio_feature_reference.md`

Extraction now includes the reference feature groups: pre-emphasis, MFCC + delta + delta-delta, Mel-band energies, spectral flux, spectral contrast, F0/voiced ratio, and RMS temporal statistics. Chroma features are excluded.

Training feature count: 199 numeric features. `sample_count` is retained in the CSV but excluded from training.

Split:
- Train: 1713 rows
- Validation: 367 rows
- Test: 368 rows
- Stratified by class

Note: class `sbs` was excluded because it has only 1 datapoint, which is not enough for stratified train/validation/test splitting.

## Validation Ranking

| model | validation macro F1 | validation accuracy |
|---|---:|---:|
| logistic_regression_one_vs_rest | 0.7918 | 0.8883 |
| logistic_regression_multiclass | 0.7902 | 0.8883 |
| gradient_boosting | 0.7770 | 0.8910 |
| linear_svm_one_vs_rest | 0.7634 | 0.8610 |
| random_forest | 0.7364 | 0.8801 |
| knn_scaled | 0.6700 | 0.8229 |
| gaussian_nb | 0.6106 | 0.7357 |

Best model selected by validation macro F1: `logistic_regression_one_vs_rest`.

## Test Metrics

| model | test macro F1 | test accuracy | test balanced accuracy |
|---|---:|---:|---:|
| logistic_regression_one_vs_rest | 0.7734 | 0.8641 | 0.7844 |
| logistic_regression_multiclass | 0.7468 | 0.8478 | 0.7565 |
| gradient_boosting | 0.7949 | 0.9022 | 0.7628 |
| linear_svm_one_vs_rest | 0.7605 | 0.8587 | 0.7613 |
| random_forest | 0.7531 | 0.8886 | 0.7198 |
| knn_scaled | 0.6357 | 0.7853 | 0.5998 |
| gaussian_nb | 0.6615 | 0.7717 | 0.7315 |

Best validation-selected model on test: `logistic_regression_one_vs_rest`, macro F1 `0.7734`.

Best test macro F1 observed: `gradient_boosting`, macro F1 `0.7949`.

XGBoost was requested earlier, but the environment still does not have `xgboost` installed. The training script includes XGBoost automatically when `xgboost` is importable.
