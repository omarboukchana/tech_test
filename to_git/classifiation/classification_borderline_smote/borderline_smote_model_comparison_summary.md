# Borderline-SMOTE Static Feature Classification Summary

Reference: `analysis_outputs/static_audio_features/borderline_smote.md`

Borderline-SMOTE config: `borderline-1`, `k_neighbors=5`, `m_neighbors=10`. Oversampling is applied only to the training split.

Training feature count: 199 numeric features.

Excluded classes: `{'sbs': 1}`

## Train Class Counts

| class | before | after Borderline-SMOTE |
|---|---:|---:|
| b | 600 | 703 |
| h | 76 | 703 |
| mb | 703 | 703 |
| n | 73 | 703 |
| sb | 178 | 703 |
| v | 83 | 703 |

## Validation Ranking

| model                                            |   macro_f1 |   accuracy |   balanced_accuracy |
|:-------------------------------------------------|-----------:|-----------:|--------------------:|
| borderline_smote_gradient_boosting               |     0.807  |     0.8965 |              0.7811 |
| borderline_smote_logistic_regression_multiclass  |     0.7625 |     0.8719 |              0.7841 |
| borderline_smote_logistic_regression_one_vs_rest |     0.7482 |     0.8583 |              0.7779 |
| borderline_smote_random_forest                   |     0.7428 |     0.8801 |              0.7158 |
| borderline_smote_linear_svm_one_vs_rest          |     0.736  |     0.8529 |              0.7627 |
| borderline_smote_knn_scaled                      |     0.6357 |     0.7384 |              0.7256 |
| borderline_smote_gaussian_nb                     |     0.62   |     0.7248 |              0.6863 |

## Test Metrics Ranked by Validation

| model                                            |   macro_f1 |   accuracy |   balanced_accuracy |
|:-------------------------------------------------|-----------:|-----------:|--------------------:|
| borderline_smote_gradient_boosting               |     0.7774 |     0.8859 |              0.7885 |
| borderline_smote_logistic_regression_multiclass  |     0.7409 |     0.8478 |              0.7528 |
| borderline_smote_logistic_regression_one_vs_rest |     0.7336 |     0.8505 |              0.7525 |
| borderline_smote_random_forest                   |     0.7944 |     0.894  |              0.7928 |
| borderline_smote_linear_svm_one_vs_rest          |     0.7669 |     0.8587 |              0.7871 |
| borderline_smote_knn_scaled                      |     0.6113 |     0.7147 |              0.7226 |
| borderline_smote_gaussian_nb                     |     0.6458 |     0.7554 |              0.7187 |

Best model selected by validation macro F1: `borderline_smote_gradient_boosting`.

Best test macro F1 observed: `borderline_smote_random_forest`, macro F1 `0.7944`.
