#!/usr/bin/env python3
"""
Train static-feature classifiers with Borderline-SMOTE using the exact train/val/test
splits produced by an experiment. Saves metrics, confusion matrices and best model
to the experiment's `classification_borderline_smote` folder.

Usage:
  python experiments/train_classifier_smote_on_splits.py --exp-dir analysis_outputs/experiments/exp_resplit_v1_20260602
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


DROP_META = {"label", "audio_id", "audio_path", "annotation_path", "annotation_line", "start_time_s", "end_time_s", "sample_count"}


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    candidates = [c for c in df.columns if c not in DROP_META]
    return [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]


def make_borderline_smote(random_state: int, kind: str, k_neighbors: int, m_neighbors: int) -> BorderlineSMOTE:
    return BorderlineSMOTE(kind=kind, k_neighbors=k_neighbors, m_neighbors=m_neighbors, random_state=random_state)


def scaled_smote_pipeline(model: Any, random_state: int, kind: str, k_neighbors: int, m_neighbors: int) -> ImbPipeline:
    return ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("borderline_smote", make_borderline_smote(random_state, kind, k_neighbors, m_neighbors)),
        ("model", model),
    ])


def unscaled_smote_pipeline(model: Any, random_state: int, kind: str, k_neighbors: int, m_neighbors: int) -> ImbPipeline:
    return ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("borderline_smote", make_borderline_smote(random_state, kind, k_neighbors, m_neighbors)),
        ("model", model),
    ])


def build_models(random_state: int, kind: str, k_neighbors: int, m_neighbors: int) -> dict[str, Any]:
    models: dict[str, Any] = {
        "borderline_smote_logistic_regression_multiclass": scaled_smote_pipeline(
            LogisticRegression(max_iter=5000, random_state=random_state), random_state, kind, k_neighbors, m_neighbors
        ),
        "borderline_smote_linear_svm_one_vs_rest": scaled_smote_pipeline(
            OneVsRestClassifier(LinearSVC(random_state=random_state, max_iter=10000)), random_state, kind, k_neighbors, m_neighbors
        ),
        "borderline_smote_logistic_regression_one_vs_rest": scaled_smote_pipeline(
            OneVsRestClassifier(LogisticRegression(max_iter=5000, random_state=random_state)), random_state, kind, k_neighbors, m_neighbors
        ),
        "borderline_smote_random_forest": unscaled_smote_pipeline(RandomForestClassifier(n_estimators=500, random_state=random_state, n_jobs=-1), random_state, kind, k_neighbors, m_neighbors),
        "borderline_smote_gradient_boosting": unscaled_smote_pipeline(GradientBoostingClassifier(random_state=random_state), random_state, kind, k_neighbors, m_neighbors),
        "borderline_smote_knn_scaled": scaled_smote_pipeline(KNeighborsClassifier(n_neighbors=7), random_state, kind, k_neighbors, m_neighbors),
        "borderline_smote_gaussian_nb": unscaled_smote_pipeline(GaussianNB(), random_state, kind, k_neighbors, m_neighbors),
    }
    try:
        from xgboost import XGBClassifier

        models["borderline_smote_xgboost"] = unscaled_smote_pipeline(
            XGBClassifier(objective="multi:softprob", num_class=0, n_estimators=350, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, eval_metric="mlogloss", random_state=random_state, n_jobs=-1),
            random_state,
            kind,
            k_neighbors,
            m_neighbors,
        )
    except Exception:
        pass
    return models


def evaluate_model(name: str, model: Any, x_eval: pd.DataFrame, y_eval: pd.Series) -> dict[str, Any]:
    pred = model.predict(x_eval)
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_eval, pred)),
        "macro_f1": float(f1_score(y_eval, pred, average="macro", zero_division=0)),
    }


def save_confusion_matrix_csv(y_true: pd.Series, y_pred: np.ndarray, labels: list[str], out_path: Path) -> None:
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-dir", type=Path, required=True)
    p.add_argument("--smote-kind", choices=["borderline-1", "borderline-2"], default="borderline-1")
    p.add_argument("--k-neighbors", type=int, default=5)
    p.add_argument("--m-neighbors", type=int, default=10)
    p.add_argument("--min-class-count", type=int, default=3)
    p.add_argument("--random-state", type=int, default=42)
    args = p.parse_args()

    exp_dir = args.exp_dir
    class_dir = exp_dir / "classification_borderline_smote"
    class_dir.mkdir(parents=True, exist_ok=True)

    train_csv = exp_dir / "classification" / "per_datapoint_train.csv"
    val_csv = exp_dir / "classification" / "per_datapoint_val.csv"
    test_csv = exp_dir / "classification" / "per_datapoint_test.csv"
    if not (train_csv.exists() and val_csv.exists() and test_csv.exists()):
        raise FileNotFoundError("Experiment splits not found. Run the resplit step first.")

    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    df_test = pd.read_csv(test_csv)

    feature_cols = numeric_feature_columns(df_train)
    x_train = df_train[feature_cols].replace([np.inf, -np.inf], np.nan)
    y_train = df_train["label"].astype(str)
    x_val = df_val[feature_cols].replace([np.inf, -np.inf], np.nan)
    y_val = df_val["label"].astype(str)
    x_test = df_test[feature_cols].replace([np.inf, -np.inf], np.nan)
    y_test = df_test["label"].astype(str)

    models = build_models(args.random_state, args.smote_kind, args.k_neighbors, args.m_neighbors)

    results_val = []
    results_test = []
    fitted = {}
    confusion_dir = class_dir / "test_confusion_matrices"
    confusion_dir.mkdir(parents=True, exist_ok=True)

    for name, pipeline in models.items():
        try:
            pipeline.fit(x_train, y_train)
            # predict
            val_pred = pipeline.predict(x_val)
            test_pred = pipeline.predict(x_test)

            val_metrics = {"model": name, "macro_f1": float(f1_score(y_val, val_pred, average="macro", zero_division=0)), "accuracy": float(accuracy_score(y_val, val_pred))}
            test_metrics = {"model": name, "macro_f1": float(f1_score(y_test, test_pred, average="macro", zero_division=0)), "accuracy": float(accuracy_score(y_test, test_pred))}
            results_val.append(val_metrics)
            results_test.append(test_metrics)
            fitted[name] = pipeline

            labels = sorted(pd.concat([y_train, y_val, y_test]).unique())
            save_confusion_matrix_csv(y_test, np.asarray(test_pred), labels, confusion_dir / f"{name}_confusion_matrix.csv")
            print(f"{name}: val_macro_f1={val_metrics['macro_f1']:.4f} test_macro_f1={test_metrics['macro_f1']:.4f}")
        except Exception as exc:
            print(f"Model {name} failed: {exc}")

    val_df = pd.DataFrame(results_val).sort_values(["macro_f1", "accuracy"], ascending=False)
    test_df = pd.DataFrame(results_test).set_index("model").loc[val_df["model"]].reset_index()
    val_df.to_csv(class_dir / "validation_metrics.csv", index=False)
    test_df.to_csv(class_dir / "test_metrics_ranked_by_validation.csv", index=False)

    best_name = str(val_df.iloc[0]["model"]) if not val_df.empty else None
    best_model = fitted.get(best_name)

    joblib.dump({"model_name": best_name, "model": best_model, "feature_columns": feature_cols}, class_dir / "best_model.joblib")

    summary = {"best_model": best_name, "models_trained": list(models.keys())}
    (class_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Wrote Borderline-SMOTE classifier outputs to: {class_dir}")


if __name__ == "__main__":
    main()
