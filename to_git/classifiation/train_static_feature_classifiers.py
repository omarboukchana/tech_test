#!/usr/bin/env python3
"""
Train/validation/test comparison for static audio features.

The script reads per_datapoint_static_features.csv, performs a stratified split,
trains simple multiclass classifiers, one-vs-rest classifiers, and XGBoost when
installed, then writes metrics and the best validation model's test report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC


DROP_COLUMNS = {
    "label",
    "audio_id",
    "audio_path",
    "annotation_path",
    "annotation_line",
    "start_time_s",
    "end_time_s",
    "sample_count",
}


def make_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    candidates = [c for c in df.columns if c not in DROP_COLUMNS]
    return [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]


def prepare_data(
    csv_path: Path,
    min_class_count: int,
) -> tuple[pd.DataFrame, pd.Series, list[str], dict[str, Any]]:
    df = pd.read_csv(csv_path)
    original_counts = df["label"].value_counts().sort_index()
    keep_labels = original_counts[original_counts >= min_class_count].index
    excluded = original_counts[original_counts < min_class_count].to_dict()
    filtered = df[df["label"].isin(keep_labels)].copy()
    feature_cols = numeric_feature_columns(filtered)
    x = filtered[feature_cols].replace([np.inf, -np.inf], np.nan)
    y = filtered["label"].astype(str)
    info = {
        "source_csv": str(csv_path),
        "original_rows": int(len(df)),
        "used_rows": int(len(filtered)),
        "feature_count": int(len(feature_cols)),
        "original_class_counts": {str(k): int(v) for k, v in original_counts.to_dict().items()},
        "excluded_classes_min_count": {str(k): int(v) for k, v in excluded.items()},
        "used_class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().to_dict().items()},
    }
    return x, y, feature_cols, info


def split_data(
    x: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    val_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    holdout_size = test_size + val_size
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        x,
        y,
        test_size=holdout_size,
        stratify=y,
        random_state=random_state,
    )
    test_fraction_of_holdout = test_size / holdout_size
    x_val, x_test, y_val, y_test = train_test_split(
        x_holdout,
        y_holdout,
        test_size=test_fraction_of_holdout,
        stratify=y_holdout,
        random_state=random_state,
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


def scaled_pipeline(model: Any) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def unscaled_pipeline(model: Any) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


def build_models(random_state: int, class_count: int) -> dict[str, Any]:
    models: dict[str, Any] = {
        "logistic_regression_multiclass": scaled_pipeline(
            LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "linear_svm_one_vs_rest": scaled_pipeline(
            OneVsRestClassifier(
                LinearSVC(class_weight="balanced", random_state=random_state, max_iter=10000)
            )
        ),
        "logistic_regression_one_vs_rest": scaled_pipeline(
            OneVsRestClassifier(
                LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_state)
            )
        ),
        "random_forest": unscaled_pipeline(
            RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "gradient_boosting": unscaled_pipeline(
            GradientBoostingClassifier(random_state=random_state)
        ),
        "knn_scaled": scaled_pipeline(KNeighborsClassifier(n_neighbors=7)),
        "gaussian_nb": unscaled_pipeline(GaussianNB()),
    }

    try:
        from xgboost import XGBClassifier

        models["xgboost"] = unscaled_pipeline(
            XGBClassifier(
                objective="multi:softprob",
                num_class=class_count,
                n_estimators=350,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="mlogloss",
                random_state=random_state,
                n_jobs=-1,
            )
        )
    except Exception as exc:
        print(f"Skipping XGBoost: {exc}")

    return models


def evaluate_model(name: str, model: Any, x_eval: pd.DataFrame, y_eval: pd.Series) -> dict[str, Any]:
    pred = model.predict(x_eval)
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_eval, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_eval, pred)),
        "macro_f1": float(f1_score(y_eval, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_eval, pred, average="weighted", zero_division=0)),
    }


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[str],
    out_path: Path,
    title: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax,
        cmap="Blues",
        colorbar=True,
        values_format=".2f",
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare classifiers for static audio features.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("analysis_outputs/static_audio_features/per_datapoint_static_features.csv"),
        help="Per-datapoint static feature CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("analysis_outputs/static_audio_features/classification"),
        help="Directory for split files, metrics, reports, and best model.",
    )
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--min-class-count", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    make_output_dir(args.out_dir)
    x, y, feature_cols, info = prepare_data(args.csv, args.min_class_count)
    x_train, x_val, x_test, y_train, y_val, y_test = split_data(
        x, y, args.test_size, args.val_size, args.random_state
    )

    split_df = pd.concat(
        [
            pd.DataFrame({"row_index": x_train.index, "split": "train", "label": y_train.values}),
            pd.DataFrame({"row_index": x_val.index, "split": "validation", "label": y_val.values}),
            pd.DataFrame({"row_index": x_test.index, "split": "test", "label": y_test.values}),
        ],
        ignore_index=True,
    ).sort_values(["split", "label", "row_index"])
    split_df.to_csv(args.out_dir / "split_assignments.csv", index=False)

    info.update(
        {
            "split_sizes": {
                "train": int(len(y_train)),
                "validation": int(len(y_val)),
                "test": int(len(y_test)),
            },
            "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().to_dict().items()},
            "validation_class_counts": {str(k): int(v) for k, v in y_val.value_counts().sort_index().to_dict().items()},
            "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().to_dict().items()},
            "features": feature_cols,
        }
    )

    label_encoder = LabelEncoder()
    y_train_encoded = pd.Series(label_encoder.fit_transform(y_train), index=y_train.index)
    y_val_encoded = pd.Series(label_encoder.transform(y_val), index=y_val.index)
    y_test_encoded = pd.Series(label_encoder.transform(y_test), index=y_test.index)

    models = build_models(args.random_state, class_count=len(label_encoder.classes_))
    validation_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    labels = sorted(y.unique())
    confusion_dir = args.out_dir / "test_confusion_matrices"
    confusion_dir.mkdir(parents=True, exist_ok=True)

    for name, estimator in models.items():
        model = clone(estimator)
        if name == "xgboost":
            model.fit(x_train, y_train_encoded)
            val_metrics = evaluate_model(name, model, x_val, y_val_encoded)
            test_metrics = evaluate_model(name, model, x_test, y_test_encoded)
            test_pred = label_encoder.inverse_transform(model.predict(x_test).astype(int))
        else:
            model.fit(x_train, y_train)
            val_metrics = evaluate_model(name, model, x_val, y_val)
            test_metrics = evaluate_model(name, model, x_test, y_test)
            test_pred = model.predict(x_test)
        validation_rows.append(val_metrics)
        test_rows.append(test_metrics)
        fitted_models[name] = model
        save_confusion_matrix(
            y_test,
            np.asarray(test_pred),
            labels,
            confusion_dir / f"{name}_test_confusion_matrix.png",
            f"Test confusion matrix: {name}",
        )
        print(
            f"{name}: validation macro_f1={val_metrics['macro_f1']:.4f}, "
            f"test macro_f1={test_metrics['macro_f1']:.4f}"
        )

    validation_df = pd.DataFrame(validation_rows).sort_values(
        ["macro_f1", "balanced_accuracy", "weighted_f1"], ascending=False
    )
    test_df = pd.DataFrame(test_rows).set_index("model").loc[validation_df["model"]].reset_index()
    validation_df.to_csv(args.out_dir / "validation_metrics.csv", index=False)
    test_df.to_csv(args.out_dir / "test_metrics_ranked_by_validation.csv", index=False)

    best_name = str(validation_df.iloc[0]["model"])
    best_model = fitted_models[best_name]
    if best_name == "xgboost":
        test_pred_encoded = best_model.predict(x_test)
        test_pred = label_encoder.inverse_transform(test_pred_encoded.astype(int))
    else:
        test_pred = best_model.predict(x_test)

    report = classification_report(y_test, test_pred, labels=labels, zero_division=0)
    (args.out_dir / "best_model_test_classification_report.txt").write_text(report, encoding="utf-8")
    save_confusion_matrix(
        y_test,
        np.asarray(test_pred),
        labels,
        args.out_dir / "best_model_test_confusion_matrix.png",
        f"Best model on test set: {best_name}",
    )

    joblib.dump(
        {
            "model_name": best_name,
            "model": best_model,
            "feature_columns": feature_cols,
            "label_encoder": label_encoder if best_name == "xgboost" else None,
        },
        args.out_dir / "best_model.joblib",
    )

    summary = {
        **info,
        "models_trained": list(models.keys()),
        "best_model_by_validation_macro_f1": best_name,
        "best_validation_metrics": validation_df.iloc[0].to_dict(),
        "corresponding_test_metrics": test_df[test_df["model"] == best_name].iloc[0].to_dict(),
    }
    (args.out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nBest model by validation macro F1:", best_name)
    print(validation_df.to_string(index=False))
    print(f"\nWrote outputs to: {args.out_dir}")


if __name__ == "__main__":
    main()
