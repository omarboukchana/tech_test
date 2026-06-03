#!/usr/bin/env python3
"""
Train/validation/test comparison with Borderline-SMOTE oversampling.

This is intentionally separate from train_static_feature_classifiers.py so the
baseline and oversampled runs can be compared side by side.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import importlib
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import BorderlineSMOTE
from imblearn.pipeline import Pipeline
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


def make_borderline_smote(random_state: int, kind: str, k_neighbors: int, m_neighbors: int) -> BorderlineSMOTE:
    return BorderlineSMOTE(
        kind=kind,
        k_neighbors=k_neighbors,
        m_neighbors=m_neighbors,
        random_state=random_state,
    )


def scaled_smote_pipeline(model: Any, random_state: int, kind: str, k_neighbors: int, m_neighbors: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("borderline_smote", make_borderline_smote(random_state, kind, k_neighbors, m_neighbors)),
            ("model", model),
        ]
    )


def unscaled_smote_pipeline(model: Any, random_state: int, kind: str, k_neighbors: int, m_neighbors: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("borderline_smote", make_borderline_smote(random_state, kind, k_neighbors, m_neighbors)),
            ("model", model),
        ]
    )


def build_models(random_state: int, class_count: int, kind: str, k_neighbors: int, m_neighbors: int) -> dict[str, Any]:
    prefix = "borderline_smote_"
    models: dict[str, Any] = {
        f"{prefix}logistic_regression_multiclass": scaled_smote_pipeline(
            LogisticRegression(max_iter=5000, random_state=random_state),
            random_state,
            kind,
            k_neighbors,
            m_neighbors,
        ),
        f"{prefix}linear_svm_one_vs_rest": scaled_smote_pipeline(
            OneVsRestClassifier(LinearSVC(random_state=random_state, max_iter=10000)),
            random_state,
            kind,
            k_neighbors,
            m_neighbors,
        ),
        f"{prefix}logistic_regression_one_vs_rest": scaled_smote_pipeline(
            OneVsRestClassifier(LogisticRegression(max_iter=5000, random_state=random_state)),
            random_state,
            kind,
            k_neighbors,
            m_neighbors,
        ),
        f"{prefix}random_forest": unscaled_smote_pipeline(
            RandomForestClassifier(n_estimators=500, random_state=random_state, n_jobs=-1),
            random_state,
            kind,
            k_neighbors,
            m_neighbors,
        ),
        f"{prefix}gradient_boosting": unscaled_smote_pipeline(
            GradientBoostingClassifier(random_state=random_state),
            random_state,
            kind,
            k_neighbors,
            m_neighbors,
        ),
        f"{prefix}knn_scaled": scaled_smote_pipeline(
            KNeighborsClassifier(n_neighbors=7),
            random_state,
            kind,
            k_neighbors,
            m_neighbors,
        ),
        f"{prefix}gaussian_nb": unscaled_smote_pipeline(
            GaussianNB(),
            random_state,
            kind,
            k_neighbors,
            m_neighbors,
        ),
    }

    try:
        from xgboost import XGBClassifier

        models[f"{prefix}xgboost"] = unscaled_smote_pipeline(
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
            ),
            random_state,
            kind,
            k_neighbors,
            m_neighbors,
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


def estimate_resampled_counts(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
    kind: str,
    k_neighbors: int,
    m_neighbors: int,
) -> dict[str, int]:
    x_imputed = SimpleImputer(strategy="median").fit_transform(x_train)
    x_scaled = StandardScaler().fit_transform(x_imputed)
    _, y_resampled = make_borderline_smote(random_state, kind, k_neighbors, m_neighbors).fit_resample(
        x_scaled,
        y_train,
    )
    return {str(k): int(v) for k, v in pd.Series(y_resampled).value_counts().sort_index().to_dict().items()}


def write_markdown_summary(
    out_path: Path,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    best_validation = summary["best_model_by_validation_macro_f1"]
    best_test_row = test_df.sort_values(["macro_f1", "balanced_accuracy", "weighted_f1"], ascending=False).iloc[0]
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write("# Borderline-SMOTE Static Feature Classification Summary\n\n")
        handle.write("Reference: `analysis_outputs/static_audio_features/borderline_smote.md`\n\n")
        handle.write(
            f"Borderline-SMOTE config: `{summary['oversampling']['kind']}`, "
            f"`k_neighbors={summary['oversampling']['k_neighbors']}`, "
            f"`m_neighbors={summary['oversampling']['m_neighbors']}`. Oversampling is applied only to the training split.\n\n"
        )
        handle.write(f"Training feature count: {summary['feature_count']} numeric features.\n\n")
        handle.write(f"Excluded classes: `{summary['excluded_classes_min_count']}`\n\n")
        handle.write("## Train Class Counts\n\n")
        handle.write("| class | before | after Borderline-SMOTE |\n|---|---:|---:|\n")
        for label, before in summary["train_class_counts"].items():
            after = summary["oversampling"]["resampled_train_class_counts"].get(label, before)
            handle.write(f"| {label} | {before} | {after} |\n")
        handle.write("\n## Validation Ranking\n\n")
        handle.write(validation_df[["model", "macro_f1", "accuracy", "balanced_accuracy"]].round(4).to_markdown(index=False))
        handle.write("\n\n## Test Metrics Ranked by Validation\n\n")
        handle.write(test_df[["model", "macro_f1", "accuracy", "balanced_accuracy"]].round(4).to_markdown(index=False))
        handle.write("\n\n")
        handle.write(f"Best model selected by validation macro F1: `{best_validation}`.\n\n")
        handle.write(
            f"Best test macro F1 observed: `{best_test_row['model']}`, "
            f"macro F1 `{best_test_row['macro_f1']:.4f}`.\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare static-feature classifiers with Borderline-SMOTE oversampling.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("analysis_outputs/static_audio_features/per_datapoint_static_features.csv"),
        help="Per-datapoint static feature CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("analysis_outputs/static_audio_features/classification_borderline_smote"),
        help="Output directory for the Borderline-SMOTE run.",
    )
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--min-class-count", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--smote-kind", choices=["borderline-1", "borderline-2"], default="borderline-1")
    parser.add_argument("--k-neighbors", type=int, default=5)
    parser.add_argument("--m-neighbors", type=int, default=10)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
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
    split_df.to_csv(args.out_dir / "borderline_smote_split_assignments.csv", index=False)

    resampled_counts = estimate_resampled_counts(
        x_train,
        y_train,
        args.random_state,
        args.smote_kind,
        args.k_neighbors,
        args.m_neighbors,
    )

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
            "oversampling": {
                "method": "BorderlineSMOTE",
                "kind": args.smote_kind,
                "k_neighbors": args.k_neighbors,
                "m_neighbors": args.m_neighbors,
                "applied_to": "train split only",
                "resampled_train_class_counts": resampled_counts,
            },
        }
    )

    label_encoder = LabelEncoder()
    y_train_encoded = pd.Series(label_encoder.fit_transform(y_train), index=y_train.index)
    y_val_encoded = pd.Series(label_encoder.transform(y_val), index=y_val.index)
    y_test_encoded = pd.Series(label_encoder.transform(y_test), index=y_test.index)

    models = build_models(
        args.random_state,
        class_count=len(label_encoder.classes_),
        kind=args.smote_kind,
        k_neighbors=args.k_neighbors,
        m_neighbors=args.m_neighbors,
    )
    validation_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    labels = sorted(y.unique())
    confusion_dir = args.out_dir / "borderline_smote_test_confusion_matrices"
    confusion_dir.mkdir(parents=True, exist_ok=True)

    for name, estimator in models.items():
        model = clone(estimator)
        if name.endswith("xgboost"):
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
            confusion_dir / f"{name}_normalized_test_confusion_matrix.png",
            f"Normalized test confusion matrix: {name}",
        )
        print(
            f"{name}: validation macro_f1={val_metrics['macro_f1']:.4f}, "
            f"test macro_f1={test_metrics['macro_f1']:.4f}"
        )

    validation_df = pd.DataFrame(validation_rows).sort_values(
        ["macro_f1", "balanced_accuracy", "weighted_f1"], ascending=False
    )
    test_df = pd.DataFrame(test_rows).set_index("model").loc[validation_df["model"]].reset_index()
    validation_df.to_csv(args.out_dir / "borderline_smote_validation_metrics.csv", index=False)
    test_df.to_csv(args.out_dir / "borderline_smote_test_metrics_ranked_by_validation.csv", index=False)

    best_name = str(validation_df.iloc[0]["model"])
    best_model = fitted_models[best_name]
    if best_name.endswith("xgboost"):
        test_pred_encoded = best_model.predict(x_test)
        test_pred = label_encoder.inverse_transform(test_pred_encoded.astype(int))
    else:
        test_pred = best_model.predict(x_test)

    report = classification_report(y_test, test_pred, labels=labels, zero_division=0)
    (args.out_dir / "borderline_smote_best_model_test_classification_report.txt").write_text(report, encoding="utf-8")
    save_confusion_matrix(
        y_test,
        np.asarray(test_pred),
        labels,
        args.out_dir / "borderline_smote_best_model_normalized_test_confusion_matrix.png",
        f"Best Borderline-SMOTE model on test set: {best_name}",
    )

    joblib.dump(
        {
            "model_name": best_name,
            "model": best_model,
            "feature_columns": feature_cols,
            "label_encoder": label_encoder if best_name.endswith("xgboost") else None,
            "oversampling": info["oversampling"],
        },
        args.out_dir / "borderline_smote_best_model.joblib",
    )

    summary = {
        **info,
        "models_trained": list(models.keys()),
        "best_model_by_validation_macro_f1": best_name,
        "best_validation_metrics": validation_df.iloc[0].to_dict(),
        "corresponding_test_metrics": test_df[test_df["model"] == best_name].iloc[0].to_dict(),
    }
    (args.out_dir / "borderline_smote_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_summary(
        args.out_dir / "borderline_smote_model_comparison_summary.md",
        validation_df,
        test_df,
        summary,
    )

    print("\nBest Borderline-SMOTE model by validation macro F1:", best_name)
    print(validation_df.to_string(index=False))
    print(f"\nWrote Borderline-SMOTE outputs to: {args.out_dir}")


if __name__ == "__main__":
    main()
