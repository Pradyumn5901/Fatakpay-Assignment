"""
================================================================================
 5-Fold Group Cross-Validation & Model Training Script
================================================================================
 Trains 15 models (3 tasks × 5 folds each) using GroupKFold grouped by call_id
 to ensure zero data leakage between train and test splits.

 Tasks evaluated:
   1. Profanity Detection (profanity_training.csv)
   2. Identity Verification Detection (verification_training.csv)
   3. Sensitive Financial Disclosure Detection (compliance_events_training.csv)

 Output:
   - Saves out-of-sample CV metrics (fold details + mean & std) to cross_validation.json
   - Retrains final 3 models on 100% of data and saves to models/
================================================================================
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline


# ── File Discovery Helpers ───────────────────────────────────────────────────

def find_csv_file(keyword: str) -> Path | None:
    """Find annotation CSV file by keyword."""
    search_dirs = [Path("annotations"), Path("csv"), Path("data"), Path(".")]
    for d in search_dirs:
        if d.exists():
            for f in d.glob("*.csv"):
                if keyword in f.name.lower():
                    return f.resolve()
            for f in d.rglob("*.csv"):
                if keyword in f.name.lower():
                    return f.resolve()
    return None


# ── Metric Computation Helper ────────────────────────────────────────────────

def evaluate_predictions(y_true: list[int] | np.ndarray, y_pred: list[int] | np.ndarray) -> dict[str, Any]:
    y_t = list(y_true)
    y_p = list(y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_t, y_p, average="binary", zero_division=0
    )
    acc = accuracy_score(y_t, y_p)
    cm = confusion_matrix(y_t, y_p, labels=[0, 1]).tolist()

    tp = int(cm[1][1])
    fp = int(cm[0][1])
    fn = int(cm[1][0])
    tn = int(cm[0][0])

    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "confusion_matrix": cm,
        "total_samples": len(y_t),
    }


# ── Build ML Pipeline Factory ─────────────────────────────────────────────────

def build_pipeline() -> Pipeline:
    """Create a TF-IDF + LogisticRegression pipeline."""
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                C=2.0,
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        ),
    ])


# ── Run 5-Fold Group Cross-Validation for One Task ───────────────────────────

def run_group_cv(
    df: pd.DataFrame,
    task_name: str,
    n_splits: int = 5,
) -> tuple[dict[str, Any], list[Pipeline]]:
    """Perform 5-fold cross-validation grouped by call_id.

    Returns:
      (cv_report_dict, list_of_5_trained_fold_models)
    """
    X = df["text"].astype(str).values
    y = df["label"].astype(int).values
    groups = df["call_id"].values

    gkf = GroupKFold(n_splits=n_splits)

    fold_metrics = []
    trained_fold_models = []
    all_y_true = []
    all_y_pred = []

    print(f"\n{'-'*65}")
    print(f"  Cross-Validating Task: {task_name} ({len(df)} utterances, {df['call_id'].nunique()} calls)")
    print(f"{'-'*65}")

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups), start=1):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # Train model for this fold
        pipe = build_pipeline()
        pipe.fit(X_train, y_train)
        trained_fold_models.append(pipe)

        # Predict out-of-sample test fold
        y_pred = pipe.predict(X_test)

        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)

        fold_eval = evaluate_predictions(y_test, y_pred)
        fold_eval["fold"] = fold_idx
        fold_eval["train_samples"] = len(X_train)
        fold_eval["test_samples"] = len(X_test)
        fold_metrics.append(fold_eval)

        print(
            f"  Fold {fold_idx}/5 -> Acc: {fold_eval['accuracy']:.4f} | "
            f"Prec: {fold_eval['precision']:.4f} | Rec: {fold_eval['recall']:.4f} | "
            f"F1: {fold_eval['f1']:.4f}  (TP={fold_eval['tp']}, FP={fold_eval['fp']}, FN={fold_eval['fn']})"
        )

    # Compute overall aggregated out-of-sample metrics
    overall_metrics = evaluate_predictions(all_y_true, all_y_pred)

    # Compute mean and standard deviation across the 5 folds
    acc_list = [m["accuracy"] for m in fold_metrics]
    prec_list = [m["precision"] for m in fold_metrics]
    rec_list = [m["recall"] for m in fold_metrics]
    f1_list = [m["f1"] for m in fold_metrics]

    cv_summary = {
        "task_name": task_name,
        "n_splits": n_splits,
        "total_utterances": len(df),
        "total_calls": int(df["call_id"].nunique()),
        "positive_utterances": int(y.sum()),
        "out_of_sample_overall": overall_metrics,
        "mean_metrics": {
            "accuracy_mean": round(float(np.mean(acc_list)), 4),
            "accuracy_std": round(float(np.std(acc_list)), 4),
            "precision_mean": round(float(np.mean(prec_list)), 4),
            "precision_std": round(float(np.std(prec_list)), 4),
            "recall_mean": round(float(np.mean(rec_list)), 4),
            "recall_std": round(float(np.std(rec_list)), 4),
            "f1_mean": round(float(np.mean(f1_list)), 4),
            "f1_std": round(float(np.std(f1_list)), 4),
        },
        "folds": fold_metrics,
    }

    print(f"  {'-'*55}")

    print(
        f"  Overall Out-of-Sample -> Acc: {overall_metrics['accuracy']:.4f} | "
        f"Prec: {overall_metrics['precision']:.4f} | Rec: {overall_metrics['recall']:.4f} | "
        f"F1: {overall_metrics['f1']:.4f}"
    )
    print(
        f"  5-Fold Mean ± Std    -> F1: {cv_summary['mean_metrics']['f1_mean']:.4f} ± "
        f"{cv_summary['mean_metrics']['f1_std']:.4f}"
    )

    return cv_summary, trained_fold_models


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 75)
    print(" 5-FOLD CROSS-VALIDATION & MODEL TRAINING PIPELINE")
    print("=" * 75)

    tasks_config = [
        ("Profanity Detection", "profanity", "profanity.joblib"),
        ("Identity Verification", "verification", "verification.joblib"),
        ("Sensitive Disclosure", "compliance", "compliance_events.joblib"),
    ]

    all_cv_reports = {}
    all_fold_models = {}
    total_models_trained = 0

    output_models_dir = Path("models")
    output_models_dir.mkdir(parents=True, exist_ok=True)

    for task_label, keyword, artifact_filename in tasks_config:
        csv_file = find_csv_file(keyword)
        if not csv_file:
            print(f"\nERROR: Could not find training CSV for keyword '{keyword}'!")
            sys.exit(1)

        print(f"\nLoading CSV from: {csv_file}")
        df = pd.read_csv(csv_file)

        # Run 5-fold cross-validation (trains 5 models per task)
        cv_summary, fold_models = run_group_cv(df, task_name=task_label, n_splits=5)
        total_models_trained += len(fold_models)

        all_cv_reports[task_label] = cv_summary
        all_fold_models[task_label] = fold_models

        # Retrain 1 final production model on 100% of data
        print(f"  Retraining final production model on 100% data ({len(df)} samples)...")
        final_pipeline = build_pipeline()
        final_pipeline.fit(df["text"].astype(str).values, df["label"].astype(int).values)
        total_models_trained += 1

        artifact_path = output_models_dir / artifact_filename
        artifact_data = {
            "model": final_pipeline,
            "task": task_label,
            "threshold": 0.5,
            "cv_f1_mean": cv_summary["mean_metrics"]["f1_mean"],
        }
        joblib.dump(artifact_data, artifact_path)
        print(f"  Saved production model artifact to: {artifact_path}")

    # Export complete results to cross_validation.json
    output_json_path = Path("cross_validation.json")
    final_output = {
        "pipeline": "TF-IDF (1,2) + LogisticRegression(C=2.0, class_weight='balanced')",
        "cv_method": "5-Fold GroupKFold (grouped by call_id)",
        "total_models_trained": total_models_trained,
        "tasks": all_cv_reports,
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print("\n" + "=" * 75)
    print(f" CROSS-VALIDATION COMPLETE!")
    print(f" Total Models Trained: {total_models_trained} (15 fold models + 3 final production models)")
    print(f" Full metrics saved to: {output_json_path.resolve()}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
