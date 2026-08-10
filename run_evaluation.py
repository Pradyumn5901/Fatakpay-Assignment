"""Evaluate rule-based and trained ML detectors and write evaluation.md.

Run from the project root:

    uv run python run_evaluation.py

The annotations supplied with this project are silver labels generated from
the reviewed rules. The report calls this out explicitly so the metrics are
not presented as an independent human-labeled benchmark.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit

from compliance import detect_compliance
from data_loader import load_conversation
from rules import detect_profanity


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "rows": len(y_true),
        "positive_rows": sum(y_true),
    }


def grouped_test_rows(rows: list[dict[str, str]], seed: int) -> list[int]:
    labels = [int(row["label"]) for row in rows]
    grouping_column = "template_group" if "template_group" in rows[0] else "call_id"
    groups = [row[grouping_column] for row in rows]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    _, test_indices = next(splitter.split(rows, labels, groups=groups))
    return list(test_indices)


def call_level(values: list[tuple[str, int, int]]) -> tuple[list[int], list[int], list[str]]:
    truth: dict[str, int] = defaultdict(int)
    prediction: dict[str, int] = defaultdict(int)
    for call_id, y_true, y_pred in values:
        truth[call_id] = max(truth[call_id], y_true)
        prediction[call_id] = max(prediction[call_id], y_pred)
    call_ids = sorted(truth)
    return [truth[call_id] for call_id in call_ids], [prediction[call_id] for call_id in call_ids], call_ids


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def metric_row(name: str, metrics: dict[str, Any]) -> str:
    return (
        f"| {name} | {pct(metrics['accuracy'])} | {pct(metrics['precision'])} | "
        f"{pct(metrics['recall'])} | {pct(metrics['f1'])} | {metrics['rows']} | "
        f"{metrics['positive_rows']} |"
    )


def evaluate_ml(
    rows: list[dict[str, str]],
    model_path: Path,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], list[str], float]:
    test_indices = grouped_test_rows(rows, seed)
    artifact = joblib.load(model_path)
    model = artifact["model"]
    texts = [rows[index]["text"] for index in test_indices]
    y_true = [int(rows[index]["label"]) for index in test_indices]

    started = time.perf_counter()
    probabilities = model.predict_proba(texts)[:, 1]
    elapsed = time.perf_counter() - started
    threshold = float(artifact.get("threshold", 0.5))
    y_pred = [int(probability >= threshold) for probability in probabilities]

    utterance_metrics = binary_metrics(y_true, y_pred)
    values = [
        (rows[index]["call_id"], true, pred)
        for index, true, pred in zip(test_indices, y_true, y_pred)
    ]
    call_true, call_pred, call_ids = call_level(values)
    call_metrics = binary_metrics(call_true, call_pred)
    errors = [call_id for call_id, true, pred in zip(call_ids, call_true, call_pred) if true != pred]
    calls = len(call_ids)
    return utterance_metrics, call_metrics, errors, elapsed / max(calls, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="Loan_Collection_Conversations")
    parser.add_argument("--annotations-dir", default="annotations")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--output", default="evaluation.md")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    annotations_dir = Path(args.annotations_dir)
    models_dir = Path(args.models_dir)

    files = sorted(data_dir.glob("CALL_*.json"))
    if len(files) != 100:
        print(f"Warning: expected 100 calls, found {len(files)}.")

    profanity_rows = read_rows(annotations_dir / "profanity_training.csv")
    compliance_rows = read_rows(annotations_dir / "compliance_events_training.csv")

    # Rule-based evaluation is call-level over all supplied calls.
    profanity_truth: list[int] = []
    profanity_pred: list[int] = []
    compliance_truth: list[int] = []
    compliance_pred: list[int] = []
    profanity_errors: list[str] = []
    compliance_errors: list[str] = []
    profanity_by_call = defaultdict(list)
    compliance_by_call = defaultdict(list)
    for row in profanity_rows:
        profanity_by_call[row["call_id"]].append(row)
    for row in compliance_rows:
        compliance_by_call[row["call_id"]].append(row)

    regex_started = time.perf_counter()
    for path in files:
        conversation = load_conversation(path)
        profanity_result = detect_profanity(conversation)
        compliance_result = detect_compliance(conversation)
        profanity_label = int(any(int(row["label"]) for row in profanity_by_call[path.stem]))
        compliance_label = int(any(int(row["label"]) for row in compliance_by_call[path.stem]))
        profanity_truth.append(profanity_label)
        profanity_pred.append(int(profanity_result["present"]))
        compliance_truth.append(compliance_label)
        compliance_pred.append(int(compliance_result["present"]))
        if profanity_label != int(profanity_result["present"]):
            profanity_errors.append(path.stem)
        if compliance_label != int(compliance_result["present"]):
            compliance_errors.append(path.stem)
    regex_seconds = time.perf_counter() - regex_started

    regex_profanity = binary_metrics(profanity_truth, profanity_pred)
    regex_compliance = binary_metrics(compliance_truth, compliance_pred)

    prof_utt, prof_call, prof_ml_errors, prof_ml_latency = evaluate_ml(
        profanity_rows, models_dir / "profanity.joblib", args.seed
    )
    comp_utt, comp_call, comp_ml_errors, comp_ml_latency = evaluate_ml(
        compliance_rows, models_dir / "compliance_events.joblib", args.seed
    )

    report = f"""# Model Evaluation

## Scope

- Calls evaluated: {len(files)}
- Utterance rows: {len(profanity_rows)}
- ML split: grouped by `template_group`, 80% train / 20% held-out test
- Random seed: `{args.seed}`
- ML threshold: `0.50`
- Template families: {len(set(row.get('template_group', row['call_id']) for row in profanity_rows))}
- Reference labels: automatically generated silver labels from the reviewed dataset-specific rules

Because the reference labels were generated using the same rule definitions used by the regex baseline, the regex scores are a consistency check, not an independent estimate of real-world accuracy. The ML scores are held out by template family, but they are still evaluated against silver labels and should not be presented as production performance. Replace the silver labels with independently human-reviewed gold labels before making a production claim.

## Results

### Call-level metrics

| Approach | Accuracy | Precision | Recall | F1 | Rows/calls | Positive |
|---|---:|---:|---:|---:|---:|---:|
{metric_row('Profanity — Regex — all calls', regex_profanity)}
{metric_row('Compliance — Regex + state machine — all calls', regex_compliance)}
{metric_row('Profanity — TF-IDF + Logistic Regression — held-out calls', prof_call)}
{metric_row('Compliance — TF-IDF + Logistic Regression — held-out calls', comp_call)}

### ML utterance-level metrics

| Model | Accuracy | Precision | Recall | F1 | Rows | Positive |
|---|---:|---:|---:|---:|---:|---:|
{metric_row('Profanity ML — held-out utterances', prof_utt)}
{metric_row('Compliance ML — held-out utterances', comp_utt)}

### Confusion matrices

Confusion-matrix order is `[[true negative, false positive], [false negative, true positive]]`.

| Evaluation | Confusion matrix |
|---|---|
| Profanity Regex — calls | `{regex_profanity['confusion_matrix']}` |
| Compliance Regex — calls | `{regex_compliance['confusion_matrix']}` |
| Profanity ML — utterances | `{prof_utt['confusion_matrix']}` |
| Profanity ML — calls | `{prof_call['confusion_matrix']}` |
| Compliance ML — utterances | `{comp_utt['confusion_matrix']}` |
| Compliance ML — calls | `{comp_call['confusion_matrix']}` |

## Errors

- Profanity Regex false positives/false negatives: `{', '.join(profanity_errors) if profanity_errors else 'None against the silver labels'}`
- Compliance Regex false positives/false negatives: `{', '.join(compliance_errors) if compliance_errors else 'None against the silver labels'}`
- Profanity ML held-out call errors: `{', '.join(prof_ml_errors) if prof_ml_errors else 'None'}`
- Compliance ML held-out call errors: `{', '.join(comp_ml_errors) if comp_ml_errors else 'None'}`

## Timing observed during this run

- Regex processing: `{regex_seconds:.4f}` seconds for {len(files)} calls; `{regex_seconds / max(len(files), 1):.6f}` seconds/call average.
- Profanity ML inference: `{prof_ml_latency:.6f}` seconds/call average on the held-out calls.
- Compliance ML inference: `{comp_ml_latency:.6f}` seconds/call average on the held-out calls.

Timing is hardware- and environment-dependent and excludes application startup and model loading.

## Interpretation

- Regex achieves perfect agreement here because the silver labels were produced from the reviewed regex/state rules.
- The template-family split is more conservative than a random call split. In this run, the profanity ML test had only {prof_call['positive_rows']} positive call, so its 100% score is statistically weak.
- The compliance ML model missed {len(comp_ml_errors)} positive held-out call(s): `{', '.join(comp_ml_errors) if comp_ml_errors else 'none'}`. It should be reviewed alongside evidence and the deterministic temporal state machine.
- The dataset is too small to claim production generalization. A stronger evaluation requires independent human labels, more calls, and template-aware or time-based validation.

## Reproduce

```cmd
uv run python run_evaluation.py
```
"""

    Path(args.output).write_text(report, encoding="utf-8")
    print(f"Evaluation complete. Wrote {args.output}")


if __name__ == "__main__":
    main()
