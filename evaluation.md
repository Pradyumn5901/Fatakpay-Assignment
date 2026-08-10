# Model Evaluation

## Scope

- Calls evaluated: 100
- Utterance rows: 790
- ML split: grouped by `template_group`, 80% train / 20% held-out test
- Random seed: `42`
- ML threshold: `0.50`
- Template families: 30
- Reference labels: automatically generated silver labels from the reviewed dataset-specific rules

Because the reference labels were generated using the same rule definitions used by the regex baseline, the regex scores are a consistency check, not an independent estimate of real-world accuracy. The ML scores are held out by template family, but they are still evaluated against silver labels and should not be presented as production performance. Replace the silver labels with independently human-reviewed gold labels before making a production claim.

## Results

### Call-level metrics

| Approach | Accuracy | Precision | Recall | F1 | Rows/calls | Positive |
|---|---:|---:|---:|---:|---:|---:|
| Profanity — Regex — all calls | 100.00% | 100.00% | 100.00% | 100.00% | 100 | 30 |
| Compliance — Regex + state machine — all calls | 100.00% | 100.00% | 100.00% | 100.00% | 100 | 20 |
| Profanity — TF-IDF + Logistic Regression — held-out calls | 100.00% | 100.00% | 100.00% | 100.00% | 18 | 1 |
| Compliance — TF-IDF + Logistic Regression — held-out calls | 72.22% | 100.00% | 37.50% | 54.55% | 18 | 8 |

### ML utterance-level metrics

| Model | Accuracy | Precision | Recall | F1 | Rows | Positive |
|---|---:|---:|---:|---:|---:|---:|
| Profanity ML — held-out utterances | 100.00% | 100.00% | 100.00% | 100.00% | 128 | 2 |
| Compliance ML — held-out utterances | 96.09% | 100.00% | 37.50% | 54.55% | 128 | 8 |

### Confusion matrices

Confusion-matrix order is `[[true negative, false positive], [false negative, true positive]]`.

| Evaluation | Confusion matrix |
|---|---|
| Profanity Regex — calls | `[[70, 0], [0, 30]]` |
| Compliance Regex — calls | `[[80, 0], [0, 20]]` |
| Profanity ML — utterances | `[[126, 0], [0, 2]]` |
| Profanity ML — calls | `[[17, 0], [0, 1]]` |
| Compliance ML — utterances | `[[120, 0], [5, 3]]` |
| Compliance ML — calls | `[[10, 0], [5, 3]]` |

## Errors

- Profanity Regex false positives/false negatives: `None against the silver labels`
- Compliance Regex false positives/false negatives: `None against the silver labels`
- Profanity ML held-out call errors: `None`
- Compliance ML held-out call errors: `CALL_0007, CALL_0013, CALL_0019, CALL_0023, CALL_0038`

## Timing observed during this run

- Regex processing: `0.0315` seconds for 100 calls; `0.000315` seconds/call average.
- Profanity ML inference: `0.000474` seconds/call average on the held-out calls.
- Compliance ML inference: `0.000281` seconds/call average on the held-out calls.

Timing is hardware- and environment-dependent and excludes application startup and model loading.

## Interpretation

- Regex achieves perfect agreement here because the silver labels were produced from the reviewed regex/state rules.
- The template-family split is more conservative than a random call split. In this run, the profanity ML test had only 1 positive call, so its 100% score is statistically weak.
- The compliance ML model missed 5 positive held-out call(s): `CALL_0007, CALL_0013, CALL_0019, CALL_0023, CALL_0038`. It should be reviewed alongside evidence and the deterministic temporal state machine.
- The dataset is too small to claim production generalization. A stronger evaluation requires independent human labels, more calls, and template-aware or time-based validation.

## Reproduce

```cmd
uv run python run_evaluation.py
```
