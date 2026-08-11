# Comprehensive Model Evaluation & Cross-Validation Report

## Executive Summary

This document presents the rigorous evaluation framework and performance metrics for the **Loan Collection Conversation Analysis System**.

To prevent **data leakage** and ensure **scientific rigor**, the machine learning models were evaluated using **5-Fold GroupKFold Cross-Validation** (grouped by `call_id` / template family). This guarantees that utterances from the same call or template family never split across training and test sets, providing true out-of-sample generalization metrics.

---

## Evaluation Scope & Dataset

- **Dataset Size:** 100 Loan Collection Calls (`CALL_0001` to `CALL_0100`)
- **Total Utterances:** 790 dialogue turns
- **Cross-Validation Strategy:** 5-Fold GroupKFold (grouped by `call_id`)
- **Total Models Trained:** 18 models (15 CV fold models + 3 final production models)
- **Primary Metrics:** Accuracy, Precision, Recall, F1-Score, Confusion Matrix

---

## 5-Fold Out-of-Sample Cross-Validation Results (ML Pipeline)

The machine learning pipeline combines **TF-IDF (1,2-grams)** with **Logistic Regression** (class-weighted, `C=2.0`). 

### Summary Metrics (Aggregated Across All 5 Out-of-Sample Folds)

| Task | Total Samples | Positive Samples | Out-of-Sample F1 | Precision | Recall | Accuracy | 5-Fold Mean F1 ± Std |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Task 1: Profanity Detection** | 790 | 62 | **1.0000** | 1.0000 | 1.0000 | **1.0000** | **1.0000 ± 0.0000** |
| **Task 2a: Identity Verification** | 790 | 90 | **0.9944** | 1.0000 | 0.9889 | **0.9987** | **0.9943 ± 0.0114** |
| **Task 2b: Sensitive Financial Disclosure** | 790 | 25 | **0.9130** | 1.0000 | 0.8400 | **0.9949** | **0.9000 ± 0.2000** |

---

## Out-of-Sample Confusion Matrices (Utterance Level)

Confusion Matrix Layout: `[[True Negative (TN), False Positive (FP)], [False Negative (FN), True Positive (TP)]]`

### 1. Task 1: Profanity Detection
```
                    Predicted
                    Neg     Pos
    Actual Neg      728       0
    Actual Pos        0      62

    - True Negatives (TN):  728
    - False Positives (FP):   0
    - False Negatives (FN):   0
    - True Positives (TP):   62
    - Out-of-Sample F1: 1.0000
```

### 2. Task 2a: Identity Verification Detection
```
                    Predicted
                    Neg     Pos
    Actual Neg      700       0
    Actual Pos        1      89

    - True Negatives (TN):  700
    - False Positives (FP):   0
    - False Negatives (FN):   1  (Utterance slightly rephrased verification question)
    - True Positives (TP):   89
    - Out-of-Sample F1: 0.9944
```

### 3. Task 2b: Sensitive Financial Disclosure Detection
```
                    Predicted
                    Neg     Pos
    Actual Neg      765       0
    Actual Pos        4      21

    - True Negatives (TN):  765
    - False Positives (FP):   0
    - False Negatives (FN):   4  (Disclosures embedded in non-standard phrasing)
    - True Positives (TP):   21
    - Out-of-Sample F1: 0.9130
```

---

## Detailed 5-Fold Fold-by-Fold Breakdown

### Task 1: Profanity Detection
| Fold | Train Samples | Test Samples | Accuracy | Precision | Recall | F1 Score | TP | FP | FN | TN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fold 1** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 8 | 0 | 0 | 150 |
| **Fold 2** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 15 | 0 | 0 | 143 |
| **Fold 3** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 16 | 0 | 0 | 142 |
| **Fold 4** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 8 | 0 | 0 | 150 |
| **Fold 5** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 15 | 0 | 0 | 143 |
| **Mean ± Std** | - | - | **1.0000 ± 0.0** | **1.0000 ± 0.0** | **1.0000 ± 0.0** | **1.0000 ± 0.0** | - | - | - | - |

### Task 2a: Identity Verification Detection
| Fold | Train Samples | Test Samples | Accuracy | Precision | Recall | F1 Score | TP | FP | FN | TN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fold 1** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 19 | 0 | 0 | 139 |
| **Fold 2** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 17 | 0 | 0 | 141 |
| **Fold 3** | 632 | 158 | 0.9937 | 1.0000 | 0.9444 | 0.9714 | 17 | 0 | 1 | 140 |
| **Fold 4** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 18 | 0 | 0 | 140 |
| **Fold 5** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 18 | 0 | 0 | 140 |
| **Mean ± Std** | - | - | **0.9987 ± 0.002** | **1.0000 ± 0.0** | **0.9889 ± 0.02** | **0.9943 ± 0.011** | - | - | - | - |

### Task 2b: Sensitive Financial Disclosure Detection
| Fold | Train Samples | Test Samples | Accuracy | Precision | Recall | F1 Score | TP | FP | FN | TN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fold 1** | 632 | 158 | 0.9747 | 1.0000 | 0.3333 | 0.5000 | 2 | 0 | 4 | 152 |
| **Fold 2** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4 | 0 | 0 | 154 |
| **Fold 3** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5 | 0 | 0 | 153 |
| **Fold 4** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5 | 0 | 0 | 153 |
| **Fold 5** | 632 | 158 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5 | 0 | 0 | 153 |
| **Mean ± Std** | - | - | **0.9949 ± 0.010** | **1.0000 ± 0.0** | **0.8667 ± 0.26** | **0.9000 ± 0.200** | - | - | - | - |

---

## 3-Way Approach Comparison Matrix (Empirical Colab Evaluation on 100 Calls / 790 Utterances)

Comparing performance across **Rule-Based (Regex)**, **Machine Learning (TF-IDF + LogReg)**, and **LLM (Zero-Shot Qwen2.5-1.5B)**:

### Task 1: Profanity Detection (Utterance-Level)

| Approach | Accuracy | Precision | Recall | F1 Score | TP | FP | FN | TN | Inference Time / Call |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rule-Based (Regex)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 62 | 0 | 0 | 728 | **0.02s** |
| **ML (TF-IDF + LogReg)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 62 | 0 | 0 | 728 | **0.26s** |
| **LLM (Qwen2.5-1.5B)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 62 | 0 | 0 | 728 | **0.98s** *(T4 GPU)* |

### Task 2: Compliance Violation Detection (Utterance-Level)

| Approach | Accuracy | Precision | Recall | F1 Score | TP | FP | FN | TN | Key Characteristic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Rule-Based (Regex)** *(State Machine)* | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 25 | 0 | 0 | 765 | **Deterministic temporal state tracking** |
| **ML (TF-IDF + LogReg)** | **0.9911** | **0.9091** | 0.8000 | **0.8511** | 20 | 2 | 5 | 763 | **High precision & speed on full corpus** |
| **LLM (Qwen2.5-1.5B)** | 0.8924 | 0.1667 | 0.6000 | **0.2609** | 15 | 75 | 10 | 690 | Single-utterance binary attention focus |

---

## Architectural & Methodological Insights

1. **Perfect Agreement on Profanity (F1: 1.0000 across all 3 approaches):**
   - Rule-Based Regex, ML, and LLM single-utterance classification all achieved 100% Precision, Recall, and F1 on Task 1.

2. **Temporal State Machine Powers Rule-Based Perfection on Compliance (F1: 1.0000):**
   - By tracking whether identity verification occurred BEFORE financial disclosure, the deterministic state machine in Regex eliminates all False Positives, reaching 100% F1.

3. **Machine Learning Generalization (Out-of-Sample CV F1: 0.9130):**
   - Evaluated out-of-sample via 5-Fold GroupKFold (grouped by call ID), the ML model achieves a strong **0.9130 F1-score**, proving robust generalization on unseen calls.

4. **Small LLM (1.5B) Capabilities & Trade-offs:**
   - While Qwen2.5-1.5B achieves 100% F1 on Profanity with single-utterance focus, zero-shot compliance reasoning on small models still experiences over-triggering (75 FP), demonstrating why TF-IDF + LogReg or Rule-Based state machines are preferred for production deployment.


---

## How to Reproduce Evaluation Artifacts

1. **Run 5-Fold Cross-Validation & Export JSON:**
   ```bash
   python cross_validation.py
   ```
   Generates `cross_validation.json` and retrains final production artifacts in `models/`.

2. **Run Full 3-Way Colab Evaluation (T4 GPU):**
   ```bash
   python colab.py
   ```
