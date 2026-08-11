"""
================================================================================
 Loan Collection Conversation Analysis — 100% Self-Contained Colab Script
================================================================================
 This script is COMPLETELY STANDALONE with zero module dependencies on other .py files!
 Automatically searches and locates JSON calls, annotation CSVs, and model files
 in any folder structure (csv/, models/, Loan_Collection_Conversations/, annotations/, etc.).

 File Structure Supported (Flexibly auto-detected):
   /content/
   ├── colab.py
   ├── csv/       (or annotations/)  -> contains profanity_training.csv, compliance_events_training.csv
   └── models/    -> contains profanity.joblib, compliance_events.joblib, *.gguf, CALL_*.json (or in root)
================================================================================
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import joblib

# ───────────────────────────────────────────────────────────────────────────────
# 0. GPU DETECTION & SETUP
# ───────────────────────────────────────────────────────────────────────────────

def detect_gpu() -> bool:
    """Check if an NVIDIA GPU is available (Colab T4, etc.)."""
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            print(f"  [GPU] NVIDIA GPU detected")
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    print("  [GPU] No NVIDIA GPU detected — running on CPU")
    return False


HAS_GPU = detect_gpu()
N_GPU_LAYERS = -1 if HAS_GPU else 0


# ───────────────────────────────────────────────────────────────────────────────
# DYNAMIC FILE PATH AUTO-DISCOVERY
# ───────────────────────────────────────────────────────────────────────────────

def find_json_files() -> list[Path]:
    """Auto-detect call JSON files anywhere in the workspace."""
    search_dirs = [
        Path("Loan_Collection_Conversations"),
        Path("conversations"),
        Path("csv"),
        Path("models"),
        Path("data"),
        Path("."),
    ]
    found = set()
    for d in search_dirs:
        if d.exists():
            for f in d.glob("CALL_*.json"):
                found.add(f.resolve())
            for f in d.rglob("CALL_*.json"):
                found.add(f.resolve())
    return sorted(list(found), key=lambda p: p.name)


def find_csv_file(keyword: str) -> Path | None:
    """Auto-detect annotation CSV files by keyword (e.g. 'profanity', 'compliance')."""
    search_dirs = [
        Path("csv"),
        Path("annotations"),
        Path("data"),
        Path("models"),
        Path("."),
    ]
    for d in search_dirs:
        if d.exists():
            for f in d.glob("*.csv"):
                if keyword in f.name.lower():
                    return f.resolve()
            for f in d.rglob("*.csv"):
                if keyword in f.name.lower():
                    return f.resolve()
    return None


def find_model_file(extension: str, keyword: str = "") -> Path | None:
    """Auto-detect model files (.joblib or .gguf)."""
    search_dirs = [Path("models"), Path(".")]
    for d in search_dirs:
        if d.exists():
            for f in d.glob(f"*{extension}"):
                if keyword in f.name.lower():
                    return f.resolve()
            for f in d.rglob(f"*{extension}"):
                if keyword in f.name.lower():
                    return f.resolve()
    return None


# ───────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADER & TEXT NORMALIZATION (Standalone)
# ───────────────────────────────────────────────────────────────────────────────

REQUIRED_FIELDS = {"speaker", "text", "stime", "etime"}
VALID_SPEAKERS = {"Agent", "Customer"}


def normalize_text(text: str) -> str:
    """Return a simple normalized representation for regex matching."""
    return re.sub(r"\s+", " ", text.casefold()).strip()


def validate_conversation(conversation: Any) -> list[dict[str, Any]]:
    if not isinstance(conversation, list):
        raise ValueError("Conversation must be a JSON array.")

    cleaned: list[dict[str, Any]] = []
    for index, utterance in enumerate(conversation):
        if not isinstance(utterance, dict) or not REQUIRED_FIELDS.issubset(utterance):
            raise ValueError(f"Utterance {index} is missing required fields.")
        if utterance["speaker"] not in VALID_SPEAKERS:
            raise ValueError(f"Utterance {index} has an invalid speaker.")
        if not isinstance(utterance["text"], str) or not utterance["text"].strip():
            raise ValueError(f"Utterance {index} has empty text.")
        try:
            stime, etime = float(utterance["stime"]), float(utterance["etime"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Utterance {index} has invalid timestamps.") from exc
        if stime > etime:
            raise ValueError(f"Utterance {index} has stime after etime.")
        cleaned.append({**utterance, "stime": stime, "etime": etime})
    return cleaned


def load_conversation(source: str | Path | bytes) -> list[dict[str, Any]]:
    if isinstance(source, bytes):
        payload = json.loads(source.decode("utf-8-sig"))
    else:
        payload = json.loads(Path(source).read_text(encoding="utf-8-sig"))
    return validate_conversation(payload)


# ───────────────────────────────────────────────────────────────────────────────
# 2. RULE-BASED REGEX DETECTORS (Standalone)
# ───────────────────────────────────────────────────────────────────────────────

PROFANITY_PATTERNS = {
    "damn": re.compile(r"\bdamn\b", re.I),
    "freaking": re.compile(r"\bfreaking\b", re.I),
    "bullshit": re.compile(r"\bbullshit\b", re.I),
    "asshole": re.compile(r"\bassholes?\b", re.I),
    "idiot": re.compile(r"\bidiots?\b", re.I),
    "bloody idiot": re.compile(r"\bbloody\s+idiot\b", re.I),
    "shut up": re.compile(r"\bshut\s+up\b", re.I),
    "go to hell": re.compile(r"\bgo\s+to\s+hell\b", re.I),
    "what the hell": re.compile(r"\bwhat\s+the\s+hell\b", re.I),
    "whatever the hell": re.compile(r"\bwhatever\s+the\s+hell\b", re.I),
    "fuck": re.compile(r"\bf+[u*]+ck\w*\b", re.I),
    "for fuck's sake": re.compile(r"for\s+fuck'?s?\s+sake", re.I),
    "piece of shit": re.compile(r"piece\s+of\s+shit", re.I),
    "shit": re.compile(r"\bsh[i*!1]+t\b", re.I),
    "schedule my ass": re.compile(r"schedule\s+my\s+ass", re.I),
    "my ass": re.compile(r"\bmy\s+ass\b", re.I),
    "you assholes": re.compile(r"you\s+assholes?", re.I),
    "you idiots": re.compile(r"you\s+idiots?", re.I),
    "you damn fools": re.compile(r"you\s+damn\s+fools?", re.I),
    "why the hell": re.compile(r"why\s+the\s+(hell|heck)\b", re.I),
    "hell alone": re.compile(r"hell\s+alone\b", re.I),
    "bloody number": re.compile(r"bloody\s+number\b", re.I),
    "bloody": re.compile(r"\bbloody\b", re.I),
    "hell": re.compile(r"\bhell\b", re.I),
}

VERIFICATION_PATTERNS = [
    re.compile(r"\bdate of birth\b|\bdob\b", re.I),
    re.compile(r"\b(last four|four digits)\b.*\b(account|aadhaar|aadhar|id)\b", re.I),
    re.compile(r"\b(customer id|account number|aadhaar|aadhar|ssn)\b", re.I),
    re.compile(r"\bverify your identity\b|\bconfirm your identity\b", re.I),
]

DISCLOSURE_PATTERNS = [
    re.compile(r"\b(owe|owes|owed|dues?|outstanding|balance|unpaid amount)\b.*\brupees?\b", re.I),
    re.compile(r"\b(emi|payment|amount)\b.*\brupees?\b", re.I),
    re.compile(r"\b(account|loan|emi|payment)\b.*\b(default|overdue|bounced|failed|pending|unpaid)\b", re.I),
]


def is_verification_event(text: str) -> bool:
    return any(pattern.search(text) for pattern in VERIFICATION_PATTERNS)


def is_sensitive_disclosure(text: str, speaker: str) -> bool:
    return speaker == "Agent" and any(pattern.search(text) for pattern in DISCLOSURE_PATTERNS)


def run_regex_profanity(conversations: dict[str, list]) -> dict[str, list[int]]:
    """Return utterance-level profanity predictions (0/1) per call."""
    preds: dict[str, list[int]] = {}
    for call_id, conv in sorted(conversations.items()):
        call_preds = []
        for u in conv:
            norm_t = normalize_text(u["text"])
            has_prof = any(pat.search(norm_t) for pat in PROFANITY_PATTERNS.values())
            call_preds.append(1 if has_prof else 0)
        preds[call_id] = call_preds
    return preds


def run_regex_compliance(conversations: dict[str, list]) -> dict[str, list[int]]:
    """Return utterance-level compliance violation predictions (0/1) per call."""
    preds: dict[str, list[int]] = {}
    for call_id, conv in sorted(conversations.items()):
        call_preds = [0] * len(conv)
        verified = False
        for idx, u in enumerate(conv):
            text = u["text"]
            speaker = u["speaker"]

            if speaker == "Agent" and is_verification_event(text):
                verified = True

            if is_sensitive_disclosure(text, speaker):
                if not verified:
                    call_preds[idx] = 1

        preds[call_id] = call_preds
    return preds



# ───────────────────────────────────────────────────────────────────────────────
# 3. MACHINE LEARNING PIPELINE (Standalone with Cross-Version Compatibility)
# ───────────────────────────────────────────────────────────────────────────────

def _patch_classifier_attributes(model: Any) -> None:
    """Patch missing attributes on LogisticRegression for cross-version compatibility."""
    if hasattr(model, "named_steps"):
        for step_name, step_obj in model.named_steps.items():
            if not hasattr(step_obj, "multi_class"):
                setattr(step_obj, "multi_class", "auto")
    elif not hasattr(model, "multi_class"):
        setattr(model, "multi_class", "auto")


def predict_texts(texts: list[str], artifact: dict[str, Any]) -> list[dict[str, Any]]:
    model = artifact["model"]
    _patch_classifier_attributes(model)

    threshold = float(artifact.get("threshold", 0.5))

    try:
        if "vectorizer" in artifact:
            features = artifact["vectorizer"].transform(texts)
            probabilities = model.predict_proba(features)[:, 1]
        else:
            probabilities = model.predict_proba(texts)[:, 1]
        return [
            {"label": bool(prob >= threshold), "confidence": float(prob)}
            for prob in probabilities
        ]
    except Exception:
        # Fallback to direct predict() if version incompatibility affects predict_proba
        if "vectorizer" in artifact:
            features = artifact["vectorizer"].transform(texts)
            predictions = model.predict(features)
        else:
            predictions = model.predict(texts)
        return [
            {"label": bool(pred), "confidence": 1.0 if pred else 0.0}
            for pred in predictions
        ]


def run_ml_profanity(conversations: dict[str, list]) -> dict[str, list[int]] | None:
    model_path = find_model_file(".joblib", "profanity")
    if not model_path:
        print("  [ML] Profanity model file (profanity.joblib) not found.")
        return None

    print(f"  [ML] Found profanity model at: {model_path}")
    artifact = joblib.load(model_path)
    preds: dict[str, list[int]] = {}
    for call_id, conv in sorted(conversations.items()):
        results = predict_texts([u["text"] for u in conv], artifact)
        preds[call_id] = [1 if r["label"] else 0 for r in results]
    return preds


def run_ml_compliance(conversations: dict[str, list]) -> dict[str, list[int]] | None:
    model_path = find_model_file(".joblib", "compliance")
    if not model_path:
        print("  [ML] Compliance model file (compliance_events.joblib) not found.")
        return None

    print(f"  [ML] Found compliance model at: {model_path}")
    artifact = joblib.load(model_path)
    preds: dict[str, list[int]] = {}
    for call_id, conv in sorted(conversations.items()):
        results = predict_texts([u["text"] for u in conv], artifact)
        preds[call_id] = [1 if r["label"] else 0 for r in results]
    return preds


# ───────────────────────────────────────────────────────────────────────────────
# 4. LLM PIPELINE (Single-Utterance Attention Focus for 1.5B/3B Models)
# ───────────────────────────────────────────────────────────────────────────────

_UTT_PROFANITY_SYSTEM = """\
You are a binary profanity classifier.
Determine if the single utterance text contains EXPLICIT profanity or abusive words (e.g. damn, freaking, bullshit, asshole, idiot, shut up, go to hell, fuck, shit, bloody).

Do NOT flag mild frustration or payment demands. ONLY flag explicit vulgar words.
Respond ONLY with valid JSON: {"profane": true} or {"profane": false}
"""

_UTT_COMPLIANCE_SYSTEM = """\
You are a financial compliance auditor.
Determine if the Agent's single utterance is an unverified financial disclosure (stating loan dues, EMI amounts, or unpaid balance).

Do NOT flag general greetings or verification requests. ONLY flag financial disclosure of amounts/dues.
Respond ONLY with valid JSON: {"event": true} or {"event": false}
"""


_cached_llm = None
_cached_llm_path = None


def _load_llm_model(model_path: str) -> Any:
    global _cached_llm, _cached_llm_path
    if _cached_llm is not None and _cached_llm_path == model_path:
        return _cached_llm

    from llama_cpp import Llama

    n_ctx = int(os.environ.get("LLM_N_CTX", "2048"))
    verbose = os.environ.get("LLM_VERBOSE", "0") == "1"

    print(f"  [LLM] Loading GGUF with n_gpu_layers={N_GPU_LAYERS} "
          f"({'GPU offload' if N_GPU_LAYERS != 0 else 'CPU only'})")

    llm = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=N_GPU_LAYERS,
        verbose=verbose,
    )
    _cached_llm = llm
    _cached_llm_path = model_path
    return llm


def _classify_utterance_text(llm: Any, text: str, task: str) -> bool:
    sys_prompt = _UTT_PROFANITY_SYSTEM if task == "profanity" else _UTT_COMPLIANCE_SYSTEM
    user_prompt = f'Utterance Text: "{text}"'

    try:
        response = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=16,
            temperature=0.0,
        )
        raw = response["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
            return bool(data.get("profane", data.get("event", False)))
    except Exception:
        pass
    return False


def run_llm_task(
    conversations: dict[str, list],
    task: str,
) -> dict[str, list[int]] | None:
    gguf_path = find_model_file(".gguf")
    if not gguf_path:
        print("  [LLM] No .gguf model file found in models/ or workspace.")
        return None

    model_path = str(gguf_path)
    print(f"  [LLM] Found GGUF model at: {model_path}")

    try:
        llm = _load_llm_model(model_path)
    except Exception as exc:
        print(f"  [LLM] ERROR loading model: {exc}")
        return None

    preds: dict[str, list[int]] = {}
    total_calls = len(conversations)
    count = 0

    print(f"  [LLM] Running single-utterance binary classification for {task}...")

    for call_id, conv in sorted(conversations.items()):
        count += 1
        call_preds = []
        for u in conv:
            is_flagged = _classify_utterance_text(llm, u["text"], task)
            call_preds.append(1 if is_flagged else 0)
        preds[call_id] = call_preds

        if count % 10 == 0 or count == total_calls:
            print(f"    ... {task}: {count}/{total_calls} calls processed")

    return preds





# ───────────────────────────────────────────────────────────────────────────────
# 5. ANNOTATION LOADER & METRICS EVALUATOR (Standalone)
# ───────────────────────────────────────────────────────────────────────────────

def load_annotations(csv_path: str | Path) -> dict[str, list[int]]:
    annotations: dict[str, list[tuple[int, int]]] = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            call_id = row["call_id"]
            utt_idx = int(row["utterance_index"])
            label = int(row["label"])
            annotations.setdefault(call_id, []).append((utt_idx, label))

    result: dict[str, list[int]] = {}
    for call_id, pairs in annotations.items():
        pairs.sort(key=lambda x: x[0])
        result[call_id] = [label for _, label in pairs]
    return result


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)

    accuracy = (tp + tn) / len(y_true) if y_true else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "total": len(y_true),
    }


def print_confusion_matrix(name: str, task: str, metrics: dict):
    tp, fp, fn, tn = metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]
    print(f"\n  [{name}] {task}")
    print(f"  {'─'*50}")
    print(f"                    Predicted")
    print(f"                    Neg     Pos")
    print(f"    Actual Neg    {tn:>5}   {fp:>5}")
    print(f"    Actual Pos    {fn:>5}   {tp:>5}")
    print(f"  {'─'*50}")
    print(f"    Accuracy:  {metrics['accuracy']:.4f}  ({tp+tn}/{metrics['total']})")
    print(f"    Precision: {metrics['precision']:.4f}")
    print(f"    Recall:    {metrics['recall']:.4f}")
    print(f"    F1 Score:  {metrics['f1']:.4f}")


def print_header(title: str):
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}")


def evaluate_utterance_level(
    name: str,
    task: str,
    preds: dict[str, list[int]],
    ground_truth: dict[str, list[int]],
) -> dict[str, Any]:
    y_true = []
    y_pred = []
    for call_id in sorted(ground_truth.keys()):
        gt_labels = ground_truth[call_id]
        pred_labels = preds.get(call_id, [0] * len(gt_labels))
        min_len = min(len(gt_labels), len(pred_labels))
        y_true.extend(gt_labels[:min_len])
        y_pred.extend(pred_labels[:min_len])

    metrics = compute_metrics(y_true, y_pred)
    print_confusion_matrix(name, task, metrics)
    return metrics


# ───────────────────────────────────────────────────────────────────────────────
# 6. MAIN EXECUTION
# ───────────────────────────────────────────────────────────────────────────────

def main():
    print_header("LOAN COLLECTION CONVERSATION ANALYSIS — COLAB EVALUATION")
    print(f"  GPU Acceleration: {'ENABLED (T4)' if HAS_GPU else 'DISABLED (CPU)'}")

    # ── Auto-detect JSON conversations ────────────────────────────────────────
    json_paths = find_json_files()
    if not json_paths:
        print("  ERROR: No CALL_*.json files found anywhere in the workspace!")
        sys.exit(1)

    conversations: dict[str, list] = {}
    for p in json_paths:
        conversations[p.stem] = load_conversation(p)
    print(f"  Loaded {len(conversations)} conversations from workspace")

    # ── Auto-detect annotation CSVs ───────────────────────────────────────────
    profanity_csv = find_csv_file("profanity")
    compliance_csv = find_csv_file("compliance")

    if not profanity_csv or not compliance_csv:
        print("  ERROR: Could not locate annotation CSV files!")
        print("  Please make sure profanity_training.csv and compliance_events_training.csv exist.")
        sys.exit(1)

    print(f"  Profanity CSV: {profanity_csv}")
    print(f"  Compliance CSV: {compliance_csv}")

    profanity_gt = load_annotations(profanity_csv)
    compliance_gt = load_annotations(compliance_csv)

    all_metrics: dict[str, dict] = {}

    # ══════════════════════════════════════════════════════════════════════════
    #  APPROACH 1: Rule-Based (Regex)
    # ══════════════════════════════════════════════════════════════════════════
    print_header("APPROACH 1: Rule-Based (Regex)")
    t0 = time.time()

    regex_prof = run_regex_profanity(conversations)
    regex_comp = run_regex_compliance(conversations)

    t1 = time.time()
    print(f"  Completed in {t1 - t0:.2f}s")

    m1_prof = evaluate_utterance_level("Regex", "Profanity Detection", regex_prof, profanity_gt)
    m1_comp = evaluate_utterance_level("Regex", "Compliance Events", regex_comp, compliance_gt)
    all_metrics["Rule-Based (Regex)"] = {"profanity": m1_prof, "compliance": m1_comp, "time": t1 - t0}

    # ══════════════════════════════════════════════════════════════════════════
    #  APPROACH 2: Machine Learning (TF-IDF + LogReg)
    # ══════════════════════════════════════════════════════════════════════════
    print_header("APPROACH 2: Machine Learning (TF-IDF + LogReg)")
    t0 = time.time()

    ml_prof = run_ml_profanity(conversations)
    ml_comp = run_ml_compliance(conversations)

    t1 = time.time()

    if ml_prof and ml_comp:
        print(f"  Completed in {t1 - t0:.2f}s")
        m2_prof = evaluate_utterance_level("ML", "Profanity Detection", ml_prof, profanity_gt)
        m2_comp = evaluate_utterance_level("ML", "Compliance Events", ml_comp, compliance_gt)
        all_metrics["ML (TF-IDF+LogReg)"] = {"profanity": m2_prof, "compliance": m2_comp, "time": t1 - t0}
    else:
        print("  Skipped — trained .joblib models not found.")

    # ══════════════════════════════════════════════════════════════════════════
    #  APPROACH 3: LLM (Qwen2.5 / GGUF)
    # ══════════════════════════════════════════════════════════════════════════
    print_header("APPROACH 3: LLM (Qwen2.5 / GGUF)")
    t0 = time.time()

    llm_prof = run_llm_task(conversations, task="profanity")
    llm_comp = run_llm_task(conversations, task="compliance")

    t1 = time.time()

    if llm_prof and llm_comp:
        print(f"  Completed in {t1 - t0:.2f}s ({(t1-t0)/len(conversations):.1f}s per call)")
        m3_prof = evaluate_utterance_level("LLM", "Profanity Detection", llm_prof, profanity_gt)
        m3_comp = evaluate_utterance_level("LLM", "Compliance Events", llm_comp, compliance_gt)
        all_metrics["LLM (Qwen2.5)"] = {"profanity": m3_prof, "compliance": m3_comp, "time": t1 - t0}
    else:
        print("  Skipped — no .gguf model found.")

    # ══════════════════════════════════════════════════════════════════════════
    #  FINAL COMPARISON TABLE
    # ══════════════════════════════════════════════════════════════════════════
    print_header("FINAL COMPARISON — ALL APPROACHES")

    for task_label, task_key in [("Profanity Detection", "profanity"), ("Compliance Events", "compliance")]:
        print(f"\n  {task_label}:")
        print(f"    {'Approach':<25} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8}  "
              f"{'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5}  {'Time':>8}")
        print(f"    {'─'*90}")
        for name, data in all_metrics.items():
            m = data[task_key]
            print(f"    {name:<25} {m['accuracy']:>8.4f} {m['precision']:>8.4f} "
                  f"{m['recall']:>8.4f} {m['f1']:>8.4f}  "
                  f"{m['tp']:>5} {m['fp']:>5} {m['fn']:>5} {m['tn']:>5}  "
                  f"{data['time']:>7.2f}s")

    print(f"\n{'='*80}")
    print("  EVALUATION COMPLETE")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
