# Solutions Guide – Loan Collection Conversation Analysis
## FatakPay AI/ML Engineer Assignment

---

## Table of Contents

1. [Project Setup & Dataset Preparation](#1-project-setup--dataset-preparation)
2. [Task 1 – Profanity Detection](#2-task-1--profanity-detection)
   - [Approach A: Rule-Based (Regex)](#approach-a-rule-based-regex)
   - [Approach B: Machine Learning](#approach-b-machine-learning)
   - [Approach C: Large Language Model (LLM)](#approach-c-large-language-model-llm)
3. [Task 2 – Privacy & Compliance Violation Detection](#3-task-2--privacy--compliance-violation-detection)
   - [Approach A: Rule-Based (Regex)](#approach-a-rule-based-regex-1)
   - [Approach B: Machine Learning](#approach-b-machine-learning-1)
   - [Approach C: Large Language Model (LLM)](#approach-c-large-language-model-llm-1)
4. [Comparative Analysis](#4-comparative-analysis)
5. [Streamlit Application](#5-streamlit-application)
6. [Production Recommendations](#6-production-recommendations)
7. [Repository Structure](#7-repository-structure)

---

## 1. Project Setup & Dataset Preparation

### Environment Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**`requirements.txt`**
```
streamlit>=1.30.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
transformers>=4.35.0
torch>=2.0.0
openai>=1.0.0
better-profanity>=0.7.0
nltk>=3.8.0
spacy>=3.7.0
sentence-transformers>=2.2.0
joblib>=1.3.0
pytest>=7.4.0
tqdm>=4.66.0
python-dotenv>=1.0.0
```

### Dataset Loading & Parsing

**File:** `utils/data_loader.py`

```python
import json
from pathlib import Path
from typing import List, Dict

def load_conversation(filepath: str) -> Dict:
    """Load a single JSON conversation file."""
    with open(filepath, "r", encoding="utf-8") as f:
        utterances = json.load(f)
    call_id = Path(filepath).stem   # e.g. "CALL_0001"
    return {"call_id": call_id, "utterances": utterances}

def load_all_conversations(data_dir: str) -> List[Dict]:
    """Load all JSON files from a directory."""
    conversations = []
    for filepath in sorted(Path(data_dir).glob("*.json")):
        conversations.append(load_conversation(str(filepath)))
    return conversations

def get_utterances_by_speaker(conversation: Dict, speaker: str) -> List[Dict]:
    """Filter utterances by speaker (Agent or Customer)."""
    return [u for u in conversation["utterances"] if u["speaker"] == speaker]
```

> **Reasoning:** A clean data loader decouples I/O from detection logic, making each approach independently testable. Using `Path.stem` extracts the Call ID directly from the filename as required by the assignment.

---

## 2. Task 1 – Profanity Detection

**Goal:** Identify all Call IDs where either the Agent or Customer used profane or abusive language, and clearly distinguish which speaker used it.

---

### Approach A: Rule-Based (Regex)

#### Core Idea

Maintain a curated lexicon of profane/abusive terms — including common obfuscations like `f**k`, `sh!t` — and match them against each utterance using regex with word-boundary anchors to minimize false positives.

#### Implementation

**File:** `solutions/task1/rule_based.py`

```python
import re
from typing import Dict, List, Tuple

# ── Profanity Lexicon ──────────────────────────────────────────────────────────
# Covers direct words + common letter substitutions (a→@, i→1, e→3, o→0)
PROFANITY_PATTERNS = [
    r"\bf+[u\*]+c+k+\w*\b",            # fuck, f**k, fck, fucker
    r"\bs+[h\*]+[i1\*]+t+\w*\b",       # shit, sh*t, shite
    r"\bb+[i1\*]+t+c+h+\w*\b",         # bitch, b1tch
    r"\ba+s+s+h+o+l+e+\w*\b",          # asshole
    r"\ba+s+s+\b",                      # ass (standalone)
    r"\bd+[a@\*]+m+n+\w*\b",           # damn, d@mn
    r"\bc+[u\*]+n+t+\w*\b",            # cunt
    r"\bb+[a@\*]+s+t+[a@\*]+r+d+\w*\b", # bastard
    r"\bs+t+[u\*]+p+[i1\*]+d+\w*\b",   # stupid
    r"\bi+d+[i1\*]+o+t+\w*\b",         # idiot
    # Hindi/Hinglish abusive terms (common in Indian loan collection context)
    r"\bm+[a@]+d+[a@]+r+c+h+o+d+\w*\b",
    r"\bb+[e3]+h+n+c+h+o+d+\w*\b",
    r"\bs+[a@]+l+[a@]+\b",              # sala/saala
    r"\bk+[a@]+m+[i1]+n+[a@]\b",       # kamina
    r"\bh+[a@]+r+[a@]+m+[i1]+\b",      # harami
    r"\bc+h+[u\*]+t+[i1\*]+y+[a@]+\b", # chutiya
    r"\bg+[a@]+n+d+[u\*]+\b",          # gandu
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in PROFANITY_PATTERNS]


def detect_profanity_in_text(text: str) -> Tuple[bool, List[str]]:
    """Returns (is_profane, list_of_matched_terms)."""
    matched = []
    for pattern in COMPILED_PATTERNS:
        found = pattern.findall(text)
        matched.extend(found)
    return len(matched) > 0, matched


def analyze_conversation(conversation: Dict) -> Dict:
    result = {
        "call_id": conversation["call_id"],
        "agent_profanity": False,
        "customer_profanity": False,
        "agent_snippets": [],
        "customer_snippets": [],
    }
    for utterance in conversation["utterances"]:
        is_profane, matches = detect_profanity_in_text(utterance["text"])
        if is_profane:
            entry = {
                "speaker": utterance["speaker"],
                "text": utterance["text"],
                "matched_terms": matches,
                "stime": utterance["stime"],
                "etime": utterance["etime"],
            }
            if utterance["speaker"] == "Agent":
                result["agent_profanity"] = True
                result["agent_snippets"].append(entry)
            else:
                result["customer_profanity"] = True
                result["customer_snippets"].append(entry)
    return result


def run_on_dataset(conversations: List[Dict]) -> List[Dict]:
    return [analyze_conversation(c) for c in conversations]
```

#### Key Design Decisions & Reasoning

| Decision | Reasoning |
|---|---|
| **Word-boundary anchors (`\b`)** | Prevents matching "classic" when targeting "ass". Drastically reduces false positives. |
| **Obfuscation patterns** | Users type `f**k` or `sh!t`; capturing letter substitutions is critical for recall. |
| **Hindi/Hinglish terms** | Indian loan collection context — agents/customers commonly use Hindi abusive terms. |
| **Pre-compile patterns** | `re.compile()` at module load time improves runtime performance across thousands of calls. |
| **Per-utterance `stime`/`etime`** | Allows compliance reviewers to pinpoint the exact moment in the call recording. |

#### Limitations
- Cannot detect context-dependent abuse (e.g., "you animal" used as an insult).
- Requires manual updates as new slang emerges.
- May miss heavily obfuscated text (e.g., "fvck", "b!tch" with unusual substitutions).

---

### Approach B: Machine Learning

#### Core Idea

Train a binary text classifier (toxic / not-toxic) at the utterance level. Use a public labeled dataset (Jigsaw Toxic Comments) combined with self-annotated utterances from the call data. Apply utterance-by-utterance and aggregate results per speaker.

#### Dataset Preparation

```
Data Sources:
1. Jigsaw Toxic Comment Classification Dataset (Kaggle) — ~150k labeled comments
2. HateXplain Dataset — hate speech & offensive language annotations
3. Self-annotated utterances from the provided call dataset (weak labels from rule-based, manually corrected)
```

**Annotation Guidelines (for self-labeling):**
- Label `1` (profane): direct slurs, sexually explicit language, threatening language, derogatory insults.
- Label `0` (clean): professional language, neutral statements, mild frustration without slurs.
- Ambiguous cases (mild words like "stupid" without aggression) → default `0`; document the decision.

#### Implementation

**File:** `solutions/task1/ml_model.py`

```python
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report
import joblib, re
from typing import Dict, List

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def build_tfidf_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=preprocess_text,
            ngram_range=(1, 3),     # unigrams, bigrams, trigrams
            max_features=50_000,
            sublinear_tf=True,      # log normalization
            min_df=2,
        )),
        ("clf", LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced"
        )),
    ])

def train_model(df: pd.DataFrame) -> Pipeline:
    """df must have 'text' (str) and 'label' (0/1) columns."""
    X, y = df["text"].astype(str), df["label"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = build_tfidf_pipeline()
    pipeline.fit(X_train, y_train)
    print(classification_report(y_test, pipeline.predict(X_test),
                                target_names=["clean", "profane"]))
    cv = cross_val_score(pipeline, X, y, cv=5, scoring="f1")
    print(f"5-Fold CV F1: {cv.mean():.3f} ± {cv.std():.3f}")
    return pipeline

def save_model(pipeline: Pipeline, path: str = "models/profanity_ml.pkl"):
    joblib.dump(pipeline, path)

def load_model(path: str = "models/profanity_ml.pkl") -> Pipeline:
    return joblib.load(path)

def predict_utterance(pipeline: Pipeline, text: str) -> Dict:
    label = pipeline.predict([text])[0]
    prob = None
    if hasattr(pipeline.named_steps["clf"], "predict_proba"):
        prob = pipeline.predict_proba([text])[0][1]
    return {"is_profane": bool(label), "confidence": prob}

def analyze_conversation_ml(conversation: Dict, pipeline: Pipeline) -> Dict:
    result = {
        "call_id": conversation["call_id"],
        "agent_profanity": False,
        "customer_profanity": False,
        "agent_snippets": [],
        "customer_snippets": [],
    }
    for u in conversation["utterances"]:
        pred = predict_utterance(pipeline, u["text"])
        if pred["is_profane"]:
            entry = {**u, "confidence": pred["confidence"]}
            if u["speaker"] == "Agent":
                result["agent_profanity"] = True
                result["agent_snippets"].append(entry)
            else:
                result["customer_profanity"] = True
                result["customer_snippets"].append(entry)
    return result
```

#### Feature Engineering Rationale

| Feature | Reasoning |
|---|---|
| **TF-IDF with n-grams (1–3)** | Captures multi-word profane phrases like "son of a bitch" or "go to hell". |
| **`sublinear_tf=True`** | Dampens very frequent neutral words; focuses weight on discriminative terms. |
| **`class_weight="balanced"`** | Profane utterances are rare in call data; balancing prevents all-clean prediction. |
| **Logistic Regression** | Interpretable, fast inference, works well with sparse TF-IDF features. |

#### Advanced Option: Transformer-Based Model (Zero-Shot Transfer)

```python
from transformers import pipeline as hf_pipeline

def build_transformer_detector():
    """
    Pre-trained toxic text classifier from HuggingFace Hub.
    No fine-tuning required — zero-shot transfer from Jigsaw dataset.
    Model: unitary/toxic-bert
    """
    return hf_pipeline(
        "text-classification",
        model="unitary/toxic-bert",
        tokenizer="unitary/toxic-bert",
        top_k=None,
    )

def predict_with_transformer(classifier, text: str) -> Dict:
    result = classifier(text[:512])[0]   # truncate to model max length
    toxic_score = next(r["score"] for r in result if r["label"] == "toxic")
    return {"is_profane": toxic_score > 0.5, "confidence": toxic_score}
```

> **Why `unitary/toxic-bert`?** It is fine-tuned specifically on the Jigsaw Toxic Comments dataset. It understands context (not just keyword presence), handles negation, and generalises to subtle abuse — all without any annotation effort.

#### Limitations
- TF-IDF model fails on unseen slang or heavy code-switching (English + Hindi in one sentence).
- Transformer model has higher latency (~200–400ms per utterance on CPU).
- Supervised approach requires labeled data — annotation effort is non-trivial.

---

### Approach C: Large Language Model (LLM)

#### Core Idea

Use an LLM (GPT-4o-mini, Gemini 1.5 Flash) with a carefully engineered system prompt and few-shot examples to classify profanity. LLMs natively understand context, sarcasm, code-switching, and cultural nuances — all critical for the Indian loan collection domain.

#### Implementation

**File:** `solutions/task1/llm_detector.py`

```python
import openai, json
from typing import Dict, List

SYSTEM_PROMPT = """
You are a compliance analyst for a loan collection call center in India.
Detect profane, abusive, or disrespectful language in call transcripts.

PROFANE/ABUSIVE LANGUAGE includes:
- Direct profanity or slurs (English, Hindi, or transliterated Hinglish)
- Threatening language directed at a person
- Sexually explicit language
- Derogatory insults used aggressively
Do NOT flag professional firmness or assertive debt-collection language.

OUTPUT FORMAT: Respond ONLY with valid JSON — no text outside the JSON.
{
  "agent_profanity": true | false,
  "customer_profanity": true | false,
  "agent_snippets": ["exact quote", ...],
  "customer_snippets": ["exact quote", ...],
  "reasoning": "brief explanation"
}
"""

FEW_SHOT = """
EXAMPLE 1:
Agent: "Sir, your payment is overdue."
Customer: "Tum log chor ho! Harami kahin ke!"
Agent: "Sir, please calm down."
Output: {"agent_profanity": false, "customer_profanity": true, "agent_snippets": [], "customer_snippets": ["Tum log chor ho! Harami kahin ke!"], "reasoning": "Customer used 'harami' — a Hindi abusive term."}

EXAMPLE 2:
Agent: "You stupid fool, just pay the damn money!"
Customer: "I'll pay next week."
Output: {"agent_profanity": true, "customer_profanity": false, "agent_snippets": ["You stupid fool, just pay the damn money!"], "customer_snippets": [], "reasoning": "Agent used 'stupid fool' as a direct insult."}

EXAMPLE 3:
Agent: "Your EMI of Rs. 5000 is due."
Customer: "Yes, I understand."
Output: {"agent_profanity": false, "customer_profanity": false, "agent_snippets": [], "customer_snippets": [], "reasoning": "No profane language detected."}
"""

def format_transcript(utterances: List[Dict]) -> str:
    return "\n".join(f"{u['speaker']}: \"{u['text']}\"" for u in utterances)

def detect_profanity_llm(conversation: Dict, client: openai.OpenAI,
                          model: str = "gpt-4o-mini") -> Dict:
    transcript = format_transcript(conversation["utterances"])
    user_msg = f"{FEW_SHOT}\n\nNow analyze:\n\n{transcript}"
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        result = json.loads(response.choices[0].message.content)
        result["call_id"] = conversation["call_id"]
        return result
    except Exception as e:
        return {"call_id": conversation["call_id"], "error": str(e),
                "agent_profanity": False, "customer_profanity": False}
```

#### Prompt Design Rationale

| Design Choice | Reasoning |
|---|---|
| **System prompt sets role as "compliance analyst"** | Grounds the model in context; reduces hallucination and irrelevant output. |
| **JSON-only output enforced** | `response_format={"type": "json_object"}` makes parsing reliable. |
| **3 few-shot examples** | Covers Agent-profane, Customer-profane, and Clean cases; calibrates the decision boundary. |
| **`temperature=0`** | Profanity detection is deterministic, not creative. |
| **Hindi/Hinglish in examples** | Primes the LLM to flag Hindi abusive terms — critical for the Indian context. |
| **"reasoning" field** | Creates an audit trail; enables human review of borderline cases. |

#### Cost Considerations

| Model | Input / Output (per 1M tokens) | Recommendation |
|---|---|---|
| GPT-4o-mini | $0.15 / $0.60 | **Best cost/performance** |
| Gemini 1.5 Flash | $0.075 / $0.30 | Cheapest option |
| GPT-4o | $2.50 / $10.00 | Validation only |
| Claude 3 Haiku | $0.25 / $1.25 | Good balance |

> **Estimated cost:** ~500–1500 tokens per call → **~$0.001–$0.003 per call** with GPT-4o-mini.

#### Limitations
- API latency: 1–3 seconds per call (not suitable for real-time monitoring).
- Internet + API key dependency — not fully air-gapped.
- At scale (10k calls/day): ~$10–30/day in API costs.
- Even with `json_object` enforcement, occasional parsing failures require error handling.

---

## 3. Task 2 – Privacy & Compliance Violation Detection

**Goal:** Identify Call IDs where the Agent shares sensitive financial information **before** the customer's identity is verified.

**Key Insight:** This is a **temporal ordering problem**. We must detect:
1. Did identity verification occur?
2. Did the Agent disclose sensitive financial information?
3. Did #2 happen **before** #1 in the conversation timeline?

---

### Approach A: Rule-Based (Regex)

#### Core Idea

Define two distinct pattern sets — one for identity verification signals and one for financial disclosures. Walk through utterances **chronologically**. If an Agent utterance matches a financial disclosure pattern **before** any identity verification utterance is detected, flag a violation.

#### Implementation

**File:** `solutions/task2/rule_based.py`

```python
import re
from typing import Dict, List, Tuple

IDENTITY_VERIFICATION_PATTERNS = [
    # Date of Birth
    r"\bdate\s+of\s+birth\b",
    r"\bjanm\s+tithi\b",                     # Hindi: date of birth
    r"\b\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}\b",  # date formats like 15/03/1990
    # Address
    r"\baddress\b",
    r"\bpin\s*code\b", r"\bpincode\b",
    # Identity Documents
    r"\bcustomer\s+id\b",
    r"\baccount\s+number\b",
    r"\baadhaar\b", r"\baadhar\b",
    r"\bpan\s+(?:card|number)\b",
    r"\bregistered\s+(?:mobile|phone|email)\b",
    # Verification Actions
    r"\bverif(?:y|ied|ication)\b",
    r"\bconfirm\s+(?:your\s+)?(?:identity|details|information)\b",
    r"\botp\b",
    r"\bsecur(?:ity|e)\s+(?:question|code)\b",
]

SENSITIVE_FINANCIAL_PATTERNS = [
    # Balances & Dues
    r"\boutstanding\s+(?:balance|amount|dues?)\b",
    r"\bdue\s+amount\b", r"\boverdue\b",
    r"\bpending\s+(?:payment|amount|emi)\b",
    # Loan Details
    r"\bloan\s+(?:amount|balance|status|number|account)\b",
    r"\bprincipal\s+(?:amount|balance)\b",
    r"\bsanctioned\s+amount\b",
    # EMI
    r"\bemi\b", r"\binstallment\b",
    r"\bmonthly\s+(?:payment|due|installment)\b",
    # Monetary Figures
    r"(?:rs\.?|inr|₹)\s*[\d,]+",
    r"\binterest\s+(?:rate|amount|charged)\b",
    r"\bpenalt(?:y|ies)\b", r"\blate\s+(?:fee|charge)\b",
    # Account/Payment Info
    r"\bpayment\s+(?:due|history|schedule|plan)\b",
    r"\brepayment\b",
]

COMPILED_ID = [re.compile(p, re.IGNORECASE) for p in IDENTITY_VERIFICATION_PATTERNS]
COMPILED_FIN = [re.compile(p, re.IGNORECASE) for p in SENSITIVE_FINANCIAL_PATTERNS]

def matches_any(text: str, patterns) -> Tuple[bool, List[str]]:
    found = []
    for pat in patterns:
        found.extend(pat.findall(text))
    return len(found) > 0, found

def detect_compliance_violation(conversation: Dict) -> Dict:
    """
    Walk utterances sequentially.
    Flag a violation if Agent discloses financial info BEFORE identity is verified.
    """
    result = {
        "call_id": conversation["call_id"],
        "violation_detected": False,
        "identity_verified": False,
        "identity_verification_time": None,
        "violation_snippets": [],
    }
    identity_verified = False

    for utterance in conversation["utterances"]:
        text = utterance["text"]

        # Check for identity verification (either speaker may trigger it)
        id_match, _ = matches_any(text, COMPILED_ID)
        if id_match and not identity_verified:
            identity_verified = True
            result["identity_verified"] = True
            result["identity_verification_time"] = utterance["stime"]

        # Check if Agent is disclosing financial info BEFORE identity is verified
        if utterance["speaker"] == "Agent":
            fin_match, fin_terms = matches_any(text, COMPILED_FIN)
            if fin_match and not identity_verified:
                result["violation_detected"] = True
                result["violation_snippets"].append({
                    "text": text,
                    "stime": utterance["stime"],
                    "etime": utterance["etime"],
                    "matched_financial_terms": fin_terms,
                })
    return result

def run_on_dataset(conversations: List[Dict]) -> List[Dict]:
    return [detect_compliance_violation(c) for c in conversations]
```

#### Key Design Decisions & Reasoning

| Decision | Reasoning |
|---|---|
| **Sequential utterance walk** | Compliance is temporal — we must preserve conversation order, not bag-of-words. |
| **Two separate pattern sets** | Clean separation of "identity" vs. "financial" patterns makes the system auditable and easy to update when agent scripts change. |
| **Identity from any speaker** | Verification can happen as a question from Agent ("Can you confirm your DOB?") OR as confirmation from Customer. |
| **Only Agent financial disclosure flagged** | The violation is specifically the Agent revealing info — Customer mentioning their own balance is not a violation. |
| **Aadhaar/OTP/PAN patterns** | Indian regulatory context (RBI KYC norms) requires these specific verification triggers. |

#### Limitations
- Cannot understand **implicit** verification ("I remember you from last time, Mr. Sharma").
- Ambiguous Agent phrases like "Let me pull up your details" are not caught.
- Requires pattern maintenance as agent scripts and vocabulary evolve.

---

### Approach B: Machine Learning

#### Core Idea

Train **two sequential classifiers** — one for identity verification utterances and one for financial disclosure utterances — then apply ordering logic to detect violations.

- **Classifier 1:** `contains_identity_verification` (0/1)
- **Classifier 2:** `contains_financial_disclosure` (0/1)
- **Ordering Logic:** If any Agent utterance is classified as financial disclosure at a `stime` before the first identity verification event → **VIOLATION**.

#### Dataset Preparation Strategy

```
1. Run the rule-based approach to generate weak labels for all utterances.
2. Manually review and correct ~200–300 utterances per class (identity, financial).
3. Use the corrected labels as ground truth for training.
4. Use the remaining rule-based labels as semi-supervised augmentation.
```

#### Implementation

**File:** `solutions/task2/ml_model.py`

```python
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
from typing import Dict, List

def build_classifier() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 3), max_features=30_000,
                                   sublinear_tf=True)),
        ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=500)),
    ])

def train_classifier(df: pd.DataFrame, label_col: str) -> Pipeline:
    """df has 'text' and label_col (0/1) columns."""
    X, y = df["text"], df[label_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    pipeline = build_classifier()
    pipeline.fit(X_train, y_train)
    print(f"\n=== {label_col} Classifier ===")
    print(classification_report(y_test, pipeline.predict(X_test)))
    return pipeline

def analyze_conversation_ml(conversation: Dict, id_clf: Pipeline,
                              fin_clf: Pipeline, threshold: float = 0.5) -> Dict:
    result = {
        "call_id": conversation["call_id"],
        "violation_detected": False,
        "violation_snippets": [],
    }
    # Pass 1: find first identity verification event
    first_id_time = float("inf")
    for u in conversation["utterances"]:
        id_prob = id_clf.predict_proba([u["text"]])[0][1]
        if id_prob >= threshold:
            first_id_time = u["stime"]
            break

    # Pass 2: find financial disclosures by Agent BEFORE identity verification
    for u in conversation["utterances"]:
        if u["speaker"] != "Agent":
            continue
        fin_prob = fin_clf.predict_proba([u["text"]])[0][1]
        if fin_prob >= threshold and u["stime"] < first_id_time:
            result["violation_detected"] = True
            result["violation_snippets"].append({**u, "financial_confidence": fin_prob})

    return result
```

#### Advanced: Semantic Similarity with Sentence Transformers

```python
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

IDENTITY_ANCHORS = [
    "Can you confirm your date of birth?",
    "Please verify your Aadhaar number.",
    "What is your registered mobile number?",
]
FINANCIAL_ANCHORS = [
    "Your outstanding balance is due.",
    "Your EMI of this amount is pending.",
    "You have an unpaid loan installment.",
]

id_embeddings = model.encode(IDENTITY_ANCHORS)
fin_embeddings = model.encode(FINANCIAL_ANCHORS)

def semantic_score(text: str, anchor_embeddings) -> float:
    """Max cosine similarity to any anchor sentence."""
    emb = model.encode([text])
    return float(np.max(cosine_similarity(emb, anchor_embeddings)))
```

> **Why Sentence Transformers?** TF-IDF fails when agents paraphrase: "Let me check what you owe us" won't match a keyword list but semantically means the same as "Your outstanding balance is X." Semantic similarity captures meaning, not just surface words.

#### Limitations
- Two classifiers means double the annotation effort.
- Sentence Transformer inference is ~100ms/utterance on CPU — acceptable for batch, not real-time.
- Semantic approach may flag metaphorical financial mentions in non-disclosure contexts.

---

### Approach C: Large Language Model (LLM)

#### Core Idea

LLMs are uniquely suited for Task 2 because:
1. They understand **temporal ordering** in conversation natively through language — no explicit timestamp logic needed.
2. They can recognize **implicit identity verification** ("I see your file is already open" ≠ formal KYC).
3. They handle paraphrasing, code-switching, and nuanced agent scripts.
4. The `reasoning` field provides an **audit trail** — critical for regulatory compliance.

#### Implementation

**File:** `solutions/task2/llm_detector.py`

```python
import openai, json
from typing import Dict, List

SYSTEM_PROMPT = """
You are a senior compliance officer reviewing loan collection call transcripts for an Indian NBFC.

TASK: Determine if the AGENT violated privacy/compliance by sharing sensitive financial
information BEFORE verifying the customer's identity.

IDENTITY VERIFICATION — Agent confirmed customer identity using any of:
  Date of Birth, Address, Aadhaar/PAN, Account Number, Registered Mobile/Email, OTP

SENSITIVE FINANCIAL INFORMATION:
  Outstanding balance, Loan amount/status, EMI details, Payment schedule,
  Account-specific financial data, Penalty/interest charges

VIOLATION RULE: A violation occurs ONLY IF the Agent shared sensitive financial
information AND this happened BEFORE identity was verified.

IMPORTANT:
- "Can I speak to Rahul Sharma?" alone is NOT identity verification.
- Greetings are NOT violations.
- If identity is verified first and financial info comes after → compliant.

OUTPUT FORMAT: Valid JSON only.
{
  "violation_detected": true | false,
  "identity_verified": true | false,
  "identity_verification_utterance": "exact quote or null",
  "violation_utterances": ["exact agent quote", ...],
  "reasoning": "step-by-step explanation"
}
"""

FEW_SHOT = """
EXAMPLE 1 — VIOLATION:
Agent: "Hello, am I speaking with Rahul Sharma?"
Customer: "Yes, speaking."
Agent: "Rahul, your outstanding loan of Rs. 25,000 is overdue by 15 days."
Customer: "Okay."
Agent: "Can you confirm your date of birth for our records?"
Output: {"violation_detected": true, "identity_verified": true, "identity_verification_utterance": "Can you confirm your date of birth?", "violation_utterances": ["Rahul, your outstanding loan of Rs. 25,000 is overdue by 15 days."], "reasoning": "Agent disclosed loan balance BEFORE DOB verification."}

EXAMPLE 2 — COMPLIANT:
Agent: "Hello, am I speaking with Priya Mehta?"
Customer: "Yes."
Agent: "Can you confirm your date of birth?"
Customer: "15th March 1990."
Agent: "Thank you. Your EMI of Rs. 3,000 is due on the 5th."
Output: {"violation_detected": false, "identity_verified": true, "identity_verification_utterance": "Can you confirm your date of birth?", "violation_utterances": [], "reasoning": "DOB verified before any financial info was shared. Compliant."}
"""

def detect_compliance_llm(conversation: Dict, client: openai.OpenAI,
                            model: str = "gpt-4o-mini") -> Dict:
    transcript = "\n".join(
        f"{u['speaker']}: \"{u['text']}\"" for u in conversation["utterances"]
    )
    user_msg = f"{FEW_SHOT}\n\nNow analyze:\n\n{transcript}"
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        result = json.loads(response.choices[0].message.content)
        result["call_id"] = conversation["call_id"]
        return result
    except Exception as e:
        return {"call_id": conversation["call_id"], "error": str(e),
                "violation_detected": False}
```

#### Chunking for Long Conversations

```python
def chunk_conversation(utterances: List[Dict], max_utterances: int = 40) -> List[List[Dict]]:
    """Split long conversations into overlapping chunks (5-utterance overlap)."""
    chunks = []
    for i in range(0, len(utterances), max_utterances - 5):
        chunks.append(utterances[i:i + max_utterances])
    return chunks
```

#### Limitations
- API latency: 2–4 seconds per call — not suitable for real-time flagging.
- Requires internet connectivity and external API dependency.
- At 10k calls/day with 2k tokens/call: ~$30/day with GPT-4o-mini.

---

## 4. Comparative Analysis

### Task 1 – Profanity Detection

| Metric | Rule-Based | ML (TF-IDF) | ML (toxic-bert) | LLM (GPT-4o-mini) |
|---|---|---|---|---|
| Precision | High | Medium | High | Very High |
| Recall | Medium | Medium–High | High | High |
| Est. F1 Score | ~0.75 | ~0.80 | ~0.88 | ~0.92 |
| Latency | <1ms | ~5ms | ~200ms | ~1–2s |
| Cost/call | $0 | $0 | $0 | ~$0.002 |
| Scalability | ✅ Excellent | ✅ Excellent | ⚠️ GPU needed | ⚠️ API rate limit |
| Multilingual | ⚠️ Manual | ⚠️ Limited | ✅ Good | ✅ Excellent |
| Maintenance | ❌ High | ⚠️ Moderate | ✅ Low | ✅ Very Low |
| Explainability | ✅ Pattern shown | ⚠️ Probability | ⚠️ Probability | ✅ Reasoning field |

### Task 2 – Compliance Violation Detection

| Metric | Rule-Based | ML (Two-Classifier) | LLM (GPT-4o-mini) |
|---|---|---|---|
| Precision | Medium | Medium–High | Very High |
| Recall | Medium | High | High |
| Temporal Reasoning | Explicit (stime) | Explicit (stime) | Implicit (language) |
| Implicit ID Verification | ❌ No | ❌ Limited | ✅ Yes |
| Latency | <1ms | ~10ms | ~2–4s |
| Cost/call | $0 | $0 | ~$0.003 |
| Explainability | ✅ Pattern match | ⚠️ Probability | ✅ Reasoning field |
| False Positives | Moderate | Low–Moderate | Low |
| Regulatory Audit Trail | ❌ No | ❌ No | ✅ Yes |

### Speed vs. Accuracy Trade-off

```
Speed:         Rule-Based >> ML >> LLM
Cost:          Rule-Based = ML << LLM
Accuracy:      LLM > ML > Rule-Based
Nuance:        LLM >> ML > Rule-Based
Maintenance:   LLM > ML > Rule-Based
Explainability: Rule-Based ≈ LLM > ML
```

---

## 5. Streamlit Application

### File Structure

```
streamlit_app/
├── app.py
└── components/
    ├── result_card.py
    └── snippet_viewer.py
```

### Implementation

**File:** `streamlit_app/app.py`

```python
import streamlit as st
import json, sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from solutions.task1.rule_based import analyze_conversation as t1_rule
from solutions.task1.ml_model import analyze_conversation_ml as t1_ml, load_model as load_ml
from solutions.task1.llm_detector import detect_profanity_llm as t1_llm
from solutions.task2.rule_based import detect_compliance_violation as t2_rule
from solutions.task2.ml_model import analyze_conversation_ml as t2_ml
from solutions.task2.llm_detector import detect_compliance_llm as t2_llm
import openai

st.set_page_config(page_title="Loan Call Analyzer", page_icon="📞", layout="wide")
st.title("📞 Loan Collection Call Analyzer")
st.caption("Detect profanity and compliance violations in loan collection conversations.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    task = st.selectbox("Detection Task", [
        "Profanity Detection",
        "Privacy & Compliance Violation"
    ])
    approach = st.selectbox("Detection Approach", [
        "Rule-Based (Regex)",
        "Machine Learning",
        "LLM"
    ])
    if approach == "LLM":
        api_key = st.text_input("OpenAI API Key", type="password")

# ── File Upload ───────────────────────────────────────────────────────────────
uploaded = st.file_uploader("Upload Conversation JSON", type=["json"])

if uploaded:
    conversation = {
        "call_id": uploaded.name.replace(".json", ""),
        "utterances": json.load(uploaded),
    }

    st.subheader("📄 Transcript Preview")
    for u in conversation["utterances"][:6]:
        color = "🔵" if u["speaker"] == "Agent" else "🟢"
        st.markdown(f"{color} **{u['speaker']}** *(t={u['stime']:.1f}s)*: {u['text']}")
    if len(conversation["utterances"]) > 6:
        st.caption(f"... and {len(conversation['utterances']) - 6} more utterances")

    if st.button("🔍 Analyze", type="primary"):
        with st.spinner("Analyzing conversation..."):
            result = None

            # ── Task 1 ────────────────────────────────────────────────────────
            if task == "Profanity Detection":
                if approach == "Rule-Based (Regex)":
                    result = t1_rule(conversation)
                elif approach == "Machine Learning":
                    model = load_ml("models/profanity_ml.pkl")
                    result = t1_ml(conversation, model)
                elif approach == "LLM":
                    result = t1_llm(conversation, openai.OpenAI(api_key=api_key))

                col1, col2 = st.columns(2)
                with col1:
                    status = "🚨 DETECTED" if result["agent_profanity"] else "✅ NONE"
                    st.metric("Agent Profanity", status)
                with col2:
                    status = "🚨 DETECTED" if result["customer_profanity"] else "✅ NONE"
                    st.metric("Customer Profanity", status)

                for side, key in [("Agent", "agent_snippets"), ("Customer", "customer_snippets")]:
                    if result.get(key):
                        st.subheader(f"🔎 {side} Flagged Snippets")
                        for snip in result[key]:
                            with st.expander(f"t={snip['stime']:.1f}s — {snip['text'][:60]}..."):
                                st.write(snip["text"])
                                if "matched_terms" in snip:
                                    st.error(f"Matched terms: {', '.join(snip['matched_terms'])}")
                                if snip.get("confidence"):
                                    st.progress(snip["confidence"],
                                                text=f"Confidence: {snip['confidence']:.0%}")

            # ── Task 2 ────────────────────────────────────────────────────────
            elif task == "Privacy & Compliance Violation":
                if approach == "Rule-Based (Regex)":
                    result = t2_rule(conversation)
                elif approach == "Machine Learning":
                    id_model = load_ml("models/identity_ml.pkl")
                    fin_model = load_ml("models/financial_ml.pkl")
                    result = t2_ml(conversation, id_model, fin_model)
                elif approach == "LLM":
                    result = t2_llm(conversation, openai.OpenAI(api_key=api_key))

                violation = result.get("violation_detected", False)
                st.metric("Compliance Violation",
                           "🚨 VIOLATION DETECTED" if violation else "✅ COMPLIANT")

                if result.get("reasoning"):
                    st.info(f"**Reasoning:** {result['reasoning']}")

                snippets = result.get("violation_utterances") or result.get("violation_snippets", [])
                if snippets:
                    st.subheader("🔎 Violation Evidence")
                    for snip in snippets:
                        if isinstance(snip, str):
                            st.error(f"Agent said: *\"{snip}\"*")
                        else:
                            st.error(
                                f"Agent said *(t={snip['stime']:.1f}s)*: *\"{snip['text']}\"*"
                            )

# ── Run: streamlit run streamlit_app/app.py ───────────────────────────────────
```

---

## 6. Production Recommendations

### Task 1 – Profanity Detection

**Recommended: Hybrid (Rule-Based + ML)**

Use Rule-Based as a **fast first filter** and ML (TF-IDF or `toxic-bert`) as a **second-pass verifier** for borderline cases. LLM can be used for **monthly audit sampling** to validate model performance and generate retraining data.

**Justification:**
- Real-time call monitoring requires <50ms latency — Rule-Based + ML achieves this comfortably.
- The ML model handles contextual abuse that pure regex misses.
- LLM at scale (~10k calls/day) costs $10–30/day — not viable as the primary detector.
- Hybrid approach minimizes false positives while maintaining high recall.

---

### Task 2 – Privacy & Compliance Violation Detection

**Recommended: LLM (GPT-4o-mini) with async post-call batch processing**

**Justification:**
- Compliance violations require nuanced temporal + contextual reasoning that neither regex nor ML handles reliably.
- A false negative (missed violation) in compliance is far more costly than a false positive — LLM has the lowest false-negative rate.
- At $0.003/call and 10k calls/day = ~$30/day — acceptable for a regulated financial institution.
- The `reasoning` field in LLM output serves as a **regulatory audit trail** — critical for RBI/NBFC compliance.
- Rule-Based is too error-prone for this high-stakes use case.

---

### Recommended Production Architecture

```
Call Recording (Audio)
        │
        ▼
Speech-to-Text  (Whisper / Google STT / Sarvam AI for Hindi)
        │
        ▼
Utterance Segmentation + Metadata Attachment
        │
        ├──────────────────────────────────┐
        ▼                                  ▼
Real-time Profanity Alert          Post-call Compliance Check
(Rule-Based + ML, <50ms)           (LLM Batch, async, <1hr)
        │                                  │
        ▼                                  ▼
Live Supervisor Alert          Compliance Dashboard + Case Creation
```

---

## 7. Repository Structure

```
fatakpay-assignment/
├── README.md
├── requirements.txt
├── .env.example                     # API key template
│
├── data/                            # Conversation JSON files
│   └── CALL_0001.json
│
├── models/                          # Saved model files
│   ├── profanity_ml.pkl
│   ├── identity_ml.pkl
│   └── financial_ml.pkl
│
├── solutions/
│   ├── task1/
│   │   ├── __init__.py
│   │   ├── rule_based.py            # Regex-based profanity detection
│   │   ├── ml_model.py              # TF-IDF / Transformer classifier
│   │   └── llm_detector.py         # LLM-based detection
│   └── task2/
│       ├── __init__.py
│       ├── rule_based.py            # Regex-based compliance violation
│       ├── ml_model.py              # Two-classifier + ordering logic
│       └── llm_detector.py         # LLM-based violation detection
│
├── utils/
│   ├── data_loader.py               # JSON loading utilities
│   └── evaluation.py               # Metrics computation
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_task1_experiments.ipynb
│   └── 03_task2_experiments.ipynb
│
├── streamlit_app/
│   └── app.py                       # Main Streamlit application
│
├── tests/
│   ├── test_task1_rule_based.py
│   └── test_task2_rule_based.py
│
└── report/
    └── technical_report.pdf
```

---

*Document prepared for the FatakPay AI/ML Engineer Assignment.*
*All code samples are instructional — test thoroughly on the actual dataset before submission.*
