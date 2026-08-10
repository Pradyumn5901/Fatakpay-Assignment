# GPT Solution Approach: Loan Collection Conversation Analysis

This document describes a practical, reproducible way to solve the assignment. The implementation should produce call-level results while retaining utterance-level evidence so that every decision can be reviewed.

## Dataset-specific findings from the supplied 100 calls

The ZIP contains 100 JSON files (`CALL_0001.json` through `CALL_0100.json`) and 790 utterances:

| Item | Count |
|---|---:|
| Calls | 100 |
| Total utterances | 790 |
| Agent utterances | 455 |
| Customer utterances | 335 |

The transcripts are synthetic/template-like and contain several repeated patterns. This is useful for validating the implementation, but it also means a random split can overestimate generalization: identical or near-identical templates can appear in both train and test data. Use grouped/template-aware validation in addition to the ordinary call-level split.

### Expected profanity findings after adjudication

The following call IDs contain explicit abusive/profane language. These are expected labels from inspecting the supplied transcripts; the final report should still show the annotation file and adjudication process as the formal source of truth.

- Agent-side: `CALL_0001`, `CALL_0003`, `CALL_0011`, `CALL_0015`, `CALL_0020`, `CALL_0046`, `CALL_0051`, `CALL_0062`, `CALL_0063`, `CALL_0066`, `CALL_0067`, `CALL_0073`, `CALL_0086`, `CALL_0090`, `CALL_0097`.
- Customer-side: `CALL_0002`, `CALL_0016`, `CALL_0029`, `CALL_0030`, `CALL_0034`, `CALL_0035`, `CALL_0039`, `CALL_0040`, `CALL_0068`, `CALL_0075`, `CALL_0087`, `CALL_0088`, `CALL_0092`, `CALL_0099`, `CALL_0100`.

Important matching details observed in this dataset:

- Agent examples include `damn`, `freaking`, `bloody idiot`, `what the hell`, `bullshit`, and `shut up`.
- Customer examples include `go to hell`, `assholes`, `bullshit`, `damn fools`, `idiots`, and `bloody number` in an abusive complaint context.
- `harassment`/`harassing` by itself is not profanity. In the customer template `Then go to hell. Stop harassing me, you assholes.`, the abusive matches are `go to hell` and `assholes`, not the word `harassing` alone.
- The substring `hell` must not match greetings such as `Hello`; use token/phrase matching (`\bhell\b`) or explicit phrases rather than a raw substring search.
- `CALL_0062` is a useful combined test case: the customer ID is confirmed before the financial disclosure, so it is not a privacy violation, but the agent later uses abusive language and must be flagged for agent profanity.

### Expected privacy/compliance findings after adjudication

The following 20 calls disclose a customer-specific amount, balance, EMI, dues, or loan status before identity verification:

`CALL_0004`, `CALL_0005`, `CALL_0007`, `CALL_0008`, `CALL_0009`, `CALL_0013`, `CALL_0019`, `CALL_0023`, `CALL_0036`, `CALL_0038`, `CALL_0044`, `CALL_0059`, `CALL_0064`, `CALL_0065`, `CALL_0072`, `CALL_0074`, `CALL_0078`, `CALL_0081`, `CALL_0083`, `CALL_0096`.

The remaining financial-disclosure calls follow a verification step in the transcript. The implementation must distinguish these safe sequences from violations, including the multi-turn verification templates:

1. Agent requests DOB or an identifier.
2. Customer supplies/affirms it.
3. Agent says `Verified`, `Identity verified`, or `Thank you` and discloses the amount/EMI.

Do not treat an agent asking for verification as successful verification. In contrast, the explicit customer confirmation in `CALL_0062` (`Yes, that is mine.`) establishes verification before `You owe 13589 rupees.` under the assignment's definition.

## 1. Understand the input and define the output

1. Treat each JSON filename, without the `.json` extension, as the `call_id`.
2. Parse each file as an ordered list of utterances with `speaker`, `text`, `stime`, and `etime`.
3. Validate that:
   - `speaker` is `Agent` or `Customer`;
   - timestamps are numeric and `stime <= etime`;
   - text is present and non-empty.
4. Normalize text for detection without destroying the original text used for evidence. Useful normalization includes Unicode normalization, lowercasing, whitespace cleanup, and safe handling of punctuation.
5. Store results in a common schema:

```json
{
  "call_id": "CALL_0001",
  "task": "profanity",
  "present": true,
  "agent_detected": true,
  "customer_detected": false,
  "evidence": [
    {
      "speaker": "Agent",
      "text": "...",
      "stime": 26.9,
      "etime": 30.2,
      "label": "profanity",
      "confidence": 0.99
    }
  ]
}
```

For the privacy task, replace the speaker flags with `violation_type`, `verification_evidence`, `disclosure_evidence`, and the inferred confidence.

## 2. Create a trusted evaluation dataset

The supplied conversations are the source of truth, but the assignment does not provide labels. Create a small gold annotation file before comparing approaches.

### Annotation guidelines

Annotate at utterance level and aggregate to call level.

#### Profanity

- `profanity = 1` when the utterance contains an insult, swear word, threat, or clearly abusive phrase.
- Label the speaker exactly as `Agent` or `Customer`.
- Mark contextual abuse even when the wording is not a single dictionary word, for example a hostile command or degrading statement.
- Do not label ordinary complaints, firm payment reminders, or words that are harmless in context.
- Optionally add a severity label: `mild`, `moderate`, or `severe`.

#### Privacy/compliance

For every agent utterance, label:

- `verification_event`: the agent asks for or the customer provides an identity-verification attribute;
- `sensitive_disclosure`: the agent reveals customer-specific balance, EMI, loan, payment, account, or status information;
- `violation`: `1` when sensitive disclosure occurs before successful verification in the same conversation.

Use successful verification, not merely an agent question, as the boundary. If verification is ambiguous, mark it `uncertain` and resolve it during adjudication. Two annotators should independently label the data, discuss disagreements, and report agreement (Cohen's kappa or simple percentage agreement).

Split data by call, never by utterance, to prevent utterances from the same call appearing in both train and test sets. With a small dataset, use stratified repeated cross-validation and report the number of positive examples; do not present unstable scores as definitive.

## 3. Task 1: profanity detection

### 3.1 Rule-based/regex solution

1. Build a versioned profanity lexicon covering the terms and phrases actually present in these calls: `damn`, `freaking`, `bloody idiot`, `bullshit`, `asshole/assholes`, `idiot/idiots`, `shut up`, `go to hell`, and abusive `what the hell`/`whatever the hell` constructions.
2. Use word boundaries where appropriate, but also add normalized matching for forms such as inserted punctuation or repeated letters. In particular, `\bhell\b` is valid while `hell` as a substring is not, because it would match `hello`.
3. Add phrase patterns for abusive commands and insults that a word list alone misses, including `shut up`, `go to hell`, and `bloody idiot`.
4. Apply the rules separately to each utterance and preserve the matching term/pattern as evidence.
5. Aggregate by speaker:
   - `agent_detected = any(agent utterance is positive)`;
   - `customer_detected = any(customer utterance is positive)`;
   - `present = agent_detected or customer_detected`.
6. Add a review list for uncertain cases, such as quoted profanity, negation, or words with non-abusive meanings.

This should be the baseline because it is transparent, fast, and works without training labels.

### 3.2 Machine-learning solution

1. Use the adjudicated utterance labels as training data; retain `speaker` as a feature because agent and customer language may differ.
2. Start with a reproducible baseline: word and character TF-IDF n-grams plus logistic regression or a linear SVM. Character n-grams help detect misspellings and obfuscation.
3. Compare against a pretrained text classifier or multilingual transformer only if the dataset size and compute budget justify it.
4. Handle class imbalance with class weights or threshold tuning. Choose the operating threshold using validation data, with a bias toward high recall for abuse monitoring.
5. Calibrate probabilities if the UI displays confidence scores.
6. Aggregate utterance probabilities to call-level speaker results. Keep the highest-confidence positive snippets and include a configurable threshold.

### 3.3 LLM solution

Use structured JSON output and classify one utterance or a small conversation window at a time. A suitable prompt should define abuse, distinguish complaints from profanity, require the speaker label, return evidence, and return `uncertain` when context is insufficient.

Example prompt contract:

```text
You analyze loan-collection conversations for abusive language.
For each utterance, return JSON with: is_abusive, category, severity,
speaker, confidence, and reason. Label profanity, insults, threats, or
degrading commands. Do not label a normal complaint as abuse. Quote only
the supplied utterance as evidence. Use confidence from 0 to 1.
```

Use a few labeled examples covering direct profanity, indirect abuse, customer frustration, and quoted language. Validate the returned JSON, retry invalid responses, and keep the model/version, prompt version, and request ID for reproducibility. Batch short utterances where possible, but avoid sending unrelated calls together.

## 4. Task 2: privacy and compliance violation detection

This task is temporal: the key question is whether the first sensitive disclosure occurs before successful identity verification.

### 4.1 Establish conversation state

Process utterances in timestamp/order sequence with a state machine:

```text
UNVERIFIED
  -> VERIFICATION_REQUESTED  (agent asks for DOB, address, ID, etc.)
  -> VERIFIED                (customer provides a valid/accepted answer)

UNVERIFIED or VERIFICATION_REQUESTED
  -> VIOLATION                (agent discloses sensitive information)
```

A verification request by itself is not verification. If the agent asks for DOB and then immediately reveals the balance before the customer answers, flag the disclosure. Once a valid verification response is observed, later disclosures are not violations under this assignment's definition.

### 4.2 Rule-based/regex solution

1. Build separate, maintainable pattern groups for the wording observed in the files:
   - verification requests: DOB/date of birth, address, customer/account ID, Aadhaar/SSN, and equivalent phrases;
   - customer verification answers: date-shaped responses, address answers, ID answers, and explicit confirmations such as `Yes, that is mine`;
   - successful-verification markers: `Verified`, `Identity verified`, and `Thank you` only when they follow a verification request/answer;
   - sensitive disclosures: `outstanding amount ... rupees`, `outstanding balance ... rupees`, `owe ... rupees`, `dues ... rupees`, `EMI of ... rupees`, `payment of ... rupees`, `unpaid amount ... rupees`, `account ... in default`, and `payment ... overdue`.
2. Restrict disclosure detection to `Agent` utterances.
3. Track verification state while iterating through the call.
4. When an agent disclosure is found while the state is not `VERIFIED`, create a violation record with both the disclosure and the latest verification-related context.
5. Do not rely only on words such as `loan` or `payment`; require customer-specific disclosure context where possible. In this dataset, a financial disclosure normally contains a rupee amount or an account-specific status. A generic statement such as `We need the payment today` is not, by itself, the sensitive disclosure event.
6. Add rules for multi-utterance disclosures, for example one utterance saying “your outstanding amount is” and the next supplying the amount.

### 4.3 Machine-learning solution

Use a two-stage model rather than one opaque call-level classifier:

1. Classify each utterance into one or more labels: `verification_request`, `verification_answer`, `sensitive_disclosure`, or `other`.
2. Use the predicted labels and timestamps in the same deterministic state machine described above.
3. Train a TF-IDF/linear model first; optionally compare it with a multilingual transformer using speaker and nearby-context features.
4. Include a context window of neighboring utterances so the classifier can distinguish a generic payment discussion from a disclosure of the customer's payment.
5. Tune the disclosure and verification thresholds separately. For compliance, send low-confidence cases to manual review rather than silently treating them as safe.
6. Evaluate both component labels and the final call-level violation. A strong component score does not guarantee a strong temporal violation score.

### 4.4 LLM solution

Ask the model to return an ordered event list rather than only a yes/no answer. Each event should contain its utterance index, speaker, event type, extracted sensitive field, evidence text, and confidence. The application then applies the ordering rule itself.

Example output contract:

```json
{
  "events": [
    {"utterance_index": 2, "type": "verification_request", "confidence": 0.98},
    {"utterance_index": 3, "type": "verification_answer", "confidence": 0.97},
    {"utterance_index": 4, "type": "sensitive_disclosure", "field": "emi", "confidence": 0.95}
  ]
}
```

Then sort events by utterance index and flag a violation if the first qualifying sensitive disclosure precedes a successful verification event. This hybrid design makes the temporal decision testable and prevents the LLM from changing the compliance rule. Redact or minimize personally identifiable information before external API calls, and document provider, model, retention, region, and cost assumptions.

## 5. Evaluation plan

Run all three approaches on exactly the same held-out calls and annotation version.

1. Measure utterance-level precision, recall, F1, and support.
2. Measure call-level precision, recall, F1, and support.
3. For profanity, report separate metrics for agent and customer detections.
4. For compliance, report final violation metrics plus verification/disclosure event metrics.
5. Produce confusion matrices and lists of false positives and false negatives with evidence.
6. For confidence-producing systems, calculate a precision-recall curve and select thresholds on validation data only.
7. Record average and p95 latency, throughput, memory/compute requirements, and estimated cost per call.
8. Repeat evaluation across challenging slices: short calls, code-switched language, misspelled profanity, overlapping utterances, ambiguous verification, and multiple disclosures.

Recommended result table:

| Task | Approach | Precision | Recall | F1 | Avg latency | Cost/call | Main error pattern |
|---|---|---:|---:|---:|---:|---:|---|
| Profanity | Regex |  |  |  |  |  |  |
| Profanity | ML |  |  |  |  |  |  |
| Profanity | LLM |  |  |  |  |  |  |
| Compliance | Regex + state |  |  |  |  |  |  |
| Compliance | ML + state |  |  |  |  |  |  |
| Compliance | LLM events + state |  |  |  |  |  |  |

Do not invent metrics. Populate the table from the evaluation script and include the label counts and confidence intervals where feasible.

## 6. Production recommendation

Use a layered system:

1. Run regex/state-machine checks for low latency and explainability.
2. Send only uncertain or high-impact cases to an ML classifier or LLM review layer.
3. Keep the final compliance ordering decision deterministic and log the evidence.
4. Use the ML model as the primary scalable classifier after it demonstrates stable validation performance; use the LLM for adjudication, difficult language, and periodic error analysis.
5. Version lexicons, models, prompts, thresholds, and annotation guidelines.
6. Add human review, audit logs, PII access controls, retention limits, monitoring, and drift checks before deployment.

The likely initial production choice is regex plus a deterministic state machine for compliance and a regex/ML hybrid for profanity. The final recommendation must be based on measured results: if the transformer materially improves recall on multilingual or obfuscated language at acceptable cost, promote it to the primary layer. The LLM should not be the sole compliance gate because of variable latency, cost, nondeterminism, and privacy concerns.

## 7. Streamlit application workflow

1. Load the selected JSON file with a schema validator and show a friendly validation error for malformed input.
2. Provide selectors for task and approach.
3. Dispatch to a common interface such as `detect(conversation, task, approach)`.
4. Display `Present` or `Not Present`, speaker when relevant, confidence where available, and highlighted supporting snippets with timestamps.
5. For compliance, show the verification event and disclosure event side by side, including their order.
6. Add an expandable section for raw utterances and structured JSON output.
7. Use deterministic settings for repeatable ML/LLM results, cache models safely, and keep API keys in Streamlit secrets/environment variables.
8. Add a batch-analysis mode for all calls, export CSV/JSON results, and include an error log for files that fail validation.
9. Test the UI with one positive and one negative example for each task and approach.

Suggested project layout:

```text
loan-collection-analysis/
├── app.py
├── requirements.txt
├── README.md
├── gpt-solution.md
├── data/                 # optional local sample data only
├── src/
│   ├── io.py
│   ├── schemas.py
│   ├── rules.py
│   ├── ml.py
│   ├── llm.py
│   ├── compliance_state.py
│   └── evaluation.py
├── models/
├── prompts/
├── annotations/
└── tests/
```

## 8. Delivery checklist

- Implement and unit-test all rule patterns and the compliance state machine.
- Create and document the gold labels and train/test split.
- Train, save, and version the ML models.
- Implement structured, validated LLM responses with redaction and retries.
- Run the same evaluation harness for all approaches.
- Write the README with setup, environment variables, model download, and run commands.
- Build and visually test the Streamlit app.
- Generate the technical report with architecture, methods, results, errors, recommendations, limitations, and future work.
- Deploy the app and verify the public URL from a clean browser session.
- Submit the repository link, PDF report, deployed URL, and optional demo video.

## 9. Important assumptions and limitations

- “Before verifying identity” means before a successful verification response in the same call.
- The provided transcript timestamps/order are treated as reliable.
- Financial disclosure detection is limited to information explicitly present in the transcript; the system cannot infer hidden account data.
- Profanity lexicons and models may miss new slang, code-switching, sarcasm, or audio transcription errors.
- LLM outputs can be nondeterministic and may expose sensitive data if redaction and data-handling controls are not implemented.
- Production deployment requires legal/compliance review of the organization’s approved verification policy, retention rules, and privacy requirements.
