"""Build silver-label training CSVs from the supplied conversation JSON files.

The labels are generated from the reviewed dataset-specific rules. They are
useful for demonstrating the ML pipeline, but should be manually reviewed
before being called a gold evaluation set.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from data_loader import validate_conversation, normalize_text
from rules import (
    DISCLOSURE_PATTERNS,
    PROFANITY_PATTERNS,
    VERIFICATION_PATTERNS,
)


def has_match(text: str, patterns) -> bool:
    if isinstance(patterns, dict):
        patterns = patterns.values()
    return any(pattern.search(text) for pattern in patterns)


def template_group(conversation: list[dict]) -> str:
    """Create a stable family ID after removing obvious template variables."""
    variable_patterns = [
        (r"\b\d+\b", "<num>"),
        (r"\b(mr|ms|mrs)\.?\s+[a-z]+\b", "<person>"),
        (r"\b(urban finance|easyloan finance|prime capital|axis collections|fintrust|capital recoveries|abc finance|xyz collections)\b", "<company>"),
        (r"\b(personal|home|vehicle|business) loan\b", "<loan>"),
        (r"\bcredit card\b", "<product>"),
        (r"\b(pune|mumbai|delhi|bengaluru|bangalore|hyderabad|chennai|kolkata)\b", "<city>"),
    ]
    parts = []
    for utterance in conversation:
        text = normalize_text(utterance["text"])
        for pattern, replacement in variable_patterns:
            text = re.sub(pattern, replacement, text, flags=re.I)
        parts.append(f"{utterance['speaker']}:{text}")
    signature = "|".join(parts)
    return "template_" + hashlib.sha1(signature.encode("utf-8")).hexdigest()[:12]


def build_rows(data_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(data_dir.glob("CALL_*.json")):
        conversation = validate_conversation(json.loads(path.read_text(encoding="utf-8-sig")))
        family = template_group(conversation)
        verification_requested = False
        verified = False
        for index, utterance in enumerate(conversation):
            text = normalize_text(utterance["text"])
            is_request = utterance["speaker"] == "Agent" and has_match(text, VERIFICATION_PATTERNS)
            is_disclosure = utterance["speaker"] == "Agent" and has_match(text, DISCLOSURE_PATTERNS)

            # In these transcripts, the customer utterance immediately after
            # a verification request is the supplied verification answer.
            is_answer = (
                verification_requested
                and utterance["speaker"] == "Customer"
                and bool(text)
                and not text.startswith(("don't know", "do not know", "refuse", "won't", "will not", "can't", "cannot"))
            )
            violation = is_disclosure and not verified
            rows.append({
                "call_id": path.stem,
                "template_group": family,
                "utterance_index": index,
                "speaker": utterance["speaker"],
                "text": utterance["text"],
                "stime": utterance["stime"],
                "etime": utterance["etime"],
                "profanity_label": int(has_match(text, PROFANITY_PATTERNS)),
                "verification_request_label": int(is_request),
                "verification_answer_label": int(is_answer),
                "sensitive_disclosure_label": int(is_disclosure),
                "compliance_violation_label": int(violation),
            })

            if is_request:
                verification_requested = True
            if is_answer:
                verified = True
    return rows


def write_csv(rows: list[dict], path: Path, label_column: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["call_id", "template_group", "utterance_index", "speaker", "text", "stime", "etime", "label"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, row[label_column] if field == "label" else "") for field in fields})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="Loan_Collection_Conversations")
    parser.add_argument("--output-dir", default="annotations")
    args = parser.parse_args()

    rows = build_rows(Path(args.data_dir))
    output_dir = Path(args.output_dir)
    write_csv(rows, output_dir / "profanity_training.csv", "profanity_label")
    write_csv(rows, output_dir / "compliance_events_training.csv", "compliance_violation_label")
    write_csv(rows, output_dir / "verification_training.csv", "verification_request_label")
    print(f"Generated {len(rows)} utterance rows from {len(set(row['call_id'] for row in rows))} calls.")


if __name__ == "__main__":
    main()
