"""Test script to verify Qwen2.5 GGUF LLM pipeline on sample conversation calls."""

from __future__ import annotations

import json
from pathlib import Path
from data_loader import load_conversation
from llm_pipeline import classify_with_llm


def run_tests():
    data_dir = Path("Loan_Collection_Conversations")

    # Test 1: Profanity detection on CALL_0001.json (known agent profanity)
    call_1 = data_dir / "CALL_0001.json"
    if call_1.exists():
        print(f"--- Testing Profanity Detection on {call_1} ---")
        conv = load_conversation(call_1)
        res = classify_with_llm(conv, task="profanity")
        print(json.dumps(res, indent=2))
    else:
        print(f"File {call_1} not found.")

    # Test 2: Compliance violation detection on CALL_0004.json (known violation)
    call_4 = data_dir / "CALL_0004.json"
    if call_4.exists():
        print(f"\n--- Testing Compliance Detection on {call_4} ---")
        conv = load_conversation(call_4)
        res = classify_with_llm(conv, task="compliance")
        print(json.dumps(res, indent=2))
    else:
        print(f"File {call_4} not found.")


if __name__ == "__main__":
    run_tests()
