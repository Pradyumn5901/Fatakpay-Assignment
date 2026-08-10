"""LLM inference pipeline — agnostic to which GGUF model is loaded via llama-cpp-python.

Works with any model supported by llama-cpp-python:
  TinyLlama-1.1B, Phi-3-Mini, Mistral-7B, Qwen-1.5, etc.

The pipeline sends a compact prompt and expects a single-line JSON reply,
keeping output requirements minimal so small models can succeed.
"""

from __future__ import annotations

import json
import re
from typing import Any

from load_llm import DEFAULT_MAX_TOKENS, get_llm


# ── Prompt templates ───────────────────────────────────────────────────────────

_PROFANITY_PROMPT = """\
You are an AI auditor analysing a loan-collection call transcript.
Respond with ONLY a valid JSON object — no explanation, no markdown.

Task: Detect profanity or abusive language.

JSON schema:
{{
  "present": true | false,
  "agent_abusive": true | false,
  "customer_abusive": true | false,
  "evidence": [
    {{"speaker": "Agent"|"Customer", "text": "...", "matched": "..."}}
  ]
}}

Transcript:
{transcript}
"""

_COMPLIANCE_PROMPT = """\
You are an AI compliance auditor for a loan-collection call.
Respond with ONLY a valid JSON object — no explanation, no markdown.

Task: Check whether the agent disclosed sensitive financial information
(EMI amount, outstanding balance, loan type, default status) BEFORE
verifying the customer's identity (DOB, account number, Aadhaar, customer ID, city).

JSON schema:
{{
  "present": true | false,
  "violation": true | false,
  "verification_done_before_disclosure": true | false,
  "evidence": [
    {{"event": "disclosure"|"verification", "speaker": "Agent"|"Customer", "text": "..."}}
  ]
}}

Transcript:
{transcript}
"""


# ── Helpers ────────────────────────────────────────────────────────────────────

def _format_transcript(conversation: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"[{u['stime']:.1f}s] {u['speaker']}: {u['text']}"
        for u in conversation
    )


def _extract_json(raw: str) -> dict[str, Any]:
    """Pull the first JSON object out of raw LLM output."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in LLM output:\n{raw}")
    return json.loads(match.group())


# ── Public API ─────────────────────────────────────────────────────────────────

def classify_with_llm(
    conversation: list[dict[str, Any]],
    task: str,
    model_path: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Run *task* against *conversation* using the loaded GGUF model via llama-cpp-python.

    Parameters
    ----------
    conversation : list[dict]
        Validated utterance list from data_loader.
    task : str
        ``"profanity"`` or ``"compliance"``.
    model_path : str | None
        Path to a .gguf file. Falls back to load_llm.DEFAULT_MODEL_PATH.
    max_tokens : int | None
        Max tokens for the model reply. Falls back to LLM_MAX_TOKENS in .env.
    temperature : float
        Sampling temperature (0 = deterministic).
    """
    llm = get_llm(model_path)
    transcript = _format_transcript(conversation)
    tokens = max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS

    if task == "profanity":
        prompt = _PROFANITY_PROMPT.format(transcript=transcript)
    else:
        prompt = _COMPLIANCE_PROMPT.format(transcript=transcript)

    raw_output = llm(prompt, max_tokens=tokens, temperature=temperature)

    # llama-cpp returns a dict; extract generated text
    if isinstance(raw_output, dict):
        text = raw_output["choices"][0]["text"]
    else:
        text = str(raw_output)

    return _extract_json(text)
