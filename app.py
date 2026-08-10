"""Streamlit entry point for the assignment demo."""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()  # must run before any module reads os.environ

import streamlit as st

from compliance import detect_compliance
from data_loader import load_conversation
from rules import detect_profanity
from utils import format_evidence, model_path


st.set_page_config(page_title="Loan Collection Analysis", layout="wide")
st.title("Loan Collection Conversation Analysis")

uploaded = st.file_uploader("Upload a conversation JSON file", type=["json"])
task = st.selectbox("Detection task", ["Profanity Detection", "Privacy & Compliance Violation"])
approach = st.selectbox("Detection approach", ["Rule-Based (Regex)", "Machine Learning", "LLM"])

if uploaded and st.button("Analyze"):
    try:
        conversation = load_conversation(uploaded.getvalue())
        if approach == "Rule-Based (Regex)":
            result = detect_profanity(conversation) if task.startswith("Profanity") else detect_compliance(conversation)
        else:
            st.info(f"Connect the {approach} adapter in the selected pipeline module.")
            result = None
        if result is not None:
            st.metric("Detection result", "Present" if result["present"] else "Not Present")
            if "agent_detected" in result:
                st.write({"Agent": result["agent_detected"], "Customer": result["customer_detected"]})
            st.subheader("Supporting snippets")
            st.code(format_evidence(result.get("evidence", [])))
            with st.expander("Structured result"):
                st.json(result)
    except Exception as exc:
        st.error(str(exc))
