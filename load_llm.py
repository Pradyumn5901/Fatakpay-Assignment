"""GGUF model loader — POC level, LLM-agnostic via llama-cpp-python.

Drop any GGUF file into the models/ folder and point LLM_MODEL_PATH at it.
Tested with TinyLlama, Phi-3-Mini, Mistral-7B-Instruct.

Usage
-----
    from load_llm import get_llm
    llm = get_llm()                                   # uses default path / env var
    llm = get_llm("models/phi3-mini-q4.gguf")         # explicit path
    response = llm("Your prompt here", max_tokens=256)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load .env on first import (no-op if already loaded or file missing)
load_dotenv()

# ── Defaults pulled from .env / environment ────────────────────────────────────
DEFAULT_MODEL_PATH: str = os.environ.get(
    "LLM_MODEL_PATH",
    "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
)
DEFAULT_N_CTX: int = int(os.environ.get("LLM_N_CTX", "2048"))
DEFAULT_MAX_TOKENS: int = int(os.environ.get("LLM_MAX_TOKENS", "512"))
DEFAULT_N_THREADS: int | None = (
    int(os.environ["LLM_N_THREADS"]) if "LLM_N_THREADS" in os.environ else None
)
DEFAULT_VERBOSE: bool = os.environ.get("LLM_VERBOSE", "0") == "1"

# ── Module-level cache so we only load model into RAM once ────────────────────
_loaded: dict[str, Any] = {}


def get_llm(
    model_path: str | Path | None = None,
    *,
    n_ctx: int | None = None,
    n_threads: int | None = None,
    verbose: bool | None = None,
) -> Any:
    """Return a cached llama_cpp.Llama instance for *model_path*.

    Parameters
    ----------
    model_path:
        Path to the .gguf file. Defaults to DEFAULT_MODEL_PATH / env var.
    n_ctx:
        Context window size in tokens.
    n_threads:
        CPU threads. None = auto-detect (llama.cpp default).
    verbose:
        Show llama.cpp loading output.
    """
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError(
            "llama-cpp-python is not installed.\n"
            "Run:  uv add llama-cpp-python"
        ) from exc

    path = str(model_path or DEFAULT_MODEL_PATH)

    if not Path(path).exists():
        raise FileNotFoundError(
            f"GGUF model file not found at '{path}'.\n"
            "Please place your .gguf model in models/ or set LLM_MODEL_PATH in .env."
        )

    if path not in _loaded:
        resolved_ctx = n_ctx if n_ctx is not None else DEFAULT_N_CTX
        resolved_verbose = verbose if verbose is not None else DEFAULT_VERBOSE
        resolved_threads = n_threads if n_threads is not None else DEFAULT_N_THREADS
        kwargs: dict[str, Any] = {
            "model_path": path,
            "n_ctx": resolved_ctx,
            "verbose": resolved_verbose,
        }
        if resolved_threads is not None:
            kwargs["n_threads"] = resolved_threads
        _loaded[path] = Llama(**kwargs)

    return _loaded[path]


def unload_llm(model_path: str | Path | None = None) -> None:
    """Remove a loaded model from the cache (frees RAM)."""
    key = str(model_path or DEFAULT_MODEL_PATH)
    _loaded.pop(key, None)
