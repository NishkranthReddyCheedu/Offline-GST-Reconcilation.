"""Local LLM client (llama.cpp, in-process). Loads the model once per process.

Output is forced into the `LlmInvoice` JSON schema by llama.cpp's grammar-
constrained decoding, so the result always parses. Values still need checking:
that is the job of the regex cross-checks and the validation layer.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

from gst_recon.core.config import Settings
from gst_recon.core.logging import get_logger
from gst_recon.extract.prompts import SYSTEM_PROMPT, user_prompt
from gst_recon.extract.schema import LlmInvoice, empty_llm_invoice, llm_json_schema

log = get_logger("extract.llm")


@dataclass
class LlmOutput:
    invoice: LlmInvoice
    seconds: float
    prompt_tokens: int
    completion_tokens: int


class InvoiceLlm(Protocol):
    def extract(self, document_text: str, include_lines: bool = True) -> LlmOutput: ...


def _physical_cores() -> int:
    n = os.cpu_count() or 2
    return max(1, n // 2) if n >= 4 else n


class LlamaCppClient:
    """Thin wrapper over `llama_cpp.Llama` with schema-constrained chat completion."""

    _lock = threading.Lock()  # llama.cpp contexts are not thread-safe

    def __init__(self, settings: Settings) -> None:
        from llama_cpp import Llama

        cfg = settings.llm
        path = settings.model_path
        if not path.is_file():
            raise FileNotFoundError(f"model not found at {path}; run `make model` once")
        start = time.perf_counter()
        self.llm = Llama(
            model_path=str(path),
            n_ctx=cfg.n_ctx,
            n_threads=cfg.n_threads or _physical_cores(),
            n_gpu_layers=0,
            verbose=False,
            seed=0,
        )
        self.cfg = cfg
        self.schemas = {
            True: llm_json_schema(cfg.max_line_items, include_lines=True),
            False: llm_json_schema(cfg.max_line_items, include_lines=False),
        }
        log.info("loaded %s in %.1fs", path.name, time.perf_counter() - start)

    def _fit_text(self, text: str) -> str:
        """Trim the document so prompt + answer fit in the context window."""
        budget = self.cfg.n_ctx - self.cfg.max_tokens - 400  # system prompt + template
        tokens = self.llm.tokenize(text.encode("utf-8"), add_bos=False)
        if len(tokens) <= budget:
            return text
        log.warning("document text truncated from %d to %d tokens", len(tokens), budget)
        return self.llm.detokenize(tokens[:budget]).decode("utf-8", errors="ignore")

    def extract(self, document_text: str, include_lines: bool = True) -> LlmOutput:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": user_prompt(self._fit_text(document_text), self.cfg.disable_thinking),
            },
        ]
        start = time.perf_counter()
        with self._lock:
            resp: Any = self.llm.create_chat_completion(
                messages=messages,
                response_format={"type": "json_object", "schema": self.schemas[include_lines]},
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_tokens,
            )
        seconds = time.perf_counter() - start
        content = resp["choices"][0]["message"]["content"]
        usage = resp.get("usage", {})
        return LlmOutput(
            invoice=parse_llm_json(content),
            seconds=seconds,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )


def parse_llm_json(content: str) -> LlmInvoice:
    """Parse model output. Truncated JSON (max_tokens hit) degrades to header fields."""
    try:
        return LlmInvoice.model_validate(json.loads(content))
    except (json.JSONDecodeError, ValueError):
        cut = content.find('"lines"')
        if cut > 0:
            head = content[:cut].rstrip().rstrip(",") + ', "lines": []}'
            try:
                return LlmInvoice.model_validate(json.loads(head))
            except (json.JSONDecodeError, ValueError):
                pass
        log.warning("LLM output could not be parsed; treating as empty")
        return empty_llm_invoice()


_CLIENT: LlamaCppClient | None = None


def get_llm(settings: Settings) -> InvoiceLlm | None:
    """Process-wide model instance (None when llm.backend is 'none')."""
    global _CLIENT
    if settings.llm.backend == "none":
        return None
    if _CLIENT is None:
        _CLIENT = LlamaCppClient(settings)
    return _CLIENT
