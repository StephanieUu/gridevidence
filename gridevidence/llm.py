"""Local-only Ollama HTTP adapter for GridEvidence.

Enforces localhost-only execution (zero remote endpoints or paid APIs),
explicit CPU-only frozen Gate 0 defaults, timeout bounds, and separation of
reasoning content (<think>...</think>), final text, and native tool calls.
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol

ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
MAX_ALLOWED_TIMEOUT_S = 300


class ModelClient(Protocol):
    model: str
    num_ctx: int
    num_predict: int

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]: ...


def validate_local_host(host: str) -> str:
    """Ensure the Ollama base URL points strictly to localhost."""
    parsed = urllib.parse.urlparse(host.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(
            f"Unsupported Ollama URL scheme in {host!r}; expected http://127.0.0.1:11434"
        )
    hostname = (parsed.hostname or "").lower()
    if hostname not in ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            "Remote LLM endpoints are forbidden. Localhost only (127.0.0.1/localhost), "
            f"got {host!r}"
        )
    return host.rstrip("/")


def split_reasoning_and_answer(raw_content: str, explicit_thinking: str = "") -> tuple[str, str]:
    """Separate optional Qwen3 <think>...</think> reasoning from the final answer text."""
    text = raw_content or ""
    reasoning_parts: list[str] = []
    if explicit_thinking:
        reasoning_parts.append(explicit_thinking.strip())

    # Case 1: complete <think>...</think> tags
    if "<think>" in text and "</think>" in text:
        blocks = re.findall(r"<think>(.*?)</think>", text, flags=re.S)
        reasoning_parts.extend(b.strip() for b in blocks if b.strip())
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        return "\n".join(reasoning_parts).strip(), cleaned

    # Case 2: template opened <think> in prompt so output only contains closing </think>
    if "</think>" in text:
        before, after = text.rsplit("</think>", 1)
        if before.strip():
            reasoning_parts.append(before.strip())
        return "\n".join(reasoning_parts).strip(), after.strip()

    # Case 3: unclosed <think> (e.g. truncated mid-thought)
    if "<think>" in text:
        _, rest = text.split("<think>", 1)
        reasoning_parts.append(rest.strip())
        return "\n".join(reasoning_parts).strip(), ""

    return "\n".join(reasoning_parts).strip(), text.strip()


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_calls, list):
        return []
    normalized: list[dict[str, Any]] = []
    for idx, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"_raw_invalid_json": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        if name:
            normalized.append(
                {
                    "id": str(call.get("id") or f"call_{idx}"),
                    "name": name,
                    "arguments": args,
                }
            )
    return normalized


class OllamaClient:
    """Thin local HTTP client for Ollama /api/chat with frozen Gate 0 defaults."""

    def __init__(
        self,
        host: str | None = None,
        model: str | None = None,
        *,
        num_gpu: int | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        temperature: float | None = None,
        timeout_s: int | None = None,
        think: bool | None = None,
    ) -> None:
        raw_host = host or os.environ.get("GRID_OLLAMA_HOST", "http://127.0.0.1:11434")
        self.host = validate_local_host(raw_host)
        self.model = model or os.environ.get("GRID_OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
        self.num_gpu = int(
            num_gpu if num_gpu is not None else os.environ.get("GRID_OLLAMA_NUM_GPU", "0")
        )
        self.num_ctx = int(
            num_ctx if num_ctx is not None else os.environ.get("GRID_OLLAMA_NUM_CTX", "4096")
        )
        self.num_predict = int(
            num_predict if num_predict is not None else os.environ.get("GRID_LLM_MAX_TOKENS", "512")
        )
        self.temperature = float(
            temperature if temperature is not None else os.environ.get("GRID_LLM_TEMPERATURE", "0")
        )
        raw_timeout = int(
            timeout_s if timeout_s is not None else os.environ.get("GRID_LLM_TIMEOUT_S", "120")
        )
        if raw_timeout <= 0 or raw_timeout > MAX_ALLOWED_TIMEOUT_S:
            raise ValueError(
                f"timeout_s must be between 1 and {MAX_ALLOWED_TIMEOUT_S}, got {raw_timeout}"
            )
        self.timeout_s = raw_timeout
        self.think = think

    def settings(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "model": self.model,
            "num_gpu": self.num_gpu,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "temperature": self.temperature,
            "timeout_s": self.timeout_s,
            "think": self.think,
        }

    def check_health(self, timeout_s: float = 3.0) -> tuple[bool, str]:
        """Check whether the local Ollama server is reachable and lists the configured model."""
        try:
            req = urllib.request.Request(f"{self.host}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            if self.model in models:
                return True, f"Ollama online at {self.host} with model '{self.model}'."
            return (
                False,
                f"Ollama reachable at {self.host}, but model '{self.model}' is not installed "
                f"(available: {models}).",
            )
        except Exception as exc:
            return (
                False,
                f"Local Ollama server not reachable at {self.host} ({exc}). "
                "Start Ollama locally; plots and deterministic signal features still work offline.",
            )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Execute one bounded local /api/chat call without remote fallback."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
                "num_gpu": self.num_gpu,
                "num_ctx": self.num_ctx,
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        if tools is not None:
            payload["tools"] = tools

        encoded = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            latency_s = round(time.perf_counter() - t0, 3)
        except (TimeoutError, socket.timeout):
            return {
                "ok": False,
                "error": "timeout",
                "error_detail": f"Ollama call timed out after {self.timeout_s}s.",
                "model_id": self.model,
                "raw_content": "",
                "reasoning": "",
                "content": "",
                "tool_calls": [],
                "done_reason": "timeout",
                "truncated": False,
                "latency_s": round(time.perf_counter() - t0, 3),
                "usage": "unavailable",
                "settings": self.settings(),
            }
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            OSError,
            json.JSONDecodeError,
        ) as exc:
            return {
                "ok": False,
                "error": "connection_error",
                "error_detail": str(exc),
                "model_id": self.model,
                "raw_content": "",
                "reasoning": "",
                "content": "",
                "tool_calls": [],
                "done_reason": "error",
                "truncated": False,
                "latency_s": round(time.perf_counter() - t0, 3),
                "usage": "unavailable",
                "settings": self.settings(),
            }

        msg = body.get("message") or {}
        raw_content = str(msg.get("content") or "")
        explicit_thinking = str(msg.get("thinking") or "")
        reasoning, clean_content = split_reasoning_and_answer(raw_content, explicit_thinking)
        tool_calls = _normalize_tool_calls(msg.get("tool_calls"))
        done_reason = str(body.get("done_reason") or "stop")

        prompt_tok = body.get("prompt_eval_count")
        eval_tok = body.get("eval_count")
        usage: Any = (
            {"prompt_tokens": int(prompt_tok), "eval_tokens": int(eval_tok)}
            if prompt_tok is not None or eval_tok is not None
            else "unavailable"
        )

        return {
            "ok": True,
            "error": None,
            "error_detail": None,
            "model_id": str(body.get("model") or self.model),
            "raw_content": raw_content,
            "reasoning": reasoning,
            "content": clean_content,
            "tool_calls": tool_calls,
            "done_reason": done_reason,
            "truncated": done_reason == "length",
            "latency_s": latency_s,
            "usage": usage,
            "settings": self.settings(),
        }
