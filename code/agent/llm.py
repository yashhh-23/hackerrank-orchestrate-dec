"""Single rate-limited multi-provider LLM/VLM/Whisper client with input-hash cache and usage tracking."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import mimetypes
import os
import re
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .rate_limiter import RateLimiterRegistry, RetryableHTTPError

def _load_dotenv_files() -> None:
    try:
        from dotenv import load_dotenv

        code_env = Path(__file__).resolve().parents[1] / ".env"
        if code_env.exists():
            load_dotenv(code_env)
        load_dotenv()
    except ImportError:
        for env_candidate in (Path(__file__).resolve().parents[1] / ".env", Path(".env")):
            if not env_candidate.exists():
                continue
            for line in env_candidate.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#") and "=" in stripped:
                    k, v = stripped.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv_files()

_LOGGER = logging.getLogger(__name__)
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_OPENAI_COMPAT_ENDPOINTS: dict[str, tuple[str, str]] = {
    "cerebras": ("https://api.cerebras.ai/v1/chat/completions", "cerebras_key"),
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "groq_key"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "openrouter_key"),
    "nim": ("https://integrate.api.nvidia.com/v1/chat/completions", "nvidia_key"),
}


_SCHEMA_KEYS = frozenset({"allocations_json", "approved", "verdict", "supported"})


def _extract_last_schema_json(text: str, stage: str = "") -> str | None:
    """Return the last balanced JSON object in reasoning text using an O(N) forward scan."""
    if not text or "{" not in text:
        return None
    tail = text[-100_000:]
    decoder = json.JSONDecoder()
    last_match: str | None = None
    idx = 0
    n = len(tail)
    while idx < n:
        pos = tail.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(tail, pos)
            if isinstance(obj, dict) and (
                stage in ("brief_parse", "creative_card") or (_SCHEMA_KEYS & set(obj.keys()))
            ):
                last_match = tail[pos:end_pos]
            idx = max(pos + 1, end_pos)
        except json.JSONDecodeError:
            idx = pos + 1
    return last_match


def _sanitize_error_msg(exc: Exception) -> str:
    msg = f"{type(exc).__name__}: {exc!r}"
    msg = re.sub(r"([?&]key=)[^&\s'\"]+", r"\1[REDACTED]", msg)
    msg = re.sub(r"(Bearer\s+|x-goog-api-key['\"]?\s*[:=]\s*['\"]?)[A-Za-z0-9._-]+", r"\1[REDACTED]", msg, flags=re.IGNORECASE)
    msg = re.sub(r"(://)[^/@\s]+@", r"\1[REDACTED]@", msg)
    msg = re.sub(r"\b(?:AIza[A-Za-z0-9_-]{10,}|gsk_[A-Za-z0-9_-]{10,}|sk-or-v1-[A-Za-z0-9_-]{10,}|nvapi-[A-Za-z0-9_-]{10,})", "[REDACTED]", msg)
    return msg


_LIST_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-flash": (0.15, 0.60),
    "gemini-lite": (0.075, 0.30),
    "groq": (0.20, 0.60),
    "openrouter": (0.15, 0.60),
    "nim": (0.20, 0.60),
    "ollama": (0.0, 0.0),
}


def parse_json_response(text: str) -> dict[str, Any]:
    """Strip optional markdown code fences and parse JSON object."""
    s = (text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(s[start : end + 1])
            except json.JSONDecodeError:
                parsed, _ = json.JSONDecoder().raw_decode(s[start:])
        else:
            raise
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    val = headers.get("retry-after") or headers.get("Retry-After")
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _csv_env(key: str, default: list[str]) -> list[str]:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return default
    return [x.strip() for x in raw.split(",") if x.strip()]


def _image_message(mime: str, b64: str, prompt: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def _normalize_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        nm = {k: v for k, v in msg.items() if k != "raw_parts"}
        if nm.get("role") == "assistant" and nm.get("tool_calls"):
            norm_tcs = []
            for tc in nm["tool_calls"]:
                if "function" in tc:
                    norm_tcs.append(tc)
                    continue
                args_val = tc.get("arguments") or {}
                args_str = args_val if isinstance(args_val, str) else json.dumps(args_val, ensure_ascii=False)
                norm_tcs.append(
                    {
                        "id": tc.get("id") or f"call_{len(norm_tcs)}",
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": args_str},
                    }
                )
            nm["tool_calls"] = norm_tcs
        elif nm.get("role") == "tool" and not isinstance(nm.get("content"), str):
            nm["content"] = json.dumps(nm.get("content"), ensure_ascii=False)
        normalized.append(nm)
    return normalized


def _parse_openai_response(data: dict[str, Any], provider: str, model: str, stage: str = "") -> dict[str, Any]:
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices in {provider}/{model} response")
    choice = choices[0].get("message") or {}
    usage = data.get("usage") or {}
    tool_calls: list[dict[str, Any]] = []
    for tc in choice.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(parsed_args, dict):
                raise ValueError("tool arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            _LOGGER.warning("Malformed tool-call arguments from %s/%s: %s", provider, model, exc)
            parsed_args = {"_malformed_json": True, "_raw": raw_args}
        tool_calls.append(
            {
                "id": tc.get("id") or f"call_{len(tool_calls)}",
                "name": fn.get("name"),
                "arguments": parsed_args,
            }
        )
    content_str = choice.get("content") or ""
    if not content_str.strip() and not tool_calls:
        reasoning_str = choice.get("reasoning") or choice.get("reasoning_content") or ""
        candidate = _extract_last_schema_json(reasoning_str, stage=stage)
        if candidate is not None:
            content_str = candidate
    return {
        "content": content_str,
        "tool_calls": tool_calls,
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
    }


def _gemini_parts_from_user_content(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return [{"text": str(content)}]
    parts: list[dict[str, Any]] = []
    for item in content:
        if item.get("type") == "text":
            parts.append({"text": item["text"]})
        elif item.get("type") == "image_url":
            data_url = item["image_url"]["url"]
            if data_url.startswith("data:"):
                header, b64 = data_url.split(",", 1)
                mime = header.split(";")[0].split(":", 1)[1]
                parts.append({"inlineData": {"mimeType": mime, "data": b64}})
    return parts


def _build_gemini_contents(messages: list[dict[str, Any]]) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    system_parts: list[dict[str, str]] = []
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        content = msg.get("content")
        if role == "system":
            system_parts.append({"text": str(content)})
        elif role == "assistant":
            if msg.get("raw_parts"):
                contents.append({"role": "model", "parts": msg["raw_parts"]})
            else:
                parts: list[dict[str, Any]] = []
                if content:
                    parts.append({"text": str(content)})
                for tc in msg.get("tool_calls") or []:
                    parts.append({"functionCall": {"name": tc["name"], "args": tc.get("arguments") or {}}})
                if parts:
                    contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            fr_part = {"functionResponse": {"name": msg["name"], "response": {"result": content}}}
            if contents and contents[-1]["role"] == "user" and any("functionResponse" in p for p in contents[-1]["parts"]):
                contents[-1]["parts"].append(fr_part)
            else:
                contents.append({"role": "user", "parts": [fr_part]})
        else:
            contents.append({"role": "user", "parts": _gemini_parts_from_user_content(content)})
    return system_parts, contents


def _parse_gemini_response(data: dict[str, Any], model: str) -> dict[str, Any]:
    block_reason = (data.get("promptFeedback") or {}).get("blockReason")
    if block_reason:
        raise RuntimeError(f"Gemini blocked prompt: blockReason={block_reason}")
    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError(f"Gemini returned no candidates for model={model}")
    cand = cands[0] or {}
    finish_reason = cand.get("finishReason")
    parts_out = (cand.get("content") or {}).get("parts") or []
    if not parts_out and finish_reason in ("SAFETY", "RECITATION", "MALFORMED_FUNCTION_CALL"):
        raise RuntimeError(f"Gemini candidate stopped with finishReason={finish_reason}")

    text_chunks: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for part in parts_out:
        if "text" in part:
            text_chunks.append(part["text"])
        elif "functionCall" in part:
            fc = part["functionCall"]
            tool_calls.append(
                {
                    "id": f"call_{len(tool_calls)}",
                    "name": fc["name"],
                    "arguments": fc.get("args") or {},
                }
            )
    usage = data.get("usageMetadata") or {}
    return {
        "content": "\n".join(text_chunks).strip(),
        "tool_calls": tool_calls,
        "raw_parts": parts_out,
        "input_tokens": int(usage.get("promptTokenCount") or 0),
        "output_tokens": int(usage.get("candidatesTokenCount") or 0),
    }


class LLMClient:
    """Unified rate-limited client for Google AI Studio, Groq, OpenRouter, and NVIDIA NIM."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        usage_log_path: str | Path | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        base = Path(__file__).resolve().parents[1]
        env_cache = os.environ.get("LLM_CACHE_DIR")
        self.cache_dir = Path(cache_dir) if cache_dir else (Path(env_cache) if env_cache else base / ".cache" / "llm")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.usage_log_path = Path(usage_log_path) if usage_log_path else base / "traces" / "usage_log.jsonl"
        self.usage_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_lock = threading.Lock()
        self._disabled_routes: set[tuple[str, str]] = set()
        self.ollama_base_url = os.environ.get("OLLAMA_BASE_URL", "").strip().rstrip("/")
        if self.ollama_base_url and timeout_sec == 120.0:
            timeout_sec = 300.0
        self.http = httpx.Client(timeout=timeout_sec)

        self.cerebras_key = os.environ.get("CEREBRAS_API_KEY") or ""
        self.gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        self.groq_key = os.environ.get("GROQ_API_KEY") or ""
        self.openrouter_key = os.environ.get("OPENROUTER_API_KEY") or ""
        self.nvidia_key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("NIM_API_KEY") or ""

        self.cerebras_models = _csv_env("CEREBRAS_MODELS", ["llama-3.3-70b", "qwen-3-32b"])
        self.gemini_planner_model = os.environ.get("GEMINI_PLANNER_MODEL", "gemini-3.8-flash")
        self.gemini_lite_model = os.environ.get("GEMINI_LITE_MODEL", "gemini-3.5-flash-lite")
        self.groq_models = _csv_env("GROQ_MODELS", ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"])
        self.openrouter_models = _csv_env(
            "OPENROUTER_MODELS",
            ["nvidia/nemotron-3.5-lightning:free", "google/gemma-4-31b-it:free"],
        )
        self.openrouter_vlm_model = os.environ.get(
            "OPENROUTER_VLM_MODEL", "nvidia/nemotron-3.5-super-vl:free"
        )
        self.nim_models = _csv_env(
            "NIM_MODELS",
            ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3.5-bolt-e4b"],
        )
        self.nim_vlm_model = os.environ.get("NIM_VLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
        self.groq_whisper_model = os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")

        self.ollama_planner_model = os.environ.get("OLLAMA_PLANNER_MODEL", "qwen3.8:27b")
        self.ollama_judge_model = os.environ.get("OLLAMA_JUDGE_MODEL", "gpt-oss:20b")

        self.limiter = RateLimiterRegistry(
            {
                "cerebras": float(os.environ.get("CEREBRAS_RPM", 30)),
                "google_flash": float(os.environ.get("GEMINI_FLASH_RPM", 5)),
                "google_lite": float(os.environ.get("GEMINI_LITE_RPM", 15)),
                "groq": float(os.environ.get("GROQ_RPM", 10)),
                "openrouter": float(os.environ.get("OPENROUTER_RPM", 20)),
                "nim": float(os.environ.get("NIM_RPM", 40)),
                "ollama": 120.0,
            }
        )

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.http.close()

    def _estimate_list_cost(
        self, provider: str, model: str, input_tokens: int, output_tokens: int, audio_seconds: float = 0.0
    ) -> float:
        if audio_seconds > 0:
            # Whisper list price ~$0.04/hr
            return round((audio_seconds / 3600.0) * 0.04, 6)
        if provider == "google":
            tier = "gemini-lite" if "lite" in model.lower() else "gemini-flash"
        else:
            tier = provider if provider in _LIST_PRICING_PER_1M else "openrouter"
        in_p, out_p = _LIST_PRICING_PER_1M[tier]
        return round((input_tokens * in_p + output_tokens * out_p) / 1_000_000.0, 6)

    def _record_usage(
        self,
        *,
        case_id: str | None,
        stage: str,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        cache_hit: bool,
        audio_seconds: float = 0.0,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "case_id": case_id,
            "stage": stage,
            "provider": provider,
            "model": model,
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "audio_seconds": round(float(audio_seconds), 2),
            "latency_ms": int(latency_ms),
            "cache_hit": bool(cache_hit),
            "actual_cost_usd": 0.0,
            "list_price_usd": self._estimate_list_cost(
                provider, model, input_tokens, output_tokens, audio_seconds=audio_seconds
            ),
        }
        with self._log_lock:
            with self.usage_log_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(entry, separators=(",", ":")) + "\n")

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        p = self.cache_dir / f"{key}.json"
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def _cache_put(self, key: str, value: dict[str, Any]) -> None:
        p = self.cache_dir / f"{key}.json"
        tmp = p.with_suffix(".json.tmp")
        with self._log_lock:
            tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            tmp.replace(p)

    def _lookup_cached(
        self,
        cache_key: str,
        *,
        case_id: str | None,
        stage: str,
    ) -> dict[str, Any] | None:
        cached = self._cache_get(cache_key)
        if cached is None:
            return None
        self._record_usage(
            case_id=case_id,
            stage=stage,
            provider=cached["provider"],
            model=cached["model"],
            input_tokens=cached.get("input_tokens", 0),
            output_tokens=cached.get("output_tokens", 0),
            latency_ms=0,
            cache_hit=True,
            audio_seconds=cached.get("duration", 0.0),
        )
        return {**cached, "cache_hit": True}

    def _save_and_record(
        self,
        cache_key: str,
        payload: dict[str, Any],
        *,
        case_id: str | None,
        stage: str,
    ) -> dict[str, Any]:
        self._cache_put(cache_key, payload)
        self._record_usage(
            case_id=case_id,
            stage=stage,
            provider=payload["provider"],
            model=payload["model"],
            input_tokens=payload.get("input_tokens", 0),
            output_tokens=payload.get("output_tokens", 0),
            latency_ms=payload.get("latency_ms", 0),
            cache_hit=False,
            audio_seconds=payload.get("duration", 0.0),
        )
        return payload

    def _request_json_with_retry(
        self,
        bucket: str,
        method: str,
        url: str,
        **request_kwargs: Any,
    ) -> dict[str, Any]:
        sender = self.http.post if method == "POST" else self.http.get

        def _do() -> dict[str, Any]:
            r = sender(url, **request_kwargs)
            if r.status_code in _RETRYABLE_STATUS_CODES:
                raise RetryableHTTPError(r.status_code, r.text[:300], _parse_retry_after(r.headers))
            r.raise_for_status()
            return r.json()

        return self.limiter.call_with_retry(bucket, _do)

    def route_for_stage(self, stage: str, *, include_disabled: bool = False) -> list[tuple[str, str]]:
        """Ordered (provider, model) route chain per stage."""
        ollama_planner = [("ollama", self.ollama_base_url, [self.ollama_planner_model])] if self.ollama_base_url else []
        ollama_judge = [("ollama", self.ollama_base_url, [self.ollama_judge_model])] if self.ollama_base_url else []
        fast_nim_models = ["nvidia/nemotron-3.5-lightning-30b-a3b"]
        planner_chain = ollama_planner + [
            ("cerebras", self.cerebras_key, self.cerebras_models),
            ("nim", self.nvidia_key, fast_nim_models),
            ("groq", self.groq_key, self.groq_models),
            ("google", self.gemini_key, [self.gemini_planner_model]),
            ("openrouter", self.openrouter_key, self.openrouter_models),
        ]
        critic_chain = ollama_judge + [
            ("openrouter", self.openrouter_key, self.openrouter_models),
            ("nim", self.nvidia_key, self.nim_models),
            ("groq", self.groq_key, self.groq_models),
        ]
        specs: dict[str, list[tuple[str, str, list[str]]]] = {
            "planner": planner_chain,
            "repair": planner_chain,
            "brief_parse": [
                ("google", self.gemini_key, [self.gemini_lite_model]),
                ("groq", self.groq_key, self.groq_models),
                ("openrouter", self.openrouter_key, self.openrouter_models),
            ],
            "creative_card": [
                ("google", self.gemini_key, [self.gemini_lite_model]),
                ("openrouter", self.openrouter_key, [self.openrouter_vlm_model]),
            ],
            "critic": critic_chain,
            "judge": critic_chain,
            "calibration": critic_chain,
            "vlm_recheck": [
                ("nim", self.nvidia_key, [self.nim_vlm_model]),
                ("openrouter", self.openrouter_key, [self.openrouter_vlm_model]),
                ("google", self.gemini_key, [self.gemini_planner_model]),
            ],
            "inspect_creative_followup": [
                ("google", self.gemini_key, [self.gemini_planner_model]),
                ("openrouter", self.openrouter_key, [self.openrouter_vlm_model]),
                ("nim", self.nvidia_key, [self.nim_vlm_model]),
            ],
        }
        if stage not in specs:
            raise ValueError(f"Unknown routing stage: {stage!r}")
        configured = [(prov, model) for prov, key, models in specs[stage] if key for model in models]
        if include_disabled:
            return configured
        with self._log_lock:
            disabled = set(self._disabled_routes)
        return [r for r in configured if r not in disabled]

    def _maybe_disable_route(self, provider: str, model: str, exc: Exception) -> None:
        disable = False
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 402, 403, 404, 410):
            disable = True
        elif isinstance(exc, RetryableHTTPError) and exc.status_code == 429:
            low = str(exc).lower()
            if "quota exceeded" in low or "exceeded your current quota" in low or "resource_exhausted" in low:
                disable = True
        if disable:
            with self._log_lock:
                self._disabled_routes.add((provider, model))

    def chat(
        self,
        *,
        stage: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        case_id: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        preferred_routes: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Execute a cached, rate-limited chat/tool call with provider fallback."""
        configured_routes = (
            preferred_routes if preferred_routes is not None else self.route_for_stage(stage, include_disabled=True)
        )
        cache_key = _sha256_json(
            {
                "stage": stage,
                "routes": configured_routes,
                "messages": messages,
                "tools": tools,
                "json_mode": json_mode,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        cached = self._lookup_cached(cache_key, case_id=case_id, stage=stage)
        if cached is not None:
            return cached

        routes = preferred_routes if preferred_routes is not None else self.route_for_stage(stage)
        if not routes:
            if configured_routes:
                raise RuntimeError(f"All configured routes for stage={stage!r} are disabled/exhausted.")
            raise RuntimeError(
                f"No API keys configured for stage={stage!r}. Set GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY / NVIDIA_API_KEY."
            )

        errors: list[str] = []
        last_exc: Exception | None = None
        for provider, model in routes:
            t0 = time.monotonic()
            try:
                if provider == "google":
                    resp = self._call_google_chat(
                        model=model,
                        messages=messages,
                        tools=tools,
                        json_mode=json_mode,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                else:
                    resp = self._call_openai_compat(
                        provider=provider,
                        model=model,
                        messages=messages,
                        tools=tools,
                        json_mode=json_mode,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        stage=stage,
                    )
                content_val = resp.get("content") or ""
                tcs_val = resp.get("tool_calls") or []
                if not content_val.strip() and not tcs_val:
                    raise RuntimeError(f"Empty completion from {provider}/{model}")
                payload = {
                    "provider": provider,
                    "model": model,
                    "content": content_val,
                    "tool_calls": tcs_val,
                    "raw_parts": resp.get("raw_parts"),
                    "input_tokens": resp.get("input_tokens", 0),
                    "output_tokens": resp.get("output_tokens", 0),
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                    "cache_hit": False,
                }
                return self._save_and_record(cache_key, payload, case_id=case_id, stage=stage)
            except (httpx.HTTPError, RetryableHTTPError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError, OSError) as exc:
                last_exc = exc
                self._maybe_disable_route(provider, model, exc)
                err_s = _sanitize_error_msg(exc)
                _LOGGER.warning("LLM route %s/%s failed for stage=%s: %s", provider, model, stage, err_s)
                errors.append(f"{provider}/{model}: {err_s}")

        raise RuntimeError(f"All routes failed for stage={stage}: {'; '.join(errors)}") from last_exc

    def _call_openai_compat(
        self,
        *,
        provider: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        json_mode: bool,
        temperature: float,
        max_tokens: int,
        stage: str = "",
    ) -> dict[str, Any]:
        if provider == "ollama":
            url = f"{self.ollama_base_url}/chat/completions"
            headers = {"Authorization": "Bearer ollama", "Content-Type": "application/json"}
        elif provider not in _OPENAI_COMPAT_ENDPOINTS:
            raise ValueError(f"Unknown OpenAI-compat provider: {provider}")
        else:
            url, key_attr = _OPENAI_COMPAT_ENDPOINTS[provider]
            headers = {"Authorization": f"Bearer {getattr(self, key_attr)}", "Content-Type": "application/json"}
        body: dict[str, Any] = {
            "model": model,
            "messages": _normalize_openai_messages(messages),
            "temperature": temperature,
            "max_tokens": max(max_tokens, 16384) if provider in ("ollama", "nim") else max_tokens,
        }
        if provider == "nim":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if json_mode and not tools and provider not in ("ollama", "nim"):
            body["response_format"] = {"type": "json_object"}

        data = self._request_json_with_retry(provider, "POST", url, headers=headers, json=body)
        return _parse_openai_response(data, provider, model, stage=stage)

    def _call_google_chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        json_mode: bool,
        temperature: float,
        max_tokens: int,
        stage: str = "",
    ) -> dict[str, Any]:
        bucket = "google_lite" if "lite" in model.lower() else "google_flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": self.gemini_key, "Content-Type": "application/json"}

        system_parts, contents = _build_gemini_contents(messages)
        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}
        if json_mode and not tools:
            body["generationConfig"]["responseMimeType"] = "application/json"
        if tools:
            decls = [t["function"] for t in tools if t.get("type") == "function"]
            if decls:
                body["tools"] = [{"functionDeclarations": decls}]

        data = self._request_json_with_retry(bucket, "POST", url, headers=headers, json=body)
        return _parse_gemini_response(data, model)

    def analyze_media(
        self,
        *,
        stage: str,
        media_path: Path,
        prompt: str,
        json_mode: bool = True,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        """Analyze an image or mp4 video (with native audio via Gemini File API, VLM fallback)."""
        media_bytes = media_path.read_bytes()
        media_sha = hashlib.sha256(media_bytes).hexdigest()
        mime, _ = mimetypes.guess_type(str(media_path))
        mime = mime or ("video/mp4" if media_path.suffix.lower() == ".mp4" else "image/jpeg")

        configured_routes = self.route_for_stage(stage, include_disabled=True)
        cache_key = _sha256_json(
            {"stage": stage, "routes": configured_routes, "media_sha": media_sha, "prompt": prompt, "json_mode": json_mode}
        )
        cached = self._lookup_cached(cache_key, case_id=case_id, stage=stage)
        if cached is not None:
            return cached

        routes = self.route_for_stage(stage)
        if not routes:
            if configured_routes:
                raise RuntimeError(f"All configured media routes for stage={stage!r} are disabled/exhausted.")
            raise RuntimeError(
                f"No API keys configured for media stage={stage!r}. Set GEMINI_API_KEY / OPENROUTER_API_KEY / NVIDIA_API_KEY."
            )

        is_video = mime.startswith("video/")
        image_msg = None if is_video else _image_message(mime, base64.b64encode(media_bytes).decode("ascii"), prompt)
        video_fallback_msgs: list[dict[str, Any]] | None = None

        errors: list[str] = []
        last_exc: Exception | None = None
        for provider, model in routes:
            t0 = time.monotonic()
            try:
                if provider == "google" and is_video:
                    resp = self._call_google_video(
                        model=model, media_bytes=media_bytes, mime=mime, prompt=prompt, json_mode=json_mode
                    )
                elif provider == "google":
                    resp = self._call_google_chat(
                        model=model,
                        messages=image_msg or [],
                        tools=None,
                        json_mode=json_mode,
                        temperature=0.0,
                        max_tokens=2048,
                    )
                else:
                    if is_video and video_fallback_msgs is None:
                        frames_b64 = _extract_keyframes_b64(media_path, max_frames=6)
                        parts: list[dict[str, Any]] = [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                            for b64 in frames_b64
                        ]
                        parts.append({"type": "text", "text": prompt})
                        video_fallback_msgs = [{"role": "user", "content": parts}]
                    resp = self._call_openai_compat(
                        provider=provider,
                        model=model,
                        messages=(video_fallback_msgs if is_video else image_msg) or [],
                        tools=None,
                        json_mode=json_mode,
                        temperature=0.0,
                        max_tokens=2048,
                    )
                content_val = (resp.get("content") or "").strip()
                if not content_val:
                    raise RuntimeError(f"Empty media response from {provider}/{model}")
                payload = {
                    "provider": provider,
                    "model": model,
                    "content": content_val,
                    "input_tokens": resp.get("input_tokens", 0),
                    "output_tokens": resp.get("output_tokens", 0),
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                    "cache_hit": False,
                }
                return self._save_and_record(cache_key, payload, case_id=case_id, stage=stage)
            except (httpx.HTTPError, RetryableHTTPError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError, OSError) as exc:
                last_exc = exc
                self._maybe_disable_route(provider, model, exc)
                err_s = _sanitize_error_msg(exc)
                _LOGGER.warning("Media route %s/%s failed for stage=%s: %s", provider, model, stage, err_s)
                errors.append(f"{provider}/{model}: {err_s}")
        raise RuntimeError(f"Media analysis failed: {'; '.join(errors)}") from last_exc

    def _call_google_video(
        self,
        *,
        model: str,
        media_bytes: bytes,
        mime: str,
        prompt: str,
        json_mode: bool,
    ) -> dict[str, Any]:
        bucket = "google_lite" if "lite" in model.lower() else "google_flash"
        auth_headers = {"x-goog-api-key": self.gemini_key}
        upload_url = "https://generativelanguage.googleapis.com/upload/v1beta/files"
        upload_headers = {
            **auth_headers,
            "X-Goog-Upload-Protocol": "raw",
            "X-Goog-Upload-Command": "upload, finalize",
            "Content-Type": mime,
        }
        file_info = self._request_json_with_retry(
            bucket, "POST", upload_url, headers=upload_headers, content=media_bytes
        ).get("file") or {}
        file_uri = file_info["uri"]
        file_name = file_info["name"]
        if not re.match(r"^files/[A-Za-z0-9_-]+$", file_name):
            raise RuntimeError(f"Unexpected Gemini file resource name: {file_name!r}")

        status_url = f"https://generativelanguage.googleapis.com/v1beta/{file_name}"
        gen_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

        try:
            state = None
            for _ in range(30):
                meta = self._request_json_with_retry(bucket, "GET", status_url, headers=auth_headers)
                state = meta.get("state")
                if state == "ACTIVE":
                    break
                if state == "FAILED":
                    raise RuntimeError(f"Gemini file processing failed: {meta}")
                time.sleep(1.5)
            if state != "ACTIVE":
                raise RuntimeError(f"Gemini file {file_name} did not become ACTIVE within timeout (last state={state})")

            body: dict[str, Any] = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"fileData": {"mimeType": mime, "fileUri": file_uri}},
                            {"text": prompt},
                        ],
                    }
                ],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 2048},
            }
            if json_mode:
                body["generationConfig"]["responseMimeType"] = "application/json"

            data = self._request_json_with_retry(
                bucket,
                "POST",
                gen_url,
                headers={**auth_headers, "Content-Type": "application/json"},
                json=body,
            )
        finally:
            try:
                r_del = self.http.delete(status_url, headers=auth_headers)
                r_del.raise_for_status()
            except Exception as exc:
                _LOGGER.warning("Failed to delete Gemini file %s: %s", file_name, _sanitize_error_msg(exc))

        parsed = _parse_gemini_response(data, model)
        return {
            "content": parsed["content"],
            "input_tokens": parsed["input_tokens"],
            "output_tokens": parsed["output_tokens"],
        }

    def transcribe_audio_fallback(
        self,
        *,
        media_path: Path,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        """Extract audio via ffmpeg and transcribe with Groq whisper-large-v3-turbo."""
        if not self.groq_key:
            raise RuntimeError("GROQ_API_KEY is required for Whisper audio fallback.")
        media_sha = hashlib.sha256(media_path.read_bytes()).hexdigest()
        cache_key = _sha256_json({"stage": "whisper", "model": self.groq_whisper_model, "media_sha": media_sha})
        cached = self._lookup_cached(cache_key, case_id=case_id, stage="audio_fallback")
        if cached is not None:
            return cached

        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_path = Path(tmpdir) / "audio.mp3"
            subprocess.run(
                [
                    "ffmpeg",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-y",
                    "-i",
                    str(media_path.resolve()),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(mp3_path),
                ],
                check=True,
                timeout=120,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            audio_bytes = mp3_path.read_bytes()

        t0 = time.monotonic()
        data = self._request_json_with_retry(
            "groq",
            "POST",
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {self.groq_key}"},
            files={"file": ("audio.mp3", audio_bytes, "audio/mpeg")},
            data={"model": self.groq_whisper_model, "response_format": "verbose_json"},
        )
        payload = {
            "provider": "groq",
            "model": self.groq_whisper_model,
            "text": data.get("text", ""),
            "language": data.get("language"),
            "segments": data.get("segments") or [],
            "duration": float(data.get("duration") or 0.0),
            "latency_ms": int((time.monotonic() - t0) * 1000),
            "cache_hit": False,
        }
        return self._save_and_record(cache_key, payload, case_id=case_id, stage="audio_fallback")

    def inspect_media_followup(
        self,
        *,
        ad: dict[str, Any],
        media_path: Path,
        creative_card: dict[str, Any] | None,
        question: str,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        """Targeted VLM follow-up when specific frames/timestamps could change the decision."""
        prompt = (
            f"Ad ID: {ad['ad_id']} | Brand: {ad['brand']} | CTA: {ad.get('cta')}\n"
            f"Ad Copy: {ad.get('ad_copy')}\n"
            f"Existing Creative Card: {json.dumps(creative_card or {}, ensure_ascii=False)}\n\n"
            f"Targeted Question: {question}\n"
            "Answer strictly from what is visible/audible in the media. Cite exact mm:ss timestamps for videos."
        )
        return self.analyze_media(
            stage="inspect_creative_followup",
            media_path=media_path,
            prompt=prompt,
            json_mode=False,
            case_id=case_id,
        )


def _extract_keyframes_b64(video_path: Path, max_frames: int = 6) -> list[str]:
    """Extract evenly spaced keyframes across the full video duration for multi-frame VLM fallback."""
    resolved = str(video_path.resolve())
    fps_expr = "fps=0.5"
    try:
        dur_out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                resolved,
            ],
            text=True,
            timeout=15,
            stderr=subprocess.DEVNULL,
        ).strip()
        dur = float(dur_out)
        if dur > 0:
            fps_expr = f"fps={max_frames / dur:.4f}"
    except (subprocess.SubprocessError, ValueError, FileNotFoundError):
        pass

    with tempfile.TemporaryDirectory() as tmpdir:
        out_pattern = str(Path(tmpdir) / "frame_%02d.jpg")
        subprocess.run(
            [
                "ffmpeg",
                "-protocol_whitelist",
                "file,pipe",
                "-y",
                "-i",
                resolved,
                "-vf",
                fps_expr,
                "-frames:v",
                str(max_frames),
                out_pattern,
            ],
            check=True,
            timeout=120,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        frames = sorted(Path(tmpdir).glob("frame_*.jpg"))
        if not frames:
            single = Path(tmpdir) / "frame_01.jpg"
            subprocess.run(
                ["ffmpeg", "-protocol_whitelist", "file,pipe", "-y", "-i", resolved, "-ss", "00:00:00", "-vframes", "1", str(single)],
                check=True,
                timeout=60,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            frames = [single]
        return [base64.b64encode(p.read_bytes()).decode("ascii") for p in frames]
