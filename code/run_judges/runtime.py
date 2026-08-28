"""Small runtime shared by the RuVerBench judge runners.

The runtime deliberately uses only the Python standard library. It provides a
minimal OpenAI-compatible client and a local response cache so the domain
evaluators can remain focused on benchmark-specific parsing.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                parts.append(str(item.get("text", item.get("content", item))))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    if value is None:
        return ""
    return str(value)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def fallback_binary_label(key: str) -> bool:
    """Return the protocol's random binary label for an unparsable judgment."""
    seed = os.getenv("VERIBENCH_FALLBACK_SEED", "").strip()
    if seed:
        digest = hashlib.sha256(f"{seed}\0{key}".encode("utf-8")).digest()
        return bool(digest[0] & 1)
    return bool(secrets.randbits(1))


class JsonCache:
    """Process-safe-enough JSON cache for deterministic judge calls."""

    def __init__(self, location: str | Path):
        path = Path(location)
        self.path = path if path.suffix else path / "responses.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._values: dict[str, Any] = self._load()
        self._dirty = False

    @staticmethod
    def _key(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    def get(self, key: str) -> Any:
        with self._lock:
            return self._values.get(self._key(key))

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._values[self._key(key)] = value
            self._dirty = True

    def check_prompt(self, prompt: str) -> Any:
        return self.get(prompt)

    def save_prompt(self, prompt: str, response: Any) -> None:
        self.set(prompt, response)

    def flush(self) -> None:
        with self._lock:
            if not self._dirty and self.path.exists():
                return
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(self._values, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.path)
            self._dirty = False


class APIModel:
    """Minimal OpenAI-compatible chat client used by both domain runners."""

    def __init__(self, cache_url: str, base_url: str, model_name: str, api_key: str = "EMPTY"):
        self.base_url = self._normalize_base_url(base_url)
        if not self.base_url:
            raise ValueError("JUDGE_BASE_URL must point to an OpenAI-compatible /v1 endpoint.")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = _env_int("JUDGE_TIMEOUT", 600)
        self.cache = JsonCache(cache_url)

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        value = (base_url or "").strip().rstrip("/")
        if value.endswith("/chat/completions"):
            value = value[: -len("/chat/completions")]
        return value

    @staticmethod
    def _cache_enabled(temperature: float, top_p: float | None, top_k: int | None) -> bool:
        disabled = os.getenv("VERIBENCH_DISABLE_JUDGE_CACHE", "").lower() in {
            "1", "true", "yes", "on"
        }
        return not disabled and temperature == 0.0 and top_p is None and top_k is None

    def _sampling(self, max_tokens: int, temperature: float) -> dict[str, Any]:
        top_p_raw = os.getenv("VERIBENCH_JUDGE_TOP_P")
        top_k_raw = os.getenv("VERIBENCH_JUDGE_TOP_K")
        params: dict[str, Any] = {
            "max_tokens": _env_int("VERIBENCH_JUDGE_MAX_NEW_TOKENS", max_tokens),
            "temperature": _env_float("VERIBENCH_JUDGE_TEMPERATURE", temperature),
        }
        if top_p_raw and top_p_raw.strip():
            params["top_p"] = float(top_p_raw)
        if top_k_raw and top_k_raw.strip():
            params["top_k"] = int(top_k_raw)
        return params

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key and self.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"judge API returned HTTP {exc.code}: {detail[:500]}") from exc
        except URLError as exc:
            raise RuntimeError(f"judge API request failed: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError("judge API returned invalid JSON") from exc
        if not isinstance(result, dict):
            raise RuntimeError("judge API response must be a JSON object")
        return result

    def generate_chat_with_metadata(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 8192,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        params = self._sampling(max_tokens, temperature)
        top_p = params.get("top_p")
        top_k = params.get("top_k")
        cacheable = self._cache_enabled(params["temperature"], top_p, top_k)
        cache_key = json.dumps(
            {"model": self.model_name, "messages": messages, "params": params},
            ensure_ascii=False,
            sort_keys=True,
        )
        if cacheable:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return {"response": cached, "usage": {}, "cache_hit": True}

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": params["max_tokens"],
            "temperature": params["temperature"],
        }
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload.setdefault("extra_body", {})["top_k"] = top_k
        if response_format is not None:
            payload["response_format"] = response_format

        last_error: Exception | None = None
        for attempt in range(3):
            try:
                raw = self._request(payload)
                choices = raw.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise RuntimeError("judge API response contains no choices")
                message = choices[0].get("message", {})
                result = _as_text(message.get("content"))
                if not result:
                    raise RuntimeError("judge API returned an empty message")
                if cacheable:
                    self.cache.set(cache_key, result)
                    self.cache.flush()
                return {
                    "response": result,
                    "usage": raw.get("usage", {}) or {},
                    "cache_hit": False,
                }
            except Exception as exc:  # retry transient endpoint failures
                last_error = exc
                if attempt < 2:
                    time.sleep(2**attempt)
        raise RuntimeError(str(last_error)) from last_error

    def generate_chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str | None:
        return self.generate_chat_with_metadata(messages, **kwargs)["response"]

    def generate(self, prompt: str, **kwargs: Any) -> str | None:
        return self.generate_chat([{"role": "user", "content": prompt}], **kwargs)

    def save_cache(self) -> None:
        self.cache.flush()
