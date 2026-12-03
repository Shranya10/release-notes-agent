"""Provider-agnostic LLM client over the OpenAI-compatible chat API.

Works with Gemini (free tier), Groq (free tier), OpenAI, OpenRouter or a local
Ollama, chosen by environment variables. No SDK: one POST, so the request we
log is exactly the request we send.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass

import requests

PRESETS = {
    "GEMINI_API_KEY": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"),
    "GROQ_API_KEY": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    "OPENAI_API_KEY": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "OPENROUTER_API_KEY": ("https://openrouter.ai/api/v1", "meta-llama/llama-3.3-70b-instruct:free"),
}


@dataclass
class LLMConfig:
    base_url: str
    api_key: str
    model: str

    @classmethod
    def from_env(cls) -> "LLMConfig | None":
        if os.environ.get("LLM_BASE_URL"):
            return cls(os.environ["LLM_BASE_URL"].rstrip("/"), os.environ.get("LLM_API_KEY", "none"),
                       os.environ.get("LLM_MODEL", "llama3.1"))
        for env, (url, model) in PRESETS.items():
            if os.environ.get(env):
                return cls(url, os.environ[env], os.environ.get("LLM_MODEL", model))
        return None


@dataclass
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    ms: float


class LLMError(RuntimeError):
    pass


class LLMTooLarge(LLMError):
    """HTTP 413: this one request exceeds the provider's per-minute token budget.
    Waiting cannot help; the caller must send less (see agent.write_with_llm)."""


_TRY_AGAIN = re.compile(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", re.I)


def retry_after_seconds(r: requests.Response) -> float | None:
    """How long the provider asked us to wait: Retry-After header, else Groq's message text."""
    h = r.headers.get("retry-after")
    if h:
        try:
            return float(h)
        except ValueError:
            pass
    m = _TRY_AGAIN.search(r.text or "")
    if m:
        mins, val, unit = m.groups()
        return (int(mins or 0) * 60) + (float(val) / 1000 if unit.lower() == "ms" else float(val))
    return None


def chat(cfg: LLMConfig, system: str, user: str, temperature: float = 0.2, timeout: int = 120,
         max_wait_s: float = 150.0, on_wait=None) -> LLMResult:
    """One chat call. Rate limits (429) wait as long as the provider asks, up to
    max_wait_s in total; v1 waited a fixed 3 s + 6 s and gave up (Windows eval:
    httpx, numpy, tokio, svelte all hit 'gave up after retries (HTTP 429)')."""
    t = time.perf_counter()
    waited, last = 0.0, ""
    for attempt in range(8):
        try:
            r = requests.post(f"{cfg.base_url}/chat/completions", timeout=timeout,
                              headers={"Authorization": f"Bearer {cfg.api_key}"},
                              json={"model": cfg.model, "temperature": temperature,
                                    "messages": [{"role": "system", "content": system},
                                                 {"role": "user", "content": user}]})
        except requests.RequestException as e:
            last, delay = f"network: {e.__class__.__name__}", 2.0 ** attempt
        else:
            if r.status_code == 413:
                raise LLMTooLarge(f"HTTP 413: {r.text[:300]}")
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                delay = retry_after_seconds(r) if r.status_code == 429 else None
                delay = (delay if delay is not None else 3.0 * 2 ** attempt) + 0.5
            elif r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
            else:
                d = r.json()
                try:
                    text = d["choices"][0]["message"]["content"] or ""
                except (KeyError, IndexError) as e:
                    raise LLMError(f"unexpected response shape: {str(d)[:300]}") from e
                u = d.get("usage") or {}
                return LLMResult(text, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)),
                                 (time.perf_counter() - t) * 1000)
        if waited + delay > max_wait_s:
            break
        if on_wait:
            on_wait(delay, last)
        time.sleep(delay)
        waited += delay
    raise LLMError(f"gave up after waiting {waited:.0f}s ({last})")
