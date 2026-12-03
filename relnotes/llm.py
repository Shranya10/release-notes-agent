"""Provider-agnostic LLM client over the OpenAI-compatible chat API.

Works with Gemini (free tier), Groq (free tier), OpenAI, OpenRouter or a local
Ollama, chosen by environment variables. No SDK: one POST, so the request we
log is exactly the request we send.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import requests

PRESETS = {
    "GEMINI_API_KEY": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"),
    "GROQ_API_KEY": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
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


def chat(cfg: LLMConfig, system: str, user: str, temperature: float = 0.2, timeout: int = 120) -> LLMResult:
    t = time.perf_counter()
    last = ""
    for attempt in range(3):
        try:
            r = requests.post(f"{cfg.base_url}/chat/completions", timeout=timeout,
                              headers={"Authorization": f"Bearer {cfg.api_key}"},
                              json={"model": cfg.model, "temperature": temperature,
                                    "messages": [{"role": "system", "content": system},
                                                 {"role": "user", "content": user}]})
        except requests.RequestException as e:
            last = f"network: {e.__class__.__name__}"
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            last = f"HTTP {r.status_code}"
            time.sleep(2 ** attempt * 3)
            continue
        if r.status_code >= 400:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
        d = r.json()
        try:
            text = d["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as e:
            raise LLMError(f"unexpected response shape: {str(d)[:300]}") from e
        u = d.get("usage") or {}
        return LLMResult(text, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)),
                         (time.perf_counter() - t) * 1000)
    raise LLMError(f"gave up after retries ({last})")
