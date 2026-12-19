"""LLM access through LangChain prompt chains, with a clearly labelled offline fallback.

Any OpenAI-compatible endpoint works (Google Gemini's free tier by default). When no key is configured,
or the provider is down or rate-limited, callers receive LLMUnavailable and switch to deterministic
offline logic, so the app keeps working and tells the user it is in offline mode.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

try:  # LangChain is the primary path (required in requirements.txt)
    from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI
    HAVE_LANGCHAIN = True
except Exception:  # pragma: no cover - only for minimal local test environments
    HAVE_LANGCHAIN = False

PROVIDERS: dict[str, dict[str, str]] = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "model": "gemini-3.1-flash-lite", "secret": "GEMINI_API_KEY"},
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "secret": "OPENAI_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "model": "openai/gpt-4o-mini",
                   "secret": "OPENROUTER_API_KEY"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile",
             "secret": "GROQ_API_KEY"},
}


class LLMUnavailable(Exception):
    """Raised when no LLM is configured or the provider call fails."""


@dataclass
class LLMSettings:
    provider: str = "offline"
    api_key: str = ""
    model: str = ""
    base_url: str = ""
    temperature: float = 0.0
    timeout: int = 60

    @property
    def enabled(self) -> bool:
        return self.provider != "offline" and bool(self.api_key) and HAVE_LANGCHAIN

    @property
    def label(self) -> str:
        return f"{self.provider} / {self.model}" if self.enabled else "offline (deterministic fallback)"


def settings_from_secrets(secrets: dict[str, Any]) -> LLMSettings:
    """Pick the first provider with a key. LLM_PROVIDER / LLM_MODEL secrets override the defaults."""
    wanted = str(secrets.get("LLM_PROVIDER", "")).lower().strip()
    order = [wanted] if wanted in PROVIDERS else []
    order += [p for p in PROVIDERS if p not in order]
    for name in order:
        key = str(secrets.get(PROVIDERS[name]["secret"], "")).strip()
        if key:
            return LLMSettings(provider=name, api_key=key,
                               model=str(secrets.get("LLM_MODEL", "")).strip() or PROVIDERS[name]["model"],
                               base_url=PROVIDERS[name]["base_url"])
    return LLMSettings()


class LLM:
    def __init__(self, settings: LLMSettings):
        self.settings = settings
        self.calls = 0
        self.last_error = ""
        self._chat = None
        if settings.enabled:
            self._chat = ChatOpenAI(model=settings.model, api_key=settings.api_key, base_url=settings.base_url,
                                    temperature=settings.temperature, timeout=settings.timeout, max_retries=1)

    @property
    def enabled(self) -> bool:
        return self._chat is not None

    def _prompt(self):
        # System text is passed as a variable so JSON braces inside it are never treated as template fields.
        return ChatPromptTemplate.from_messages([("system", "{system}"), ("human", "{input}")])

    def json(self, system: str, user: str) -> dict[str, Any]:
        if not self.enabled:
            raise LLMUnavailable("No LLM API key configured")
        self.calls += 1
        try:
            chain = self._prompt() | self._chat.bind(response_format={"type": "json_object"}) | JsonOutputParser()
            out = chain.invoke({"system": system, "input": user})
        except Exception as exc:
            try:  # some providers reject response_format; retry once as plain text and parse
                raw = (self._prompt() | self._chat | StrOutputParser()).invoke({"system": system, "input": user})
                out = parse_json(raw)
            except Exception as exc2:
                self.last_error = friendly_error(exc2 or exc)
                raise LLMUnavailable(self.last_error) from exc2
        if not isinstance(out, dict):
            raise LLMUnavailable("Model did not return a JSON object")
        return out

    def text(self, system: str, user: str) -> str:
        if not self.enabled:
            raise LLMUnavailable("No LLM API key configured")
        self.calls += 1
        try:
            return (self._prompt() | self._chat | StrOutputParser()).invoke({"system": system, "input": user})
        except Exception as exc:
            self.last_error = friendly_error(exc)
            raise LLMUnavailable(self.last_error) from exc


def parse_json(raw: str) -> dict[str, Any]:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.S)
        if match:
            return json.loads(match.group(0))
        raise


def friendly_error(exc: Exception) -> str:
    text = str(exc)
    if "429" in text or "rate" in text.lower() or "quota" in text.lower():
        return "The LLM provider is rate-limiting requests (HTTP 429). Offline fallback used; try again shortly."
    if "401" in text or "403" in text or "api key" in text.lower():
        return "The LLM API key was rejected. Check the key in Streamlit Secrets. Offline fallback used."
    if "timed out" in text.lower() or "timeout" in text.lower():
        return "The LLM provider timed out. Offline fallback used."
    return f"LLM call failed ({text[:160]}). Offline fallback used."
