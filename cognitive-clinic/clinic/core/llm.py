"""LLM abstraction. The pipeline only depends on `LLMClient`; swap providers freely."""
from __future__ import annotations

from typing import Callable, Protocol, Union

from ..config import Settings


class LLMClient(Protocol):
    async def complete(self, system: str, user: str, *, temperature: float = 0.3) -> str: ...


class OpenAICompatibleClient:
    """Works with vLLM / Ollama / llama.cpp servers and any OpenAI-compatible API.

    Prefer a self-hosted endpoint so child-related text never leaves your infrastructure.
    """

    def __init__(self, settings: Settings, timeout: float = 90.0):
        self._s, self._timeout = settings, timeout

    async def complete(self, system: str, user: str, *, temperature: float = 0.3) -> str:
        import httpx  # lazy import: the core stays importable without it

        headers = {"Authorization": f"Bearer {self._s.llm_api_key}"} if self._s.llm_api_key else {}
        body = {
            "model": self._s.llm_model,
            "temperature": temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            r = await client.post(f"{self._s.llm_base_url.rstrip('/')}/chat/completions", json=body, headers=headers)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]


class MockLLM:
    """Deterministic stand-in for tests; records every prompt it receives."""

    def __init__(self, reply: Union[str, Callable[[str, str], str]] = "پاسخ آزمایشی"):
        self._reply = reply
        self.calls: list[tuple[str, str]] = []

    async def complete(self, system: str, user: str, *, temperature: float = 0.3) -> str:
        self.calls.append((system, user))
        return self._reply(system, user) if callable(self._reply) else self._reply
