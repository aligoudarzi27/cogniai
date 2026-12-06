"""Tiny HTTP port so retrievers/verifiers can be tested without a network."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class FetchResult:
    status: int          # 0 = network error / timeout
    data: Any = None     # parsed JSON or text


class Fetcher(Protocol):
    async def get_json(self, url: str, params: dict | None = None) -> FetchResult: ...
    async def get_text(self, url: str, params: dict | None = None) -> FetchResult: ...


class HttpxFetcher:
    def __init__(self, timeout: float = 10.0, user_agent: str = "cognitive-clinic/0.1"):
        self._timeout, self._ua = timeout, user_agent

    async def _get(self, url: str, params: dict | None, as_json: bool) -> FetchResult:
        import httpx
        try:
            async with httpx.AsyncClient(timeout=self._timeout, headers={"User-Agent": self._ua}, follow_redirects=True) as c:
                r = await c.get(url, params=params)
            if r.status_code != 200:
                return FetchResult(r.status_code)
            return FetchResult(200, r.json() if as_json else r.text)
        except (httpx.HTTPError, ValueError):
            return FetchResult(0)

    async def get_json(self, url, params=None):
        return await self._get(url, params, True)

    async def get_text(self, url, params=None):
        return await self._get(url, params, False)
