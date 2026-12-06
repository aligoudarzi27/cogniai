"""Retrievers for authoritative sources.

Licensing note: DSM-5-TR is APA-licensed and ICD-11 has its own WHO terms; do NOT index their full text
unless you hold the licence. Store your own summaries + metadata in the local corpus instead.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Protocol

from ...core.textutil import skeleton
from .http import Fetcher
from .models import Evidence

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


class Retriever(Protocol):
    async def search(self, query: str, limit: int) -> list[Evidence]: ...


class PubMedRetriever:
    def __init__(self, fetcher: Fetcher, email: str = "", api_key: str = ""):
        self.f = fetcher
        self.common = {k: v for k, v in {"email": email, "api_key": api_key, "tool": "cognitive-clinic"}.items() if v}

    async def search(self, query: str, limit: int = 5) -> list[Evidence]:
        r = await self.f.get_json(EUTILS + "esearch.fcgi", {"db": "pubmed", "term": query, "retmode": "json",
                                                             "retmax": limit, "sort": "relevance", **self.common})
        ids = (r.data or {}).get("esearchresult", {}).get("idlist", []) if r.status == 200 else []
        if not ids:
            return []
        s = await self.f.get_json(EUTILS + "esummary.fcgi", {"db": "pubmed", "id": ",".join(ids), "retmode": "json", **self.common})
        if s.status != 200:
            return []
        result = s.data.get("result", {})
        items: list[Evidence] = []
        for uid in result.get("uids", []):
            rec = result.get(uid, {})
            if rec.get("error") or not rec.get("title"):
                continue
            doi = next((a["value"] for a in rec.get("articleids", []) if a.get("idtype") == "doi"), None)
            items.append(Evidence(
                source="pubmed", title=rec["title"].rstrip("."), url=f"https://pubmed.ncbi.nlm.nih.gov/{uid}/",
                year=(rec.get("pubdate") or "")[:4] or None, authors=[a["name"] for a in rec.get("authors", [])][:6],
                journal=rec.get("fulljournalname") or rec.get("source"), doi=doi, pmid=uid, retrieved_from_api=True))
        sem = asyncio.Semaphore(2)           # per call, never shared across event loops; stays below NCBI's 3 req/s limit
        await asyncio.gather(*(self._attach_abstract(e, sem) for e in items))
        return items

    async def _attach_abstract(self, ev: Evidence, sem: asyncio.Semaphore) -> None:
        async with sem:
            r = await self.f.get_text(EUTILS + "efetch.fcgi", {"db": "pubmed", "id": ev.pmid, "rettype": "abstract",
                                                                "retmode": "text", **self.common})
        if r.status == 200 and isinstance(r.data, str):
            ev.snippet = re.sub(r"\s+", " ", r.data).strip()[:1200]


class ERICRetriever:
    """ERIC (IES) search API. Field names below should be re-checked against a live response in your environment."""
    URL = "https://api.ies.ed.gov/eric/"

    def __init__(self, fetcher: Fetcher):
        self.f = fetcher

    async def search(self, query: str, limit: int = 5) -> list[Evidence]:
        r = await self.f.get_json(self.URL, {"search": query, "format": "json", "rows": limit})
        docs = (r.data or {}).get("response", {}).get("docs", []) if r.status == 200 else []
        return [Evidence(source="eric", title=d["title"], url=f"https://eric.ed.gov/?id={d['id']}",
                         year=str(d.get("publicationdateyear") or "") or None, authors=list(d.get("author", []))[:6],
                         journal=d.get("source"), snippet=(d.get("description") or "")[:1200], retrieved_from_api=True)
                for d in docs if d.get("id") and d.get("title")]


class LocalCorpusRetriever:
    """Curated JSONL corpus (Understood.org summaries, licensed Persian sources, your own DSM/ICD notes).

    Each line: {"title","url","summary","year","doi","pmid","source","curated":true}
    Simple token-overlap ranking; swap for BM25 / a vector store (pgvector, Qdrant) when the corpus grows.
    """
    wants_raw_text = True   # the module also hands over the (anonymised) Persian text for matching

    def __init__(self, path: Path | None = None, items: list[dict] | None = None):
        self.items = items if items is not None else self._load(path)

    @staticmethod
    def _load(path: Path | None) -> list[dict]:
        if not path or not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    async def search(self, query: str, limit: int = 5) -> list[Evidence]:
        q = set(re.findall(r"\w+", skeleton(query)))
        scored = []
        for it in self.items:
            doc = set(re.findall(r"\w+", skeleton(it["title"] + " " + it.get("summary", ""))))
            overlap = len(q & doc)
            if overlap:
                scored.append((overlap, it))
        scored.sort(key=lambda x: -x[0])
        return [Evidence(source=it.get("source", "local"), title=it["title"], url=it["url"], year=it.get("year"),
                         doi=it.get("doi"), pmid=it.get("pmid"), snippet=it.get("summary", "")[:1200],
                         curated=bool(it.get("curated", False)))
                for _, it in scored[:limit]]
