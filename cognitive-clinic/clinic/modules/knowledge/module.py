"""Module 3: evidence-grounded answers (RAG) with closed-world citations."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from ...config import DATA_DIR, Settings
from ...core.persona import PersonaProfile
from ...core.textutil import compact
from ...core.types import Citation, ClinicRequest, ModuleName
from ..base import BaseModule, ModuleContext
from .citations import render_references, strip_invalid_sids, used_sids
from .models import Evidence
from .retrievers import ERICRetriever, LocalCorpusRetriever, PubMedRetriever, Retriever
from .verifier import CitationVerifier, scrub_unverified_identifiers

# Persian term -> English search term (deterministic: no extra text leaves the server for query building).
GLOSSARY: list[tuple[str, str]] = [
    ("دیسلکسی", "dyslexia"), ("دیسگرافیا", "dysgraphia"), ("دیسکلکولیا", "dyscalculia"),
    ("ناتوانییادگیری", "specific learning disorder"), ("اختلالیادگیری", "specific learning disorder"),
    ("کارکردهایاجرایی", "executive function"), ("حافظهکاری", "working memory"), ("بازداری", "response inhibition"),
    ("انعطافپذیری", "cognitive flexibility"), ("بیشفعالی", "ADHD"), ("املا", "spelling"), ("دیکته", "spelling"),
    ("خواندن", "reading"), ("فارسی", "Persian"), ("مداخله", "intervention"), ("بازی", "game-based"),
    ("آگاهیواجی", "phonological awareness"), ("ریاضی", "mathematics"),
]

_INSTR_OK = (
    "فقط بر پایهٔ منابع شمارهٔ [S1]… که در «شواهد تأییدشده» آمده‌اند ادعای علمی بکن و پس از هر ادعا شمارهٔ منبع را بگذار. "
    "هرگز DOI، PMID، عنوان مقاله یا نویسنده‌ای خارج از فهرست نساز و فهرست منابع را خودت ننویس (سامانه آن را اضافه می‌کند). "
    "اگر شواهد به بخشی از پرسش پاسخ نمی‌دهد، همان را صریحاً بگو."
)
_INSTR_NONE = (
    "هیچ منبع تأییدشده‌ای یافت نشد. صریحاً بگو که برای این پرسش شواهد تأییدشده‌ای در دست نیست؛ "
    "فقط توضیح عمومی و محتاطانه بده، هیچ ارجاعی نساز و هیچ آماری ذکر نکن."
)


def build_queries(text: str) -> list[str]:
    c = compact(text)
    terms = list(dict.fromkeys(en for fa, en in GLOSSARY if fa in c))
    if not terms:
        return []
    qs = [" AND ".join(f'"{t}"' for t in terms[:3]), " AND ".join(f'"{t}"' for t in terms[:2]), f'"{terms[0]}"']
    return list(dict.fromkeys(qs))


@dataclass
class Collected:
    queries: list[str]
    verified: list[Evidence]
    rejected: list[Evidence]


class KnowledgeModule(BaseModule):
    name = ModuleName.KNOWLEDGE

    def __init__(self, retrievers: list[Retriever], verifier: CitationVerifier, settings: Settings):
        self.retrievers, self.verifier, self.settings = retrievers, verifier, settings

    @classmethod
    def default(cls, fetcher, settings: Settings) -> "KnowledgeModule":
        return cls([PubMedRetriever(fetcher, settings.ncbi_email, settings.ncbi_api_key), ERICRetriever(fetcher),
                    LocalCorpusRetriever(DATA_DIR / "knowledge" / "local_corpus.jsonl")],
                   CitationVerifier(fetcher), settings)

    async def _gather(self, queries: list[str], persian_text: str) -> list[Evidence]:
        found: list[Evidence] = []
        for q in queries:                                    # broaden progressively until something is found
            calls = (r.search(f"{q} {persian_text}" if getattr(r, "wants_raw_text", False) else q, 5)
                     for r in self.retrievers)
            results = await asyncio.gather(*calls, return_exceptions=True)
            found = [e for res in results if not isinstance(res, Exception) for e in res]
            if found:
                break
        return found

    async def collect(self, anon_message: str, topic: str = "") -> "Collected":
        """Retrieve -> dedupe -> verify. Returns accepted AND rejected items (the UI shows both)."""
        queries = build_queries(anon_message + " " + topic)
        raw = await self._gather(queries, anon_message) if queries else []
        seen, unique = set(), []
        for e in raw:                                        # dedupe by identifier, then URL
            key = e.doi or e.pmid or e.url
            if key not in seen:
                seen.add(key); unique.append(e)
        checked = await asyncio.gather(*(self.verifier.verify(e) for e in unique))
        verified = [e for e in checked if e.verified][: self.settings.max_evidence_items]
        rejected = [e for e in checked if not e.verified]
        for i, e in enumerate(verified, 1):
            e.sid = f"S{i}"
        return Collected(queries, verified, rejected)

    async def prepare(self, req: ClinicRequest, anon_message: str, anon_payload: dict[str, Any],
                      persona: PersonaProfile) -> ModuleContext:
        found = await self.collect(anon_message, str(anon_payload.get("topic", "")))
        verified = found.verified

        ctx = ModuleContext(_INSTR_OK if verified else _INSTR_NONE)
        ctx.state.update(evidence={e.sid: e for e in verified}, citations_required=persona.citations == "required")
        if not verified:
            ctx.flags.append("no_verified_evidence")
        for e in verified:
            head = f"[{e.sid}] {e.title} ({e.year or 's.d.'}) — {e.journal or e.source}"
            ctx.blocks.append(("شواهد تأییدشده", head + (f"\nچکیده/خلاصه: {e.snippet}" if e.snippet else "")))
        return ctx

    def validate(self, answer: str, ctx: ModuleContext) -> list[str]:
        ev = ctx.state["evidence"]
        if ev and ctx.state["citations_required"] and not used_sids(answer):
            return ["هیچ ارجاعی به منابع [S#] در پاسخ نیامده؛ پس از هر ادعای علمی شمارهٔ منبع را بگذار."]
        return []

    def finalize(self, answer: str, ctx: ModuleContext) -> tuple[str, list[Citation]]:
        ev: dict[str, Evidence] = ctx.state["evidence"]
        answer, bad_sids = strip_invalid_sids(answer, set(ev))
        answer, bad_ids = scrub_unverified_identifiers(
            answer, {e.doi for e in ev.values() if e.doi}, {e.pmid for e in ev.values() if e.pmid})
        if bad_sids:
            ctx.flags.append(f"invalid_sids_removed:{bad_sids}")
        if bad_ids:
            ctx.flags.append(f"unverified_identifiers_removed:{bad_ids}")
        refs, cites = render_references(ev, used_sids(answer))
        return (answer + "\n\n" + refs if refs else answer), cites
