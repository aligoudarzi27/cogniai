"""UI service facade: synchronous, framework-free, fully testable.

It owns one pipeline (+ optional LLM) and exposes exactly what the UI needs. The deterministic parts
(error analysis, catalog, prescription, retrieval + verification) work WITHOUT an LLM; the LLM is only
needed for the role-adapted narrative. `preview()` shows the exact prompt that would be sent.
"""
from __future__ import annotations

import asyncio
import importlib.util
import re
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher

from ..bootstrap import build_pipeline
from ..config import Settings
from ..core.llm import LLMClient, OpenAICompatibleClient
from ..core.pipeline import Prepared
from ..core.safety.anonymizer import Anonymizer
from ..core.textutil import normalize_fa
from ..core.types import ClinicRequest, ClinicResponse, ModuleName
from ..modules.game_lab.prescriber import Recommendation, resolve_challenges
from ..modules.knowledge.http import FetchResult, HttpxFetcher
from ..modules.knowledge.module import Collected
from ..modules.knowledge.verifier import DOI_RE, PMID_RE
from ..modules.persian_errors.analyzer import ErrorAnalyzer, ErrorProfile

MAX_WORDS = 400
_WORD = re.compile(r"[^\s،؛.!؟?:()«»\"']+")


class LLMNotConfigured(RuntimeError):
    pass


class _NoLLM:
    async def complete(self, system: str, user: str, *, temperature: float = 0.3) -> str:
        raise LLMNotConfigured("مدل زبانی تنظیم نشده است.")


class OfflineFetcher:
    """Used when live retrieval is switched off or httpx is missing: every request 'fails' honestly."""
    async def get_json(self, url, params=None) -> FetchResult:
        return FetchResult(0)

    async def get_text(self, url, params=None) -> FetchResult:
        return FetchResult(0)


@dataclass(frozen=True)
class UIConfig:
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    live_network: bool = True


@dataclass
class AlignResult:
    pairs: list[dict]
    notes: list[str]
    n_correct: int
    n_written: int
    truncated: bool = False


def split_words(text: str) -> list[str]:
    return _WORD.findall(normalize_fa(text))


def align_texts(correct: str, written: str) -> AlignResult:
    """Word-level alignment of a dictation text and the child's version -> (target, written) pairs.

    Equal words are kept as pairs (they count towards the error rate). When a block has different word counts
    (e.g. the child merged or split words) the overlap is paired in order and the rest is reported as notes.
    """
    c, w = split_words(correct), split_words(written)
    truncated = len(c) > MAX_WORDS or len(w) > MAX_WORDS
    c, w = c[:MAX_WORDS], w[:MAX_WORDS]
    pairs: list[dict] = []
    notes: list[str] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(a=c, b=w, autojunk=False).get_opcodes():
        if tag == "equal":
            pairs += [{"target": x, "written": x} for x in c[i1:i2]]
        elif tag == "replace":
            k = min(i2 - i1, j2 - j1)
            pairs += [{"target": a, "written": b} for a, b in zip(c[i1:i1 + k], w[j1:j1 + k])]
            notes += [f"واژهٔ «{x}» در نوشتهٔ کودک دیده نشد." for x in c[i1 + k:i2]]
            notes += [f"واژهٔ اضافه در نوشتهٔ کودک: «{x}»." for x in w[j1 + k:j2]]
        elif tag == "delete":
            notes += [f"واژهٔ «{x}» در نوشتهٔ کودک دیده نشد." for x in c[i1:i2]]
        else:
            notes += [f"واژهٔ اضافه در نوشتهٔ کودک: «{x}»." for x in w[j1:j2]]
    if len(c) != len(w):
        notes.append("تعداد واژه‌ها برابر نیست؛ تراز خودکار را بازبینی کنید (ادغام/جداسازی واژه‌ها).")
    return AlignResult(pairs, notes, len(c), len(w), truncated)


class ClinicService:
    def __init__(self, cfg: UIConfig | None = None, *, llm: LLMClient | None = None, fetcher=None):
        cfg = cfg or UIConfig()
        base = Settings()
        self.settings = replace(base, llm_base_url=cfg.llm_base_url or base.llm_base_url,
                                llm_model=cfg.llm_model or base.llm_model, llm_api_key=cfg.llm_api_key or base.llm_api_key)
        self.llm_enabled = llm is not None or bool(cfg.llm_base_url and cfg.llm_model)
        client: LLMClient = llm or (OpenAICompatibleClient(self.settings) if self.llm_enabled else _NoLLM())

        self.network_note = ""
        if fetcher is None:
            if not cfg.live_network:
                fetcher, self.network_note = OfflineFetcher(), "جست‌وجوی زنده خاموش است."
            elif importlib.util.find_spec("httpx") is None:
                fetcher, self.network_note = OfflineFetcher(), "کتابخانهٔ httpx نصب نیست؛ جست‌وجوی زنده در دسترس نیست."
            else:
                fetcher = HttpxFetcher()
        self.pipeline = build_pipeline(self.settings, llm=client, fetcher=fetcher)
        self.catalog = self.pipeline.modules[ModuleName.GAME_LAB].catalog
        self.prescriber = self.pipeline.modules[ModuleName.GAME_LAB].prescriber
        self.lexicon = self.pipeline.modules[ModuleName.CONTENT].lexicon
        self.knowledge = self.pipeline.modules[ModuleName.KNOWLEDGE]
        self.anonymizer = Anonymizer()
        self._analyzer = ErrorAnalyzer()

    # ---------------------------------------------------------------- async bridge
    @staticmethod
    def _run(coro):
        return asyncio.run(coro)

    # ---------------------------------------------------------------- pipeline
    def preview(self, req: ClinicRequest) -> Prepared:
        return self._run(self.pipeline.preview(req))

    def narrate(self, req: ClinicRequest) -> ClinicResponse:
        if not self.llm_enabled:
            raise LLMNotConfigured("مدل زبانی تنظیم نشده است.")
        return self._run(self.pipeline.run(req))

    # ---------------------------------------------------------------- module 1
    def analyze(self, samples: list[dict], grade: int | None) -> ErrorProfile:
        return self._analyzer.analyze(samples, grade)

    # ---------------------------------------------------------------- module 2
    def prescribe(self, skills: list[str], age: int | None, top_k: int = 5) -> list[Recommendation]:
        return self.prescriber.recommend(skills, age, top_k)

    def resolve_skills(self, items: list[str]) -> list[str]:
        return resolve_challenges(items, self.catalog)

    # ---------------------------------------------------------------- module 3
    def search_evidence(self, question: str, topic: str = "", child_names: list[str] | None = None) -> Collected:
        """The question is anonymised first, exactly as in the pipeline."""
        anon, _ = self.anonymizer.anonymize(question, child_names or [])
        return self._run(self.knowledge.collect(anon, topic))

    def check_identifiers(self, text: str, limit: int = 10) -> list[dict]:
        found: list[tuple[str, str]] = [("DOI", d.rstrip(".,;)")) for d in DOI_RE.findall(text)]
        found += [("PMID", m.group(1)) for m in PMID_RE.finditer(text)]
        found = list(dict.fromkeys(found))[:limit]

        async def _all():
            v = self.knowledge.verifier
            res = await asyncio.gather(*(v.verify_doi(i) if k == "DOI" else v.verify_pmid(i) for k, i in found))
            return [{"kind": k, "id": i, "ok": r.ok, "note": r.note} for (k, i), r in zip(found, res)]
        return self._run(_all()) if found else []


def make_service(cfg: UIConfig) -> ClinicService:
    """Factory used by app.py (looked up at call time so tests can substitute a fake)."""
    return ClinicService(cfg)
