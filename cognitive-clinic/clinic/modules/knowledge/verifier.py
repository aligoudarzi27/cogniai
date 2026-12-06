"""Anti-hallucination layer: real identifiers only.

  * DOI  -> Crossref (fallback: doi.org handle API for DataCite/mEDRA DOIs)
  * PMID -> NCBI esummary
  * Anything the LLM writes that looks like a DOI/PMID but is not in the verified set is removed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional
from urllib.parse import quote

from ...core.textutil import skeleton
from .citations import is_allowed_url
from .http import Fetcher
from .models import Evidence

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\]\)»<>\"']+", re.I)
PMID_RE = re.compile(r"PMID\s*[:#]?\s*(\d{1,9})", re.I)
DOI_SHAPE = re.compile(r"^10\.\d{4,9}/\S+$")
PMID_SHAPE = re.compile(r"^\d{1,9}$")


@dataclass
class VerifyResult:
    ok: bool
    note: str


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, skeleton(a), skeleton(b)).ratio()


class CitationVerifier:
    def __init__(self, fetcher: Fetcher, title_threshold: float = 0.75):
        self.f, self.threshold = fetcher, title_threshold

    async def verify_doi(self, doi: str, title: Optional[str] = None) -> VerifyResult:
        if not DOI_SHAPE.match(doi):
            return VerifyResult(False, "malformed DOI")
        r = await self.f.get_json(f"https://api.crossref.org/works/{quote(doi, safe='/')}")
        if r.status == 200:
            titles = (r.data or {}).get("message", {}).get("title", [])
            if title and titles and _similar(title, titles[0]) < self.threshold:
                return VerifyResult(False, "DOI exists but its title does not match the claimed title")
            return VerifyResult(True, "DOI resolved via Crossref")
        if r.status == 404:                      # may still be a non-Crossref DOI
            h = await self.f.get_json(f"https://doi.org/api/handles/{quote(doi, safe='/')}")
            if h.status == 200 and (h.data or {}).get("responseCode") == 1:
                return VerifyResult(True, "DOI resolved via doi.org handle")
            return VerifyResult(False, "DOI not found")
        return VerifyResult(False, "could not reach DOI registry (treated as unverified)")

    async def verify_pmid(self, pmid: str, title: Optional[str] = None) -> VerifyResult:
        if not PMID_SHAPE.match(pmid):
            return VerifyResult(False, "malformed PMID")
        r = await self.f.get_json("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                                  {"db": "pubmed", "id": pmid, "retmode": "json"})
        if r.status != 200:
            return VerifyResult(False, "could not reach PubMed (treated as unverified)")
        rec = (r.data or {}).get("result", {}).get(pmid, {})
        if not rec or rec.get("error") or not rec.get("title"):
            return VerifyResult(False, "PMID not found")
        if title and _similar(title, rec["title"]) < self.threshold:
            return VerifyResult(False, "PMID exists but its title does not match the claimed title")
        return VerifyResult(True, "PMID resolved via PubMed")

    async def verify(self, ev: Evidence) -> Evidence:
        """Policy:
          * item returned by an authoritative API in THIS request  -> accepted (identifiers came from the API itself);
          * local item carrying DOI/PMID                            -> every identifier must independently verify;
          * local item without identifiers                          -> accepted only if human-curated;
          * in all cases the URL domain must be on the allow-list.
        """
        notes: list[str] = []
        if ev.retrieved_from_api:
            ok = True
            notes.append(f"retrieved from {ev.source} API")
        else:
            checks: list[bool] = []
            if ev.doi:
                res = await self.verify_doi(ev.doi, ev.title)
                checks.append(res.ok); notes.append("DOI: " + res.note)
            if ev.pmid:
                res = await self.verify_pmid(ev.pmid, ev.title)
                checks.append(res.ok); notes.append("PMID: " + res.note)
            if checks:
                ok = all(checks)
            else:
                ok = ev.curated
                notes.append("curated local item" if ev.curated else "no identifier and not curated")
        if not is_allowed_url(ev.url):
            ok = False
            notes.append("URL domain not in allow-list")
        ev.verified, ev.verification = ok, "; ".join(notes)
        return ev


def scrub_unverified_identifiers(text: str, allowed_dois: set[str], allowed_pmids: set[str]) -> tuple[str, int]:
    """Remove any DOI/PMID in LLM output that is not in the verified evidence set."""
    removed = 0
    allowed_dois = {d.lower().rstrip(".,;") for d in allowed_dois}

    def _doi(m: re.Match) -> str:
        nonlocal removed
        if m.group(0).lower().rstrip(".,;") in allowed_dois:
            return m.group(0)
        removed += 1
        return "[مرجع تأییدنشده حذف شد]"

    def _pmid(m: re.Match) -> str:
        nonlocal removed
        if m.group(1) in allowed_pmids:
            return m.group(0)
        removed += 1
        return "[مرجع تأییدنشده حذف شد]"

    return PMID_RE.sub(_pmid, DOI_RE.sub(_doi, text)), removed
