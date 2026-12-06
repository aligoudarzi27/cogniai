"""Citation rendering: references are built by CODE from verified records, never written by the LLM."""
from __future__ import annotations

import re
from urllib.parse import urlparse

from ...core.types import Citation
from .models import Evidence

ALLOWED_DOMAINS = ("pubmed.ncbi.nlm.nih.gov", "doi.org", "eric.ed.gov", "understood.org", "who.int",
                   "ncbi.nlm.nih.gov", "psychiatry.org")
SID_RE = re.compile(r"\[S(\d+)\]")


def is_allowed_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return urlparse(url).scheme in ("http", "https") and any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def used_sids(text: str) -> list[str]:
    seen: list[str] = []
    for m in SID_RE.finditer(text):
        sid = f"S{m.group(1)}"
        if sid not in seen:
            seen.append(sid)
    return seen


def strip_invalid_sids(text: str, valid: set[str]) -> tuple[str, int]:
    bad = 0

    def _sub(m: re.Match) -> str:
        nonlocal bad
        if f"S{m.group(1)}" in valid:
            return m.group(0)
        bad += 1
        return ""
    return SID_RE.sub(_sub, text), bad


def _links(ev: Evidence) -> str:
    label = {"pubmed": "PubMed", "eric": "ERIC"}.get(ev.source, "منبع")
    parts = [f"[{label}]({ev.url})"]
    if ev.doi:
        parts.append(f"[DOI](https://doi.org/{ev.doi})")
    if ev.pmid and ev.source != "pubmed":
        parts.append(f"[PMID {ev.pmid}](https://pubmed.ncbi.nlm.nih.gov/{ev.pmid}/)")
    return " · ".join(parts)


def render_references(evidence: dict[str, Evidence], used: list[str]) -> tuple[str, list[Citation]]:
    """Clickable markdown reference list for the cited items (falls back to all retrieved items)."""
    sids = [s for s in used if s in evidence] or list(evidence)
    if not sids:
        return "", []
    lines, cites = ["**منابع (تأییدشده)**", ""], []
    for sid in sids:
        e = evidence[sid]
        authors = ", ".join(e.authors[:3]) + (" et al." if len(e.authors) > 3 else "")
        meta = " ".join(x for x in [authors, f"({e.year})." if e.year else "", e.title + ".", (e.journal or "") + ("." if e.journal else "")] if x)
        lines.append(f"- [{sid}] {meta} {_links(e)}")
        cites.append(Citation(sid, e.title, e.url, e.source, e.year, e.doi, e.pmid))
    return "\n".join(lines), cites
