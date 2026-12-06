from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Evidence:
    source: str                     # pubmed | eric | local
    title: str
    url: str
    year: Optional[str] = None
    authors: list[str] = field(default_factory=list)
    journal: Optional[str] = None
    doi: Optional[str] = None
    pmid: Optional[str] = None
    snippet: str = ""
    curated: bool = False           # local, human-reviewed corpus entry
    retrieved_from_api: bool = False  # came straight from an authoritative API in THIS request
    verified: bool = False
    verification: str = ""
    sid: str = ""                   # S1, S2 ... assigned after verification
