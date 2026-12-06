"""Framework-independent domain types (plain dataclasses, no pydantic)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class Role(str, Enum):
    CLINICIAN = "clinician"        # حالت ۱: متخصص بالینی
    LD_THERAPIST = "ld_therapist"  # حالت ۲: درمانگر اختلالات یادگیری
    TEACHER = "teacher"            # حالت ۳: معلم مدرسه
    PARENT = "parent"              # حالت ۴: والدین


class ModuleName(str, Enum):
    ERROR_ANALYSIS = "error_analysis"  # ماژول ۱ (الف)
    CONTENT = "content"                # ماژول ۱ (ب)
    GAME_LAB = "game_lab"              # ماژول ۲
    KNOWLEDGE = "knowledge"            # ماژول ۳ (RAG)


@dataclass
class ClinicRequest:
    message: str
    module: Optional[ModuleName] = None
    declared_role: Optional[Role] = None
    role_verified: bool = False              # must come from server-side auth, never from the client
    child_names: list[str] = field(default_factory=list)  # known names to mask deterministically
    child_age: Optional[int] = None
    grade: Optional[int] = None
    payload: dict[str, Any] = field(default_factory=dict)  # module-specific structured input


@dataclass
class Citation:
    sid: str
    title: str
    url: str
    source: str
    year: Optional[str] = None
    doi: Optional[str] = None
    pmid: Optional[str] = None


@dataclass
class ClinicResponse:
    request_id: str
    answer: str
    persona: Role
    persona_source: str
    module: ModuleName
    citations: list[Citation] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
