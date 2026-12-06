"""HTTP contracts (pydantic). The core never imports pydantic; conversion happens in routes.py."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from ..core.types import ClinicRequest, ModuleName, Role


class BaseIn(BaseModel):
    message: str = Field("", max_length=8000)
    declared_role: Optional[Role] = None
    # NOTE: there is intentionally no `role_verified` field: verification is decided server-side.
    child_names: list[str] = Field(default_factory=list, max_length=10)
    child_age: Optional[int] = Field(None, ge=2, le=18)
    grade: Optional[int] = Field(None, ge=1, le=12)


class ChatIn(BaseIn):
    message: str = Field(..., min_length=1, max_length=8000)
    module: Optional[ModuleName] = None
    payload: dict[str, Any] = Field(default_factory=dict)


class ErrorSample(BaseModel):
    target: str = Field(..., max_length=40)
    written: str = Field(..., max_length=40)


class ErrorAnalysisIn(BaseIn):
    samples: list[ErrorSample] = Field(..., min_length=1, max_length=300)


class ContentIn(BaseIn):
    interests: list[str] = Field(default_factory=list, max_length=8)
    content_type: str = Field("story", pattern="^(story|worksheet|exercises)$")
    samples: list[ErrorSample] = Field(default_factory=list, max_length=300)
    target_groups: list[str] = Field(default_factory=list)
    n_words: int = Field(8, ge=3, le=15)


class GameLabIn(BaseIn):
    game: Optional[str] = Field(None, max_length=80)
    game_image_b64: Optional[str] = Field(None, max_length=6_000_000)
    challenges: list[str] = Field(default_factory=list, max_length=8)


class KnowledgeIn(BaseIn):
    message: str = Field(..., min_length=3, max_length=2000)
    topic: Optional[str] = Field(None, max_length=200)


class CitationOut(BaseModel):
    sid: str
    title: str
    url: str
    source: str
    year: Optional[str] = None
    doi: Optional[str] = None
    pmid: Optional[str] = None


class ChatOut(BaseModel):
    request_id: str
    answer: str
    persona: Role
    persona_source: str
    module: ModuleName
    citations: list[CitationOut]
    flags: list[str]


def to_core(body: BaseIn, module: Optional[ModuleName], payload: dict[str, Any], verified_role: Optional[Role]) -> ClinicRequest:
    declared = body.declared_role
    return ClinicRequest(
        message=body.message, module=module, declared_role=declared,
        role_verified=(declared is not None and declared == verified_role),
        child_names=body.child_names, child_age=body.child_age, grade=body.grade, payload=payload)
