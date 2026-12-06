"""Module contract. Every module = deterministic analysis first, LLM narrative second."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..core.persona import PersonaProfile
from ..core.types import Citation, ClinicRequest, ModuleName


@dataclass
class ModuleContext:
    instructions: str                                   # module-specific system instructions
    blocks: list[tuple[str, str]] = field(default_factory=list)   # (title, text) context for the user turn
    flags: list[str] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)  # private state passed to validate/finalize


class BaseModule(ABC):
    name: ModuleName

    @abstractmethod
    async def prepare(self, req: ClinicRequest, anon_message: str, anon_payload: dict[str, Any],
                      persona: PersonaProfile) -> ModuleContext:
        """Deterministic pre-processing (analysis, retrieval, catalog lookup)."""

    def validate(self, answer: str, ctx: ModuleContext) -> list[str]:
        """Return a list of problems; non-empty triggers one repair round."""
        return []

    def finalize(self, answer: str, ctx: ModuleContext) -> tuple[str, list[Citation]]:
        """Deterministic post-processing (append exact tables, render verified references)."""
        return answer, []
