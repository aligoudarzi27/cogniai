"""Central settings (stdlib only, read from environment variables)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "http://localhost:8000/v1"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "local-model"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_is_external: bool = field(default_factory=lambda: os.getenv("LLM_IS_EXTERNAL", "false").lower() == "true")

    ncbi_email: str = field(default_factory=lambda: os.getenv("NCBI_EMAIL", ""))
    ncbi_api_key: str = field(default_factory=lambda: os.getenv("NCBI_API_KEY", ""))

    # Numbers are configurable on purpose: verify them for your deployment region.
    crisis_emergency_number: str = field(default_factory=lambda: os.getenv("CRISIS_EMERGENCY_NUMBER", "115"))
    crisis_social_number: str = field(default_factory=lambda: os.getenv("CRISIS_SOCIAL_EMERGENCY_NUMBER", "123"))

    max_evidence_items: int = 6
    max_repair_attempts: int = 1
    # When a user claims to be a clinician without server-side verification, fall back to this persona.
    unverified_clinician_fallback: str = "ld_therapist"
