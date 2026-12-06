"""Automatic de-identification + egress guard.

Design:
  * Identifiers are replaced by stable placeholders ([CHILD_1], [PHONE_1] ...).
  * The placeholder -> original map (the Vault) lives ONLY in server memory for the
    lifetime of one request and is never sent to any external service.
  * After the LLM answers, placeholders are re-hydrated locally.
  * `find_residual_pii` is a second, independent check run right before any outbound call.

Heuristics here are deliberately conservative. For production add a Persian NER model
(e.g. a fine-tuned ParsBERT) as an extra layer; the structured `child_names` field remains
the most reliable mechanism.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from ..textutil import normalize_fa


class PrivacyViolation(RuntimeError):
    """Raised when residual identifiers are found in an outbound prompt."""


@dataclass
class Vault:
    _forward: dict[str, str] = field(default_factory=dict)   # placeholder -> original
    _reverse: dict[tuple[str, str], str] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)

    def put(self, kind: str, original: str) -> str:
        key = (kind, original)
        if key in self._reverse:
            return self._reverse[key]
        n = self._counters.get(kind, 0) + 1
        self._counters[kind] = n
        placeholder = f"[{kind}_{n}]"
        self._forward[placeholder] = original
        self._reverse[key] = placeholder
        return placeholder

    def rehydrate(self, text: str) -> str:
        """Put the original values back (tolerates stray spaces the LLM may add)."""
        def _sub(m: re.Match) -> str:
            return self._forward.get(f"[{m.group(1)}]", m.group(0))
        return re.sub(r"\[\s*([A-Z]+_\d+)\s*\]", _sub, text)

    def items(self) -> list[tuple[str, str]]:
        """(placeholder, original) pairs - for local display/testing only, never for outbound text."""
        return list(self._forward.items())

    def __len__(self) -> int:
        return len(self._forward)


_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+98|0098|0)?9\d{9}(?!\d)")),          # mobile
    ("PHONE", re.compile(r"(?<!\d)0\d{2}[-\s]?\d{8}(?!\d)")),               # landline
    ("DOB", re.compile(r"(?<!\d)(?:13|14|19|20)\d{2}[/-]\d{1,2}[/-]\d{1,2}(?!\d)")),
    ("ID", re.compile(r"(?<!\d)\d{10}(?!\d)")),                             # Iranian national ID shape
]

_NAME_TRIGGERS = re.compile(
    r"(?P<prefix>(?:(?:اسم|نام)\s*(?:فرزندم|پسرم|دخترم|بچه\u200cام|بچهام|دانش\u200cآموزم|دانش\u200cآموز|کودک)"
    r"|اسمش|نامش)\s*(?:هست|است|:|،)?\s*)(?P<name>[آ-یا]{2,})"
)
_SCHOOL_HONORIFIC = re.compile(
    r"(?P<prefix>(?:دبستان|مدرسه|دبیرستان|مهد\s*کودک)\s+)"
    r"(?P<name>(?:شهید|دکتر|امام|علامه|استاد|حضرت|ملا)\s+[آ-ی]+(?:\s+[آ-ی]+)?)"
)
_SCHOOL_QUOTED = re.compile(r"(?P<prefix>(?:دبستان|مدرسه|دبیرستان|مهد\s*کودک)\s*)«(?P<name>[^»]{2,40})»")


class Anonymizer:
    def anonymize(self, text: str, known_names: Optional[list[str]] = None,
                  vault: Optional[Vault] = None) -> tuple[str, Vault]:
        vault = vault or Vault()
        text = normalize_fa(text)

        # 1) names supplied through the structured field (most reliable)
        for name in sorted({normalize_fa(n) for n in (known_names or []) if n.strip()}, key=len, reverse=True):
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", lambda m: vault.put("CHILD", name), text)

        # 2) structured identifiers
        for kind, pat in _PATTERNS:
            text = pat.sub(lambda m, k=kind: vault.put(k, m.group(0)), text)

        # 3) trigger-based names and school names
        text = _NAME_TRIGGERS.sub(lambda m: m.group("prefix") + vault.put("CHILD", m.group("name")), text)
        for pat in (_SCHOOL_HONORIFIC, _SCHOOL_QUOTED):
            text = pat.sub(lambda m: m.group("prefix") + vault.put("SCHOOL", m.group("name")), text)
        return text, vault

    def anonymize_payload(self, obj: Any, known_names: Optional[list[str]], vault: Vault) -> Any:
        """Recursively anonymise every string inside a structured payload with a shared vault."""
        if isinstance(obj, str):
            return self.anonymize(obj, known_names, vault)[0]
        if isinstance(obj, list):
            return [self.anonymize_payload(x, known_names, vault) for x in obj]
        if isinstance(obj, dict):
            return {k: self.anonymize_payload(v, known_names, vault) for k, v in obj.items()}
        return obj

    def find_residual_pii(self, text: str, known_names: Optional[list[str]] = None) -> list[str]:
        """Independent egress check. Returns the kinds of identifiers still present."""
        text = normalize_fa(text)
        found: list[str] = []
        for kind, pat in _PATTERNS:
            if pat.search(text):
                found.append(kind)
        for name in known_names or []:
            n = normalize_fa(name)
            if n and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text):
                found.append("CHILD_NAME")
        return sorted(set(found))

    def assert_clean(self, text: str, known_names: Optional[list[str]] = None) -> None:
        residual = self.find_residual_pii(text, known_names)
        if residual:
            raise PrivacyViolation(f"Outbound prompt still contains identifiers: {residual}")
