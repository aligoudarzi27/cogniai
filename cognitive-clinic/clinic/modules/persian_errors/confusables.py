"""Persian letter-confusion knowledge base.

Single source of truth = clinic/data/lexicon_fa.json (confusion_groups, error_category_weights,
pattern_banks). Nothing is hard-coded here, so data and code cannot drift apart.

Note: ج/چ are NOT homophones (two distinct affricates) - they live in the visual (shape/dot) family.
"""
from __future__ import annotations

import json

from ...config import DATA_DIR

with open(DATA_DIR / "lexicon_fa.json", encoding="utf-8") as _f:
    _LEX = json.load(_f)

_G = _LEX["confusion_groups"]
HOMOPHONE_GROUPS: dict[str, tuple[str, ...]] = {gid: tuple(g["letters"]) for gid, g in _G["homophone"].items()}
VISUAL_GROUPS: dict[str, tuple[str, ...]] = {gid: tuple(g["letters"]) for gid, g in _G["visual"].items()}
RULE_GROUPS: dict[str, tuple[str, ...]] = {gid: tuple(g["letters"]) for gid, g in _G["rule"].items()}

# group id -> metadata (weight, review_after_grade, label, notes ...). Pattern banks are included
# because their events (silent vau, ZWNJ, joining) are reported with the pattern id as `group`.
GROUP_META: dict[str, dict] = {gid: g for kind in _G.values() for gid, g in kind.items()}
GROUP_META.update(_LEX["pattern_banks"])
GROUP_LABELS_FA: dict[str, str] = {gid: m["label"] for gid, m in GROUP_META.items()}
CATEGORY_WEIGHTS: dict[str, float] = _LEX["error_category_weights"]

# Letters that never join to the following letter -> typical source of word-splitting errors.
NON_CONNECTORS = frozenset("ادذرزژوآ")


def _find_group(groups: dict[str, tuple[str, ...]], a: str, b: str) -> str | None:
    for gid, letters in groups.items():
        if a in letters and b in letters:
            return gid
    return None


def classify_substitution(target: str, written: str) -> tuple[str, str | None, bool]:
    """Return (kind, group_id, also_visual); kind in {'homophone','rule','visual','other'}."""
    h = _find_group(HOMOPHONE_GROUPS, target, written)
    v = _find_group(VISUAL_GROUPS, target, written)
    if h:
        return "homophone", h, v is not None
    r = _find_group(RULE_GROUPS, target, written)
    if r:
        return "rule", r, False
    if v:
        return "visual", v, False
    return "other", None, False
