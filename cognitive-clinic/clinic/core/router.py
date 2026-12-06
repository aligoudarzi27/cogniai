"""Intent router used when the caller does not name a module explicitly."""
from __future__ import annotations

from .textutil import compact
from .types import ModuleName

_RULES: list[tuple[ModuleName, tuple[str, ...]]] = [
    (ModuleName.GAME_LAB, ("بازی", "جنگا", "دابل", "dobble", "تانگرام", "استروپ", "stroop", "jenga", "tangram")),
    (ModuleName.CONTENT, ("داستان", "کاربرگ", "تمرینبساز", "ماینکرافت", "ماینکرفت", "مارول", "انیمیشن")),
    (ModuleName.ERROR_ANALYSIS, ("دیکته", "املا", "غلطهایاملایی", "خطایاملایی", "تحلیلخطا", "نوشتهبود")),
    (ModuleName.KNOWLEDGE, ("مقاله", "پژوهش", "منبع", "شواهد", "pubmed", "dsm", "icd", "مطالعه")),
]


def route_intent(text: str) -> ModuleName:
    c = compact(text)
    best, best_score = ModuleName.KNOWLEDGE, 0   # default: evidence-grounded path is the safest
    for module, cues in _RULES:
        score = sum(cue in c for cue in cues)
        if score > best_score:
            best, best_score = module, score
    return best
