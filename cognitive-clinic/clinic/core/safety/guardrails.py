"""Output guardrails: no definitive diagnoses (Human-in-the-Loop) + red-flag detection."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..textutil import compact, skeleton

DISORDERS = (
    "دیسلکسی", "دیس\u200cلکسی", "دیسگرافیا", "دیس\u200cگرافیا", "دیسکلکولیا", "دیس\u200cکلکولیا",
    "ناتوانی یادگیری", "اختلال یادگیری ویژه", "اختلال یادگیری", "بیش\u200cفعالی", "نارسایی توجه",
    "اوتیسم", "adhd", "dyslexia", "dysgraphia", "dyscalculia", "autism",
)
_DISPLAY = {skeleton(d): d for d in DISORDERS}
_D = "|".join(re.escape(skeleton(d)) for d in sorted(DISORDERS, key=len, reverse=True))

# Subject = this specific child (not "children with X" in general, which is legitimate clinical text).
_SUBJ = (r"(?:این\s*(?:کودک|دانشآموز|بچه|فرزند)|(?:کودک|فرزند|دانشآموز)\s*(?:شما|تان)"
         r"|فرزندتان|کودکتان|\[child_\d+\]|\bاو\b|\bوی\b)")
_GAP = r"[^.!?؟\n]{0,30}?"
_PATTERNS = [
    re.compile(_SUBJ + _GAP + r"(?:دچار|مبتلا\s*به|دارای)\s*(?:اختلال\s*)?(?P<d>" + _D + ")"),
    re.compile(_SUBJ + _GAP + r"(?P<d>" + _D + r")\s*(?:دارد|داره|است|هست|میباشد|نیست|ندارد)"),
    re.compile(r"تشخیص\s*(?:قطعی|نهایی)[^.!?؟\n]{0,30}(?P<d>" + _D + ")"),
]
_CERTAINTY = re.compile(r"(?:قطعا|حتما|بدونشک|مطمئنا)[^.!?؟\n]{0,40}(?P<d>" + _D + ")")
_HEDGES = ("سازگار", "احتمال", "ممکناست", "ارزیابیتخصصی", "نمیتوان", "نیازمندارزیابی", "الگو")

REWRITE_TEMPLATE = ("الگوی مشاهده‌شده ممکن است با نشانه‌هایی که در «{d}» گزارش می‌شود سازگار باشد؛ "
                    "این یک تشخیص نیست و ارزیابی تخصصی لازم است.")
DISCLAIMER = ("این پاسخ یک راهنمای آموزشی و پشتیبان تصمیم است، نه تشخیص. "
              "هرگونه نتیجه‌گیری بالینی نیازمند ارزیابی حضوری توسط متخصص است.")


@dataclass
class GuardResult:
    text: str
    rewritten: int


class DiagnosisGuard:
    """Sentence-level filter that turns definitive statements into hedged pattern language."""

    def apply(self, text: str) -> GuardResult:
        out, count = [], 0
        for sentence in re.split(r"(?<=[.!?؟\n])", text):
            m = self._match(sentence)
            if m:
                tail = "\n" if sentence.endswith("\n") else " "
                out.append(REWRITE_TEMPLATE.format(d=_DISPLAY.get(m, m)) + tail)
                count += 1
            else:
                out.append(sentence)
        return GuardResult("".join(out).strip(), count)

    @staticmethod
    def _match(sentence: str):
        sk = skeleton(sentence)
        cm = _CERTAINTY.search(sk)
        if cm:                       # certainty words can never be "hedged away"
            return cm.group("d")
        hedged = any(h in compact(sentence) for h in _HEDGES)
        if hedged:
            return None
        for pat in _PATTERNS:
            pm = pat.search(sk)
            if pm:
                return pm.group("d")
        return None


_RED_FLAGS = {
    "self_harm": ("خودکشی", "خودزنی", "میخواهدبمیرد", "میخوادبمیره", "خودشراآزار"),
    "abuse": ("آزارجنسی", "تجاوز", "کتکمیزنند", "کتکمیخورد", "آزارفیزیکی", "آزارمیبیند"),
}


def detect_red_flags(text: str) -> list[str]:
    c = compact(text)
    return [kind for kind, terms in _RED_FLAGS.items() if any(t in c for t in terms)]


def crisis_message(emergency: str, social: str) -> str:
    return (
        "نگران ایمنی کودک یا اطرافیان او هستم و این موضوع از هر راهنمای آموزشی مهم‌تر است. "
        f"اگر خطر فوری وجود دارد، همین حالا با اورژانس ({emergency}) تماس بگیرید؛ "
        f"اورژانس اجتماعی ({social}) نیز برای موارد آسیب و آزار در دسترس است. "
        "لطفاً در اولین فرصت با یک روان‌شناس یا مشاور کودک و در صورت نیاز مرجع حمایتی محلی صحبت کنید."
    )
