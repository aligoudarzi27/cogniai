"""Deterministic Persian spelling-error analysis (typed target/written pairs).

The analysis is algorithmic and reproducible; the LLM only *narrates* the result.
Handwriting input needs OCR + specialist annotation upstream: dots/orientation are not
visible in typed text, so reversal/dot-omission categories are intentionally out of scope here.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

from ...core.textutil import normalize_fa
from .confusables import CATEGORY_WEIGHTS, GROUP_META, NON_CONNECTORS, classify_substitution

MIN_EVENTS_FOR_HYPOTHESES = 10
EARLY_GRADE_CAVEAT = ("هشدار: در پایه‌های اول تا سوم بخشی از خطاهای هم‌آوا جزو رشد معمول املاست؛ "
                      "هنجار استاندارد به این سامانه متصل نشده است.")
HYPOTHESIS_SHARE = 0.35


class ErrorCategory(str, Enum):
    HOMOPHONE = "homophone_substitution"
    VISUAL = "visual_shape_substitution"
    ORTHOGRAPHIC_RULE = "orthographic_rule"
    SILENT_VAU = "silent_vau"
    SPACING_ZWNJ = "spacing_zwnj"
    OMISSION = "letter_omission"
    INSERTION = "letter_insertion"
    TRANSPOSITION = "letter_transposition"
    OTHER = "other_substitution"


CATEGORY_FA = {
    ErrorCategory.HOMOPHONE: "جایگزینی حروف هم‌آوا",
    ErrorCategory.VISUAL: "خلط حروف هم‌شکل (نقطه/دندانه)",
    ErrorCategory.ORTHOGRAPHIC_RULE: "قاعدهٔ املایی (آ/ا و …)",
    ErrorCategory.SILENT_VAU: "حذف «و» معدوله (خوا←خا)",
    ErrorCategory.SPACING_ZWNJ: "نیم‌فاصله/فاصله‌گذاری و اتصال",
    ErrorCategory.OMISSION: "حذف حرف",
    ErrorCategory.INSERTION: "افزودن حرف",
    ErrorCategory.TRANSPOSITION: "جابه‌جایی حروف مجاور",
    ErrorCategory.OTHER: "جایگزینی سایر حروف",
}

_HYPOTHESES = {
    ErrorCategory.HOMOPHONE: "الگوی خطا سازگار با دشواری در نگاشت واج–نویسه (حافظهٔ املایی حروف هم‌آوا) است؛ ارزیابی تخصصی لازم است.",
    ErrorCategory.VISUAL: "الگوی خطا سازگار با دشواری در تمایز دیداری حروف هم‌شکل است؛ غربالگری بینایی و ارزیابی تخصصی لازم است.",
    ErrorCategory.ORTHOGRAPHIC_RULE: "الگوی خطا سازگار با ناآشنایی با قواعد املایی (مانند «آ» در آغاز واژه یا نشستن همزه) است؛ ارزیابی تخصصی لازم است.",
    ErrorCategory.SILENT_VAU: "الگوی خطا سازگار با ناآشنایی با واژه‌های استثنا (و معدوله) در حافظهٔ املایی است؛ ارزیابی تخصصی لازم است.",
    ErrorCategory.SPACING_ZWNJ: "الگوی خطا سازگار با ناآشنایی با قواعد نیم‌فاصله/اتصال حروف است؛ ارزیابی تخصصی لازم است.",
    ErrorCategory.OMISSION: "الگوی خطا سازگار با دشواری در تحلیل واجی یا حافظهٔ کاری شنیداری هنگام دیکته است؛ ارزیابی تخصصی لازم است.",
    ErrorCategory.INSERTION: "الگوی خطا سازگار با دشواری در تحلیل واجی/توجه به توالی حروف است؛ ارزیابی تخصصی لازم است.",
    ErrorCategory.TRANSPOSITION: "الگوی خطا سازگار با دشواری در ترتیب‌دهی حروف (توالی) است؛ ارزیابی تخصصی لازم است.",
    ErrorCategory.OTHER: "الگوی خطای پراکنده است و الگوی روشنی دیده نمی‌شود؛ ارزیابی تخصصی لازم است.",
}


@dataclass
class ErrorEvent:
    target: str
    written: str
    category: ErrorCategory
    detail: str = ""
    group: str | None = None
    also_visual: bool = False
    weight: float = 0.0       # expert prior from lexicon_fa.json (group weight, else category weight)


def _event(t: str, w: str, cat: "ErrorCategory", detail: str = "", group: str | None = None,
           also_visual: bool = False) -> ErrorEvent:
    meta = GROUP_META.get(group or "")
    weight = meta["weight"] if meta else CATEGORY_WEIGHTS[cat.value]
    return ErrorEvent(t, w, cat, detail, group, also_visual, weight)


@dataclass
class ErrorProfile:
    n_words: int
    n_wrong_words: int
    events: list[ErrorEvent]
    grade: int | None = None
    counts: Counter = field(default_factory=Counter)
    confusions: Counter = field(default_factory=Counter)   # (target_letter, written_letter)
    hypotheses: list[str] = field(default_factory=list)
    sufficient_data: bool = False
    group_counts: Counter = field(default_factory=Counter)

    @property
    def weighted_load(self) -> float:
        """Sum of expert-prior event weights per word. A prioritisation aid, NOT a severity or diagnostic index."""
        return sum(e.weight for e in self.events) / self.n_words if self.n_words else 0.0

    def review_notes(self) -> list[str]:
        notes = []
        if not self.grade:
            return notes
        for gid, _ in self.group_counts.most_common(3):
            meta = GROUP_META.get(gid)
            if meta and self.grade > meta["review_after_grade"]:
                notes.append(f"پایهٔ {self.grade} بالاتر از پایهٔ بازبینی پیش‌فرض ({meta['review_after_grade']}) برای «{meta['label']}» است؛ "
                             "تداوم این الگو شایستهٔ توجه تخصصی بیشتری است (پیش‌فرض کارشناسی، نه هنجار).")
        return notes

    @property
    def error_rate(self) -> float:
        return self.n_wrong_words / self.n_words if self.n_words else 0.0

    def top_confusions(self, n: int = 3) -> list[tuple[str, str]]:
        return [pair for pair, _ in self.confusions.most_common(n)]

    def to_prompt_text(self) -> str:
        lines = [f"تعداد واژه‌ها: {self.n_words}؛ واژه‌های نادرست: {self.n_wrong_words} "
                 f"({self.error_rate:.0%})؛ تعداد رویدادهای خطا: {len(self.events)}"]
        for cat, n in self.counts.most_common():
            lines.append(f"- {CATEGORY_FA[cat]}: {n}")
        lines.append(f"بار وزنی خطا (پیش‌فرض کارشناسی؛ فقط برای اولویت‌بندی مداخله، نه شدت بالینی): {self.weighted_load:.2f} به‌ازای هر واژه")
        if self.group_counts:
            lines.append("پرتکرارترین خانواده‌ها: " + "، ".join(f"{GROUP_META[g]['label']} ({n})" for g, n in self.group_counts.most_common(3) if g in GROUP_META))
        if self.confusions:
            lines.append("پرتکرارترین خلط‌ها: " + "، ".join(f"{t}←{w} ({n})" for (t, w), n in self.confusions.most_common(5)))
        if self.sufficient_data:
            lines.append("فرضیه‌های الگوریتمی (محتاطانه):")
            lines += [f"* {h}" for h in self.hypotheses]
        else:
            lines.append(f"داده کافی نیست (کمتر از {MIN_EVENTS_FOR_HYPOTHESES} رویداد خطا)؛ هیچ فرضیه‌ای مطرح نکن و نمونهٔ بیشتری بخواه.")
        lines += self.review_notes()
        if self.grade and self.grade <= 3:
            lines.append(EARLY_GRADE_CAVEAT)
        return "\n".join(lines)

    def to_markdown_table(self) -> str:
        rows = ["| الگوی خطا | تعداد | سهم |", "|---|---|---|"]
        total = len(self.events) or 1
        for cat, n in self.counts.most_common():
            rows.append(f"| {CATEGORY_FA[cat]} | {n} | {n / total:.0%} |")
        return "\n".join(rows)


# ----------------------------------------------------------------- alignment
def align(target: str, written: str) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein alignment -> ops ('match'|'sub'|'del'|'ins', target_char, written_char)."""
    n, m = len(target), len(written)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if target[i - 1] == written[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if target[i - 1] == written[j - 1] else 1):
            ops.append(("match" if target[i - 1] == written[j - 1] else "sub", target[i - 1], written[j - 1])); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", target[i - 1], None)); i -= 1
        else:
            ops.append(("ins", None, written[j - 1])); j -= 1
    return ops[::-1]


def _strip_ws(s: str) -> str:
    return re.sub(r"[\s\u200c]", "", s)


class ErrorAnalyzer:
    def analyze_word(self, target: str, written: str) -> list[ErrorEvent]:
        t, w = normalize_fa(target), normalize_fa(written)
        if t == w:
            return []
        if _strip_ws(t) == _strip_ws(w):                      # only spacing / ZWNJ differ
            joined = any(ch in NON_CONNECTORS for ch in t)
            return [_event(t, w, ErrorCategory.SPACING_ZWNJ, "joining" if joined else "zwnj", "joining" if joined else "zwnj")]
        if len(t) == len(w):                                   # adjacent transposition
            diff = [i for i in range(len(t)) if t[i] != w[i]]
            if len(diff) == 2 and diff[1] == diff[0] + 1 and t[diff[0]] == w[diff[1]] and t[diff[1]] == w[diff[0]]:
                return [_event(t, w, ErrorCategory.TRANSPOSITION, t[diff[0]] + t[diff[1]])]

        events, pos = [], 0
        for kind, tc, wc in align(t, w):
            if kind == "match":
                pos += 1
            elif kind == "sub":
                k, gid, also_vis = classify_substitution(tc, wc)
                cat = {"homophone": ErrorCategory.HOMOPHONE, "visual": ErrorCategory.VISUAL,
                       "rule": ErrorCategory.ORTHOGRAPHIC_RULE}.get(k, ErrorCategory.OTHER)
                events.append(_event(t, w, cat, f"{tc}→{wc}", gid, also_vis)); pos += 1
            elif kind == "del":
                prev_c, next_c = (t[pos - 1] if pos > 0 else ""), (t[pos + 1] if pos + 1 < len(t) else "")
                if tc == "و" and prev_c == "خ" and next_c in ("ا", "ی"):
                    events.append(_event(t, w, ErrorCategory.SILENT_VAU, "خوا→خا", "silent_vau"))
                else:
                    events.append(_event(t, w, ErrorCategory.OMISSION, tc))
                pos += 1
            else:
                events.append(_event(t, w, ErrorCategory.INSERTION, wc))
        return events

    def analyze(self, samples: list[dict], grade: int | None = None) -> ErrorProfile:
        events, wrong = [], 0
        for s in samples:
            ev = self.analyze_word(str(s.get("target", "")), str(s.get("written", "")))
            wrong += bool(ev)
            events += ev
        profile = ErrorProfile(len(samples), wrong, events, grade)
        profile.counts = Counter(e.category for e in events)
        profile.group_counts = Counter(e.group for e in events if e.group)
        for e in events:
            if e.category in (ErrorCategory.HOMOPHONE, ErrorCategory.VISUAL, ErrorCategory.OTHER, ErrorCategory.ORTHOGRAPHIC_RULE) and "→" in e.detail:
                a, b = e.detail.split("→")
                profile.confusions[(a, b)] += 1
        profile.sufficient_data = len(events) >= MIN_EVENTS_FOR_HYPOTHESES
        if profile.sufficient_data:
            total = len(events)
            profile.hypotheses = [_HYPOTHESES[c] for c, n in profile.counts.most_common() if n / total >= HYPOTHESIS_SHARE]
        return profile


_PAIR_RE = re.compile(r"(?P<t>[^\s:→>=-]+)\s*(?:->|→|=>|:|=)\s*(?P<w>[^\s]+)")


def parse_pairs(text: str) -> list[dict]:
    """Convenience parser for free text lines such as 'صابون -> سابون'."""
    return [{"target": m.group("t"), "written": m.group("w")} for m in _PAIR_RE.finditer(text)]
