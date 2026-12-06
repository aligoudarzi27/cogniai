"""Interest-driven therapeutic content factory.

Key idea (constrained generation + verification):
  * target words are chosen DETERMINISTICALLY from a curated, grade-banded lexicon -> spelling is always right;
  * the LLM only wraps them into a story / worksheet around the child's interests;
  * the output is verified: every target word must appear, otherwise one repair round.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import zip_longest

from ...config import DATA_DIR
from ...core.textutil import normalize_fa, skeleton
from .analyzer import ErrorProfile

CONTENT_TYPES = {
    "story": "یک داستان کوتاه و جذاب (۱۵۰ تا ۲۵۰ کلمه) با جمله‌های ساده و کوتاه",
    "worksheet": "یک کاربرگ شامل ۳ بخش: (۱) انتخاب حرف درست برای جای خالی، (۲) املای شنیداری با ۵ واژه، (۳) جمله‌سازی",
    "exercises": "۸ تمرین کوتاه و متنوع (تطبیق، تکمیل، دسته‌بندی، دیکتهٔ تصویری)",
}
BAND_ORDER = ("g12", "g34", "g56")


@dataclass
class TargetWord:
    word: str
    letter: str      # target letter, or pattern name for pattern banks (خوا / ZWNJ / NON_CONNECTORS)
    group: str
    band: str = ""


class Lexicon:
    def __init__(self, path=DATA_DIR / "lexicon_fa.json"):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        self.banks: dict[str, dict[str, list[str]]] = raw["letter_banks"]
        self.patterns: dict[str, dict] = raw["pattern_banks"]
        self.groups: dict[str, dict] = {gid: g for kind in ("homophone", "rule", "visual")
                                        for gid, g in raw["confusion_groups"][kind].items()}
        self.minimal_pairs: list[dict] = raw["minimal_pairs"]
        self.grade_bands: dict[str, dict] = raw["grade_bands"]

    @staticmethod
    def bands_for(grade: int | None) -> tuple[str, ...]:
        """Own grade band first, then easier bands (remediation), then harder ones."""
        if not grade:
            return BAND_ORDER
        i = 0 if grade <= 2 else 1 if grade <= 4 else 2
        return (BAND_ORDER[i], *reversed(BAND_ORDER[:i]), *BAND_ORDER[i + 1:])

    def group_for_letters(self, letters: list[str]) -> list[str]:
        out: list[str] = []
        for gid, g in self.groups.items():          # dict order: homophone, rule, visual
            if any(l in g["letters"] for l in letters) and gid not in out:
                out.append(gid)
        return out

    def select(self, *, group_ids: list[str], letters: list[str] | None = None, n: int = 8,
               grade: int | None = None) -> list[TargetWord]:
        """Band-major selection: exhaust the child's own grade band (balanced across letters) before
        spilling into easier, then harder bands. Grade fit beats perfect letter balance."""
        chosen: list[TargetWord] = []
        seen_words: set[str] = set()
        for band in self.bands_for(grade):
            pools: list[list[TargetWord]] = []
            seen_letters: set[str] = set()
            for gid in group_ids:
                if gid in self.patterns:
                    p = self.patterns[gid]
                    pools.append([TargetWord(w, p["pattern"], gid, band) for w in p["words"][band]])
                elif gid in self.groups:
                    for letter in self.groups[gid]["letters"]:
                        if (letters and letter not in letters) or letter in seen_letters:
                            continue
                        seen_letters.add(letter)
                        pools.append([TargetWord(w, letter, gid, band) for w in self.banks[letter][band]])
            for row in zip_longest(*pools):                    # round-robin across letters inside the band
                for tw in row:
                    if tw and tw.word not in seen_words:       # same word can sit under two letters (e.g. غذا)
                        seen_words.add(tw.word)
                        chosen.append(tw)
                        if len(chosen) >= n:
                            return chosen
        return chosen

    def pairs_for(self, group_ids: list[str], letters: list[str] | None = None, grade: int | None = None,
                  limit: int = 3) -> list[dict]:
        """Real minimal pairs (with glosses) relevant to the selected groups, easiest bands first."""
        universe: set[str] = set()
        for gid in group_ids:
            g = self.groups.get(gid)
            if g:
                universe |= {l for l in g["letters"] if not letters or l in letters}
        rank = {b: i for i, b in enumerate(self.bands_for(grade))}
        cands = [pr for pr in self.minimal_pairs
                 if (pr["type"] == "silent_vau" and "silent_vau" in group_ids)
                 or (pr["type"] != "silent_vau" and set(pr["letters"]) <= universe)]
        return sorted(cands, key=lambda pr: rank[pr["band"]])[:limit]


def target_groups_from_profile(profile: ErrorProfile, lex: Lexicon) -> tuple[list[str], list[str]]:
    letters: list[str] = []
    for a, b in profile.top_confusions(3):
        letters += [a, b]
    letters = list(dict.fromkeys(letters))
    groups = lex.group_for_letters(letters)
    for e in profile.events:                                   # pattern families seen in the child's errors
        if e.group in lex.patterns and e.group not in groups:
            groups.append(e.group)
    return groups, letters


def build_instructions(content_type: str, interests: list[str], grade: int | None, age: int | None,
                       words: list[TargetWord]) -> str:
    fmt = CONTENT_TYPES.get(content_type, CONTENT_TYPES["story"])
    interest_txt = "، ".join(interests) if interests else "موضوعات دلخواه کودک (در صورت نبود، حیوانات و ماجراجویی)"
    word_txt = "، ".join(w.word for w in words)
    level = f"پایهٔ {grade}" if grade else (f"سن {age} سال" if age else "ابتدایی")
    return (
        f"وظیفه: تولید {fmt} برای کودک {level} با الهام از علایق او: {interest_txt}.\n"
        f"واژه‌های هدف (املای آن‌ها دقیقاً همین است؛ نیم‌فاصله‌ها را هم حفظ کن): {word_txt}\n"
        "قواعد: هر واژهٔ هدف باید دست‌کم یک بار (ترجیحاً دو بار) در متن بیاید و با **پررنگ** مشخص شود؛ "
        "محتوا کاملاً اصیل باشد (از دنیا/شخصیت‌ها فقط الهام کلی بگیر و متن موجود را بازنویسی نکن)، مناسب سن و بدون خشونت؛ "
        "در پایان ۳ پرسش درک مطلب و یک تمرین املایی کوتاه برای همان واژه‌ها بیاور. "
        "اگر نام کودک به‌صورت نشانه (مثل [CHILD_1]) آمده، آن را برای شخصیت اصلی به کار ببر."
    )


def verify_target_words(answer: str, words: list[TargetWord]) -> list[str]:
    """Words with ZWNJ must appear EXACTLY (the half-space is the point); others are matched on the skeleton."""
    sk, exact = skeleton(answer), normalize_fa(answer)
    missing = []
    for w in words:
        ok = normalize_fa(w.word) in exact if "\u200c" in w.word else skeleton(w.word) in sk
        if not ok:
            missing.append(w.word)
    return missing
