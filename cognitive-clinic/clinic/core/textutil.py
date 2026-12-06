"""Persian text normalisation helpers."""
from __future__ import annotations

import re

ZWNJ = "\u200c"

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_CHARS = str.maketrans({
    "\u064a": "\u06cc",  # Arabic yeh  -> Persian yeh
    "\u0649": "\u06cc",  # alef maksura -> Persian yeh
    "\u0643": "\u06a9",  # Arabic kaf  -> Persian kaf
    "\u0629": "\u0647",  # teh marbuta -> heh
    "\u0640": None,      # tatweel
})
_DIACRITICS = re.compile("[\u064B-\u0652\u0670]")
_SPACES = re.compile(r"[ \t\u00a0]+")


def normalize_fa(text: str, *, keep_zwnj: bool = True) -> str:
    """Unify Arabic/Persian letter variants, digits and diacritics.

    ZWNJ is kept by default because missing/extra ZWNJ is itself a spelling error
    that the error engine must be able to see.
    """
    text = text.translate(_DIGITS).translate(_CHARS)
    text = _DIACRITICS.sub("", text)
    if not keep_zwnj:
        text = text.replace(ZWNJ, "")
    return _SPACES.sub(" ", text).strip()


def skeleton(text: str) -> str:
    """Lower-cased, ZWNJ-free, single-spaced form used for fuzzy matching only."""
    return normalize_fa(text, keep_zwnj=False).lower()


def compact(text: str) -> str:
    """Skeleton without any whitespace (for substring cue matching)."""
    return re.sub(r"\s+", "", skeleton(text))
