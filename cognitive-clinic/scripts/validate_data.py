#!/usr/bin/env python3
"""Integrity checks for clinic/data/lexicon_fa.json and clinic/data/games.json.

Run after EVERY edit:  python scripts/validate_data.py
Exit code 1 if any error. Warnings are informational (coverage gaps).
These checks catch typos and structural drift; they cannot judge clinical or curricular validity.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clinic.core.textutil import normalize_fa  # noqa: E402

DATA = ROOT / "clinic" / "data"
ZWNJ = "\u200c"
NON_CONNECTORS = set("ادذرزژو") | {"آ"}
BANDS = ("g12", "g34", "g56")
LEVELS = ("strong", "moderate", "limited", "expert_opinion", "not_studied")
DOMAINS = ("reading", "spelling", "handwriting", "writing", "math", "attention", "language", "motor")


def validate_lexicon(path: Path = DATA / "lexicon_fa.json") -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    lex = json.loads(path.read_text(encoding="utf-8"))
    banks, patterns, groups = lex["letter_banks"], lex["pattern_banks"], lex["confusion_groups"]

    def check_word(w: str, where: str, allow_zwnj: bool = False) -> None:
        if " " in w or "\t" in w:
            errors.append(f"{where}: whitespace in {w!r}")
        if normalize_fa(w) != w:
            errors.append(f"{where}: not normalised {w!r}")
        if ZWNJ in w and not allow_zwnj:
            errors.append(f"{where}: unexpected ZWNJ in {w!r}")

    for letter, bands in banks.items():
        if set(bands) != set(BANDS):
            errors.append(f"letter_banks[{letter}]: bands must be {BANDS}")
        seen: set[str] = set()
        for b, words in bands.items():
            for w in words:
                check_word(w, f"letter_banks[{letter}][{b}]")
                if letter not in w:
                    errors.append(f"letter_banks[{letter}][{b}]: {w!r} does not contain {letter!r}")
                if w in seen:
                    errors.append(f"letter_banks[{letter}]: duplicate {w!r}")
                seen.add(w)
        if not any(bands.values()):
            errors.append(f"letter_banks[{letter}]: empty")

    for pid, p in patterns.items():
        w_ok = {"silent_vau": lambda w: "خوا" in w or "خوی" in w,
                "zwnj": lambda w: ZWNJ in w,
                "joining": lambda w: sum(ch in NON_CONNECTORS for ch in w) >= 2}[pid]
        if not 0 <= p["weight"] <= 1:
            errors.append(f"pattern {pid}: weight out of range")
        for b, words in p["words"].items():
            for w in words:
                check_word(w, f"pattern_banks[{pid}][{b}]", allow_zwnj=(pid == "zwnj"))
                if not w_ok(w):
                    errors.append(f"pattern_banks[{pid}][{b}]: {w!r} does not fit pattern")

    all_ids: set[str] = set()
    for kind, gs in groups.items():
        for gid, g in gs.items():
            if gid in all_ids:
                errors.append(f"group id {gid} duplicated")
            all_ids.add(gid)
            if not 0 <= g["weight"] <= 1:
                errors.append(f"{gid}: weight out of range")
            if not 1 <= g["review_after_grade"] <= 6:
                errors.append(f"{gid}: review_after_grade out of range")
            for ch in g["letters"]:
                if ch not in banks:
                    errors.append(f"{gid}: letter {ch!r} has no letter bank")
            if kind == "visual":
                missing = set(g["letters"]) - set(g.get("features_fa", {}))
                if missing:
                    errors.append(f"{gid}: features_fa missing {sorted(missing)}")
    if all_ids & set(patterns):
        errors.append("group ids collide with pattern ids")

    from clinic.modules.persian_errors.analyzer import ErrorCategory
    if set(lex["error_category_weights"]) != {c.value for c in ErrorCategory}:
        errors.append("error_category_weights keys differ from ErrorCategory enum")
    for k, v in lex["error_category_weights"].items():
        if not 0 <= v <= 1:
            errors.append(f"error_category_weights[{k}] out of range")

    homo = {tuple(sorted(g["letters"])): gid for gid, g in groups["homophone"].items()}
    def in_group(kind: str, x: str, y: str) -> bool:
        return any(x in g["letters"] and y in g["letters"] for g in groups[kind].values())

    for p in lex["minimal_pairs"]:
        a, b, (x, y), t = p["a"], p["b"], p["letters"], p["type"]
        where = f"minimal_pairs[{a}/{b}]"
        if p["band"] not in BANDS:
            errors.append(f"{where}: bad band")
        if set(p["gloss"]) != {a, b}:
            errors.append(f"{where}: gloss must cover both words")
        if t == "silent_vau":
            ok = a.replace("خو", "خ", 1) == b or b.replace("خو", "خ", 1) == a
            if not ok:
                errors.append(f"{where}: not a silent-vau pair")
            continue
        if len(a) != len(b):
            errors.append(f"{where}: lengths differ"); continue
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diff) != 1:
            errors.append(f"{where}: must differ in exactly one letter (found {len(diff)})"); continue
        i = diff[0]
        if {a[i], b[i]} != {x, y}:
            errors.append(f"{where}: differing letters {a[i]}/{b[i]} != declared {x}/{y}")
        if not in_group(t, x, y):
            errors.append(f"{where}: {x}/{y} not in a {t} group")
        if t == "visual" and in_group("homophone", x, y):
            warnings.append(f"{where}: pair is also homophone-grouped; consider type=homophone")

    for letter, bands in banks.items():
        for b in BANDS:
            if not bands[b]:
                warnings.append(f"coverage: letter {letter} has no words in {b}")
    return errors, warnings


def validate_games(path: Path = DATA / "games.json") -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    data = json.loads(path.read_text(encoding="utf-8"))
    skills, games, refs = data["skills"], data["games"], {r["id"] for r in data["meta"]["key_references"]}
    from clinic.modules.game_lab.catalog import derive_brain_regions

    for sid, s in skills.items():
        if not s.get("fa") or not s.get("en") or not s.get("regions"):
            errors.append(f"skill {sid}: needs fa/en/regions")
        for r in s.get("regions", []):
            if r["evidence"] not in LEVELS:
                errors.append(f"skill {sid}: bad region evidence {r}")
        if s.get("evidence_refs") and not set(s["evidence_refs"]) <= refs:
            errors.append(f"skill {sid}: unknown evidence_refs")

    ids: set[str] = set()
    mod_ids: set[str] = set()
    covered_skills: set[str] = set()
    targeted: set[str] = set()
    for g in games:
        gid = g["id"]
        if gid in ids:
            errors.append(f"duplicate game id {gid}")
        ids.add(gid)
        for key in ("fa", "en", "names", "category", "players", "age", "minutes", "availability", "materials_fa",
                    "skills", "skill_evidence", "evidence", "cautions_fa", "modifications", "brain_regions"):
            if key not in g:
                errors.append(f"{gid}: missing {key}")
        if g["age"][0] > g["age"][1] or g["minutes"][0] > g["minutes"][1] or g["players"][0] > g["players"][1]:
            errors.append(f"{gid}: range order")
        for s, w in g["skills"].items():
            covered_skills.add(s)
            if s not in skills:
                errors.append(f"{gid}: unknown skill {s}")
            if not 0 <= w <= 1:
                errors.append(f"{gid}: weight out of range {s}")
        if set(g["skill_evidence"]) != set(g["skills"]):
            errors.append(f"{gid}: skill_evidence keys must equal skills keys")
        for s, lv in g["skill_evidence"].items():
            if lv not in LEVELS:
                errors.append(f"{gid}: bad skill_evidence level {lv}")
        ev = g["evidence"]
        for k in ("construct_engagement", "training_transfer"):
            if ev.get(k) not in LEVELS:
                errors.append(f"{gid}: evidence.{k} invalid")
        if not set(ev.get("refs", [])) <= refs:
            errors.append(f"{gid}: evidence.refs unknown {set(ev.get('refs', [])) - refs}")
        if not g["modifications"]:
            errors.append(f"{gid}: no modifications")
        for m in g["modifications"]:
            mid = m["id"]
            if mid in mod_ids:
                errors.append(f"duplicate modification id {mid}")
            mod_ids.add(mid)
            if not mid.startswith(gid):
                errors.append(f"{mid}: id should start with game id {gid}")
            for k in ("targets", "domains", "title", "how", "ladder", "progress_signal", "active_ingredient",
                      "ingredient_evidence", "wrapper_evidence", "session_minutes", "cautions_fa"):
                if k not in m:
                    errors.append(f"{mid}: missing {k}")
            if not set(m["targets"]) <= set(skills):
                errors.append(f"{mid}: unknown target {set(m['targets']) - set(skills)}")
            targeted |= set(m["targets"])
            if not set(m["domains"]) <= set(DOMAINS):
                errors.append(f"{mid}: unknown domain {set(m['domains']) - set(DOMAINS)}")
            if m["ingredient_evidence"] not in LEVELS or m["wrapper_evidence"] not in LEVELS:
                errors.append(f"{mid}: bad evidence level")
            if len(m["ladder"]) < 3:
                errors.append(f"{mid}: ladder needs >=3 steps")
            if not set(m.get("refs", [])) <= refs:
                errors.append(f"{mid}: unknown refs")
            if m["wrapper_evidence"] in ("strong", "moderate"):
                errors.append(f"{mid}: wrapper_evidence may not exceed 'limited' without a trial of the game itself")
        derived = derive_brain_regions(g, skills)
        if derived != g["brain_regions"]:
            errors.append(f"{gid}: brain_regions out of sync with skills taxonomy (rebuild)")

    for s in skills:
        if s not in covered_skills:
            warnings.append(f"skill {s} is used by no game")
        if s not in targeted:
            warnings.append(f"skill {s} is targeted by no modification")
    return errors, warnings


def main() -> int:
    total_err = 0
    for name, fn in (("lexicon_fa.json", validate_lexicon), ("games.json", validate_games)):
        try:
            errs, warns = fn()
        except FileNotFoundError:
            print(f"[skip] {name} not found"); continue
        print(f"== {name}: {len(errs)} errors, {len(warns)} warnings")
        for e in errs:
            print("  ERROR  ", e)
        for w in warns[:15]:
            print("  warning", w)
        if len(warns) > 15:
            print(f"  ... {len(warns) - 15} more warnings")
        total_err += len(errs)
    return 1 if total_err else 0


if __name__ == "__main__":
    sys.exit(main())
