"""Game catalog: identification (fuzzy, Persian-aware) + neuro-cognitive breakdown with evidence levels."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import get_close_matches
from typing import Optional

from ...config import DATA_DIR
from ...core.textutil import skeleton

EVIDENCE_RANK = {"strong": 3, "moderate": 2, "limited": 1, "expert_opinion": 0, "not_studied": 0}
_RANK_LABEL = {3: "strong", 2: "moderate", 1: "limited", 0: "expert_opinion"}
EVIDENCE_FA = {"strong": "قوی", "moderate": "متوسط", "limited": "محدود",
               "expert_opinion": "نظر کارشناسی", "not_studied": "بررسی‌نشده"}
REGION_WEIGHT_THRESHOLD = 0.5


def derive_brain_regions(game: dict, skills: dict) -> list[dict]:
    """Regions engaged by a game's main skills. Confidence = the WEAKER of
    (evidence that the task engages the skill) and (evidence that the region supports the skill)."""
    agg: dict[str, dict] = {}
    for sid, w in sorted(game["skills"].items(), key=lambda kv: -kv[1]):
        if w < REGION_WEIGHT_THRESHOLD:
            continue
        task_rank = EVIDENCE_RANK[game["skill_evidence"][sid]]
        for r in skills[sid]["regions"]:
            rank = min(task_rank, EVIDENCE_RANK[r["evidence"]])
            e = agg.setdefault(r["en"], {"region_fa": r["fa"], "region_en": r["en"], "skills": [], "rank": -1})
            e["skills"].append(sid)
            e["rank"] = max(e["rank"], rank)
    rows = sorted(agg.values(), key=lambda e: (-e["rank"], e["region_en"]))
    return [{"region_fa": e["region_fa"], "region_en": e["region_en"], "skills": e["skills"],
             "evidence": _RANK_LABEL[e["rank"]]} for e in rows]


@dataclass
class Game:
    id: str
    fa: str
    names: list[str]
    age: tuple[int, int]
    minutes: tuple[int, int]
    skills: dict[str, float]
    modifications: list[dict]
    en: str = ""
    names_exact_only: list[str] = field(default_factory=list)
    category: str = ""
    players: tuple[int, int] = (1, 1)
    availability: str = ""
    materials_fa: str = ""
    skill_evidence: dict[str, str] = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    cautions_fa: list[str] = field(default_factory=list)
    brain_regions: list[dict] = field(default_factory=list)


class GameCatalog:
    def __init__(self, path=DATA_DIR / "games.json"):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        self.meta: dict = raw.get("meta", {})
        self.references = {r["id"]: r for r in self.meta.get("key_references", [])}
        self.skills: dict[str, dict] = raw["skills"]
        self.games = [Game(
            id=g["id"], fa=g["fa"], names=g["names"], age=tuple(g["age"]), minutes=tuple(g["minutes"]),
            skills=g["skills"], modifications=g["modifications"], en=g.get("en", ""),
            names_exact_only=g.get("names_exact_only", []), category=g.get("category", ""),
            players=tuple(g.get("players", (1, 1))), availability=g.get("availability", ""),
            materials_fa=g.get("materials_fa", ""), skill_evidence=g.get("skill_evidence", {}),
            evidence=g.get("evidence", {}), cautions_fa=g.get("cautions_fa", []),
            brain_regions=g.get("brain_regions", [])) for g in raw["games"]]
        self._alias = {skeleton(n): g for g in self.games for n in g.names}
        self._exact = {skeleton(n): g for g in self.games for n in g.names_exact_only}
        for g in self.games:                                  # fail fast on data typos
            assert set(g.skills) <= set(self.skills), f"unknown skill in {g.id}"
            for m in g.modifications:
                assert set(m["targets"]) <= set(self.skills), f"unknown target in {g.id}"

    def resolve(self, query: str) -> Optional[Game]:
        q = skeleton(query)
        if q in self._alias:
            return self._alias[q]
        if q in self._exact:                                   # ambiguous names (e.g. a girl's name) only match alone
            return self._exact[q]
        best, best_len = None, 0
        for alias, game in self._alias.items():                # name inside a longer sentence: longest alias wins
            if len(alias) > best_len and re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", q):
                best, best_len = game, len(alias)
        if best:
            return best
        close = get_close_matches(q, list(self._alias), n=1, cutoff=0.78)
        return self._alias[close[0]] if close else None

    # ------------------------------------------------------------------ presentation
    def _regions_text(self, skill_id: str) -> str:
        return "، ".join(f"{r['fa']} [{EVIDENCE_FA[r['evidence']]}]" for r in self.skills[skill_id]["regions"])

    def breakdown(self, game: Game) -> list[tuple[str, float, str, str]]:
        """Ranked (skill_id, weight, fa_label, regions_text)."""
        ranked = sorted(game.skills.items(), key=lambda kv: -kv[1])
        return [(s, w, self.skills[s]["fa"], self._regions_text(s)) for s, w in ranked]

    def breakdown_table(self, game: Game) -> str:
        rows = ["| کارکرد شناختی | درگیری (پیش‌فرض کارشناسی) | شواهد درگیری در این بازی | نواحی مرتبط [سطح شواهد] |", "|---|---|---|---|"]
        for s, w, fa, regs in self.breakdown(game):
            lv = EVIDENCE_FA[game.skill_evidence.get(s, "not_studied")]
            rows.append(f"| {fa} | {w:.2f} | {lv} | {regs} |")
        return "\n".join(rows)

    def evidence_text(self, game: Game) -> str:
        ev = game.evidence
        lines = [f"شواهد درگیری شناختی: {EVIDENCE_FA.get(ev.get('construct_engagement'), '—')}؛ "
                 f"شواهد اثر تمرینی/انتقال: {EVIDENCE_FA.get(ev.get('training_transfer'), '—')}.",
                 ev.get("basis_fa", "")]
        lines += [f"احتیاط: {c}" for c in game.cautions_fa]
        refs = [self.references[r]["citation"] for r in ev.get("refs", []) if r in self.references]
        if refs:
            lines.append("پشتوانهٔ پژوهشی (از حافظه ثبت‌شده؛ پیش از ارجاع بالینی با PubMed/Crossref تأیید شود): " + " | ".join(refs))
        return "\n".join(x for x in lines if x)

    def population_caveat(self) -> str:
        return self.meta.get("population_caveat_fa", "")
