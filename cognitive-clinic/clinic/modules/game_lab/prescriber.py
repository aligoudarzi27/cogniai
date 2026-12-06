"""Game prescription engine: child's challenge profile -> ranked games + targeted rule hacks."""
from __future__ import annotations

from dataclasses import dataclass

from ...core.textutil import compact
from .catalog import EVIDENCE_RANK, Game, GameCatalog

# Routing vocabulary only. These phrases are NOT diagnostic labels; they just map the
# caller's words to the cognitive skills the engine reasons about.
ALIASES: list[tuple[str, tuple[str, ...]]] = [
    ("حافظه کاری شنیداری", ("working_memory_auditory",)),
    ("حافظه شنیداری", ("working_memory_auditory",)),
    ("حافظه کاری دیداری", ("working_memory_visual",)),
    ("حافظه دیداری", ("working_memory_visual",)),
    ("حافظه کاری", ("working_memory_auditory", "working_memory_visual")),
    ("بازداری", ("response_inhibition",)), ("تکانشگری", ("response_inhibition",)),
    ("انعطاف", ("cognitive_flexibility",)),
    ("دیسکلکولیا", ("number_sense", "arithmetic_fluency")), ("حس عدد", ("number_sense",)),
    ("جدول ضرب", ("arithmetic_fluency",)), ("حقایق ریاضی", ("arithmetic_fluency",)),
    ("ریاضی", ("number_sense", "arithmetic_fluency")),
    ("دیسگرافیا", ("orthographic_mapping", "fine_motor_coordination")),
    ("دست‌خط", ("fine_motor_coordination",)), ("خط بد", ("fine_motor_coordination",)),
    ("املا", ("orthographic_mapping",)), ("دیکته", ("orthographic_mapping",)),
    ("هم‌آوا", ("orthographic_mapping", "phonological_awareness")),
    ("دیسلکسی", ("phonological_awareness", "orthographic_mapping")), ("آگاهی واجی", ("phonological_awareness",)),
    ("حروف شبیه", ("visual_discrimination",)), ("تمایز دیداری", ("visual_discrimination",)),
    ("توجه", ("sustained_attention",)), ("تمرکز", ("sustained_attention",)),
    ("سرعت پردازش", ("processing_speed",)), ("برنامه‌ریزی", ("planning",)), ("فضایی", ("visuospatial_reasoning",)),
    ("روانی کلامی", ("verbal_fluency",)), ("واژه‌یابی", ("verbal_fluency",)),
    ("هماهنگی حرکتی", ("gross_motor_coordination", "fine_motor_coordination")),
]


def resolve_challenges(items: list[str], catalog: GameCatalog) -> list[str]:
    skills: list[str] = []
    ordered = sorted(ALIASES, key=lambda a: -len(compact(a[0])))      # most specific phrase first
    for item in items:
        if item in catalog.skills:                      # already a skill id
            skills.append(item); continue
        c = compact(item)
        for phrase, ids in ordered:
            key = compact(phrase)
            if key in c:
                skills += list(ids)
                c = c.replace(key, "|")                 # consume: a generic phrase must not re-fire inside a specific one
    return list(dict.fromkeys(skills))


@dataclass
class Recommendation:
    game: Game
    score: float
    matched: list[str]
    modification: dict | None
    rationale: str
    # True only when the modification's PRIMARY target (targets[0]) is one of the child's target skills.
    # ingredient_evidence refers to that primary skill, so it must not be credited for any other skill.
    evidence_applies: bool = False


class Prescriber:
    MOD_BONUS = 0.15
    # small tie-breaker that prefers modifications whose ACTIVE INGREDIENT has better evidence
    EVIDENCE_BONUS = {3: 0.06, 2: 0.04, 1: 0.02, 0: 0.0}

    def __init__(self, catalog: GameCatalog):
        self.catalog = catalog

    def recommend(self, target_skills: list[str], age: int | None = None, top_k: int = 3) -> list[Recommendation]:
        if not target_skills:
            return []
        out = []
        for g in self.catalog.games:
            if age is not None and not (g.age[0] <= age <= g.age[1]):
                continue
            base = sum(g.skills.get(s, 0.0) for s in target_skills) / len(target_skills)
            scored = [(len(set(m["targets"]) & set(target_skills)), m["targets"][0] in target_skills,
                       EVIDENCE_RANK[m["ingredient_evidence"]], m) for m in g.modifications]
            n_hit, primary, ev_rank, best = max(scored, key=lambda x: x[:3]) if scored else (0, False, 0, None)
            score = base
            if n_hit:
                score += self.MOD_BONUS * n_hit / len(target_skills)
                if primary:
                    score += self.EVIDENCE_BONUS[ev_rank]
            matched = [s for s in target_skills if g.skills.get(s, 0) >= 0.4 or (best and n_hit and s in best["targets"])]
            fa = lambda s: self.catalog.skills[s]["fa"]
            engaged = [s for s in target_skills if g.skills.get(s, 0) >= 0.4]
            why = ("درگیری طبیعی با: " + "، ".join(f"{fa(s)} ({g.skills[s]:.2f})" for s in engaged)) if engaged \
                else "درگیری طبیعی کم؛ ارزش اصلی از راه تغییر قوانین است"
            out.append(Recommendation(g, round(score, 3), matched, best if n_hit else None, why, bool(n_hit and primary)))
        return sorted(out, key=lambda r: -r.score)[:top_k]
