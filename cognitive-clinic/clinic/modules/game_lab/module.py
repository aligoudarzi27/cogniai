from __future__ import annotations

from typing import Any, Optional, Protocol

from ...core.persona import PersonaProfile
from ...core.types import Citation, ClinicRequest, ModuleName
from ..base import BaseModule, ModuleContext
from .catalog import EVIDENCE_FA, GameCatalog
from .prescriber import Prescriber, resolve_challenges


class VisionIdentifier(Protocol):
    """Plug in a vision model that returns ONLY the game's name from a photo of the game.
    Never send photos that contain children's faces to an external service."""
    async def identify(self, image_b64: str) -> Optional[str]: ...


_INSTR = (
    "دادهٔ کاتالوگ (کارکردها، نواحی مغزی و تغییرات پیشنهادی) از پایگاه داده آمده و معتبر است؛ آن را تغییر نده. "
    "نواحی مغزی را فقط به‌عنوان «نواحی مرتبط در ادبیات تصویربرداری عصبی» (همبستگی، نه تشخیص و نه سنجش فردی) معرفی کن. "
    "برای هر تغییر قانون، سه چیز بنویس: وسایل لازم، مراحل اجرا، و نشانهٔ پیشرفت کودک. "
    "هیچ نتیجه‌گیری تشخیصی دربارهٔ کودک نکن. "
    "سطح شواهد را عیناً مطابق کاتالوگ بگو: شواهد برای «جزء فعال» مداخله است و برای قالب بازی همیشه حداکثر «محدود/نظر کارشناسی»؛ "
    "هرگز نگو یک بازی اختلال یادگیری را درمان می‌کند یا اثر آن اثبات‌شده است. اگر سطح شواهد «محدود» یا «بررسی‌نشده» است صریحاً بگو. "
    "احتیاط‌های کاتالوگ را حتماً در پاسخ بیاور."
)


def _mod_text(catalog: GameCatalog, m: dict) -> str:
    targets = "، ".join(catalog.skills[t]["fa"] for t in m["targets"])
    lines = [f"- {m['title']} (هدف: {targets}؛ حدود {m['session_minutes']} دقیقه): {m['how']}",
             f"  جزء فعال: {m['active_ingredient']} — شواهد جزء فعال برای مهارت اصلی ({catalog.skills[m['targets'][0]]['fa']}): "
             f"{EVIDENCE_FA[m['ingredient_evidence']]}؛ شواهد قالب بازی: {EVIDENCE_FA[m['wrapper_evidence']]}",
             "  پلهٔ دشواری: " + " ← ".join(m["ladder"]),
             f"  نشانهٔ پیشرفت: {m['progress_signal']}"]
    lines += [f"  احتیاط: {c}" for c in m["cautions_fa"]]
    return "\n".join(lines)


class GameLabModule(BaseModule):
    name = ModuleName.GAME_LAB

    def __init__(self, catalog: GameCatalog | None = None, vision: VisionIdentifier | None = None):
        self.catalog = catalog or GameCatalog()
        self.prescriber = Prescriber(self.catalog)
        self.vision = vision

    async def prepare(self, req: ClinicRequest, anon_message: str, anon_payload: dict[str, Any],
                      persona: PersonaProfile) -> ModuleContext:
        ctx = ModuleContext(_INSTR)
        query = anon_payload.get("game") or anon_message
        if anon_payload.get("game_image_b64"):
            name = await self.vision.identify(anon_payload["game_image_b64"]) if self.vision else None
            if name:
                query = name
            else:
                ctx.flags.append("vision_unavailable")
        game = self.catalog.resolve(query)

        if game:                                                   # (1) neuro-cognitive dissection
            ctx.state["game"] = game
            ctx.blocks.append((f"کالبدشکافی شناختی بازی «{game.fa}»", self.catalog.breakdown_table(game)))
            ctx.blocks.append(("سطح شواهد و احتیاط‌های بازی", self.catalog.evidence_text(game)))
            ctx.blocks.append(("تغییرات درمانی پیشنهادی در کاتالوگ",
                               "\n".join(_mod_text(self.catalog, m) for m in game.modifications)))
            ctx.blocks.append(("محدودیت جمعیتی شواهد", self.catalog.population_caveat()))
        elif anon_payload.get("game"):
            ctx.flags.append("game_not_in_catalog")
            ctx.instructions += ("\nبازی در کاتالوگ نیست. یک تحلیل مقدماتی بده و صریحاً بنویس "
                                 "«تحلیل مقدماتی بدون پشتوانهٔ کاتالوگ است و نیاز به بازبینی کارشناس دارد».")

        skills = resolve_challenges(list(anon_payload.get("challenges", [])), self.catalog)
        if skills:                                                 # (2) prescription engine
            recs = self.prescriber.recommend(skills, req.child_age)
            ctx.state["recs"] = recs
            lines = [f"{i}. {r.game.fa} — امتیاز {r.score}؛ {r.rationale}؛ شواهد درگیری: "
                     f"{EVIDENCE_FA.get(r.game.evidence.get('construct_engagement'), '—')}؛ شواهد اثر تمرینی: "
                     f"{EVIDENCE_FA.get(r.game.evidence.get('training_transfer'), '—')}"
                     + (f"\n   تغییر پیشنهادی: {r.modification['title']} — {r.modification['how']} "
                        f"(جزء فعال: {r.modification['active_ingredient']}؛ "
                        + (f"شواهد جزء فعال: {EVIDENCE_FA[r.modification['ingredient_evidence']]})" if r.evidence_applies else
                           "شواهد جزء فعال مربوط به مهارت اصلیِ دیگری است و برای هدف این کودک اعتبار ندارد؛ برای هدف او فقط «نظر کارشناسی» است)")
                        if r.modification else "")
                     + "".join(f"\n   احتیاط: {c}" for c in r.game.cautions_fa)
                     for i, r in enumerate(recs, 1)]
            ctx.blocks.append(("نتیجهٔ موتور تجویز (رتبه‌بندی الگوریتمی)",
                               "مهارت‌های هدف: " + "، ".join(self.catalog.skills[s]["fa"] for s in skills) + "\n" + "\n".join(lines)))
        if not game and not skills:
            ctx.flags.append("game_lab_no_input")
            ctx.instructions += "\nنه نام بازی مشخص است نه چالش کودک؛ از کاربر بپرس کدام بازی را می‌خواهد تحلیل کند یا کودک چه چالشی دارد."
        return ctx
