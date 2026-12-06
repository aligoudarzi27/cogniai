from __future__ import annotations

from typing import Any

from ...core.persona import PersonaProfile
from ...core.types import Citation, ClinicRequest, ModuleName
from ..base import BaseModule, ModuleContext
from .analyzer import ErrorAnalyzer, parse_pairs
from .content_factory import (Lexicon, build_instructions, target_groups_from_profile, verify_target_words)

_ANALYSIS_INSTRUCTIONS = (
    "تحلیل عددی خطاها پیش‌تر به‌صورت الگوریتمی انجام شده است. اعداد را تغییر نده و عدد جدید نساز؛ "
    "فقط تفسیر را با لحن و قالب نقش مخاطب بنویس. هیچ برچسب تشخیصی نده و فقط از عبارت «الگوی خطا سازگار با … است؛ "
    "ارزیابی تخصصی لازم است» استفاده کن. بر اساس الگوها ۲ تا ۳ هدف مداخله‌ای مشخص پیشنهاد بده."
)


class ErrorAnalysisModule(BaseModule):
    name = ModuleName.ERROR_ANALYSIS

    def __init__(self) -> None:
        self.analyzer = ErrorAnalyzer()

    async def prepare(self, req: ClinicRequest, anon_message: str, anon_payload: dict[str, Any],
                      persona: PersonaProfile) -> ModuleContext:
        samples = anon_payload.get("samples") or parse_pairs(anon_message)
        ctx = ModuleContext(_ANALYSIS_INSTRUCTIONS)
        if not samples:
            ctx.flags.append("no_samples")
            ctx.instructions += "\nنمونهٔ املایی ساختاریافته‌ای داده نشده؛ مؤدبانه بخواه جفت‌های «واژهٔ درست ← نوشتهٔ کودک» را بفرستند."
            return ctx
        profile = self.analyzer.analyze(samples, req.grade)
        ctx.state["profile"] = profile
        ctx.blocks.append(("نتیجهٔ تحلیل الگوریتمی خطا (معتبر؛ تغییر نده)", profile.to_prompt_text()))
        return ctx

    def finalize(self, answer: str, ctx: ModuleContext) -> tuple[str, list[Citation]]:
        profile = ctx.state.get("profile")
        if profile and profile.events:      # exact numbers are rendered by code, never by the LLM
            answer += "\n\n**جدول خطاها (محاسبه‌شده توسط سامانه)**\n\n" + profile.to_markdown_table()
        return answer, []


class ContentFactoryModule(BaseModule):
    name = ModuleName.CONTENT

    def __init__(self) -> None:
        self.analyzer, self.lexicon = ErrorAnalyzer(), Lexicon()

    async def prepare(self, req: ClinicRequest, anon_message: str, anon_payload: dict[str, Any],
                      persona: PersonaProfile) -> ModuleContext:
        interests = [str(x) for x in anon_payload.get("interests", [])]
        content_type = anon_payload.get("content_type", "story")
        groups, letters = list(anon_payload.get("target_groups", [])), None
        if not groups and anon_payload.get("samples"):
            profile = self.analyzer.analyze(anon_payload["samples"], req.grade)
            groups, letters = target_groups_from_profile(profile, self.lexicon)
        if not groups:
            groups = ["s_group"]
        words = self.lexicon.select(group_ids=groups, letters=letters, n=int(anon_payload.get("n_words", 8)), grade=req.grade)
        ctx = ModuleContext(build_instructions(content_type, interests, req.grade, req.child_age, words))
        ctx.state["words"] = words
        pairs = self.lexicon.pairs_for(groups, letters, req.grade)
        if pairs:
            ctx.blocks.append(("جفت‌های کمینهٔ واقعی (با معنی)", "\n".join(
                f"{pr['a']} ({pr['gloss'][pr['a']]}) ↔ {pr['b']} ({pr['gloss'][pr['b']]})" for pr in pairs)))
            ctx.instructions += ("\nدر صورت مناسب‌بودن، یک تمرین «کدام درست است؟» فقط با همین جفت‌های کمینه بساز؛ "
                                 "هیچ جفت تازه‌ای از خودت نساز و معنی‌ها را تغییر نده.")
        ctx.blocks.append(("واژه‌های هدف انتخاب‌شده از واژگان گزینش‌شده",
                           "، ".join(f"{w.word} ({w.letter})" for w in words)))
        return ctx

    def validate(self, answer: str, ctx: ModuleContext) -> list[str]:
        missing = verify_target_words(answer, ctx.state["words"])
        return [f"این واژه‌های هدف در متن نیامده‌اند: {'، '.join(missing)}"] if missing else []
