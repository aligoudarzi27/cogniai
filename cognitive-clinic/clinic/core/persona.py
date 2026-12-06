"""Multi-Persona Engine: decides WHO is asking, then fixes tone / depth / output format."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..config import Settings
from .textutil import compact
from .types import Role


@dataclass(frozen=True)
class PersonaProfile:
    role: Role
    label_fa: str
    instruction: str          # injected into the system prompt
    citations: str            # "required" | "optional"
    max_words: int


PROFILES: dict[Role, PersonaProfile] = {
    Role.CLINICIAN: PersonaProfile(
        Role.CLINICIAN, "متخصص بالینی",
        "مخاطب: متخصص بالینی (روان‌شناس/عصب‌روان‌شناس/روان‌پزشک کودک). لحن: دقیق، علمی و بی‌پیرایه.\n"
        "از اصطلاحات تخصصی استفاده کن: کارکردهای اجرایی، بازداری پاسخ، حافظه کاری، انعطاف‌پذیری شناختی، "
        "سرعت پردازش، نیمرخ شناختی. در صورت ارتباط به طبقه‌بندی «اختلال یادگیری ویژه» در DSM-5-TR و "
        "«اختلال رشدی یادگیری» در ICD-11 اشاره کن؛ فقط نام طبقه‌بندی، نه بازنویسی یا نقل متن معیارها.\n"
        "ساختار پاسخ: ۱) خلاصهٔ مشاهدات ۲) تحلیل کارکردهای اجرایی و نیمرخ شناختی "
        "۳) فرضیه‌های افتراقی (فقط با عبارت‌های احتمالی) ۴) ابزارهای ارزیابی پیشنهادی ۵) محدودیت‌ها ۶) منابع.",
        citations="required", max_words=700),
    Role.LD_THERAPIST: PersonaProfile(
        Role.LD_THERAPIST, "درمانگر اختلالات یادگیری",
        "مخاطب: درمانگر اختلالات یادگیری. تمرکز: تحلیل خطاهای املا، خواندن و ریاضی و طراحی برنامهٔ مداخله.\n"
        "اصطلاحات کاربردی مجازند (آگاهی واجی، نگاشت واج–نویسه، رمزگشایی). "
        "ساختار: ۱) تحلیل الگوی خطا ۲) اهداف بلندمدت و کوتاه‌مدت قابل‌اندازه‌گیری برای IEP "
        "۳) راهبردهای مداخله و تمرین‌های جلسه ۴) شاخص پایش پیشرفت و زمان بازبینی.",
        citations="required", max_words=600),
    Role.TEACHER: PersonaProfile(
        Role.TEACHER, "معلم مدرسه",
        "مخاطب: معلم کلاس. پاسخ کوتاه، عملی و اجرایی در کلاس واقعی؛ بدون اصطلاحات تخصصی و بدون برچسب‌زنی.\n"
        "قالب: یک چک‌لیست ۵ تا ۱۰ موردی که در ۵ تا ۱۰ دقیقه قابل اجراست "
        "(تعدیل جایگاه نشستن، زمان اضافه، خرد کردن تکلیف، بازخورد خصوصی، مدیریت کلاس). "
        "در پایان در صورت تداوم نگرانی، ارجاع به مشاور مدرسه را پیشنهاد کن.",
        citations="optional", max_words=250),
    Role.PARENT: PersonaProfile(
        Role.PARENT, "والدین",
        "مخاطب: والدین. لحن: گرم، همدلانه و صمیمی؛ بدون اصطلاحات پیچیده (در صورت نیاز ساده توضیح بده).\n"
        "قالب: یک جملهٔ همدلی؛ ۲ تا ۴ پیشنهاد ساده؛ حداقل یک بازی خانگی بدون کاغذ با وسایل خانه یا بازی کلامی؛ "
        "و در صورت مناسب بودن یک پیام آمادهٔ کوتاه برای ارسال به معلم یا مدرسه. "
        "والدین را نترسان و سرزنش نکن و به‌صراحت بگو این راهنمایی جایگزین ارزیابی متخصص نیست.",
        citations="optional", max_words=350),
}

_CUES: dict[Role, tuple[str, ...]] = {
    Role.CLINICIAN: ("dsm", "icd", "کارکردهایاجرایی", "نیمرخشناختی", "وکسلر", "wisc", "عصبروانشناختی",
                     "تشخیصافتراقی", "همبودی", "بالینی", "نوروسایکولوژی"),
    Role.LD_THERAPIST: ("iep", "برنامهآموزشیفردی", "برنامهمداخله", "آگاهیواجی", "تحلیلخطا",
                        "جلسهدرمان", "دیکتهاش", "خطاهایاملایی", "رمزگشایی"),
    Role.TEACHER: ("دانشآموزمندر", "کلاسمن", "مدیریتکلاس", "تدریس", "تخته", "نیمکت", "معلمهستم", "درکلاس"),
    Role.PARENT: ("فرزندم", "پسرم", "دخترم", "بچهام", "مامانم", "نگرانم", "خونه", "درخانه", "مدرسهاش"),
}


@dataclass(frozen=True)
class PersonaDecision:
    profile: PersonaProfile
    source: str                 # declared | declared_downgraded | heuristic | default
    flags: tuple[str, ...] = ()


class PersonaDetector:
    """Priority: verified/declared role  >  keyword heuristic  >  safest default (PARENT, plain language)."""

    def __init__(self, settings: Settings):
        self._fallback = Role(settings.unverified_clinician_fallback)

    def detect(self, text: str, declared: Optional[Role], verified: bool) -> PersonaDecision:
        if declared is not None:
            if declared is Role.CLINICIAN and not verified:
                # Credentials are verified server-side, never trusted from free text or client flags.
                return PersonaDecision(PROFILES[self._fallback], "declared_downgraded", ("clinician_unverified",))
            return PersonaDecision(PROFILES[declared], "declared")

        c = compact(text)
        scores = {r: sum(cue in c for cue in cues) for r, cues in _CUES.items()}
        best = max(scores, key=scores.get)
        ranked = sorted(scores.values(), reverse=True)
        # Heuristics may never select CLINICIAN (needs verification) and need a clear margin.
        if best is not Role.CLINICIAN and ranked[0] >= 1 and ranked[0] > ranked[1]:
            return PersonaDecision(PROFILES[best], "heuristic")
        return PersonaDecision(PROFILES[Role.PARENT], "default")
