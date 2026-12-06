import unittest

from clinic.config import Settings
from clinic.core.persona import PersonaDetector
from clinic.core.safety.anonymizer import Anonymizer, PrivacyViolation
from clinic.core.safety.guardrails import DiagnosisGuard, detect_red_flags
from clinic.core.types import Role


class AnonymizerTests(unittest.TestCase):
    def setUp(self):
        self.a = Anonymizer()

    def test_masks_structured_identifiers_and_rehydrates(self):
        text = "کد ملی ۰۰۱۲۳۴۵۶۷۸ و موبایل ۰۹۱۲۱۲۳۴۵۶۷ و ایمیل a.b@mail.com، تولد 1392/05/12"
        out, vault = self.a.anonymize(text)
        for leaked in ("0012345678", "09121234567", "a.b@mail.com", "1392/05/12"):
            self.assertNotIn(leaked, out)
        self.assertIn("0012345678", vault.rehydrate(out))

    def test_known_names_and_triggers(self):
        out, vault = self.a.anonymize("علی در مدرسه «نوین» دیکته می‌نویسد. اسمش مهسا است.", ["علی"])
        self.assertNotIn("علی", out)
        self.assertNotIn("مهسا", out)
        self.assertNotIn("نوین", out)
        self.assertIn("علی", vault.rehydrate(out))

    def test_does_not_overmask_game_names(self):
        out, _ = self.a.anonymize("اسم بازی جنگا است و پسرم دیکته می‌نویسد")
        self.assertIn("جنگا", out)
        self.assertIn("دیکته", out)

    def test_egress_guard(self):
        with self.assertRaises(PrivacyViolation):
            self.a.assert_clean("تماس: 09121234567")
        with self.assertRaises(PrivacyViolation):
            self.a.assert_clean("علی خوب است", ["علی"])
        self.a.assert_clean("[CHILD_1] خوب است", ["علی"])


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.g = DiagnosisGuard()

    def test_rewrites_definitive_diagnosis(self):
        for bad in ("این کودک دیسلکسی دارد.", "فرزند شما دچار دیسگرافیا است.", "[CHILD_1] ADHD دارد.",
                    "او قطعاً دیسلکسی دارد؛ ارزیابی تخصصی لازم است."):
            r = self.g.apply(bad)
            self.assertEqual(r.rewritten, 1, bad)
            self.assertIn("ارزیابی تخصصی لازم است", r.text)

    def test_keeps_hedged_and_general_statements(self):
        for ok in ("الگوی خطای او سازگار با دیسلکسی است؛ ارزیابی تخصصی لازم است.",
                   "کودکان دچار دیسلکسی اغلب در رمزگشایی مشکل دارند.",
                   "تشخیص دیسلکسی نیازمند ارزیابی تخصصی است."):
            self.assertEqual(self.g.apply(ok).rewritten, 0, ok)

    def test_red_flags(self):
        self.assertIn("self_harm", detect_red_flags("می‌گوید می‌خواهم خودکشی کنم"))
        self.assertEqual(detect_red_flags("دیکته‌اش ضعیف است"), [])


class PersonaTests(unittest.TestCase):
    def setUp(self):
        self.d = PersonaDetector(Settings())

    def test_declared_clinician_requires_verification(self):
        ok = self.d.detect("x", Role.CLINICIAN, True)
        self.assertEqual(ok.profile.role, Role.CLINICIAN)
        down = self.d.detect("x", Role.CLINICIAN, False)
        self.assertEqual(down.profile.role, Role.LD_THERAPIST)
        self.assertIn("clinician_unverified", down.flags)

    def test_heuristics(self):
        self.assertEqual(self.d.detect("دانش‌آموز من در کلاس حواسش نیست", None, False).profile.role, Role.TEACHER)
        self.assertEqual(self.d.detect("پسرم دیکته می‌نویسد و من نگرانم", None, False).profile.role, Role.PARENT)
        self.assertEqual(self.d.detect("برای IEP و آگاهی واجی برنامه می‌خواهم", None, False).profile.role, Role.LD_THERAPIST)

    def test_heuristics_never_grant_clinician_and_default_is_parent(self):
        self.assertNotEqual(self.d.detect("DSM و نیمرخ شناختی و وکسلر", None, False).profile.role, Role.CLINICIAN)
        r = self.d.detect("سلام", None, False)
        self.assertEqual((r.profile.role, r.source), (Role.PARENT, "default"))


if __name__ == "__main__":
    unittest.main()
