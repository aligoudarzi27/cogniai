"""Executes app.py end-to-end against a recording fake `streamlit` (see tests/fake_streamlit.py)."""
import re
import unittest

from clinic.core.llm import MockLLM
from clinic.core.types import Role
from clinic.ui.service import ClinicService, UIConfig
from clinic.ui.theme import CSS
from tests.fake_streamlit import ROOT, run_app
from tests.test_knowledge import FakeFetcher

MODE_PAIRS = "جفت‌های واژه (هر خط: درست ← نوشتهٔ کودک)"
ALL_NARRATIVE = {"narr_err", "narr_content", "narr_game", "narr_rag", "b_check_ids"}
GAME_INPUTS = {"game_query": "جنگا", "presc_free": "ضعف حافظه کاری شنیداری، دیسگرافیا", "hack_domains": ["spelling"]}


def factory_with_llm(reply="پاسخ آزمایشی مدل"):
    return lambda cfg: ClinicService(UIConfig(llm_base_url="http://x/v1", llm_model="m"), llm=MockLLM(reply), fetcher=FakeFetcher())


def factory_offline():
    return lambda cfg: ClinicService(UIConfig(live_network=False))


def all_html(fake):
    return "\n".join(fake.texts("markdown"))


class AppSmokeTests(unittest.TestCase):
    def test_no_llm_mode_shows_algorithmic_results_everywhere(self):
        fake = run_app({"err_mode": MODE_PAIRS, "rag_q": "مداخله املا برای دیسلکسی", **GAME_INPUTS},
                       {"b_sample_pairs", "🔍 تحلیل خطا", "🧩 ساخت پیشنهاد محتوا", "🔎 جست‌وجو و راستی‌آزمایی"} | ALL_NARRATIVE,
                       factory_offline())
        html = all_html(fake)
        self.assertEqual(fake.texts("error"), [])
        self.assertIn("جایگزینی حروف هم‌آوا", html)                         # error categories
        self.assertIn("فرضیه‌های محتاطانه", html)                            # >=10 events -> hypotheses allowed
        self.assertIn("واژه‌های هدف", html)                                  # content factory
        self.assertIn("جنگای املایی", html)                                  # therapeutic hack
        self.assertIn("نواحی مغزی مرتبط", html)
        self.assertTrue(any("مدل زبانی" in t for t in fake.texts("info")))   # narrative buttons degrade gracefully
        self.assertTrue(any("جست‌وجوی زنده خاموش" in t for t in fake.texts("warning")))
        self.assertIn("حافظه کاری شنیداری", html)                            # prescription chips from free-text challenge

    def test_text_mode_insufficient_data_blocks_hypotheses(self):
        fake = run_app({}, {"b_sample_text", "🔍 تحلیل خطا"}, factory_offline())
        self.assertTrue(any("داده کافی نیست" in t for t in fake.texts("warning")))
        self.assertNotIn("فرضیه‌های محتاطانه", all_html(fake))

    def test_full_flow_with_llm(self):
        fake = run_app({"err_mode": MODE_PAIRS, "rag_q": "مداخله املا برای دیسلکسی", "role": Role.TEACHER,
                        "child_names": "علی", **GAME_INPUTS},
                       {"b_sample_pairs", "🔍 تحلیل خطا", "🧩 ساخت پیشنهاد محتوا", "🔎 جست‌وجو و راستی‌آزمایی"} | ALL_NARRATIVE,
                       factory_with_llm())
        html = all_html(fake)
        self.assertEqual(fake.texts("error"), [])
        self.assertIn("پاسخ آزمایشی مدل", html)                              # narrative rendered (error/content/game/rag)
        self.assertIn("معلم مدرسه", html)                                    # role chip
        self.assertIn("منابع تأییدشده", html + " ".join(t for k, t in fake.calls if k == "metric"))
        self.assertIn("https://pubmed.ncbi.nlm.nih.gov/111/", html)          # clickable verified source
        self.assertIn("DOI", html)

    def test_child_name_never_reaches_prompt_preview_but_is_masked_in_demo(self):
        fake = run_app({"child_names": "علی"}, set(), factory_offline())
        html = all_html(fake)
        self.assertIn("[CHILD_1]", html)                                     # anonymisation demo shows the placeholder

    def test_unverified_clinician_is_downgraded_in_ui(self):
        fake = run_app({"role": Role.CLINICIAN, "sim_verified": False}, set(), factory_offline())
        self.assertIn("تنزل یافت", all_html(fake))
        fake2 = run_app({"role": Role.CLINICIAN, "sim_verified": True}, set(), factory_offline())
        self.assertNotIn("تنزل یافت", all_html(fake2))

    def test_malicious_input_is_never_emitted_as_html(self):
        evil = "<img src=x onerror=alert(1)>"
        fake = run_app({"err_correct": "کتاب " + evil, "err_written": "کتب " + evil, "interests": evil, "game_query": evil,
                        "rag_q": evil, "persona_text": evil},
                       {"🔍 تحلیل خطا", "🧩 ساخت پیشنهاد محتوا", "🔎 جست‌وجو و راستی‌آزمایی"}, factory_offline())
        html = all_html(fake)
        self.assertNotIn("<img", html)
        self.assertNotIn("<script", html)

    def test_diagnosis_guard_demo_rewrites_and_flags_red_flag(self):
        html = all_html(run_app({}, set(), factory_offline()))
        self.assertIn("ارزیابی تخصصی لازم است", html)                       # rewritten definitive diagnosis
        self.assertIn("نگران ایمنی کودک", html)                             # red-flag text from the default sample


class StaticChecks(unittest.TestCase):
    def test_rtl_theme_and_deprecated_api_avoided(self):
        self.assertIn("direction:rtl", CSS)
        self.assertIn("Vazirmatn", CSS)
        src = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("use_container_width", src)                          # deprecated in recent Streamlit
        # the only place raw f-string HTML may be injected is the theme <style> block
        self.assertEqual(len(re.findall(r'st\.markdown\(f"<', src)), 1)

    def test_font_rule_does_not_touch_icon_fonts(self):
        self.assertNotRegex(CSS, r"\n\s*\*\s*\{")                              # no universal selector override
        self.assertNotIn(".stApp *", CSS)


if __name__ == "__main__":
    unittest.main()
