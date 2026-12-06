import asyncio
import unittest

from clinic.bootstrap import build_pipeline
from clinic.config import Settings
from clinic.core.llm import MockLLM
from clinic.core.types import ClinicRequest, ModuleName, Role
from clinic.modules.persian_errors.content_factory import Lexicon
from tests.test_knowledge import FakeFetcher, REAL


def run(coro):
    return asyncio.run(coro)


def pipeline(reply):
    llm = MockLLM(reply)
    return build_pipeline(Settings(), llm=llm, fetcher=FakeFetcher()), llm


class PipelineTests(unittest.TestCase):
    def test_pii_never_reaches_llm_and_is_rehydrated(self):
        p, llm = pipeline("سلام [CHILD_1]، این یک پاسخ آزمایشی است.")
        req = ClinicRequest("پسرم علی دیکته می‌نویسد، شماره من ۰۹۱۲۱۲۳۴۵۶۷ است", module=ModuleName.ERROR_ANALYSIS,
                            child_names=["علی"], payload={"samples": [{"target": "صابون", "written": "سابون"}]})
        res = run(p.run(req))
        sent = "\n".join(s + u for s, u in llm.calls)
        self.assertNotIn("علی", sent)
        self.assertNotIn("09121234567", sent)
        self.assertIn("[CHILD_1]", sent)
        self.assertIn("سلام علی", res.answer)                    # rehydrated locally
        self.assertIn("pii_masked", res.flags)
        self.assertIn("| جایگزینی حروف هم‌آوا |", res.answer)    # exact table appended by code
        self.assertEqual(res.persona, Role.PARENT)

    def test_diagnosis_is_rewritten(self):
        p, _ = pipeline("بررسی شد. این کودک دیسلکسی دارد. تمرین روزانه کمک می‌کند.")
        res = run(p.run(ClinicRequest("املا", module=ModuleName.ERROR_ANALYSIS)))
        self.assertNotIn("دیسلکسی دارد", res.answer)
        self.assertIn("ارزیابی تخصصی لازم است", res.answer)
        self.assertTrue(any(f.startswith("diagnosis_rewritten") for f in res.flags))

    def test_content_repair_loop(self):
        words = Lexicon().select(group_ids=["s_group"], n=4)
        full = "داستان کامل: " + " ".join(f"**{w.word}**" for w in words)

        def reply(system, user):
            return full if "اصلاح" in user else "داستان ناقص بدون واژه‌ها"
        p, llm = pipeline(reply)
        req = ClinicRequest("داستان ماینکرفتی بساز", module=ModuleName.CONTENT,
                            payload={"interests": ["ماینکرفت"], "target_groups": ["s_group"], "n_words": 4})
        res = run(p.run(req))
        self.assertEqual(len(llm.calls), 2)
        self.assertIn("repaired", res.flags)
        self.assertFalse(any(f.startswith("validation_failed") for f in res.flags))

    def test_content_failure_is_flagged_not_hidden(self):
        p, llm = pipeline("داستان بدون واژه‌های هدف")
        req = ClinicRequest("داستان", module=ModuleName.CONTENT, payload={"target_groups": ["s_group"], "n_words": 4})
        res = run(p.run(req))
        self.assertEqual(len(llm.calls), 2)                       # one repair attempt only (bounded)
        self.assertTrue(any(f.startswith("validation_failed") for f in res.flags))

    def test_knowledge_blocks_fabricated_references(self):
        p, _ = pipeline(f"مداخلهٔ واج‌محور مؤثر است [S1]. همچنین DOI: 10.5555/made.up و PMID: 424242.")
        req = ClinicRequest("مداخله املا برای دیسلکسی", module=ModuleName.KNOWLEDGE, declared_role=Role.CLINICIAN,
                            role_verified=True)
        res = run(p.run(req))
        self.assertNotIn("made.up", res.answer)
        self.assertNotIn("424242", res.answer)
        self.assertIn("https://pubmed.ncbi.nlm.nih.gov/111/", res.answer)
        self.assertEqual(res.persona, Role.CLINICIAN)
        self.assertTrue(any(f.startswith("unverified_identifiers_removed") for f in res.flags))

    def test_unverified_clinician_is_downgraded(self):
        p, _ = pipeline("پاسخ")
        res = run(p.run(ClinicRequest("سلام", module=ModuleName.KNOWLEDGE, declared_role=Role.CLINICIAN)))
        self.assertEqual(res.persona, Role.LD_THERAPIST)
        self.assertIn("clinician_unverified", res.flags)

    def test_red_flag_prepends_crisis_text(self):
        p, _ = pipeline("پاسخ")
        res = run(p.run(ClinicRequest("پسرم می‌گوید می‌خواهم خودکشی کنم", module=ModuleName.KNOWLEDGE)))
        self.assertIn("red_flag:self_harm", res.flags)
        self.assertTrue(res.answer.startswith("نگران ایمنی"))
        self.assertIn("115", res.answer)

    def test_game_lab_end_to_end_and_intent_routing(self):
        p, llm = pipeline("تحلیل جنگا")
        res = run(p.run(ClinicRequest("بازی جنگا را برای کودک با ضعف حافظه کاری شنیداری تحلیل کن",
                                      child_age=7, payload={"challenges": ["حافظه کاری شنیداری"]})))
        self.assertEqual(res.module, ModuleName.GAME_LAB)                 # routed by intent
        user_prompt = llm.calls[0][1]
        self.assertIn("جنگای زنجیرهٔ واژه", user_prompt)                  # modification matching the challenge
        self.assertIn("نتیجهٔ موتور تجویز", user_prompt)


if __name__ == "__main__":
    unittest.main()
