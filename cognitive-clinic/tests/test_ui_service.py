import asyncio
import unittest

from clinic.config import Settings
from clinic.core.llm import MockLLM
from clinic.core.types import ClinicRequest, ModuleName, Role
from clinic.modules.knowledge.http import FetchResult
from clinic.modules.knowledge.retrievers import LocalCorpusRetriever, PubMedRetriever
from clinic.ui.service import (MAX_WORDS, ClinicService, LLMNotConfigured, OfflineFetcher, UIConfig, align_texts)
from clinic.bootstrap import build_pipeline
from tests.test_knowledge import REAL, FakeFetcher


class AlignTests(unittest.TestCase):
    def test_equal_counts_pair_in_order_and_keep_correct_words(self):
        r = align_texts("خواهر من صبح صابون آورد", "خاهر من سبح سابون اورد")
        self.assertEqual(len(r.pairs), 5)
        self.assertIn({"target": "من", "written": "من"}, r.pairs)       # correct words count towards the error rate
        self.assertEqual(r.notes, [])

    def test_punctuation_and_arabic_letters_are_ignored(self):
        r = align_texts("كتاب خوب است.", "کتاب خوب است")
        self.assertTrue(all(p["target"] == p["written"] for p in r.pairs))

    def test_unequal_counts_produce_notes_not_crashes(self):
        r = align_texts("می‌خواهم کتاب بخوانم", "میخواهم کتاب")
        self.assertTrue(r.notes)
        self.assertTrue(any("برابر نیست" in n for n in r.notes))

    def test_empty_and_truncation(self):
        self.assertEqual(align_texts("", "").pairs, [])
        big = " ".join(["کتاب"] * (MAX_WORDS + 50))
        self.assertTrue(align_texts(big, big).truncated)
        self.assertEqual(len(align_texts(big, big).pairs), MAX_WORDS)


def service(llm=None, fetcher=None, **cfg):
    return ClinicService(UIConfig(**cfg), llm=llm, fetcher=fetcher or FakeFetcher())


class ServiceTests(unittest.TestCase):
    def test_preview_never_calls_the_llm_and_shows_masked_prompt(self):
        llm = MockLLM("x")
        svc = service(llm)
        req = ClinicRequest("پسرم علی نگران‌کننده می‌نویسد 09121234567", module=ModuleName.ERROR_ANALYSIS,
                            declared_role=Role.PARENT, child_names=["علی"], payload={"samples": [{"target": "صبح", "written": "سبح"}]})
        prep = svc.preview(req)
        self.assertEqual(llm.calls, [])
        self.assertEqual(len(prep.vault), 2)
        joined = prep.prompt.system + prep.prompt.user
        self.assertNotIn("علی", joined)
        self.assertNotIn("09121234567", joined)
        self.assertEqual(prep.decision.profile.role, Role.PARENT)

    def test_narrate_requires_llm(self):
        off = ClinicService(UIConfig(live_network=False))
        self.assertFalse(off.llm_enabled)
        with self.assertRaises(LLMNotConfigured):
            off.narrate(ClinicRequest("x", module=ModuleName.KNOWLEDGE))
        llm = MockLLM("پاسخ")
        on = service(llm)
        self.assertTrue(on.llm_enabled)
        res = on.narrate(ClinicRequest("سلام", module=ModuleName.GAME_LAB, payload={"game": "جنگا"}))
        self.assertIn("پاسخ", res.answer)
        self.assertEqual(len(llm.calls), 1)

    def test_offline_mode_degrades_honestly(self):
        svc = ClinicService(UIConfig(live_network=False))
        self.assertTrue(svc.network_note)
        found = svc.search_evidence("مداخله املا برای دیسلکسی")
        self.assertTrue(found.queries)
        self.assertEqual((found.verified, found.rejected), ([], []))   # no network -> no evidence, never invented
        self.assertEqual(svc.check_identifiers("DOI 10.1000/182")[0]["ok"], False)

    def test_search_evidence_returns_accepted_and_rejected(self):
        svc = service()
        svc.knowledge.retrievers.append(LocalCorpusRetriever(items=[
            {"title": "Fake dyslexia paper", "url": "https://doi.org/10.9999/fake", "doi": "10.9999/fake", "summary": "dyslexia"}]))
        found = svc.search_evidence("مداخله املا برای دیسلکسی", "", [])
        self.assertEqual([e.pmid for e in found.verified], ["111"])
        self.assertEqual([e.title for e in found.rejected], ["Fake dyslexia paper"])
        self.assertIn("DOI", found.rejected[0].verification)

    def test_question_is_anonymised_before_search(self):
        calls = []
        class Spy(LocalCorpusRetriever):
            async def search(self, query, limit=5):
                calls.append(query)
                return []
        svc = service()
        svc.knowledge.retrievers = [Spy(items=[])]
        svc.search_evidence("علی دیسلکسی دارد؟ 09121234567", "", ["علی"])
        self.assertTrue(calls)
        self.assertNotIn("علی", calls[0])
        self.assertNotIn("09121234567", calls[0])

    def test_check_identifiers(self):
        rows = service().check_identifiers(f"طبق {REAL}. و 10.9999/invented و PMID: 999 و PMID 888")
        by_id = {r["id"]: r["ok"] for r in rows}
        self.assertTrue(by_id[REAL])
        self.assertFalse(by_id["10.9999/invented"])
        self.assertTrue(by_id["999"])
        self.assertFalse(by_id["888"])
        self.assertEqual(service().check_identifiers("بدون شناسه"), [])

    def test_prescribe_and_resolve(self):
        svc = service()
        skills = svc.resolve_skills(["ضعف حافظه کاری شنیداری"])
        self.assertEqual(skills, ["working_memory_auditory"])
        self.assertEqual(svc.prescribe(skills, 7)[0].game.id, "simon_says")


class FiveFetcher:
    """Five PubMed hits -> the semaphore is genuinely contended (3 of 5 must wait)."""
    async def get_json(self, url, params=None):
        ids = [str(i) for i in range(1, 6)]
        if "esearch" in url:
            return FetchResult(200, {"esearchresult": {"idlist": ids}})
        res = {"uids": ids}
        res.update({i: {"title": f"Study {i}.", "pubdate": "2021", "source": "J", "authors": [], "articleids": []} for i in ids})
        return FetchResult(200, {"result": res})

    async def get_text(self, url, params=None):
        await asyncio.sleep(0.01)
        return FetchResult(200, "abstract")


class EventLoopTests(unittest.TestCase):
    def test_retriever_survives_many_event_loops(self):
        """Streamlit calls asyncio.run() on every interaction; a loop-bound Semaphore stored on the retriever would crash."""
        r = PubMedRetriever(FiveFetcher())
        for _ in range(3):
            items = asyncio.run(r.search("q", 5))
            self.assertEqual(len(items), 5)
            self.assertTrue(all(e.snippet == "abstract" for e in items))


class PipelinePreviewTests(unittest.TestCase):
    def test_run_and_preview_agree_on_prompt(self):
        llm = MockLLM("ok")
        p = build_pipeline(Settings(), llm=llm, fetcher=FakeFetcher())
        req = ClinicRequest("املا", module=ModuleName.ERROR_ANALYSIS, payload={"samples": [{"target": "صبح", "written": "سبح"}]})
        prep = asyncio.run(p.preview(req))
        self.assertEqual(llm.calls, [])
        asyncio.run(p.run(req))
        self.assertEqual(llm.calls[0][0], prep.prompt.system)


if __name__ == "__main__":
    unittest.main()
