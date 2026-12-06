import asyncio
import unittest

from clinic.config import Settings
from clinic.core.persona import PROFILES
from clinic.core.types import ClinicRequest, Role
from clinic.modules.knowledge.http import FetchResult
from clinic.modules.knowledge.module import KnowledgeModule, build_queries
from clinic.modules.knowledge.retrievers import LocalCorpusRetriever, PubMedRetriever
from clinic.modules.knowledge.verifier import CitationVerifier, scrub_unverified_identifiers

REAL = "10.1000/real.1"
PM_SEARCH = {"esearchresult": {"idlist": ["111", "222"]}}
PM_SUMMARY = {"result": {"uids": ["111", "222"],
    "111": {"title": "Spelling interventions in dyslexia.", "pubdate": "2020 Jan", "source": "J Test",
            "authors": [{"name": "Doe J"}], "articleids": [{"idtype": "doi", "value": REAL}]},
    "222": {"uid": "222", "error": "cannot get document summary"}}}


class FakeFetcher:
    """Maps URL substrings to canned responses; unknown -> 404. Records calls."""
    def __init__(self):
        self.calls = []

    async def get_json(self, url, params=None):
        self.calls.append(url)
        if "esearch" in url:
            return FetchResult(200, PM_SEARCH)
        if "esummary" in url:
            ids = (params or {}).get("id", "")
            if ids == "999":
                return FetchResult(200, {"result": {"uids": ["999"], "999": {"uid": "999", "title": "Real PMID title"}}})
            if ids == "888":
                return FetchResult(200, {"result": {"uids": ["888"], "888": {"error": "not found"}}})
            return FetchResult(200, PM_SUMMARY)
        if "crossref.org/works/10.1000/real.1" in url:
            return FetchResult(200, {"message": {"title": ["Spelling interventions in dyslexia"]}})
        if "crossref.org" in url:
            return FetchResult(404)
        if "doi.org/api/handles" in url:
            return FetchResult(404)
        return FetchResult(404)

    async def get_text(self, url, params=None):
        return FetchResult(200, "Spelling interventions in dyslexia.\nAbstract: structured phonics improved spelling.")


def run(coro):
    return asyncio.run(coro)


class VerifierTests(unittest.TestCase):
    def setUp(self):
        self.v = CitationVerifier(FakeFetcher())

    def test_doi(self):
        self.assertTrue(run(self.v.verify_doi(REAL, "Spelling interventions in dyslexia")).ok)
        self.assertFalse(run(self.v.verify_doi("10.9999/fake.doi")).ok)
        self.assertFalse(run(self.v.verify_doi(REAL, "A completely different title about cooking")).ok)
        self.assertFalse(run(self.v.verify_doi("not-a-doi")).ok)

    def test_pmid(self):
        self.assertTrue(run(self.v.verify_pmid("999", "Real PMID title")).ok)
        self.assertFalse(run(self.v.verify_pmid("888")).ok)
        self.assertFalse(run(self.v.verify_pmid("12ab")).ok)

    def test_scrub_removes_fabricated_identifiers_only(self):
        text = f"طبق {REAL} و PMID: 111 و همچنین 10.1234/invented.5 و PMID 424242 اثر دارد."
        out, removed = scrub_unverified_identifiers(text, {REAL}, {"111"})
        self.assertIn(REAL, out)
        self.assertIn("PMID: 111", out)
        self.assertNotIn("invented", out)
        self.assertNotIn("424242", out)
        self.assertEqual(removed, 2)


class RetrieverAndModuleTests(unittest.TestCase):
    def test_pubmed_retriever_skips_error_records_and_adds_abstract(self):
        items = run(PubMedRetriever(FakeFetcher()).search('"dyslexia"', 5))
        self.assertEqual([e.pmid for e in items], ["111"])
        self.assertEqual(items[0].doi, REAL)
        self.assertIn("structured phonics", items[0].snippet)

    def test_query_builder(self):
        qs = build_queries("مداخله املا برای دیسلکسی در کودکان فارسی‌زبان")
        self.assertTrue(qs[0].startswith('"dyslexia"'))
        self.assertEqual(build_queries("سلام"), [])

    def _module(self, local_items):
        f = FakeFetcher()
        return KnowledgeModule([PubMedRetriever(f), LocalCorpusRetriever(items=local_items)], CitationVerifier(f), Settings())

    def test_only_verified_evidence_survives(self):
        local = [
            {"title": "Fake dyslexia paper", "url": "https://doi.org/10.9999/fake", "doi": "10.9999/fake", "summary": "dyslexia dyslexia"},
            {"title": "Curated dyslexia overview", "url": "https://www.understood.org/en/articles/x", "summary": "dyslexia", "curated": True},
            {"title": "Evil dyslexia site", "url": "https://evil.example.com/a", "summary": "dyslexia", "curated": True},
        ]
        m = self._module(local)
        req = ClinicRequest("مداخله برای دیسلکسی", declared_role=Role.CLINICIAN)
        ctx = run(m.prepare(req, req.message, {}, PROFILES[Role.CLINICIAN]))
        titles = {e.title for e in ctx.state["evidence"].values()}
        self.assertIn("Spelling interventions in dyslexia", titles)
        self.assertIn("Curated dyslexia overview", titles)
        self.assertNotIn("Fake dyslexia paper", titles)       # DOI does not resolve
        self.assertNotIn("Evil dyslexia site", titles)        # domain not allow-listed

    def test_finalize_builds_clickable_references_and_strips_inventions(self):
        m = self._module([])
        req = ClinicRequest("دیسلکسی", declared_role=Role.CLINICIAN)
        ctx = run(m.prepare(req, req.message, {}, PROFILES[Role.CLINICIAN]))
        self.assertTrue(m.validate("متن بدون ارجاع", ctx))    # citations required but missing
        raw = "مداخله مؤثر است [S1]. نتیجه دیگر [S9]. DOI: 10.5555/made.up"
        out, cites = m.finalize(raw, ctx)
        self.assertNotIn("[S9]", out)
        self.assertNotIn("made.up", out)
        self.assertIn("https://pubmed.ncbi.nlm.nih.gov/111/", out)
        self.assertIn(f"https://doi.org/{REAL}", out)
        self.assertEqual([c.sid for c in cites], ["S1"])

    def test_no_evidence_flag(self):
        m = self._module([])
        req = ClinicRequest("سلام")
        ctx = run(m.prepare(req, req.message, {}, PROFILES[Role.PARENT]))
        self.assertIn("no_verified_evidence", ctx.flags)
        self.assertEqual(ctx.state["evidence"], {})


if __name__ == "__main__":
    unittest.main()
