import unittest

from clinic.modules.game_lab.catalog import GameCatalog
from clinic.modules.game_lab.prescriber import Prescriber
from clinic.modules.knowledge.models import Evidence
from clinic.modules.persian_errors.analyzer import ErrorAnalyzer
from clinic.core.persona import PROFILES
from clinic.core.types import Role
from clinic.ui import render as R

EVIL = "<script>alert(1)</script><img src=x onerror=alert(2)>"


class EscapingTests(unittest.TestCase):
    def test_primitives_escape_everything_dynamic(self):
        for out in (R.chip(EVIL), R.callout(EVIL), R.card(EVIL, EVIL), R.pre(EVIL), R.table([EVIL], [[EVIL]]),
                    R.kv(EVIL, EVIL), R.facts([(EVIL, EVIL)]), R.hero(EVIL, EVIL), R.banner(EVIL)):
            self.assertNotIn("<script", out)
            self.assertNotIn("<img", out)
            self.assertIn("&lt;", out)

    def test_raw_is_the_only_bypass(self):
        self.assertIn("<b>x</b>", R.table(["h"], [[R.Raw("<b>x</b>")]]))
        self.assertNotIn("<b>", R.table(["h"], [["<b>x</b>"]]))

    def test_error_events_table_escapes_child_input(self):
        prof = ErrorAnalyzer().analyze([{"target": "ب" + EVIL, "written": "پ" + EVIL}])
        html = R.events_table(prof)
        self.assertNotIn("<img", html)
        self.assertNotIn("<script", html)

    def test_evidence_card_untrusted_titles_and_links(self):
        ok = Evidence("pubmed", EVIL, "https://pubmed.ncbi.nlm.nih.gov/1/", year="2020", authors=[EVIL], journal=EVIL,
                      doi="10.1000/x\"><script>", pmid="1", sid="S1", verification=EVIL)
        html = R.evidence_card(ok, True)
        self.assertNotIn("<script", html)
        self.assertNotIn("<img", html)
        self.assertIn('href="https://pubmed.ncbi.nlm.nih.gov/1/"', html)
        bad_url = Evidence("local", "t", "javascript:alert(1)", curated=True)
        self.assertNotIn("<a ", R.evidence_card(bad_url, True))        # non-allow-listed URL is never linked
        rejected = Evidence("local", "t", "https://pubmed.ncbi.nlm.nih.gov/1/")
        self.assertNotIn("<a ", R.evidence_card(rejected, False))      # rejected items are never clickable


class MarkdownSafetyTests(unittest.TestCase):
    """Markdown turns indented or blank-line-separated HTML into code blocks, so non-pre output must be single-line."""
    def setUp(self):
        self.cat = GameCatalog()
        self.prof = ErrorAnalyzer().analyze([{"target": "صابون", "written": "سابون"}, {"target": "کتاب", "written": "کتب"},
                                             {"target": "خواب", "written": "خاب"}], grade=6)
        self.game = self.cat.resolve("جنگا")

    def test_single_line_outputs(self):
        recs = Prescriber(self.cat).recommend(["response_inhibition"], age=5, top_k=4)
        outs = [R.category_table(self.prof), R.family_table(self.prof), R.confusion_chips(self.prof), R.events_table(self.prof),
                R.persona_card(PROFILES[Role.PARENT], True), R.game_facts(self.game), R.game_evidence(self.game),
                R.skills_bars(self.game, self.cat), R.regions_table(self.game, self.cat),
                R.modification_card(self.cat, self.game.modifications[0]), R.recommendation_table(recs, self.cat),
                R.references_list(self.cat, ["miyake2000"]), R.response_meta("والدین", "default", ["pii_masked"]),
                R.identifier_table([{"kind": "DOI", "id": "10.1/x", "ok": False, "note": "n"}])]
        for html in outs:
            self.assertNotIn("\n", html)

    def test_game_views_content(self):
        self.assertIn("cc-bar", R.skills_bars(self.game, self.cat))
        reg = R.regions_table(self.game, self.cat)
        self.assertIn('<bdi dir="ltr">', reg)                          # Latin region names stay LTR inside RTL text
        card = R.modification_card(self.cat, self.game.modifications[0])
        self.assertIn("پلهٔ دشواری", card)
        self.assertIn("cc-step", card)
        self.assertIn("شواهد جزء فعال", card)

    def test_recommendation_table_does_not_credit_foreign_evidence(self):
        recs = {r.game.id: r for r in Prescriber(self.cat).recommend(["response_inhibition"], age=5, top_k=20)}
        html = R.recommendation_table([recs["simon_says"]], self.cat)
        self.assertIn("شواهد جزء فعال برای مهارت دیگری است", html)

    def test_badge_and_bar(self):
        self.assertIn("lv-strong", R.badge("strong"))
        self.assertIn("قوی", R.badge("strong"))
        self.assertIn("lv-na", R.badge(None))
        self.assertIn("width:100%", R.bar(7))
        self.assertIn("width:0%", R.bar(-1))


if __name__ == "__main__":
    unittest.main()
