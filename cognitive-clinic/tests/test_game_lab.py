import unittest

from clinic.modules.game_lab.catalog import GameCatalog
from clinic.modules.game_lab.prescriber import Prescriber, resolve_challenges


class GameLabTests(unittest.TestCase):
    def setUp(self):
        self.cat = GameCatalog()
        self.pres = Prescriber(self.cat)

    def test_resolve_names_persian_and_english_and_typos(self):
        self.assertEqual(self.cat.resolve("جنگا").id, "jenga")
        self.assertEqual(self.cat.resolve("Dobble").id, "dobble")
        self.assertEqual(self.cat.resolve("می‌خواهم بازی تانگرام را تحلیل کنی").id, "tangram")
        self.assertEqual(self.cat.resolve("استروب").id, "stroop")       # typo -> fuzzy match
        self.assertIsNone(self.cat.resolve("بازی ناشناخته xyz"))

    def test_breakdown_is_ranked(self):
        rows = self.cat.breakdown(self.cat.resolve("stroop"))
        self.assertEqual(rows[0][0], "response_inhibition")
        self.assertEqual([r[1] for r in rows], sorted((r[1] for r in rows), reverse=True))

    def test_challenge_aliases(self):
        self.assertEqual(resolve_challenges(["ضعف حافظه کاری شنیداری"], self.cat), ["working_memory_auditory"])
        self.assertEqual(resolve_challenges(["دیسکلکولیا"], self.cat), ["number_sense", "arithmetic_fluency"])
        self.assertEqual(resolve_challenges(["حافظه کاری"], self.cat), ["working_memory_auditory", "working_memory_visual"])
        self.assertEqual(resolve_challenges(["response_inhibition"], self.cat), ["response_inhibition"])

    def test_prescription_matches_challenge_and_age(self):
        recs = self.pres.recommend(["working_memory_auditory"], age=7)
        self.assertTrue(recs)
        top = recs[0]
        self.assertIn("working_memory_auditory", top.modification["targets"])
        self.assertNotIn("simon_says", [r.game.id for r in self.pres.recommend(["working_memory_auditory"], age=15, top_k=8)])
        single = self.pres.recommend(["number_sense"], age=8)
        self.assertEqual(single[0].game.id, "snakes_ladders")            # strongest linear-number-line match
        both = self.pres.recommend(["number_sense", "arithmetic_fluency"], age=8)
        self.assertEqual([r.game.id for r in both[:2]], ["dominoes", "snakes_ladders"])


if __name__ == "__main__":
    unittest.main()
