import json
import unittest

from clinic.config import DATA_DIR
from clinic.modules.game_lab.catalog import GameCatalog, derive_brain_regions
from clinic.modules.game_lab.prescriber import Prescriber
from scripts.validate_data import validate_games, validate_lexicon


class DataIntegrityTests(unittest.TestCase):
    def test_validators_report_no_errors(self):
        for fn in (validate_lexicon, validate_games):
            errors, _ = fn()
            self.assertEqual(errors, [], errors[:5])

    def test_lexicon_size_floor(self):
        lex = json.loads((DATA_DIR / "lexicon_fa.json").read_text(encoding="utf-8"))
        per_band = {b: 0 for b in ("g12", "g34", "g56")}
        for bands in lex["letter_banks"].values():
            for b, ws in bands.items():
                per_band[b] += len(ws)
        self.assertTrue(all(n >= 100 for n in per_band.values()), per_band)
        self.assertGreaterEqual(len(lex["minimal_pairs"]), 30)

    def test_required_games_present_with_modifications(self):
        cat = GameCatalog()
        ids = {g.id for g in cat.games}
        for need in ("jenga", "dobble", "tangram", "stroop", "hanoi", "kohs_blocks"):
            self.assertIn(need, ids)
        self.assertGreaterEqual(len(cat.games), 20)
        self.assertTrue(all(len(g.modifications) >= 1 and g.brain_regions for g in cat.games))

    def test_weakest_link_rule_for_brain_region_confidence(self):
        cat = GameCatalog()
        jenga, stroop = cat.resolve("جنگا"), cat.resolve("stroop")
        self.assertNotIn("strong", {r["evidence"] for r in jenga.brain_regions})     # task evidence is only limited/moderate
        self.assertIn("strong", {r["evidence"] for r in stroop.brain_regions})
        raw = json.loads((DATA_DIR / "games.json").read_text(encoding="utf-8"))
        g = next(x for x in raw["games"] if x["id"] == "stroop")
        self.assertEqual(derive_brain_regions(g, raw["skills"]), g["brain_regions"])

    def test_no_wrapper_evidence_above_limited_and_honest_treatment_policy(self):
        raw = json.loads((DATA_DIR / "games.json").read_text(encoding="utf-8"))
        levels = {m["wrapper_evidence"] for g in raw["games"] for m in g["modifications"]}
        self.assertTrue(levels <= {"limited", "expert_opinion", "not_studied"}, levels)
        self.assertIn("درمان اثبات‌شده", raw["meta"]["treatment_claim_policy_fa"])
        self.assertTrue(all(r["citation"] and "doi" not in r["citation"].lower() for r in raw["meta"]["key_references"]))

    def test_resolution_is_safe_against_common_words_and_names(self):
        cat = GameCatalog()
        self.assertEqual(cat.resolve("لی‌لی").id, "hopscotch")
        self.assertIsNone(cat.resolve("دخترم لیلی دیکته می‌نویسد"))            # a girl's name must not select a game
        self.assertIsNone(cat.resolve("کوه"))                                  # 'mountain' is not Kohs blocks
        self.assertIsNone(cat.resolve("ضعف حافظه کاری شنیداری"))              # a challenge is not a game name
        self.assertEqual(cat.resolve("بازی حافظه").id, "memory_cards")
        self.assertEqual(cat.resolve("می‌خواهم برج هانوی را تحلیل کنی").id, "hanoi")
        self.assertEqual(cat.resolve("منچ").id, "monchi")
        self.assertEqual(cat.resolve("مار و پله").id, "snakes_ladders")
        self.assertEqual(cat.resolve("اسم و فامیل").id, "esm_famil")
        self.assertEqual(cat.resolve("مکعب‌های کوه").id, "kohs_blocks")

    def test_ingredient_evidence_is_credited_only_for_its_primary_skill(self):
        pres = Prescriber(GameCatalog())
        recs = {r.game.id: r for r in pres.recommend(["response_inhibition"], age=5, top_k=20)}
        # simon_says_phon is 'strong' for phonological awareness, NOT for inhibition -> must not be credited
        self.assertEqual(recs["simon_says"].modification["id"], "simon_says_phon")
        self.assertFalse(recs["simon_says"].evidence_applies)
        self.assertTrue(recs["chess"].evidence_applies)                        # chess_stop's primary target IS inhibition
        pa = {r.game.id: r for r in pres.recommend(["phonological_awareness"], age=6, top_k=20)}
        self.assertTrue(pa["dobble"].evidence_applies)
        self.assertEqual(pa["dobble"].modification["ingredient_evidence"], "strong")


if __name__ == "__main__":
    unittest.main()
