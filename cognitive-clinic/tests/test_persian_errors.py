import unittest

from clinic.modules.persian_errors.analyzer import ErrorAnalyzer, ErrorCategory as C, parse_pairs
from clinic.modules.persian_errors.content_factory import Lexicon, target_groups_from_profile, verify_target_words


def cats(target, written):
    return [e.category for e in ErrorAnalyzer().analyze_word(target, written)]


class AnalyzerTests(unittest.TestCase):
    def test_classification(self):
        self.assertEqual(cats("صابون", "سابون"), [C.HOMOPHONE])
        self.assertEqual(cats("طوطی", "توتی"), [C.HOMOPHONE, C.HOMOPHONE])
        self.assertEqual(cats("جوجه", "چوچه"), [C.VISUAL, C.VISUAL])
        self.assertEqual(cats("خواهر", "خاهر"), [C.SILENT_VAU])
        self.assertEqual(cats("می‌خواهم", "میخواهم"), [C.SPACING_ZWNJ])
        self.assertEqual(cats("کتاب", "کتب"), [C.OMISSION])
        self.assertEqual(cats("مدرسه", "مدرسسه"), [C.INSERTION])
        self.assertEqual(cats("برف", "برف"), [])

    def test_arabic_letter_variants_are_not_errors(self):
        self.assertEqual(cats("کتاب", "كتاب"), [])     # Arabic kaf typed by keyboard

    def test_transposition(self):
        self.assertEqual(cats("برگ", "بگر"), [C.TRANSPOSITION])

    def test_profile_and_gating(self):
        a = ErrorAnalyzer()
        few = a.analyze([{"target": "صابون", "written": "سابون"}])
        self.assertFalse(few.sufficient_data)
        self.assertEqual(few.hypotheses, [])
        many = a.analyze([{"target": t, "written": w} for t, w in
                          [("صابون", "سابون"), ("صبح", "سبح"), ("صدا", "سدا"), ("طوطی", "توتی"), ("ثروت", "سروت"),
                           ("ثابت", "سابت"), ("صورت", "سورت"), ("خواب", "خاب"), ("سیب", "سیب"), ("کتاب", "کتاب"),
                           ("طلا", "تلا"), ("صندلی", "سندلی")]], grade=2)
        self.assertTrue(many.sufficient_data)
        self.assertEqual(many.counts.most_common(1)[0][0], C.HOMOPHONE)
        self.assertIn("ص", [t for t, _ in many.top_confusions(1)])
        self.assertIn("ارزیابی تخصصی لازم است", many.hypotheses[0])
        self.assertIn("پایه‌های اول تا سوم", many.to_prompt_text())
        self.assertIn("| جایگزینی حروف هم‌آوا |", many.to_markdown_table())

    def test_parse_pairs(self):
        self.assertEqual(parse_pairs("صابون -> سابون\nخواهر → خاهر"),
                         [{"target": "صابون", "written": "سابون"}, {"target": "خواهر", "written": "خاهر"}])


class ContentFactoryTests(unittest.TestCase):
    def test_word_selection_is_balanced_and_profile_driven(self):
        lex = Lexicon()
        words = lex.select(group_ids=["s_group"], n=6)
        self.assertEqual({w.letter for w in words}, {"س", "ص", "ث"})
        prof = ErrorAnalyzer().analyze([{"target": "طوطی", "written": "توتی"}, {"target": "طلا", "written": "تلا"}])
        groups, letters = target_groups_from_profile(prof, lex)
        self.assertIn("t_group", groups)
        self.assertTrue(set(letters) >= {"ط", "ت"})

    def test_verification_finds_missing_words(self):
        words = Lexicon().select(group_ids=["t_group"], n=4)
        story = "**" + words[0].word + "** و " + words[1].word
        self.assertEqual(len(verify_target_words(story, words)), 2)


if __name__ == "__main__":
    unittest.main()


class EnrichedLexiconTests(unittest.TestCase):
    def setUp(self):
        self.a, self.lex = ErrorAnalyzer(), Lexicon()

    def test_new_categories_and_family_split(self):
        self.assertEqual(cats("آرام", "ارام"), [C.ORTHOGRAPHIC_RULE])
        self.assertEqual(cats("آب", "اب"), [C.ORTHOGRAPHIC_RULE])
        self.assertEqual(cats("غریب", "قریب"), [C.HOMOPHONE])
        self.assertEqual(cats("جای", "چای"), [C.VISUAL])            # ج/چ are shape-confusable, not homophones
        self.assertEqual(cats("شیر", "سیر"), [C.VISUAL])
        self.assertEqual(cats("عمو", "امو"), [C.HOMOPHONE])

    def test_event_weights_and_weighted_load(self):
        ev = self.a.analyze_word("صابون", "سابون")[0]
        self.assertAlmostEqual(ev.weight, 0.40)                        # s_group weight
        self.assertAlmostEqual(self.a.analyze_word("کتاب", "کتب")[0].weight, 0.80)   # omission category weight
        prof = self.a.analyze([{"target": "صابون", "written": "سابون"}, {"target": "کتاب", "written": "کتب"}])
        self.assertAlmostEqual(prof.weighted_load, 0.60)
        self.assertIn("نه شدت بالینی", prof.to_prompt_text())          # never presented as severity

    def test_review_notes_use_group_grade_prior(self):
        pairs = [("صابون", "سابون"), ("صبح", "سبح"), ("صدا", "سدا"), ("صورت", "سورت"), ("صبر", "سبر"),
                 ("صندلی", "سندلی"), ("صنعت", "سنعت"), ("صلح", "سلح"), ("صدف", "سدف"), ("صحبت", "سحبت")]
        samples = [{"target": t, "written": w} for t, w in pairs]
        late = self.a.analyze(samples, grade=6)
        self.assertTrue(any("پایهٔ 6" in n and "ص" in n for n in late.review_notes()))
        self.assertEqual(self.a.analyze(samples, grade=3).review_notes(), [])

    def test_grade_bands(self):
        self.assertEqual(Lexicon.bands_for(2), ("g12", "g34", "g56"))
        self.assertEqual(Lexicon.bands_for(4), ("g34", "g12", "g56"))
        self.assertEqual(Lexicon.bands_for(6), ("g56", "g34", "g12"))
        self.assertEqual(Lexicon.bands_for(None), ("g12", "g34", "g56"))
        early = self.lex.select(group_ids=["s_group"], n=6, grade=2)
        self.assertTrue(all(w.band == "g12" for w in early))
        late = self.lex.select(group_ids=["s_group"], n=6, grade=6)
        self.assertTrue(all(w.band == "g56" for w in late))

    def test_pattern_banks_and_exact_zwnj_verification(self):
        words = self.lex.select(group_ids=["zwnj"], n=3, grade=4)
        self.assertTrue(all("\u200c" in w.word for w in words))
        good = " ".join(w.word for w in words)
        self.assertEqual(verify_target_words(good, words), [])
        bad = good.replace("\u200c", "")                                # half-space dropped -> must be caught
        self.assertEqual(len(verify_target_words(bad, words)), 3)
        vau = self.lex.select(group_ids=["silent_vau"], n=3, grade=1)
        self.assertTrue(all("خوا" in w.word for w in vau))

    def test_minimal_pairs_for_selected_groups(self):
        pairs = self.lex.pairs_for(["s_group"], ["ص", "س"], grade=2)
        self.assertIn(("سد", "صد"), [(p["a"], p["b"]) for p in pairs])
        self.assertTrue(all(set(p["letters"]) <= {"ص", "س"} for p in pairs))
        self.assertTrue(self.lex.pairs_for(["silent_vau"], None, 4))
