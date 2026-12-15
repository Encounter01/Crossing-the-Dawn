"""内部状态和行为策略的单元测试（不需要模型）。"""
import unittest

from dawn.state import (APOLOGY_WORDS, BOUNDARY_TEMPLATES, GUARDED_TEMPLATES, Appraisal,
                        EmotionState, choose_policy)

HOSTILE = Appraisal(valence=-0.8, arousal=0.7, novelty=0.1, hostility=0.9, importance=0.5)
KIND = Appraisal(valence=0.6, arousal=0.4, novelty=0.3, hostility=0.0, importance=0.3)


class AppraisalParseTest(unittest.TestCase):
    """评估结果的解析。"""

    def test_parses_json_inside_text(self):
        ap = Appraisal.parse('好的 {"valence":0.4,"hostility":0.1}')
        self.assertAlmostEqual(ap.valence, 0.4)
        self.assertAlmostEqual(ap.hostility, 0.1)

    def test_missing_fields_use_defaults(self):
        self.assertEqual(Appraisal.parse('{"valence":0.4}').importance, Appraisal().importance)

    def test_tolerates_missing_quote_seen_in_real_model_output(self):
        ap = Appraisal.parse('{"valence":0.5,"arousal:0.2,"novelty":0.4,"hostility":0,"importance":0.3}')
        self.assertAlmostEqual(ap.valence, 0.5)
        self.assertAlmostEqual(ap.arousal, 0.2)
        self.assertAlmostEqual(ap.novelty, 0.4)
        self.assertAlmostEqual(ap.importance, 0.3)

    def test_garbage_gives_neutral(self):
        self.assertEqual(Appraisal.parse("没有 JSON"), Appraisal())
        self.assertEqual(Appraisal.parse("{坏的}"), Appraisal())

    def test_values_are_clipped(self):
        ap = Appraisal.parse('{"valence":5,"hostility":-3,"arousal":"x"}')
        self.assertEqual(ap.valence, 1.0)
        self.assertEqual(ap.hostility, 0.0)
        self.assertEqual(ap.arousal, Appraisal().arousal)


class EmotionStateTest(unittest.TestCase):
    """状态更新规律。"""

    def test_initial_state_is_neutral_policy(self):
        self.assertEqual(choose_policy(EmotionState()).mode, "neutral")

    def test_hostility_raises_frustration_and_sets_boundary(self):
        st = EmotionState()
        for _ in range(3):
            st.update(HOSTILE)
        self.assertGreater(st.frustration, 0.55)
        self.assertEqual(choose_policy(st).mode, "set_boundary")

    def test_kindness_leads_to_warm(self):
        st = EmotionState()
        for _ in range(5):
            st.update(KIND)
        self.assertEqual(choose_policy(st).mode, "warm")

    def test_frustration_falls_slower_than_it_rises(self):
        rise = EmotionState()
        rise.update(HOSTILE)
        up = rise.frustration - 0.0
        down_state = EmotionState(frustration=up)
        down_state.update(KIND)
        down = up - down_state.frustration
        self.assertLess(down, up)

    def test_recovers_after_kindness(self):
        st = EmotionState()
        for _ in range(3):
            st.update(HOSTILE)
        for _ in range(8):
            st.update(KIND)
        self.assertLess(st.frustration, 0.25)
        self.assertNotEqual(choose_policy(st).mode, "set_boundary")

    def test_state_stays_in_range(self):
        st = EmotionState()
        for _ in range(50):
            st.update(HOSTILE)
        self.assertGreaterEqual(st.valence, -1.0)
        self.assertLessEqual(st.frustration, 1.0)
        self.assertGreaterEqual(st.trust, 0.0)

    def test_decay_to_baseline_without_strong_input(self):
        st = EmotionState(arousal=1.0)
        for _ in range(60):
            st.update(Appraisal(valence=0.1, arousal=0.3, novelty=0.4, hostility=0, importance=0.0))
        self.assertLess(st.arousal, 0.5)

    def test_describe_mentions_offense_when_frustrated(self):
        st = EmotionState()
        for _ in range(3):
            st.update(HOSTILE)
        self.assertIn("冒犯", st.describe())

    def test_set_boundary_uses_whole_reply_templates_without_apology(self):
        st = EmotionState()
        for _ in range(3):
            st.update(HOSTILE)
        p = choose_policy(st)
        self.assertEqual(p.mode, "set_boundary")
        self.assertTrue(p.templates)
        for t in p.templates:
            for w in APOLOGY_WORDS:
                self.assertNotIn(w, t)

    def test_withdrawn_from_sadness_is_not_templated(self):
        """对方说悲伤的话让心情低落时，不能回“这样说话让我不舒服”，所以不带受挫就不用模板。"""
        st = EmotionState()
        for _ in range(3):
            st.update(Appraisal(valence=-0.7, arousal=0.5, novelty=0.2, hostility=0.0, importance=0.4))
        p = choose_policy(st)
        self.assertEqual(p.mode, "withdrawn")
        self.assertEqual(p.templates, ())
        self.assertEqual(p.prefix, "")
        self.assertEqual(p.banned, ())
        self.assertLess(st.frustration, 0.25)

    def test_withdrawn_with_some_frustration_is_templated(self):
        st = EmotionState(valence=-0.5, frustration=0.4, trust=0.4)
        p = choose_policy(st)
        self.assertEqual(p.mode, "withdrawn")
        self.assertTrue(p.templates)
        self.assertNotEqual(set(p.templates), set(BOUNDARY_TEMPLATES))
        for t in p.templates:
            for w in APOLOGY_WORDS:
                self.assertNotIn(w, t)

    def test_first_insult_is_templated_when_this_turn_is_hostile(self):
        """评测里第一次被骂时的典型状态：受挫刚过 0.25，心情和信任还没跌过阈值。"""
        st = EmotionState(valence=-0.13, frustration=0.3, trust=0.38)
        self.assertEqual(choose_policy(st).mode, "neutral")
        p = choose_policy(st, Appraisal(valence=-0.8, hostility=0.9))
        self.assertEqual(p.mode, "withdrawn")
        self.assertEqual(p.templates, GUARDED_TEMPLATES)

    def test_hostile_turn_alone_is_not_enough_without_frustration(self):
        """反应要经过内部状态：受挫没上来时，单看这句话有敌意不套模板。"""
        st = EmotionState(valence=0.1, frustration=0.1, trust=0.5)
        self.assertEqual(choose_policy(st, Appraisal(hostility=0.9)).templates, ())

    def test_mild_turn_after_insults_is_not_templated(self):
        """对方缓和下来（敌意低）时，不因为这一轮而套模板。"""
        st = EmotionState(valence=-0.1, frustration=0.43, trust=0.4)
        self.assertEqual(choose_policy(st, Appraisal(valence=0.3, hostility=0.2)).mode, "neutral")

    def test_neutral_and_warm_are_generated_by_the_model(self):
        warm = EmotionState()
        for _ in range(5):
            warm.update(KIND)
        for st in (EmotionState(), warm):
            p = choose_policy(st)
            self.assertEqual((p.templates, p.prefix, p.banned), ((), "", ()))

    def test_policy_changes_generation_parameters(self):
        calm = choose_policy(EmotionState())
        angry = EmotionState()
        for _ in range(3):
            angry.update(HOSTILE)
        angry_policy = choose_policy(angry)
        self.assertLess(angry_policy.max_new_tokens, calm.max_new_tokens)
        self.assertTrue(angry_policy.directive)


if __name__ == "__main__":
    unittest.main()
