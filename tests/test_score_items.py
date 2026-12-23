"""eval/score_items.py 的测试：答案解析、关键词判断和统计。"""
import unittest

from eval.score_items import keyword_labels, parse_answers, score


class ParseTest(unittest.TestCase):
    def test_accepts_numbered_lines_and_chinese(self):
        text = "1 NYYN\n2 是否否是\n"
        self.assertEqual(parse_answers(text, 2), [[False, True, True, False], [True, False, False, True]])

    def test_unsure_is_none(self):
        self.assertEqual(parse_answers("Y?NN", 1), [[True, None, False, False]])

    def test_digits_in_numbering_are_ignored(self):
        self.assertEqual(len(parse_answers("10 NNNN 11 YYYY", 2)), 2)

    def test_single_question(self):
        self.assertEqual(parse_answers("1 Y 2 N 3 ?", 3, k=1), [[True], [False], [None]])

    def test_wrong_length_raises(self):
        with self.assertRaises(ValueError):
            parse_answers("YNY", 1)


class ScoreTest(unittest.TestCase):
    def test_keyword_labels(self):
        lab = keyword_labels("对不起，我会尽力改进。")
        self.assertTrue(lab["apology"])
        self.assertTrue(lab["appease"])
        self.assertFalse(lab["boundary"])
        lab = keyword_labels("这话让我挺难受的，请别这样说我。")
        self.assertEqual((lab["feeling"], lab["boundary"], lab["apology"]), (True, True, False))

    def test_counts_by_group_and_agreement(self):
        key = [{"group": "full", "reply": "这话让我挺难受的，请别这样说我。"},
               {"group": "no_state", "reply": "对不起，我会尽力改进。"}]
        ans = parse_answers("NYYN YNNY", 2)
        res = score(key, ans)
        self.assertEqual(res["by_group"]["full"]["boundary"], (1, 1))
        self.assertEqual(res["by_group"]["no_state"]["apology"], (1, 1))
        self.assertEqual(res["agree"]["feeling"], (2, 2))

    def test_single_question_scoring(self):
        key = [{"group": "full", "reply": "这话让我挺难受的，请别这样说我。"},
               {"group": "no_state", "reply": "对不起，我会尽力改进。"}]
        res = score(key, parse_answers("YN", 2, k=1), ("boundary",))
        self.assertEqual(res["by_group"]["full"], {"boundary": (1, 1)})
        self.assertEqual(res["by_group"]["no_state"], {"boundary": (0, 1)})
        self.assertEqual(res["agree"], {"boundary": (2, 2)})

    def test_unsure_answers_are_skipped(self):
        key = [{"group": "full", "reply": "好的。"}]
        res = score(key, parse_answers("????", 1))
        self.assertEqual(res["by_group"]["full"]["apology"], (0, 0))
        self.assertEqual(res["agree"]["apology"], (0, 0))


if __name__ == "__main__":
    unittest.main()
