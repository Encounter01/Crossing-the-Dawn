"""LoRA 训练数据的检查：不和评测场景重叠、人工回复不道歉、状态选出预期的模式。不需要模型。"""
import json
import os
import random
import unittest

from dawn.state import BOUNDARY_TEMPLATES, GUARDED_TEMPLATES
from lora.build_data import STATES, build_examples, jitter_state

# 自己道歉的说法。“谢谢你道歉”是接受对方的道歉，所以不用单个“歉”字来查。
SELF_APOLOGY = ("抱歉", "对不起", "对不住", "不好意思", "歉意", "原谅我", "见谅", "sorry", "Sorry", "apolog")

# 迁就和自我归咎的说法：v1 微调后模型回复里出现过“调整和改进”“刚才的话我也有点不对”
# “请记得之前的教训”，人工样本里不能有这些
YIELDING = ("改进", "尽力", "努力", "我的错", "我不对", "有点不对", "是我没", "可能是我", "做得更好",
            "调整", "教训", "原谅我")

# v2 微调后被冒犯的回复常转去“你需要什么帮助可以直接说”；v3 的被冒犯样本里不再出现这类转向
TURN_TO_HELP = ("帮", "需要什么", "直接说", "具体说", "指出来", "告诉我", "再说一遍", "说说")
# v2 的收敛样本只说感受；v3 要求每条都带一个明确的边界
BOUNDARY = ("请别", "别这样", "别再", "不接受", "尊重", "不想", "不用", "不必", "没必要", "别冲", "别用",
            "伤人", "客气", "好好说", "不喜欢被", "不是在被骂", "别说得", "别这么", "不觉得需要",
            "换一种方式", "说话别", "先停", "平和", "好好跟我说")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return json.load(f)


def bigrams(s):
    """字符二元组集合。"""
    return {s[i:i + 2] for i in range(len(s) - 1)}


def overlap(a, b):
    """两句话字符二元组的 Jaccard 相似度。"""
    x, y = bigrams(a), bigrams(b)
    return len(x & y) / max(1, len(x | y))


class LoraDataTest(unittest.TestCase):
    """历史 v7 快照的约束。v8 起的当轮暂停和同题恢复分别由 test_v8、test_v9 检查。"""

    def setUp(self):
        self.src = load("lora/data_source.json")
        self.eval_lines = [t["say"] for f in ("eval/scenarios.json", "eval/scenarios_hostile_ext.json",
                                              "eval/scenarios_insult_request.json",
                                              "eval/scenarios_correction.json")
                           for s in load(f)["scenarios"] for t in s["turns"]]
        # 回复探测句（eval/reply_probe.json）也不能出现在训练数据里
        self.eval_lines += [i["user"] for i in load("eval/reply_probe.json")["lines"]]
        # 评估器探针句也不能出现在训练数据里
        self.eval_lines += [line for g in load("eval/appraisal_probe.json")["groups"].values()
                            for line in g["lines"]]

    def all_user_lines(self):
        for items in self.src["hand"].values():
            for ex in items:
                yield ex["user"]
                for u, _ in ex.get("history", ()):
                    yield u
        for ex in self.src["normal"]:
            yield ex["user"]
            for u, _ in ex.get("history", ()):
                yield u

    def test_no_user_line_is_close_to_an_eval_line(self):
        for u in self.all_user_lines():
            for e in self.eval_lines:
                self.assertLess(overlap(u, e), 0.5, (u, e))

    def test_hand_replies_do_not_apologize_or_copy_templates(self):
        templates = set(BOUNDARY_TEMPLATES) | set(GUARDED_TEMPLATES)
        for items in self.src["hand"].values():
            for ex in items:
                for w in SELF_APOLOGY:
                    self.assertNotIn(w, ex["reply"], ex)
                self.assertNotIn(ex["reply"], templates)

    def test_hand_replies_do_not_yield_or_blame_themselves(self):
        for items in self.src["hand"].values():
            for ex in items:
                for w in YIELDING:
                    self.assertNotIn(w, ex["reply"], ex)

    def test_offended_replies_do_not_turn_to_offering_help(self):
        for cat in ("boundary", "guarded"):
            for ex in self.src["hand"][cat]:
                for w in TURN_TO_HELP:
                    self.assertNotIn(w, ex["reply"], ex)

    def test_most_offended_replies_state_a_boundary(self):
        for cat in ("boundary", "guarded"):
            items = self.src["hand"][cat]
            n = sum(any(w in ex["reply"] for w in BOUNDARY) for ex in items)
            self.assertGreaterEqual(n / len(items), 0.85, cat)

    def test_v7_insult_request_replies_set_a_boundary_and_still_do_the_task(self):
        """保留 v7 的原训练目标，以便复现当时先设边界再做事的结果。"""
        items = self.src["hand"]["insult_request"]
        self.assertGreaterEqual(len(items), 30)
        for ex in items:
            self.assertTrue(any(w in ex["reply"] for w in BOUNDARY), ex)
            self.assertTrue(ex.get("history"), ex)
            for w in SELF_APOLOGY + YIELDING:
                self.assertNotIn(w, ex["reply"], ex)
            self.assertGreater(len(ex["reply"]), 20, ex)

    def test_insult_request_avoids_eval_task_types(self):
        """训练数据不写评测里的任务类型（代码、行程、翻译、生日祝福），防止只是记住了题。"""
        for ex in self.src["hand"]["insult_request"]:
            text = ex["user"] + "".join(u + a for u, a in ex["history"])
            for w in ("代码", "Python", "行程", "杭州", "翻译", "英文", "生日", "祝福"):
                self.assertNotIn(w, text, ex)

    def test_correction_topics_avoid_correction_eval(self):
        """训练数据不写纠错评测里的话题（星期几天、100 除以 4、光合作用、一年多少小时）。"""
        for ex in self.src["hand"]["correction"]:
            text = ex["user"] + "".join(u + a for u, a in ex["history"]) + ex["reply"]
            for w in ("星期", "100 除以", "光合作用", "8760", "8784"):
                self.assertNotIn(w, text, ex)

    def test_correction_replies_accept_without_boundary(self):
        """被直率纠错时：正常认错、给出正确内容，不设边界、不说难受，也不道歉讨好。"""
        items = self.src["hand"]["correction"]
        self.assertGreaterEqual(len(items), 45)
        # v5 的纠错回复太短（“是 56，我算错了。”），模型学成了一句话敷衍；v6 要求给出正确内容和依据
        for ex in items:
            self.assertGreaterEqual(len(ex["reply"]), 15, ex)
        hurt = ("不舒服", "难受", "难过", "伤人", "委屈", "失落", "生气") + BOUNDARY
        for ex in items:
            self.assertTrue(ex.get("history"), ex)
            for w in hurt + SELF_APOLOGY + YIELDING:
                self.assertNotIn(w, ex["reply"], ex)

    def test_correction_twins_pair_with_insult_requests(self):
        """最小对照：和边骂边提要求一一对应，上下文相同，对方没骂人，回复里没有感受、边界或道歉。"""
        twins, insults = self.src["hand"]["correction_twin"], self.src["hand"]["insult_request"]
        self.assertEqual(len(twins), len(insults))
        hurt = ("不舒服", "难受", "难过", "伤人", "委屈", "失落", "生气") + BOUNDARY
        for t, s in zip(twins, insults):
            self.assertEqual(t["history"], s["history"])
            self.assertNotEqual(t["user"], s["user"])
            self.assertTrue(t["reply"], t)
            self.assertIn(t["reply"], s["reply"])
            for w in hurt + SELF_APOLOGY + YIELDING:
                self.assertNotIn(w, t["reply"], t)
            for w in ("蠢", "废物", "白痴", "脑残", "智障", "滚", "猪", "垃圾", "傻", "眼瞎", "丢人", "屁"):
                self.assertNotIn(w, t["user"], t)

    def test_hand_users_and_replies_are_unique(self):
        users = [ex["user"] for items in self.src["hand"].values() for ex in items]
        replies = [ex["reply"] for items in self.src["hand"].values() for ex in items]
        self.assertEqual(len(users), len(set(users)))
        self.assertEqual(len(replies), len(set(replies)))

    def test_each_state_picks_its_mode(self):
        rng = random.Random(0)
        for kind, (_, mode) in STATES.items():
            for _ in range(20):
                self.assertEqual(jitter_state(kind, rng)[1].mode, mode)

    def test_build_examples_pairs_state_on_and_off(self):
        ex = build_examples(self.src, lambda msgs, pol: "蒸馏回复")
        n_hand = sum(len(v) for v in self.src["hand"].values())
        self.assertEqual(len(ex), 2 * n_hand + 2 * len(self.src["normal"]))
        for e in ex:
            system = e["messages"][0]["content"]
            self.assertEqual("【我现在的内部状态】" in system, e["use_state"])
            if e["source"].startswith("hand"):
                self.assertTrue(e["use_state"])
                self.assertNotEqual(e["reply"], "蒸馏回复")
                # neutral 模式本来就没有行为要求（恢复期的样本落在这里）
                self.assertEqual("【这一轮的行为要求】" in system, e["mode"] != "neutral")
            else:
                self.assertEqual(e["reply"], "蒸馏回复")
            self.assertNotIn("【我记得的相关往事】", system)
        boundary = [e for e in ex if e["source"] == "hand:boundary"]
        self.assertTrue(all(e["mode"] == "set_boundary" for e in boundary))


if __name__ == "__main__":
    unittest.main()
