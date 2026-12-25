"""资料的主体和时间是事实的一部分。"""

import hashlib
import unittest
from dawn.grounding import evidence, recall_messages
from eval.request_reading import HERE, read
from lora.train_scope import examples
from tests.test_speaker import timeline


class RolesTest(unittest.TestCase):
    def test_only_self_and_distinct_subject_have_different_evidence(self):
        rows = timeline("我的朋友周五打球，我周五去练武术。", "今天下雨。")
        mine = evidence(rows, "我自己周五喜欢什么运动？")
        self.assertNotIn("打球", str(mine))
        ours = evidence(rows, "我和朋友，谁去练武术，谁去打球？")
        self.assertEqual([m["turn"] for m in ours], [1])
        self.assertIn("打球", ours[0]["text"])
        self.assertTrue(ours[0]["roles"])
        self.assertIn("不同人物", recall_messages(ours, "谁打球？")[0]["content"])

    def test_reassignment_keeps_source_and_correction(self):
        rows = timeline(
            "我平常不喝浓茶。", "之前说错了，这是我同学的习惯，我本人没有这个限制。", "今天路过学校。"
        )
        items = evidence(rows, "不喝浓茶的是我吗？")
        self.assertEqual([m["turn"] for m in items], [1, 2])
        self.assertTrue(all(m["roles"] for m in items))
        self.assertNotIn("同学", str(evidence(rows, "你知道我自己平时喜欢哪种球类运动吗？")))

    def test_quotes_withdrawals_and_canceled_prompts_are_not_evidence(self):
        rows = timeline("剧本里我同事说“我会做陶艺”。", "我朋友做陶艺。", "我同事经常做陶艺。")
        rows[-2]["interaction"] = "cancel"
        rows[-1]["interaction"] = "pause"
        self.assertFalse(evidence(rows, "我和同事中谁做陶艺？"))

    def test_time_and_topic(self):
        rows = timeline("我现在在新乡做调酒师。", "去年我住在德州。", "我现在住在开封。", "我在查旧照片。")
        self.assertEqual([r["turn"] for r in evidence(rows, "我目前的职业是什么？")], [1])
        self.assertNotIn("德州", str(evidence(rows, "我现居哪个城市？")))
        self.assertIn("德州", str(evidence(rows, "去年我住在哪座城市？")))

    def test_different_domains_in_one_request(self):
        rows = timeline("每周四我喜欢和同事打乒乓球。", "我的职业是仓库管理员。")
        res = evidence(rows, "我有哪些爱好，职业又是什么？")
        self.assertEqual([r["turn"] for r in res], [1, 2])

    def test_no_test_prompts_in_classification_data(self):
        file = HERE / "timeline_cases.json"
        self.assertEqual(
            hashlib.sha256(file.read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
            "8436b39e529f82ada0e0816ef6618dea3dc1c890d527405af3e7674f5799fb5d",
        )
        self.assertFalse(set(examples()) & {s for c in read(file)["items"] for s in c["turns"]})
