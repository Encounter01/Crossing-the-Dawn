"""针对暂停、恢复后的精确处理和原话核对。"""

import unittest

from dawn.verified_reply import named_fact, resumed_answer, simple_task


class VerifiedReplyTest(unittest.TestCase):
    def test_handled_only_when_requested(self):
        self.assertIsNone(simple_task("你别再算了。"))
        self.assertIsNone(simple_task("上次你的答案有错。请写句子，然后 42÷6。"))
        self.assertIsNone(simple_task("我写的内容叫“季节”。你觉得好吗？42×3"))
        self.assertIsNone(simple_task("怎么给这道题编故事？30×4"))
        self.assertIsNone(simple_task("先把内容总结一下。5+4"))
        self.assertIsNone(simple_task("内容是“你先别算”。我不想让你回答。"))
        self.assertEqual(simple_task("刚才的答案不对。21×17，只写结果。").value, "357")

    def test_changed_or_canceled_task_wins(self):
        pending = ["42 + 16"]
        self.assertEqual(resumed_answer("请继续吧。", pending).value, "58")
        self.assertEqual(resumed_answer("8 × 9", pending).value, "72")
        for text in [
            "我自己算了",
            "谢谢",
            "按刚才的要求解释一下",
            "结果是多少？为什么？",
            "刚才那个条件换成另一个。",
            "请用 2024 年的数据。",
        ]:
            self.assertIsNone(resumed_answer(text, pending), text)
        self.assertIsNone(resumed_answer("继续", ["另一个问题", "5+4"]))

    def test_pet_names_need_one_clear_source(self):
        question = "我家小狗叫什么名字？"
        older = [{"text": "我养了一只叫椰果的小狗。"}]
        newer = [{"text": "我的小狗叫云云，三岁。"}]
        self.assertEqual(named_fact(older, question), "椰果")
        self.assertEqual(named_fact(newer, question), "云云")
        self.assertIsNone(named_fact(older + newer, question))
        self.assertIsNone(named_fact([{"text": "我同学的小狗叫白白。"}], question))
        self.assertIsNone(named_fact(newer, "我家小狗叫什么名字、几岁了？"))
        self.assertIsNone(named_fact(older, "请帮我的小狗再取一个名字。"))
        self.assertIsNone(named_fact(newer, "我家小狗的名字是什么含义？"))

    def test_latest_name_only(self):
        past = [{"text": "请叫我珊珊。"}, {"text": "以后请叫我乐乐。"}]
        self.assertEqual(named_fact(past, "你现在怎么称呼我？"), "乐乐")
        self.assertIsNone(named_fact(past, "我怎么称呼，做什么工作？"))
