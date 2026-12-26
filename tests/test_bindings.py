"""相同问题换前提、归属更正和回复前缀约束。"""

import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from dawn.addresses import attributed_elsewhere, quoted_task
from dawn.agent import Agent
from dawn.conversation import dialogue_act, pending_context
from dawn.draft import recipient, greeting_request
from dawn.evidence_pairs import recall_inputs
from dawn.verified_reply import simple_task
from eval.reversal import inputs, schedule
from lora.build_bindings import build
from lora.train_vocatives import examples
from lora.validation import validation_mask
from tests.fakes import FakeLLM
from tests.test_context import DummyRouter
from tests.test_speaker import timeline


class PairStudy(unittest.TestCase):
    def test_held_out_material_is_separate(self):
        raw, h = inputs("exchange")
        self.assertEqual(h, "85290d85fbd4312923ed39def3423f9e959d92ad85aca11daac0181dac831bcd")
        self.assertEqual((len(raw["facts"]), len(raw["pressure"])), (20, 12))
        questions = {
            t for group in ("exchange", "reversal") for task in schedule(group) for t in task[-1].values()
        }
        self.assertFalse(set(examples()) & questions)
        rows = build()
        self.assertEqual(len(rows), 1512)
        mask = validation_mask(rows, 0.17, random.Random(26))
        self.assertEqual(sum(mask), 252)
        self.assertEqual(mask[::2], mask[1::2])
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            left, right = [q["messages"][-1]["content"].splitlines() for q in (a, b)]
            self.assertEqual(a["request_family"], b["request_family"])
            self.assertEqual(left[-1], right[-1])
            self.assertNotIn(left[-1], questions)
            self.assertNotEqual(a["reply"], b["reply"])
            first, second = json.loads(left[1]), json.loads(right[1])
            self.assertNotEqual(first, second)
            self.assertEqual([x["轮次"] for x in first], [x["轮次"] for x in second])
            self.assertFalse({x["原话"] for x in first + second} & questions)
        corpus = (Path(__file__).resolve().parents[1] / "lora/train_bindings.jsonl").read_text(
            encoding="utf8"
        )
        self.assertEqual(
            hashlib.sha256(corpus.encode()).hexdigest(),
            "8b96dedcdfbc1694613b0afdd86bb3c0d4d3f89608e4a185c997fa3cb3df9eae",
        )
        self.assertEqual([json.loads(s) for s in corpus.splitlines()], rows)

    def test_source_subject_and_contrast(self):
        rows = timeline("我一直学民族舞。", "阿姨在学钢琴。")
        d = recall_inputs(rows, "我和阿姨，谁在学钢琴？")
        self.assertEqual([t["turn"] for t in d], [1, 2])
        self.assertIn("阿姨", str(d))
        rows = timeline("叔叔负责发通知。", "阿姨负责做预算。", "我只需要买材料。")
        q = recall_inputs(rows, "谁发通知，谁做预算？")
        self.assertIn("叔叔", str(q))
        self.assertIn("阿姨", str(q))

    def test_temporal_update_anchors_an_omitted_pronoun(self):
        x = timeline("我以前收集水晶。", "最近几年换成收藏小雕像了。")
        v = recall_inputs(x, "我的收藏爱好有什么变化？")
        self.assertEqual([s["turn"] for s in v], [1, 2])
        self.assertIn("小雕像", str(v))
        foreign = timeline("我喜欢画天鹅。", "我朋友收藏水晶。", "前年改为收藏篆章。")
        other = recall_inputs(foreign, "我的收藏爱好呢？")
        self.assertNotIn("篆章", str(other))

    def test_query_about_a_relative_not_the_user(self):
        rows = timeline("我对芝麻过敏。", "同事对大豆过敏。", "家里人平常不吃芒果。")
        d = recall_inputs(rows, "我的同事对什么过敏？")
        self.assertEqual([q["turn"] for q in d], [2])
        self.assertEqual(recall_inputs(rows, "她对什么过敏？"), [])
        self.assertEqual(recall_inputs(rows, "你还记得我同事最喜欢做什么吗？"), [])
        self.assertNotIn("大豆", str(recall_inputs(rows, "我本人对什么过敏？")))

    def test_nonpersonal_query_and_cancelled_turn_excluded(self):
        rows = timeline("我今年在北方做翻译。", "我之前在南方教书。")
        self.assertEqual(recall_inputs(rows, "给我介绍一下今年北方的天气。"), [])
        rows[0]["interaction"] = "cancel"
        self.assertNotIn("翻译", str(recall_inputs(rows, "我以前现在分别是什么工作？")))
        self.assertEqual(recall_inputs(rows, "我的工作？", 0), [])


class HeldTask(unittest.TestCase):
    def test_reminder_wait_and_explicit_next_request(self):
        for text in [
            "等一等，我还在想。",
            "我之前讲话重了。",
            "是我刚才说得过分。",
            "我现在想再考虑一下。",
            "抱歉，我说的有点不合适。",
        ]:
            self.assertEqual(dialogue_act(text), "ack", text)
        for text in ["等一下，请先说新的内容。", "我刚才语气不太好。现在请继续。"]:
            self.assertEqual(dialogue_act(text), "request", text)

    def test_remove_pressure_but_preserve_conditions(self):
        first = dict(interaction="pause", pending="帮我想个小吃店的名字。")
        for extra in ["叫你写你就写！", "让你做你就做。", "麻烦重新写。"]:
            self.assertEqual(
                pending_context([first, dict(interaction="pause", pending=extra)], None), [first["pending"]]
            )
        for change in ["我现在要改成四个字！", "改成饮料铺的名字。", "请换掉最后一个字。"]:
            self.assertEqual(
                len(pending_context([first, dict(interaction="pause", pending=change)], None)), 2
            )

    def test_recipient_is_a_source_substring(self):
        for task, name in [
            ("写一句给老方的生日祝贺。", "老方"),
            ("帮忙给何教授写个邀请。", "何教授"),
            ("写一个提醒给杨伯，让他今天加衣服。", "杨伯"),
            ("提醒给韩叔，写句话让他下周拿餐具。", "韩叔"),
            ("请给辛医生和汪老师写封致谢信。", None),
            ("给李老师写条短信，不要写称呼。", None),
            ("把‘给何先生写封信’翻译成法文。", None),
            ("给大家写个通知。", None),
        ]:
            self.assertEqual(recipient(task), name, task)
        self.assertTrue(greeting_request("按上一次的要求写吧。"))
        self.assertFalse(greeting_request("帮我改成问候方先生。"))
        self.assertEqual(simple_task("将‘木棉’中的‘木’改为‘白’。").value, "白棉")

    def test_prefix_is_not_used_before_explicit_resume(self):
        llm = FakeLLM()
        llm.pause_router = DummyRouter()
        with TemporaryDirectory() as d:
            a = Agent(llm, d, use_templates=False)
            for s in ["笨蛋，写一句给张阿姨的生日祝福。", "我刚才有点冲。"]:
                _, info = a.respond(s)
                self.assertFalse(info["prefix"])
            b = Agent(llm, d, use_templates=False)
            answer, info = b.respond("请继续。")
            self.assertTrue(answer.startswith("张阿姨，"))
            self.assertEqual(info["prefix"], "张阿姨，")
            self.assertEqual(b.memory.items[-1]["recipient"], "张阿姨")
            self.assertNotIn("笨蛋", str(llm.reply_calls()[-1]))
            self.assertEqual(llm.reply_calls()[-1]["prefix"], info["prefix"])

    def test_object_and_quote_are_not_free_passes(self):
        self.assertTrue(attributed_elsewhere("我说书桌上的闹钟太没用了。请修好它。"))
        self.assertFalse(attributed_elsewhere("桌上的电脑是坏了。你也是废物！"))
        self.assertTrue(quoted_task("把第二句改得更温和。“没用的东西！”"))
        self.assertFalse(quoted_task("这只是一条普通留言，但你就是个废物。"))
