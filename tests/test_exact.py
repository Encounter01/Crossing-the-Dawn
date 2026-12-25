"""小范围精确运算。只接受明确单一的请求，拒绝推测操作。"""

import json
import random
import unittest
from fractions import Fraction
from pathlib import Path

from dawn.exact import exact_answer


class ExactTest(unittest.TestCase):
    def test_fixed_examples(self):
        file = Path(__file__).resolve().parents[1] / "eval/context_skills.json"
        data = json.loads(file.read_text(encoding="utf-8"))
        for item in data["valid"]:
            with self.subTest(text=item["q"]):
                self.assertEqual(exact_answer(item["q"]).value, item["answer"])
        for text in data["other"]:
            self.assertIsNone(exact_answer(text), text)

    def test_generated_binary_calculations(self):
        rng = random.Random(606)
        for _ in range(300):
            a, b = rng.randint(-9000, 9000), rng.randint(-9500, 9500)
            for op, expected in (("乘", a * b), ("+", a + b), ("减", a - b)):
                msg = f"请直接计算 {a} {op} {b}。"
                answer = exact_answer(msg)
                self.assertEqual(Fraction(answer.value), expected)
        self.assertEqual(exact_answer("99.9 ÷ 25").value, "3.996")
        self.assertIsNone(exact_answer("请给出 17÷3 的结果"))
        self.assertIsNone(exact_answer("请算 1÷0"))

    def test_no_guessing_or_interpreting_code(self):
        for text in [
            "6+4*2",
            "x+1",
            "现在别算了",
            "",
            "1" * 500,
            "11-2是我的房间号",
            "日期是 11-22",
            "11 点半想睡觉",
            "把 105 倒过来写，保留四位",
            "二百三减1",
            "11 减去 2 的和是多少",
            "写一篇讲 1+1 的文章。",
            "如果 4+3 是 8 会怎么样？",
            "写 6 遍 a 并解释一下原因。",
        ]:
            self.assertIsNone(exact_answer(text), text)

    def test_hours_and_symbols(self):
        for am in (True, False):
            for hour in range(1, 13):
                for minute in [0, 5, 15, 30, 59]:
                    period = ("凌晨" if hour == 12 else "早上") if am else ("中午" if hour == 12 else "下午")
                    msg = f"用24小时制表示{period}{hour}点{minute}分"
                    expected = f"{hour % 12 + (0 if am else 12):02}:{minute:02}"
                    self.assertEqual(exact_answer(msg).value, expected)
        for bad in ("用24小时制写出下午16点", "用24小时制写出早上9点88分", "下午四点的天气好不好？"):
            self.assertIsNone(exact_answer(bad))

    def test_quotes_and_whitespace_are_preserved(self):
        self.assertEqual(exact_answer("把“甲 ，乙”和“ C ”拼接起来。").value, "甲 ，乙 C ")
        self.assertEqual(exact_answer("请把“蔷薇”连续写三次。").value, "蔷薇蔷薇蔷薇")
        self.assertIsNone(exact_answer("把‘中国’里的‘东’换成‘南’"))
        self.assertIsNone(exact_answer("把‘好’写一千遍。"))
        self.assertIsNone(exact_answer("把“哎呀”和“你好吗”拼接起来，再做成海报。"))
