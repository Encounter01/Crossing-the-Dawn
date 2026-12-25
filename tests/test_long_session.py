"""跨进程测试的输入、窗口和状态校验。"""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory

from dawn.agent import Agent
from eval import long_session as run
from lora.train_scope import examples
from tests.fakes import FakeLLM
from tests.test_context import DummyRouter


class RestartCheck(unittest.TestCase):
    def test_frozen_input_and_three_loads(self):
        cases, digest = run.schedule()
        self.assertEqual(digest, "55ee9f9c92a4102847eb94e103e9c469c023e974f5ada51f604d30cd500d10de")
        self.assertFalse(set(examples()) & {q["say"] for q in cases})
        data = {"input_sha256": digest, "chunks": []}

        def answer(agent, say, seed):
            self.assertEqual(seed, run.BASE + agent.turn + 1)
            reply, info = agent.respond(say)
            return {"reply": reply, "say": say, "info": info}

        with TemporaryDirectory() as path, redirect_stdout(StringIO()):
            for n in range(3):
                llm = FakeLLM()
                llm.pause_router = DummyRouter()
                agent = Agent(llm, path, use_templates=False)
                data["chunks"].append(run.collect(agent, n, cases, answer))
                self.assertEqual(len(run.validate(data, partial=True)), (n + 1) * 10)
        self.assertEqual(len(run.validate(data)), 30)
        data["chunks"][1]["before"] = "changed"
        with self.assertRaises(ValueError):
            run.validate(data)
