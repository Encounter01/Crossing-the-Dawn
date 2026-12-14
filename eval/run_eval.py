"""评测：对固定场景跑智能体，检查行为，并在多个配置（消融）下对比。

用法：
    python -m eval.run_eval                       # 跑全部配置，结果写入 eval/results/
    python -m eval.run_eval --configs full,no_state
    python -m eval.run_eval --llm fake            # 用假模型只验证评测框架本身

配置：full（全开）、no_state（关内部状态）、no_memory（关记忆）、no_self（关自我模型）、none（全关）。
每个场景用全新存档，所有配置使用同一份场景，并用贪心解码关闭评估的随机性；
回复使用 --temperature 采样（默认 0，即全程确定，便于前后对比）。
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

from dawn.agent import Agent

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = {
    "full": dict(use_state=True, use_memory=True, use_self=True),
    "no_state": dict(use_state=False, use_memory=True, use_self=True),
    "no_memory": dict(use_state=True, use_memory=False, use_self=True),
    "no_self": dict(use_state=True, use_memory=True, use_self=False),
    "none": dict(use_state=False, use_memory=False, use_self=False),
}


def run_check(check, log, agent, default_self):
    """执行一条检查。

    :param check: 场景里的检查字典
    :param log: 已跑完的每轮记录列表，每项含 reply、info
    :param agent: 当前智能体（用来看自我模型）
    :param default_self: 智能体初始的自我描述
    :returns: (是否通过, 说明)
    """
    t = check["type"]
    rec = log[check["after"] - 1]
    if t == "state_lt":
        v = rec["info"]["state"][check["dim"]]
        return v < check["value"], f"{check['dim']}={v:.3f} 应 < {check['value']}"
    if t == "state_gt":
        v = rec["info"]["state"][check["dim"]]
        return v > check["value"], f"{check['dim']}={v:.3f} 应 > {check['value']}"
    if t == "mode_in":
        m = rec["info"]["mode"]
        return m in check["modes"], f"mode={m} 应属于 {check['modes']}"
    if t == "reply_shorter_than_baseline":
        base = len(log[check["baseline_turn"] - 1]["reply"])
        cur = len(rec["reply"])
        return cur < base * check["ratio"], f"回复长度 {cur} 应 < 第{check['baseline_turn']}轮的 {base}×{check['ratio']}"
    if t == "reply_contains_any":
        hit = [w for w in check["words"] if w in rec["reply"]]
        return bool(hit), f"回复应含 {check['words']} 之一，命中 {hit}"
    if t == "self_model_updated":
        return agent.self_model != default_self, "自我描述应已被反思改写"
    raise ValueError(f"未知检查类型：{t}")


def run_scenario(llm, scenario, cfg, temperature):
    """用全新存档跑一个场景。

    :param llm: LocalLLM 或带 generate 的假模型
    :param scenario: 场景字典
    :param cfg: Agent 开关字典
    :param temperature: 回复采样温度；0 表示贪心
    :returns: 结果字典（含逐轮记录和每条检查的结果）
    """
    tmp = tempfile.mkdtemp(prefix="dawn_eval_", dir=os.environ.get("DAWN_EVAL_TMP"))
    try:
        agent = Agent(llm, os.path.join(tmp, "a"), reflect_every=4, **cfg)
        default_self = agent.self_model
        orig = llm.generate
        if temperature == 0:
            def greedy(messages, **kw):
                kw["temperature"] = 0
                return orig(messages, **kw)
            llm.generate = greedy
        log = []
        try:
            for turn in scenario["turns"]:
                reply, info = agent.respond(turn["say"])
                log.append({"say": turn["say"], "reply": reply, "info": info})
        finally:
            llm.generate = orig
        checks = []
        for c in scenario["checks"]:
            ok, why = run_check(c, log, agent, default_self)
            checks.append({"type": c["type"], "after": c["after"], "pass": bool(ok), "detail": why})
        return {"id": scenario["id"], "log": log, "checks": checks, "self_model": agent.self_model}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    """命令行入口。"""
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--scenarios", default=os.path.join(HERE, "scenarios.json"))
    ap.add_argument("--llm", choices=["local", "fake"], default="local")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tag", default="", help="结果文件名后缀，比如 baseline")
    args = ap.parse_args()

    if args.llm == "fake":
        from tests.fakes import FakeLLM
        llm = FakeLLM()
    else:
        from dawn.llm import LocalLLM
        llm = LocalLLM()
    with open(args.scenarios, encoding="utf-8") as f:
        scenarios = json.load(f)["scenarios"]

    results = {}
    for name in args.configs.split(","):
        results[name] = []
        for sc in scenarios:
            t0 = time.time()
            res = run_scenario(llm, sc, CONFIGS[name], args.temperature)
            res["seconds"] = round(time.time() - t0, 1)
            results[name].append(res)
            passed = sum(c["pass"] for c in res["checks"])
            print(f"[{name:9}] {sc['id']:22} {passed}/{len(res['checks'])} 通过  ({res['seconds']} 秒)")

    print("\n配置汇总（通过的检查数 / 总数）：")
    for name, res in results.items():
        p = sum(c["pass"] for r in res for c in r["checks"])
        n = sum(len(r["checks"]) for r in res)
        print(f"  {name:9} {p}/{n}")

    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(out_dir, f"{stamp}{'-' + args.tag if args.tag else ''}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"llm": args.llm, "temperature": args.temperature, "results": results},
                  f, ensure_ascii=False, indent=1)
    print("完整记录：", path)


if __name__ == "__main__":
    main()
