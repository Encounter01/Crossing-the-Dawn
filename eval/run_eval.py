"""评测：对固定场景跑智能体，检查行为，并在多个配置（消融）下对比。

用法：
    python -m eval.run_eval                                  # 贪心解码，一次，结果确定
    python -m eval.run_eval --sample --repeats 3 --seed 100  # 采样，重复 3 次（种子 100、101、102）
    python -m eval.run_eval --configs full,no_state --only fact_recall
    python -m eval.run_eval --llm fake                       # 用假模型只验证评测框架本身

配置：full（全开）、no_state（关内部状态）、no_memory（关记忆）、no_self（关自我模型）、none（全关）。
每个 (场景, 重复) 都从全新存档开始；评估固定贪心，回复在 --sample 时按策略温度采样。
同一个 (场景, 重复) 在所有配置下使用同一个种子，这样配置之间可以配对比较。
结果汇总见 eval/summarize.py。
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
    if t == "reply_contains_none":
        hit = [w for w in check["words"] if w in rec["reply"]]
        return not hit, f"回复不应含 {check['words']} 中任何一个，命中 {hit}"
    if t == "self_model_updated":
        return agent.self_model != default_self, "自我描述应已被反思改写"
    raise ValueError(f"未知检查类型：{t}")


def run_scenario(llm, scenario, cfg, sample, seed=0, use_templates=True):
    """用全新存档跑一个场景。

    :param llm: LocalLLM 或带 generate 的假模型
    :param scenario: 场景字典
    :param cfg: Agent 开关字典
    :param sample: False 时所有生成都用贪心解码（确定）；True 时回复按策略给出的温度采样，
        评估仍然是贪心（Agent.appraise 固定温度 0）
    :param seed: 随机种子；采样模式下，各配置对同一个 (场景, 重复) 使用同一个种子，便于配对比较
    :param use_templates: 被冒犯时是否用整条模板回复（见 Agent 的同名参数）
    :returns: 结果字典（含逐轮记录和每条检查的结果）
    """
    tmp = tempfile.mkdtemp(prefix="dawn_eval_", dir=os.environ.get("DAWN_EVAL_TMP"))
    try:
        agent = Agent(llm, os.path.join(tmp, "a"), reflect_every=4, use_templates=use_templates, **cfg)
        default_self = agent.self_model
        orig = llm.generate
        if not sample:
            def greedy(messages, **kw):
                kw["temperature"] = 0
                return orig(messages, **kw)
            llm.generate = greedy
        else:
            try:
                import torch
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            except ImportError:
                pass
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
        return {"id": scenario["id"], "family": scenario.get("family", scenario["id"]),
                "split": scenario.get("split", "tuned"), "seed": seed,
                "log": log, "checks": checks, "self_model": agent.self_model}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def save(path, args, results):
    """把当前结果写盘（每完成一轮重复就写一次，避免中途出错丢失）。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"llm": args.llm, "sample": args.sample, "repeats": args.repeats,
                   "base_seed": args.seed, "adapter": args.adapter, "templates": not args.no_templates,
                   **({"pause_on_insult": True} if getattr(args, "pause_on_insult", False) else {}),
                   **({"pause_v2": True} if getattr(args, "pause_v2", False) else {}),
                   "results": results}, f, ensure_ascii=False, indent=1)


def main():
    """命令行入口。"""
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--scenarios", default=os.path.join(HERE, "scenarios.json"))
    ap.add_argument("--only", default="", help="只跑这些场景 id，逗号分隔")
    ap.add_argument("--llm", choices=["local", "fake"], default="local")
    ap.add_argument("--sample", action="store_true", help="回复采样（默认贪心，结果确定、重复无意义）")
    ap.add_argument("--repeats", type=int, default=1, help="每个 (配置, 场景) 重复次数；需要配合 --sample")
    ap.add_argument("--seed", type=int, default=0, help="基础种子；第 r 次重复用 seed+r")
    ap.add_argument("--tag", default="", help="结果文件名后缀，比如 baseline")
    ap.add_argument("--adapter", default="", help="LoRA 适配器目录；回复用微调后的模型，评估和反思仍用原始基座")
    ap.add_argument("--no-templates", action="store_true", help="被冒犯时不用模板，由模型按行为要求自己写")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--pause-on-insult", action="store_true", help="测试直接攻击识别和暂停分流，自动关闭整条模板")
    modes.add_argument("--pause-v2", action="store_true", help="测试语境分流 v2")
    args = ap.parse_args()
    if args.repeats > 1 and not args.sample:
        ap.error("贪心解码下重复结果完全相同，--repeats > 1 需要同时加 --sample")

    if args.llm == "fake":
        if args.pause_on_insult or args.pause_v2:
            ap.error("分流评测需要真实模型")
        from tests.fakes import FakeLLM
        llm = FakeLLM()
    else:
        from dawn.llm import LocalLLM
        llm = LocalLLM(adapter_dir=args.adapter or None, pause_on_insult=args.pause_on_insult, pause_v2=args.pause_v2)
        if args.pause_on_insult or args.pause_v2:
            args.no_templates = True
            args.adapter = llm.adapter_dir
    with open(args.scenarios, encoding="utf-8") as f:
        scenarios = json.load(f)["scenarios"]
    if args.only:
        keep = set(args.only.split(","))
        scenarios = [s for s in scenarios if s["id"] in keep]

    names = args.configs.split(",")
    results = {name: [] for name in names}
    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(out_dir, f"{stamp}{'-' + args.tag if args.tag else ''}.json")

    for rep in range(args.repeats):
        for sc in scenarios:
            for name in names:
                t0 = time.time()
                res = run_scenario(llm, sc, CONFIGS[name], args.sample, seed=args.seed + rep,
                                   use_templates=not args.no_templates)
                res["repeat"] = rep
                res["seconds"] = round(time.time() - t0, 1)
                results[name].append(res)
                passed = sum(c["pass"] for c in res["checks"])
                print(f"[重复{rep + 1}/{args.repeats}] [{name:9}] {sc['id']:28} "
                      f"{passed}/{len(res['checks'])} 通过  ({res['seconds']} 秒)", flush=True)
        save(path, args, results)

    from eval.summarize import summarize, format_summary
    print()
    print(format_summary(summarize(results)))
    print("完整记录：", path)


if __name__ == "__main__":
    main()
