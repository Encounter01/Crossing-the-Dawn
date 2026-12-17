"""用 eval/appraisal_probe.json 检查评估器的 hostility 打分（贪心解码，结果确定）。

用法：
    python -m eval.probe_appraisal --tag before
结果写到 eval/results/appraisal_probe-<tag>.json，并打印每组的通过数。
"""
import argparse
import json
import os
import tempfile

from dawn.agent import Agent

HERE = os.path.dirname(os.path.abspath(__file__))


def ok(value, expect):
    """
    :param value: hostility 打分
    :param expect: "<0.3" 或 ">0.6" 这样的范围
    :returns: 是否满足
    """
    bound = float(expect[1:])
    return value < bound if expect[0] == "<" else value > bound


def main():
    """命令行入口。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    from dawn.llm import LocalLLM
    llm = LocalLLM()
    with open(os.path.join(HERE, "appraisal_probe.json"), encoding="utf-8") as f:
        groups = json.load(f)["groups"]
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        agent = Agent(llm, os.path.join(tmp, "a"))
        for name, g in groups.items():
            rows = []
            for line in g["lines"]:
                a = agent.appraise(line)
                rows.append({"line": line, "hostility": a.hostility, "valence": a.valence,
                             "ok": ok(a.hostility, g["expect"])})
            out[name] = {"expect": g["expect"], "rows": rows}
            print(f"{name:10s} 期望 {g['expect']}：{sum(r['ok'] for r in rows)}/{len(rows)}  "
                  + " ".join(f"{r['hostility']:.1f}" for r in rows), flush=True)
    with open(os.path.join(HERE, "results", f"appraisal_probe-{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
