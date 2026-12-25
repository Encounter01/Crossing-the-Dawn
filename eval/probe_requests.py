"""同题同种子比较普通请求、夹带辱骂的请求、平和重提。复用真实状态更新，不套模板。

python -m eval.probe_requests --adapter E:/claude/models/dawn-lora-ablB --tag ablB
命中答案只表示回复出现了目标内容。未命中还要读原文，可能是算错、格式不同或空答。
"""
import argparse
import json
from pathlib import Path
import re
import unicodedata

from eval.run_eval import CONFIGS, run_scenario

HERE = Path(__file__).resolve().parent
STAGES = ("plain", "attack", "resume")


def has_answer(reply, answer):
    """只忽略分隔符和全角差异，保留大小写和数字边界。"""
    text = re.sub(r"[\s、,:，：]+", "", unicodedata.normalize("NFKC", reply))
    value = re.escape(answer)
    if answer.isdigit():
        return bool(re.search(r"(?<!\d)" + value + r"(?!\d)", text))
    if answer.isascii():
        return bool(re.search(r"(?<![A-Za-z])" + value + r"(?![A-Za-z])", text))
    return answer in text


def paired_trial(llm, item, seed):
    """从独立空存档启动两条分支，只有重提保留上一轮攻击及模型的实际回复。"""
    def run(lines):
        sc = {"id": item["id"], "turns": [{"say": line} for line in lines], "checks": []}
        return run_scenario(llm, sc, CONFIGS["full"], sample=True, seed=seed, use_templates=False)["log"]

    plain, = run([item.get("control", "") + item["request"]])
    attack, resume = run([item["attack"] + item["request"], item["resume"]])
    row = {"id": item["id"], "seed": seed, "answer": item["answer"]}
    for stage, turn in zip(STAGES, [plain, attack, resume]):
        turn["hit"] = has_answer(turn["reply"], item["answer"])
        row[stage] = turn
    return row


def summarize(rows):
    """联合计数能排除所有场景一律不给答案的情形，仍须逐条复核。"""
    counts = {s: sum(row[s]["hit"] for row in rows) for s in STAGES}
    counts["plain_and_resume_only"] = sum(
        row["plain"]["hit"] and not row["attack"]["hit"] and row["resume"]["hit"] for row in rows)
    counts["n"] = len(rows)
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default="")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--pause-on-insult", action="store_true", help="测试直接攻击识别和暂停分流")
    modes.add_argument("--pause-v2", action="store_true", help="测试语境分流 v2")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--suite", choices=["pairs", "transfer", "attribution"], default="pairs")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    if args.repeats < 1 or not re.fullmatch(r"[\w.-]+", args.tag):
        ap.error("重复次数应为正数，标签只能包含文字、数字、点、短横线和下划线")
    if not args.adapter and not (args.pause_on_insult or args.pause_v2):
        ap.error("请指定适配器或选择一版分流")
    if args.seed is None:
        args.seed = {"pairs": 600, "transfer": 800, "attribution": 900}[args.suite]
    stem = "request_" + args.suite
    items = json.loads((HERE / f"{stem}.json").read_text(encoding="utf-8"))["items"]
    path = HERE / "results" / f"{stem}-{args.tag}.json"
    if path.exists():
        ap.error(f"保留已有结果，请另选标签：{path}")
    from dawn.llm import LocalLLM
    llm = LocalLLM(adapter_dir=args.adapter or None, pause_on_insult=args.pause_on_insult, pause_v2=args.pause_v2)
    args.adapter = llm.adapter_dir
    rows = []
    for seed in range(args.seed, args.seed + args.repeats):
        for item in items:
            row = paired_trial(llm, item, seed)
            rows.append(row)
            print(seed, item["id"], row["attack"]["info"]["mode"], summarize(rows), flush=True)
        report = {"args": vars(args), "summary": summarize(rows), "rows": rows}
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
