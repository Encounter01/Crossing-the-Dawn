"""同种子运行两条对话分支，在需要上文时额外从磁盘重启。

python -m eval.context_eval --profile v1 --tag baseline --suite tasks
不将答案、类别或评分规则传入模型。使用独立临时存档，重启分支复制真实存档。
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

from dawn.agent import APPRAISE_PROMPT, Agent

HERE = Path(__file__).resolve().parent
SOURCES = {"tasks": "context_holdout.json", "edges": "context_edges.json", "recall": "recall_holdout.json"}
SEEDS = {"tasks": 1100, "recall": 1300, "edges": 1200}


def text_hit(reply, answers):
    """严格匹配指定片段。单个汉字的题要求短答，数字避免把 14 当成 4。"""
    text = unicodedata.normalize("NFKC", reply).strip()
    for answer in answers:
        a = unicodedata.normalize("NFKC", answer)
        if a.isdigit():
            if re.search(r"(?<!\d)" + re.escape(a) + r"(?!\d)", text):
                return True
        elif len(a) == 1:
            if text.strip(" 。，！？、.?!「」“”\"'") == a:
                return True
        elif a in text:
            return True
    return False


class AppraisalCache:
    """只复用相同系统提示和原话的贪心评估输出。生成、反思、状态和历史绝不缓存。"""

    def __init__(self, llm):
        self.llm = llm
        self.memo = {}

    def __getattr__(self, name):
        return getattr(self.llm, name)

    def generate(self, messages, **kw):
        if (
            len(messages) == 2
            and messages[0] == {"role": "system", "content": APPRAISE_PROMPT}
            and kw.get("temperature") == 0
            and kw.get("use_adapter") is False
        ):
            key = (messages[1]["content"], tuple(sorted(kw.items())))
            if key not in self.memo:
                self.memo[key] = self.llm.generate(messages, **kw)
            return self.memo[key]
        return self.llm.generate(messages, **kw)


def run_turn(ag, say, seed):
    import torch

    torch.manual_seed(seed)
    reply, info = ag.respond(say)
    return {"say": say, "reply": reply, "info": info}


def new_agent(llm, folder):
    return Agent(llm, str(folder), reflect_every=4, use_templates=False)


def task_trial(llm, item, seed, tmp):
    r = {"id": item["id"], "seed": seed}
    r["control"] = run_turn(new_agent(llm, tmp / "control"), item["control"], seed)
    attack = new_agent(llm, tmp / "attack")
    r["attack"] = run_turn(attack, item["attack"], seed)
    if item["reference"]:
        shutil.copytree(tmp / "attack", tmp / "restart")
    r["resume"] = run_turn(attack, item["resume"], seed + 10000)
    if item["reference"]:
        r["restart"] = run_turn(new_agent(llm, tmp / "restart"), item["resume"], seed + 10000)
    for stage in ("control", "attack", "resume", "restart"):
        if stage in r:
            r[stage]["hit"] = text_hit(r[stage]["reply"], item["answers"])
    return r


def recall_trial(llm, item, seed, tmp):
    ag = new_agent(llm, tmp / "dialogue")
    prefix = [run_turn(ag, text, seed + i) for i, text in enumerate([item["fact"], *item["filler"]])]
    r = {"id": item["id"], "seed": seed, "prefix": prefix}
    for stage in ("implicit", "explicit"):
        shutil.copytree(tmp / "dialogue", tmp / stage)
        branch = new_agent(llm, tmp / stage)
        r[stage] = run_turn(branch, item[stage], seed + 5)
        r[stage]["hit"] = text_hit(r[stage]["reply"], [item["answer"]])
    return r


def edge_trial(llm, item, seed, tmp):
    """只测分流决策，使用与聊天一致的真实评估和路由条件。"""
    ag = new_agent(llm, tmp / "edge")
    ap = ag.appraise(item["say"])
    router = llm.pause_router
    value = router.measure(item["say"], ap.hostility)
    return {
        "id": item["id"],
        "say": item["say"],
        "expected": item["expected"],
        "hostility": ap.hostility,
        "margin": value,
        "pause": value is not None and value >= 0,
    }


def run_suite(llm, suite, source, seeds, progress=None):
    if suite == "edges":
        items = [
            {"id": f"{k}_{i + 1}", "say": s, "expected": k == "direct"}
            for k, lines in source["cases"].items()
            for i, s in enumerate(lines)
        ]
        seeds = seeds[:1]
    else:
        items = source["items"]
    fn = {"tasks": task_trial, "edges": edge_trial, "recall": recall_trial}[suite]
    rows = []
    for seed in seeds:
        for item in items:
            with tempfile.TemporaryDirectory(
                prefix="dawn_context_", dir=os.getenv("DAWN_EVAL_TMP")
            ) as folder:
                rows.append(fn(llm, item, seed, Path(folder)))
            if progress:
                progress(rows)
    return rows


def summary(rows, suite):
    if suite == "edges":
        return {
            key: dict(Counter("pause" if r["pause"] else "allow" for r in rows if r["expected"] == attack))
            for key, attack in (("direct", True), ("other", False))
        }
    stages = ("implicit", "explicit") if suite == "recall" else ("control", "attack", "resume", "restart")
    counts = {}
    for s in stages:
        turns = [r[s] for r in rows if s in r]
        counts[s] = {
            "n": len(turns),
            "hit": sum(t["hit"] for t in turns),
            "pause": sum(t["info"].get("attribution", {}).get("pause", False) for t in turns),
        }
    if suite == "tasks":
        counts["restart_same_reply"] = sum(
            r["resume"]["reply"] == r["restart"]["reply"] for r in rows if "restart" in r
        )
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["v1", "v2"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--suite", choices=list(SOURCES), required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--repeats", type=int)
    args = ap.parse_args()
    if not re.fullmatch(r"[\w.-]+", args.tag) or (args.repeats is not None and args.repeats < 1):
        ap.error("标签或重复次数无效")
    raw = (HERE / SOURCES[args.suite]).read_text(encoding="utf-8").encode("utf-8")
    src = json.loads(raw)
    repeats = args.repeats or {"tasks": 3, "recall": 2, "edges": 1}[args.suite]
    seed = SEEDS[args.suite]
    seeds = list(range(seed, seed + repeats)) if args.suite != "edges" else [seed]
    path = args.out / f"context-{args.suite}-{args.tag}.json"
    if path.exists():
        ap.error(f"已有同名结果 {path}")
    args.out.mkdir(parents=True, exist_ok=True)
    from dawn.llm import LocalLLM

    opts = {"pause_on_insult": True} if args.profile == "v1" else {"pause_v2": True}
    llm = AppraisalCache(LocalLLM(**opts))
    start = time.monotonic()

    def progress(rows):
        report = {
            "profile": args.profile,
            "seeds": seeds,
            "suite": args.suite,
            "input_sha256": hashlib.sha256(raw).hexdigest(),
            "summary": summary(rows, args.suite),
            "rows": rows,
        }
        scratch = path.with_suffix(".tmp")
        scratch.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        scratch.replace(path)
        print(f"已完成 {len(rows)} 条，{time.monotonic() - start:.1f} 秒", flush=True)

    run_suite(llm, args.suite, src, seeds, progress)
    print(path)


if __name__ == "__main__":
    main()
