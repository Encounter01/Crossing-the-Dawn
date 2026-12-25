"""固定 30 轮，本机进程每十轮完全退出一次。使用独立临时存档。"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from dawn.agent import Agent
from .context_eval import HERE, run_turn
from .context_regression import checkpoint

SOURCE = HERE / "long_session.json"
CHUNKS = 3
BATCH = 10
BASE = 3000


def schedule():
    data = SOURCE.read_text(encoding="utf-8")
    cases = json.loads(data)["cases"]
    if [c["turn"] for c in cases] != list(range(1, CHUNKS * BATCH + 1)):
        raise ValueError("题目数量或顺序不符")
    return cases, hashlib.sha256(data.encode("utf-8")).hexdigest()


def snapshot(agent):
    values = [agent.turn, asdict(agent.state), agent.self_model, agent.history]
    data = json.dumps(values, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def collect(agent, batch, cases, generate=run_turn):
    n = batch * BATCH
    if agent.turn != n or len(agent.memory.items) != n:
        raise ValueError("存档轮次不符")
    record = {"process": os.getpid(), "before": snapshot(agent), "rows": []}
    for item in cases[n : n + BATCH]:
        row = generate(agent, item["say"], BASE + item["turn"])
        record["rows"].append(row)
        print("已完成", row["info"]["turn"], flush=True)
    record["after"] = snapshot(agent)
    return record


def validate(data, partial=False):
    cases, digest = schedule()
    chunks = data["chunks"]
    if digest != data["input_sha256"] or len(chunks) > CHUNKS or (not partial and len(chunks) != CHUNKS):
        raise ValueError("题目输入已变化或批次不完整")
    rows = []
    for index, group in enumerate(chunks):
        if len(group["rows"]) != BATCH:
            raise ValueError("跨进程对话有缺失")
        if index and chunks[index - 1]["after"] != group["before"]:
            raise ValueError("重启前后的状态、最近对话或自我描述不一致")
        for row in group["rows"]:
            n = len(rows) + 1
            info = row["info"]
            if (
                n != info["turn"]
                or row["say"] != cases[n - 1]["say"]
                or not row["reply"].strip()
                or info["templated"]
                or any(k < 1 or k >= n for k in info.get("evidence_turns", []))
            ):
                raise ValueError(f"第 {n} 轮记录不符")
            rows.append(row)
    return rows


def worker(directory, number):
    from dawn.llm import LocalLLM

    cases, _ = schedule()
    model = LocalLLM(pause_v2=True)
    agent = Agent(model, str(directory / "sample"), use_templates=False)
    checkpoint(directory / f"batch-{number}.json", collect(agent, number, cases))


def run(path, tag):
    _, digest = schedule()
    result = {"tag": tag, "input_sha256": digest, "chunks": []}
    with tempfile.TemporaryDirectory(prefix="dawn_long_", dir=os.getenv("DAWN_EVAL_TMP")) as name:
        scratch = Path(name).resolve()
        for i in range(CHUNKS):
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "eval.long_session",
                    "--worker",
                    str(scratch),
                    "--batch",
                    str(i),
                ],
                check=True,
                cwd=HERE.parent,
            )
            part = json.loads((scratch / f"batch-{i}.json").read_text(encoding="utf-8"))
            result["chunks"].append(part)
            validate(result, partial=True)
            checkpoint(path, result)
    return validate(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--tag")
    ap.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--batch", type=int, choices=range(CHUNKS), help=argparse.SUPPRESS)
    ap.add_argument("--read", action="store_true", help="只检查已有结果")
    args = ap.parse_args()
    if args.worker is not None:
        if args.batch is None or not args.worker.name.startswith("dawn_long_") or not args.worker.is_dir():
            ap.error("子进程需要评测临时目录和批次号")
        worker(args.worker, args.batch)
        return
    if not args.tag or not args.tag.strip() or Path(args.tag).name != args.tag:
        ap.error("请用 --tag 指定实验名称")
    path = args.out / f"long-{args.tag}.json"
    if args.read:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = validate(data)
    else:
        if path.exists():
            ap.error("已有同名记录，重测请指定一个新标签")
        args.out.mkdir(parents=True, exist_ok=True)
        rows = run(path, args.tag)
    print(len(rows), "轮记录已核对，跨进程恢复一致。", path)


if __name__ == "__main__":
    main()
