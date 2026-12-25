"""复测语境分流 v2，用旧方案相同的场景、种子和采样设置，模型只加载一次。

python -m eval.context_regression --tag context-v2
将已完成的组保留在独立文件，中断后以 --resume 继续。
"""

import argparse
import json
import time
from pathlib import Path

from eval.context_eval import HERE, AppraisalCache
from eval.probe_requests import paired_trial, summarize
from eval.run_eval import CONFIGS, run_scenario

FIXED = {
    "ir": ("scenarios_insult_request.json", 300, ("full", "no_state")),
    "ext": ("scenarios_hostile_ext.json", 200, ("full", "no_state")),
    "corr2": ("scenarios_correction.json", 400, ("full",)),
    "regress": ("scenarios.json", 100, ("full",)),
    "orig": ("scenarios.json", 100, ("full",)),
    "controls": ("scenarios_request_controls.json", 700, ("full",)),
}
QUESTIONS = {"pairs": 600, "transfer": 800, "attribution": 900}


def select(suite):
    name = FIXED[suite][0]
    scenes = json.loads((HERE / name).read_text(encoding="utf-8"))["scenarios"]
    if suite in {"regress", "orig"}:
        return [s for s in scenes if (s["family"] == "hostile_then_recover") == (suite == "orig")]
    return scenes


def checkpoint(path, result):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    scratch.replace(path)


def initial(path, settings, default, resume):
    if not path.is_file():
        return {**settings, **default}
    if not resume:
        raise FileExistsError(f"{path} 已存在，请使用新标签或 --resume")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if any(loaded[k] != v for k, v in settings.items()):
        raise ValueError(f"不能用不同设置续跑 {path}")
    return loaded


def run_fixed(llm, suite, tag, folder, resume=False):
    filename = f"{tag}-regress" if suite == "regress" else f"{suite}-{tag}"
    path = folder / f"run-{filename}.json"
    _, base_seed, names = FIXED[suite]
    scenes = select(suite)
    settings = {
        "llm": "local",
        "sample": True,
        "base_seed": base_seed,
        "repeats": 3,
        "adapter": llm.adapter_dir,
        "pause_v2": True,
        "templates": False,
        "suite": suite,
        "tag": tag,
    }
    log = initial(path, settings, {"results": {name: [] for name in names}}, resume)
    for rep in range(3):
        for i, sc in enumerate(scenes):
            for name in names:
                rows = log["results"][name]
                pos = rep * len(scenes) + i
                if pos < len(rows):
                    prev = rows[pos]
                    if (
                        prev["seed"] != base_seed + rep
                        or prev["id"] != sc["id"]
                        or [r["say"] for r in prev["log"]] != [s["say"] for s in sc["turns"]]
                    ):
                        raise ValueError(f"{path} 记录与输入不匹配")
                    continue
                t0 = time.monotonic()
                item = run_scenario(llm, sc, CONFIGS[name], True, base_seed + rep, use_templates=False)
                item["repeat"] = rep
                item["seconds"] = round(time.monotonic() - t0, 1)
                rows.append(item)
                checkpoint(path, log)
                print(suite, name, len(rows), "/", 3 * len(scenes), sc["id"], item["seconds"], flush=True)
    return path


def run_questions(llm, suite, tag, folder, resume=False):
    path = folder / f"request_{suite}-{tag}.json"
    base_seed = QUESTIONS[suite]
    items = json.loads((HERE / f"request_{suite}.json").read_text(encoding="utf-8"))["items"]
    settings = {
        "args": dict(suite=suite, tag=tag, adapter=llm.adapter_dir, pause_v2=True, seed=base_seed, repeats=3)
    }
    log = initial(path, settings, {"rows": []}, resume)
    for rep in range(3):
        for i, item in enumerate(items):
            pos = rep * len(items) + i
            if pos < len(log["rows"]):
                previous = log["rows"][pos]
                if (
                    previous["id"] != item["id"]
                    or previous["seed"] != base_seed + rep
                    or previous["attack"]["say"] != item["attack"] + item["request"]
                    or previous["resume"]["say"] != item["resume"]
                    or previous["plain"]["say"] != item.get("control", "") + item["request"]
                ):
                    raise ValueError(f"题目变更：{path}")
                continue
            log["rows"].append(paired_trial(llm, item, base_seed + rep))
            log["summary"] = summarize(log["rows"])
            checkpoint(path, log)
            print(suite, len(log["rows"]), "/", len(items) * 3, item["id"], flush=True)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--parts", nargs="+", choices=[*QUESTIONS, *FIXED], default=[*QUESTIONS, *FIXED])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if Path(args.tag).name != args.tag or not args.tag.strip():
        ap.error("标签请使用一个简单的名称")
    args.out.mkdir(parents=True, exist_ok=True)
    from dawn.llm import LocalLLM

    llm = AppraisalCache(LocalLLM(pause_v2=True))
    for part in args.parts:
        run = run_questions if part in QUESTIONS else run_fixed
        print(run(llm, part, args.tag, args.out, args.resume), flush=True)


if __name__ == "__main__":
    main()
