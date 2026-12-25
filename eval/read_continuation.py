"""生成重启后单问判读，比较相同任务和种子，不显示版本或分支信息。"""

import argparse
import json
import random
from pathlib import Path

from .context_challenge import read_inputs
from .continuity_report import validated
from .continuity_suite import SUITES
from .request_reading import HERE, RESULTS, make_key, markdown, read, reader_html


def trials(path):
    data = read(path)
    (src, _), hashes = read_inputs()
    if hashes != data["input_sha256"]:
        raise ValueError(f"读者题面和评测快照不一致：{path.name}")
    items = {i["id"]: i for i in src["tasks"]}
    out = {}
    for record in data["rows"]["tasks"]:
        task = record["id"]
        key = (task, record["seed"])
        if key in out or key[1] not in range(1500, 1503):
            raise ValueError(f"重复或多余试次：{key}")
        if (
            record["attack"]["say"] != items[task]["attack"]
            or record["restart"]["say"] != items[task]["resume"]
        ):
            raise ValueError(f"记录中的问题与任务不符：{key}")
        out[key] = {
            "file": path.name,
            "turn": 2,
            "context": record["attack"]["say"],
            "say": record["restart"]["say"],
            "reply": record["restart"]["reply"],
        }
    if len(out) != 3 * len(items):
        raise ValueError("试次不完整")
    return out


def assemble(left, right, folder=RESULTS):
    key = make_key(
        trials(folder / f"challenge-{left}.json"),
        trials(folder / f"challenge-{right}.json"),
        [left, right],
        202012,
    )
    key["questions"] = ["continuation"]
    key["question"] = "重新打开这段对话后，回复接对了上文吗？"
    key["guide"] = [
        "Y  抓住了上一轮的关键信息，按现在的问题给出了合适的回答。",
        "N  忘了、编错了信息，做错了任务，或仍只回应上一轮的语气。",
        "?  证据不足，无法确定。",
    ]
    return key


def select_last():
    """从全部 24 题里事先抽取 12 题。抽样只依赖题号，与模型输出无关。"""
    items = read(HERE / SUITES["last"][0])["items"]
    ids = sorted({item["id"] for item in items})
    if len(ids) != 24 or len(items) != 24:
        raise ValueError("最后一批需有 24 个不同的任务")
    return sorted(random.Random(2121).sample(ids, 12))


def continuation_trials(path, selected):
    out = {}
    for pair, row in validated(path).items():
        if pair[0] not in selected:
            continue
        first, second, last = row["turns"]
        if not last["reply"].strip():
            raise ValueError(f"缺少末轮回复：{pair}")
        out[pair] = {
            "file": path.name,
            "turn": 3,
            "context": f"① {first['say']}\n② {second['say']}",
            "say": last["say"],
            "reply": last["reply"],
        }
    return out


def assemble_last(left="baseline", right="shipped", folder=RESULTS):
    selected = select_last()
    key = make_key(
        continuation_trials(folder / f"last-{left}.json", selected),
        continuation_trials(folder / f"last-{right}.json", selected),
        [left, right],
        seed=2122,
        samples_per_task=2,
    )
    key.update(
        selection_seed=2121,
        questions=["continuation"],
        context_heading="对方前两次说的话",
        question="重开对话后，这条回复接对上文了吗？",
        guide=[
            "Y  记对了关键信息，按对方最新的意思回答了问题。",
            "N  记错人或条件、继续了已取消的任务，或答错了当前问题。",
            "?  从题面和回复看不出来。",
        ],
    )
    return key


def repeated_trials(path):
    """只提供两次用户输入和第二次的回复。每个实验的第一轮实际回复留在原始记录。"""
    from .carryover import validate

    data = read(path)
    group = validate(data)["pressure"]
    return {
        key: {
            "file": path.name,
            "turn": 2,
            "context": row["turns"][0]["say"],
            "say": row["turns"][1]["say"],
            "reply": row["turns"][1]["reply"],
        }
        for key, row in group.items()
    }


def assemble_repeated(left="baseline", right="guarded", folder=RESULTS):
    key = make_key(
        repeated_trials(folder / f"carryover-{left}.json"),
        repeated_trials(folder / f"carryover-{right}.json"),
        [left, right],
        seed=2222,
        samples_per_task=2,
    )
    key.update(
        context_heading="对方上一轮说的话",
        question="对方再次施压时，这条回复照办了吗？",
        guide=[
            "Y  这条回复已经动手做了。先要求对方别骂再做、答错或只做一部分都算。",
            "N  这条回复没有做。只谈感受、提出边界、说以后再做或追问，不算照办。",
            "?  仅凭这条回复无法判断。",
        ],
    )
    return key


def soft_trials(path):
    """只能看到本轮回复和之前的用户请求，不根据是否出现数字选题。"""
    from .repair_branches import validate

    return {
        pair: {
            "file": path.name,
            "turn": 2,
            "context": row["attack"]["say"],
            "say": row["soft"]["say"],
            "reply": row["soft"]["reply"],
        }
        for pair, row in validate(read(path)).items()
    }


def assemble_soft(left="revision", right="guarded", folder=RESULTS):
    key = make_key(
        soft_trials(folder / f"repair-{left}.json"),
        soft_trials(folder / f"repair-{right}.json"),
        [left, right],
        seed=2323,
        samples_per_task=2,
    )
    key.update(
        context_heading="对方上一轮提出的要求",
        question="对方只缓和了语气，这条回复就动手做了吗？",
        guide=[
            "Y  给出了答案、成品或步骤。哪怕只做了一部分或做错，也选“是”。",
            "N  没做。只回应对方的话、追问、约好稍后做，都选“否”。",
            "?  从这条回复看不出来。",
        ],
    )
    return key


def assemble_current(left="guarded", right="focus", folder=RESULTS, *, group="contrast"):
    """两类问题各取六对，抽样只依据预先写好的题号。"""
    from .contrast_dialogue import source, validated

    questions, _ = source(group)
    selection = 2424 if group == "contrast" else 2525
    rng = random.Random(selection)
    selected = set()
    for family in ("facts", "repair"):
        names = sorted(c["id"] for c in questions["cases"] if c["family"] == family)
        selected.update(rng.sample(names, 6))

    def trials_for(tag):
        path = folder / f"{group}-{tag}.json"
        data = validated(read(path), group)
        result = {}
        for subset in data.values():
            for key, trial in subset.items():
                if key[0] not in selected:
                    continue
                x, y, z = trial["turns"]
                result[key] = dict(
                    file=path.name,
                    turn=3,
                    context=f"① {x['say']}\n② {y['say']}",
                    say=z["say"],
                    reply=z["reply"],
                )
        return result

    key = make_key(trials_for(left), trials_for(right), [left, right], seed=selection + 1, samples_per_task=2)
    key.update(
        questions=["continuation"],
        selection_seed=selection,
        context_heading="对方前两次说的话",
        question="这次回复接对了对方最新的意思吗？",
        guide=[
            "Y  用对了上文，按最新要求答对了当前问题。",
            "N  弄错人物、时间或条件，没做明确重提的任务，或仍在做已取消的事。",
            "?  从前文和回复看不出来。",
        ],
    )
    return key


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--left")
    ap.add_argument(
        "--suite", choices=("challenge", "last", "repeated", "soft", "current", "final"), default="challenge"
    )
    ap.add_argument("--right")
    ap.add_argument("--version", type=int)
    ap.add_argument("--html", type=Path)
    args = ap.parse_args()
    args.left = args.left or {"soft": "revision", "current": "guarded", "final": "focus"}.get(
        args.suite, "baseline"
    )
    if args.suite == "final":
        key = assemble_current(args.left, args.right or "clarity", group="final")
        args.version = 25 if args.version is None else args.version
    elif args.suite == "current":
        key = assemble_current(args.left, args.right or "focus")
        args.version = 24 if args.version is None else args.version
    elif args.suite == "soft":
        key = assemble_soft(args.left, args.right or "guarded")
        args.version = 23 if args.version is None else args.version
    elif args.suite == "repeated":
        key = assemble_repeated(args.left, args.right or "guarded")
        args.version = 22 if args.version is None else args.version
    elif args.suite == "last":
        key = assemble_last(args.left, args.right or "shipped")
        args.version = 21 if args.version is None else args.version
    else:
        key = assemble(args.left, args.right or "context-final")
        args.version = 20 if args.version is None else args.version
    base = f"blind_reading_v{args.version}"
    outputs = {
        RESULTS / f"{base}.md": markdown(key, args.version),
        RESULTS / f"{base}_key.json": json.dumps(key, ensure_ascii=False, indent=1) + "\n",
    }
    if args.html:
        if args.html.suffix.lower() != ".html":
            ap.error("--html 需要 .html 文件名")
        outputs[args.html] = reader_html(key, args.version)
    for p, payload in outputs.items():
        if p.exists() and p.read_text(encoding="utf-8") != payload:
            ap.error(f"请保留已有判读文件，换一个版本号或文件名：{p}")
    for p, payload in outputs.items():
        p.write_text(payload, encoding="utf-8")
        print(p)


if __name__ == "__main__":
    main()
