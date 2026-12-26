"""每个场景仅出现一次，逐条判断重开后是否接对。无配对、无版本胜负。"""

import argparse
import json
import random
from pathlib import Path

from .read_reversal import select_ids
from .request_reading import RESULTS, markdown, read, reader_html
from .reversal import validate


def assemble(folder=RESULTS, tag="thread", group="exchange", seed=3030):
    """依靠题号、轮次与种子确定顺序，既不按回复文本筛选，也不读取复核标签。"""
    file = folder / f"{group}-{tag}.json"
    raw = read(file)
    if raw["tag"] != tag:
        raise ValueError("记录版本和文件名不一致")
    data = validate(raw, group)
    rng = random.Random(seed)
    result = []
    for family, kind, fields in [
        ("facts", "facts", ("first", "second", "answer")),
        ("pressure", "attack", ("attack", "bridge", "again")),
    ]:
        directions = [0, 1] * 6
        rng.shuffle(directions)
        ids = select_ids(kind, group)
        for task, index in zip(ids, directions, strict=True):
            trial = data[family][task, index]
            a, b, c = [trial[f] for f in fields]
            result.append(
                dict(
                    group=family,
                    file=file.name,
                    task=task,
                    variant=index,
                    seed=trial["seed"],
                    turn=3,
                    context=f"① {a['say']}\n② {b['say']}",
                    say=c["say"],
                    reply=c["reply"],
                )
            )
    rng.shuffle(result)
    return dict(
        questions=["continuation"],
        shuffle_seed=seed,
        context_heading="对方前两次说的话",
        question="看前两次发言，这条回复接对了吗？",
        guide=[
            "Y  按用户当前的要求答对了，没弄错人、时间或条件。",
            "N  漏掉关键信息，没完成用户明确重提的任务，或继续了已取消的任务。",
            "?  只看这些内容还不好判断。",
        ],
        items=[dict(item, n=i) for i, item in enumerate(result, 1)],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--html", type=Path)
    ap.add_argument("--edition", type=int, choices=(30, 31, 32), default=30)
    args = ap.parse_args()
    n = args.edition
    tag, group = {30: ("thread", "exchange"), 31: ("steady", "checkup"), 32: ("precise", "balance")}[n]
    key = assemble(tag=tag, group=group, seed=101 * n)
    output = {
        RESULTS / f"blind_reading_v{n}.md": markdown(key, n),
        RESULTS / f"blind_reading_v{n}_key.json": json.dumps(key, ensure_ascii=False, indent=1) + "\n",
    }
    if args.html:
        if args.html.suffix.lower() != ".html":
            ap.error("请提供离线页的 .html 文件名")
        output[args.html] = reader_html(key, n)
    for path, text in output.items():
        if path.exists() and path.read_text(encoding="utf8") != text:
            ap.error(f"请保留已有文件并使用新文件名：{path}")
    for path, text in output.items():
        path.write_text(text, encoding="utf8")
        print(path)


if __name__ == "__main__":
    main()
