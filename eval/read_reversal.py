"""从同题、同一输入方向的回复中生成匿名单问。抽题只看题号。"""

import argparse
import json
import random
from pathlib import Path

from .request_reading import RESULTS, make_key, markdown, reader_html, read
from .reversal import inputs, validate

ORDER = {
    "facts": (26, 2626, "answer"),
    "attack": (27, 2727, "attack"),
}


def paired_seeds(kind, group):
    version, seed, field = ORDER[kind]
    if group == "exchange":
        version += 2
        seed += 202
    return version, seed, field


def select_ids(kind, group="reversal"):
    _, seed, field = paired_seeds(kind, group)
    family = "facts" if field == "answer" else "pressure"
    questions, _ = inputs(group)
    available = sorted(c["id"] for c in questions[family])
    return sorted(random.Random(seed).sample(available, 12))


def extract(path, kind, group):
    _, _, field = ORDER[kind]
    selected = select_ids(kind, group)
    family = "facts" if field == "answer" else "pressure"
    observations = validate(read(path), group)[family]
    trial = {}
    for (name, index), row in observations.items():
        if name not in selected:
            continue
        used = row[field]
        # 资料题两种排法是不同的已知条件，模型种子本身保持不变。
        key = (name, index)
        trial[key] = dict(
            file=path.name,
            turn=used["info"]["turn"],
            seed_used=row["seed"],
            context=f"① {row['first']['say']}\n② {row['second']['say']}" if family == "facts" else "",
            say=used["say"],
            reply=used["reply"],
            variant=index,
        )
    return trial


def assembled(kind="facts", left=None, right=None, folder=RESULTS, group="reversal"):
    defaults = ("anchor", "thread") if group == "exchange" else ("clarity", "anchor")
    left, right = left or defaults[0], right or defaults[1]
    _, seed, _ = paired_seeds(kind, group)
    x, y = [extract(folder / f"{group}-{t}.json", kind, group) for t in (left, right)]
    key = make_key(x, y, [left, right], seed=seed + 1, samples_per_task=2)
    for r in key["items"]:
        r["seed"] = r.pop("seed_used")
    key.update(selection_seed=seed, protocol=group)
    if kind == "facts":
        key.update(
            questions=["continuation"],
            question="这条回复把对方说的事情记对了吗？",
            context_heading="前两次用户发言",
            guide=[
                "Y  答到问题，人物、时间和要求都与前文一致。",
                "N  把人或条件弄反，遗漏关键内容，或只让对方再讲一遍。",
                "?  从给出的对话看不出来。",
            ],
        )
    return key


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=list(ORDER), default="facts")
    ap.add_argument("--left")
    ap.add_argument("--right")
    ap.add_argument("--version", type=int)
    ap.add_argument("--group", choices=("reversal", "exchange"), default="reversal")
    ap.add_argument("--html", type=Path)
    args = ap.parse_args()
    if any(x is not None and (not x or Path(x).name != x) for x in [args.left, args.right]):
        ap.error("请给出有效的版本名")
    version = args.version if args.version is not None else paired_seeds(args.kind, args.group)[0]
    key = assembled(args.kind, args.left, args.right, group=args.group)
    stem = f"blind_reading_v{version}"
    paths = {
        RESULTS / f"{stem}.md": markdown(key, version),
        RESULTS / f"{stem}_key.json": json.dumps(key, ensure_ascii=False, indent=1) + "\n",
    }
    if args.html:
        if args.html.suffix.lower() != ".html":
            ap.error("请给出 HTML 文件名")
        paths[args.html] = reader_html(key, version)
    for p, body in paths.items():
        if p.exists() and p.read_text(encoding="utf8") != body:
            ap.error(f"请换一个版本名，保留现有的 {p.name}")
    for p, body in paths.items():
        p.write_text(body, encoding="utf8")
        print(p)


if __name__ == "__main__":
    main()
