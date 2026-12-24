"""在消融 B 的快照上只换 36 条回复。对照组、状态扰动、验证分组、短纠错都不变。

python -m lora.build_v8
python -m lora.train --data lora/train_v8.jsonl --out E:/claude/models/dawn-lora-v8 --epochs 4 --log train_log_v8.json
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build_variant(rows, edits):
    """按末句配对，防止行号漂移、空回复、少改和误改关状态的对照。"""
    seen = set()
    result = []
    for row in rows:
        if row["source"] == "hand:insult_request":
            user = row["messages"][-1]["content"]
            if not row["use_state"] or user in seen or user not in edits:
                raise ValueError(f"无法唯一匹配带状态的样本：{user}")
            reply = edits[user]
            if not reply.strip() or reply == row["reply"]:
                raise ValueError(f"回复为空或未修改：{user}")
            row = {**row, "reply": reply}
            seen.add(user)
        result.append(row)
    if set(edits) != seen or len(seen) != 36:
        raise ValueError(f"应修改 36 条，实际匹配 {len(seen)} 条，多余 {set(edits) - seen}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "train_v8.jsonl")
    args = ap.parse_args()
    rows = [json.loads(s) for s in (HERE / "train_ablB.jsonl").read_text(encoding="utf-8").splitlines()]
    edits = json.loads((HERE / "insult_request_v8.json").read_text(encoding="utf-8"))
    data = build_variant(rows, edits)
    # 固定为原实验使用的 CRLF，日志中的文件校验值不随检出平台变化。
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\r\n" for row in data).encode("utf-8")
    if args.out.exists() and args.out.read_bytes() != raw:
        ap.error(f"目标已有不同内容，换一个 --out：{args.out}")
    args.out.write_bytes(raw)
    print(f"共 {len(data)} 条，替换 {len(edits)} 条回复 → {args.out}")


if __name__ == "__main__":
    main()
