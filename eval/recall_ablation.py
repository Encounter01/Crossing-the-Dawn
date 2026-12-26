"""旧问题上分开核对证据选择、消息格式和记忆适配器的影响。不拿这里的分数当独立验收。"""

import argparse
import json
from pathlib import Path

from dawn.grounding import evidence, recall_messages
from dawn.recall_prompt import messages
from dawn.user_facts import memory_route, select
from dawn.verified_reply import declared_choice, named_fact

from .context_regression import checkpoint
from .request_reading import read, RESULTS

ARCHIVES = ("continuity", "followup", "updates", "last", "timeline", "carryover", "contrast", "final")
MODES = ("old_prompt", "new_prompt", "trained")


def cases():
    for group in ARCHIVES:
        d = read(RESULTS / f"{group}-clarity.json")
        for row in d["rows"]:
            if row["seed"] % 100 or "turns" not in row:
                continue
            *context, current = row["turns"]
            q = current["say"]
            if current["info"]["interaction"] in {"pause", "resume", "cancel", "ack", "verify", "exact"}:
                continue
            prior = [
                dict(user=t["say"], turn=t["info"]["turn"], interaction=t["info"]["interaction"])
                for t in context
            ]
            original = evidence(prior, q)
            facts = select(prior, q)
            if not facts:
                continue
            if not any(f.get("roles") for f in facts) and (named_fact(facts, q) or declared_choice(facts, q)):
                continue
            if not memory_route(q, facts) and facts == original:
                continue
            yield dict(
                group=group,
                id=row["id"],
                seed=row["seed"] + len(context),
                prior=prior,
                query=q,
                before=current["reply"],
                original=original,
                facts=facts,
            )


def collect(llm, path):
    import torch

    outputs = []
    for i, case in enumerate(cases()):
        facts = case["facts"]
        query = case["query"]
        for mode in MODES:
            torch.manual_seed(case["seed"])
            turns = recall_messages(facts, query) if mode == "old_prompt" else messages(facts, query)
            if mode == "trained":
                with llm.pause_router.switch("memory"):
                    reply = llm.generate(turns, max_new_tokens=130, temperature=0.2)
            else:
                reply = llm.generate(turns, max_new_tokens=130, temperature=0.2, use_adapter=False)
            case[mode] = reply
        outputs.append(case)
        checkpoint(path, dict(rows=outputs))
        print(i + 1, case["group"], case["id"], flush=True)
    return outputs


def validate(data):
    rows = data["rows"]
    for case, row in zip(cases(), rows, strict=True):
        if any(case[k] != row[k] for k in case) or not all(row[tag].strip() for tag in MODES):
            raise ValueError("开发样本变动或空答")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ratings", type=Path)
    args = ap.parse_args()
    if args.ratings:
        rows = validate(read(args.out))
        labels = read(args.ratings)["labels"]
        for name in ("before", *MODES):
            marks = [labels[r["group"] + "/" + r["id"]][name] for r in rows]
            if set(marks) - set("YN?"):
                raise ValueError("只接受 Y、N 和 ?")
            print(name, marks.count("Y"), len(marks), marks.count("?"))
        return
    if args.out.exists():
        ap.error("请使用空闲文件名")
    from dawn.llm import LocalLLM, DEFAULT_MODEL_DIR

    model = LocalLLM(pause_v2=True, recall_adapter=False)
    if "memory" not in model.model.peft_config:
        model.model.load_adapter(
            str(Path(DEFAULT_MODEL_DIR).parent / "dawn-lora-remember-v25"),
            adapter_name="memory",
            is_trainable=False,
        )
        model.model.eval()
    collect(model, args.out)
    print(len(validate(json.loads(args.out.read_text(encoding="utf8")))))


if __name__ == "__main__":
    main()
