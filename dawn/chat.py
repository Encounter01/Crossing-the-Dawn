"""交互式聊天：python -m dawn.chat [--name 存档名]。输入 /state 看状态，/self 看自我模型，/quit 退出。"""

import argparse
import os
import re
import sys

from .agent import Agent
from .llm import LocalLLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    """启动聊天循环。"""
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="存档名，默认 default，分流两版分别默认 pause 和 pause-v2")
    ap.add_argument("--no-state", action="store_true", help="关闭内部状态")
    ap.add_argument("--no-memory", action="store_true", help="关闭长期记忆")
    ap.add_argument("--no-recall-adapter", action="store_true", help="仅关闭记忆问答微调，保留语境版的检索")
    ap.add_argument("--no-self", action="store_true", help="关闭自我模型与反思")
    ap.add_argument(
        "--adapter", default="", help="LoRA 适配器目录；用它时被冒犯不再套模板，由微调后的模型自己写"
    )
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument(
        "--pause-on-insult",
        action="store_true",
        help="实验模式，默认使用 B，识别到直接攻击时切换到 v8 表达暂停。关闭状态时不触发",
    )
    modes.add_argument("--pause-v2", action="store_true", help="逐轮识别直接攻击，区分继续、取消和仅道歉")
    args = ap.parse_args()
    args.name = args.name or ("pause-v2" if args.pause_v2 else "pause" if args.pause_on_insult else "default")
    llm = LocalLLM(
        adapter_dir=args.adapter or None,
        pause_on_insult=args.pause_on_insult,
        pause_v2=args.pause_v2,
        recall_adapter=False if args.no_recall_adapter or args.no_memory or args.no_state else None,
    )
    agent = Agent(
        llm,
        os.path.join(ROOT, "saves", args.name),
        use_state=not args.no_state,
        use_memory=not args.no_memory,
        use_self=not args.no_self,
        use_templates=not llm.adapter_dir,
    )
    print(f"存档：{args.name}，已有 {agent.turn} 轮记忆。输入 /state /self /quit。")
    if args.pause_v2 and not args.no_memory and not args.no_state:
        print("想指定一至四轮自己的发言，可输入 /cite 1,3 你的问题。只影响本次回复。")
    while True:
        try:
            text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/state":
            print(agent.state.as_dict(), "|", agent.state.describe())
            continue
        if text == "/self":
            print(agent.self_model)
            continue
        if text == "/cite" or text.startswith("/cite "):
            m = re.fullmatch(r"/cite\s+(\d{1,8}(?:[,，]\d{1,8}){0,3})\s+(.+)", text)
            if not m:
                print("用法 /cite 1,3 你的问题")
                continue
            try:
                refs = [int(x) for x in re.split(r"[,，]", m[1])]
                reply, info = agent.respond(m[2].strip(), references=refs)
            except ValueError as err:
                print(str(err))
                continue
        else:
            reply, info = agent.respond(text)
        print(f"明：{reply}")
        action = info.get("interaction", info["mode"])
        extra = ""
        if action == "safety":
            extra += f"  本机预置 {info['operation']}，未调用模型"
        elif info.get("operation"):
            extra += f"  本机核对 {info['operation']}"
        if info.get("attribution", {}).get("reason") == "address_event":
            extra += "  综合初评敌意、整句与称呼读数后暂停"
        if info.get("retried") and info.get("prefix") and action == "resume":
            extra += "  初稿时间不符，已重试一次，请核对日期"
        if info.get("evidence_turns"):
            extra += "  引用第 " + "、".join(str(v) for v in info["evidence_turns"]) + " 轮"
        if info.get("manual"):
            extra += "  手选原话"
        if info.get("recall_engine") == "memory":
            extra += "  记忆适配器"
        if info.get("recall_engine") == "restriction":
            extra += "  2.5 饮食限制问答"
        if info.get("skipped_selection"):
            extra += "  本轮未使用手选资料"
        print(f"  [{action}] 状态 {info['state']}{extra}")


if __name__ == "__main__":
    main()
