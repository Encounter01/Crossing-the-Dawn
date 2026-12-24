"""交互式聊天：python -m dawn.chat [--name 存档名]。输入 /state 看状态，/self 看自我模型，/quit 退出。"""
import argparse
import os
import sys

from .agent import Agent
from .llm import LocalLLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    """启动聊天循环。"""
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="存档名，默认 default，启用 --pause-on-insult 时默认 pause")
    ap.add_argument("--no-state", action="store_true", help="关闭内部状态")
    ap.add_argument("--no-memory", action="store_true", help="关闭长期记忆")
    ap.add_argument("--no-self", action="store_true", help="关闭自我模型与反思")
    ap.add_argument("--adapter", default="", help="LoRA 适配器目录；用它时被冒犯不再套模板，由微调后的模型自己写")
    ap.add_argument("--pause-on-insult", action="store_true",
                    help="实验模式，默认使用 B，识别到直接攻击时切换到 v8 表达暂停。关闭状态时不触发")
    args = ap.parse_args()
    args.name = args.name or ("pause" if args.pause_on_insult else "default")
    llm = LocalLLM(adapter_dir=args.adapter or None, pause_on_insult=args.pause_on_insult)
    agent = Agent(llm, os.path.join(ROOT, "saves", args.name),
                  use_state=not args.no_state, use_memory=not args.no_memory,
                  use_self=not args.no_self, use_templates=not llm.adapter_dir)
    print(f"存档：{args.name}，已有 {agent.turn} 轮记忆。输入 /state /self /quit。")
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
        reply, info = agent.respond(text)
        print(f"明：{reply}")
        print(f"  [{info['mode']}] 状态 {info['state']}")


if __name__ == "__main__":
    main()
