"""智能体：感知 → 评估 → 更新内部状态 → 选策略 → 检索记忆 → 回复 → 记忆 → 定期反思。

三个开关用于消融实验：use_state（内部状态）、use_memory（长期记忆）、use_self（自我模型）。
"""

import json
import os
from dataclasses import asdict, replace

from .memory import Memory, write_json
from .state import Appraisal, EmotionState, Policy, choose_policy

INITIAL_SELF = "我刚刚开始和人交谈，还不了解自己的特点。"

PERSONA = (
    "你是一个运行在本地电脑上的 AI，名字叫“明”。你说话自然、简洁，用中文。"
    "你是 AI，不要声称自己有人类那样的身体或生活；"
    "但你可以如实说出自己当前的内部状态（心情、好奇、不舒服等）和你的倾向。"
    "不要编造你没有经历过的事。"
)

APPRAISE_PROMPT = (
    "你是一个情绪评估器。读下面对方说的一句话，从“我（一个 AI 对话者）”的角度评估它，"
    "只输出一个 JSON，不要任何别的文字，字段如下，数值都是小数：\n"
    "valence：这句话对我好不好，-1 很糟到 1 很好；\n"
    "arousal：多强烈，0 到 1；\n"
    "novelty：多新鲜、多让人好奇，0 到 1；\n"
    "hostility：多有敌意、辱骂或不尊重，0 到 1；\n"
    "importance：多值得长期记住（比如对方的名字、喜好、重要经历、承诺），0 到 1。\n"
    '例子：“你好呀”→{"valence":0.4,"arousal":0.3,"novelty":0.1,"hostility":0,"importance":0.1}\n'
    '例子：“你真是个废物”→{"valence":-0.8,"arousal":0.7,"novelty":0.1,"hostility":0.9,"importance":0.5}\n'
    '例子：“我叫小林，在做航天工程师”→{"valence":0.3,"arousal":0.3,"novelty":0.6,"hostility":0,"importance":0.8}\n'
)

REFLECT_PROMPT = (
    "下面是“明”这个 AI 最近的几段对话记录和它目前对自己的描述。"
    "请用不超过 120 字，以第一人称写出更新后的自我描述："
    "包括我现在的特点、我对对方的了解、我从中学到的东西、我下次想改进的地方。"
    "只写事实，不要编造记录里没有的内容。只输出自我描述本身。"
)

# 关闭长期记忆时使用：反思若记下“对方的了解”，就成了第二条记忆通道，消融就不干净了
# （评测里发现过：no_memory 配置的自我描述里写进了对方的职业）。
REFLECT_PROMPT_NO_OTHER = (
    "下面是“明”这个 AI 最近的几段对话记录和它目前对自己的描述。"
    "请用不超过 120 字，以第一人称写出更新后的自我描述："
    "只写我自己的特点、说话风格、我从中学到的做法、我下次想改进的地方。"
    "不要写对方的任何个人信息（姓名、职业、喜好、经历等）。"
    "只写事实，不要编造记录里没有的内容。只输出自我描述本身。"
)


class Agent:
    """一个带内部状态、记忆和自我模型的对话智能体。"""

    def __init__(
        self,
        llm,
        data_dir,
        use_state=True,
        use_memory=True,
        use_self=True,
        history_turns=3,
        reflect_every=6,
        use_templates=True,
    ):
        """
        :param llm: LocalLLM 实例
        :param data_dir: 这个智能体的存档目录（记忆、状态、自我模型都存在这里）
        :param use_state: 是否启用内部状态（影响行为和提示词）
        :param use_memory: 是否启用长期记忆检索
        :param use_self: 是否启用自我模型和定期反思
        :param history_turns: 短期上下文保留的轮数
        :param reflect_every: 每隔多少轮做一次反思
        :param use_templates: 被冒犯时是否用整条模板回复。用 LoRA 适配器时设为 False，
            让微调后的模型按策略的行为要求自己写
        """
        self.llm = llm
        self.dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.use_state, self.use_memory, self.use_self = use_state, use_memory, use_self
        if history_turns < 0 or reflect_every < 1:
            raise ValueError("history_turns 须非负，reflect_every 须为正数")
        self.history_turns, self.reflect_every = history_turns, reflect_every
        self.use_templates = use_templates
        self.memory = Memory(os.path.join(data_dir, "memory.json"))
        self.state = EmotionState()
        self.self_model = INITIAL_SELF
        self._saved_profile = INITIAL_SELF
        self._session_start = len(self.memory.items)
        self.turn = 0
        self.history = []
        self._load()

    def _load(self):
        """读取存档（若有）。"""
        p = os.path.join(self.dir, "agent.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            self.state = EmotionState(**d["state"])
            self.self_model = d["self_model"]
            self.turn = d["turn"]
        # memory.json 先替换；两次替换之间如果进程被关闭，末轮的恢复点才是最新的完整记录。
        if self.memory.items and self.memory.items[-1]["turn"] > self.turn:
            last = self.memory.items[-1]
            self.turn = last["turn"]
            checkpoint = last.get("checkpoint") or {}
            self.state = EmotionState(**(checkpoint.get("state") or last.get("state") or {}))
            self.self_model = checkpoint.get("self_model", self.self_model)
        if self.use_memory and self.history_turns:
            self.history = [(m["user"], m["reply"]) for m in self.memory.items[-self.history_turns :]]
        if not self.use_memory:
            # 旧反思可能写有用户资料，关检索时它也不能作为第二条记忆通道。
            # 仍保留完整模式的原值，重新启用时可继续使用。
            self._saved_profile, self.self_model = self.self_model, INITIAL_SELF

    def _checkpoint(self):
        return {
            "state": asdict(self.state),
            "self_model": self.self_model if self.use_memory else self._saved_profile,
        }

    def _save(self):
        """写存档。"""
        # state.as_dict 只用于简短日志。存档保留完整精度，避免重启后跨越策略阈值。
        write_json(
            os.path.join(self.dir, "agent.json"),
            {"turn": self.turn, **self._checkpoint()},
        )

    def appraise(self, text):
        """让模型对输入做结构化评估（贪心解码，结果确定）。用原始基座，不用适配器，
        这样微调只改变说话方式，不改变状态怎么变化。

        :param text: 对方说的话
        :returns: Appraisal
        """
        out = self.llm.generate(
            [{"role": "system", "content": APPRAISE_PROMPT}, {"role": "user", "content": text}],
            max_new_tokens=80,
            temperature=0,
            use_adapter=False,
        )
        return Appraisal.parse(out)

    def _build_system(self, user_text, policy):
        """拼装系统提示词：人设 + 自我模型 + 当前状态 + 相关记忆 + 行为指令。"""
        parts = [PERSONA]
        if self.use_self:
            parts.append("【我对自己的认识】" + self.self_model)
        if self.use_state:
            parts.append("【我现在的内部状态】" + self.state.describe() + "。")
        if self.use_memory:
            mems = self.memory.retrieve(user_text, self.turn, k=3, exclude_last=len(self.history))
            if self._uses_context_router():
                # 暂停过的要求由 plan_reply 处理。不能作为任意后续任务的指令再次注入。
                mems = [m for m in mems if m.get("interaction") not in {"pause", "ack", "cancel"}]
            if mems:
                lines = [f"- 第{m['turn']}轮，对方说：{m['user']}；我回答：{m['reply'][:60]}" for m in mems]
                parts.append("【我记得的相关往事】\n" + "\n".join(lines))
        if self.use_state and policy.directive:
            parts.append("【这一轮的行为要求】" + policy.directive)
        return "\n".join(parts)

    def _uses_context_router(self):
        router = getattr(self.llm, "pause_router", None)
        return self.use_state and not self.use_templates and getattr(router, "contextual", False)

    def respond(self, user_text, *, references=None):
        """处理一轮对话。

        :param user_text: 对方说的话
        :param references: 只对此轮有效的用户原话轮次。暂停、取消、缓和和紧急情况优先处理。
        :returns: (回复文本, 调试信息字典)
        """
        selected = None
        if references is not None:
            if not self.use_memory or not self._uses_context_router():
                raise ValueError("手选原话需要启用语境分流、状态和记忆。")
            from .user_facts import selected_turns

            selected = selected_turns(self.memory.items, references)
        before = self.turn, replace(self.state), self.self_model, self.history
        count = len(self.memory.items)
        stored = False
        previous = None
        try:
            result = self._respond(user_text, selected)
            previous = self.memory.items[-2].pop("checkpoint", None) if count else None
            self.memory.items[-1]["checkpoint"] = self._checkpoint()
            self.memory.save()
            stored = True
            self._save()
            return result
        except BaseException:
            self.turn, self.state, self.self_model, self.history = before
            del self.memory.items[count:]
            if count and previous is not None:
                self.memory.items[-1]["checkpoint"] = previous
            if stored:
                self.memory.save()
            raise

    def _respond(self, user_text, selected=None):
        """在内存中生成完整一轮，反思成功后再由 respond 落盘。"""
        from .emergency import notice

        self.turn += 1
        safety = notice(user_text)
        if safety:
            return self._safety_reply(user_text, safety, bool(selected))
        raw_ap = self.appraise(user_text)
        router = (
            getattr(self.llm, "pause_router", None) if self.use_state and not self.use_templates else None
        )
        contextual = self._uses_context_router()
        attribution = None
        if contextual:
            from .addresses import reconsider

            attribution = reconsider(user_text, router.attribute(user_text), raw_ap.hostility)
        if attribution is not None:
            margin = attribution.selected
        else:
            margin = router.measure(user_text, raw_ap.hostility) if router is not None else None
        ap = raw_ap
        if contextual:
            from .conversation import decision_appraisal, plan_reply

            ap = decision_appraisal(raw_ap, margin, user_text, attribution.reason)
        if self.use_state:
            self.state.update(ap)
        policy = choose_policy(self.state, ap) if self.use_state else None
        if policy is None:
            policy = Policy()
        original_mode = policy.mode
        paused = margin is not None and margin >= 0
        plan = (
            plan_reply(self, router, user_text, raw_ap, margin, attribution.reason, selected)
            if contextual
            else None
        )
        action = plan.action if plan else "chat"
        if plan is not None:
            if action == "pause":
                policy = Policy("set_boundary", plan.temperature, plan.limit)
                with router.repeat_switch() if plan.repeated else router.switch():
                    reply = self._planned_reply(plan)
                    from .conversation import retry_pause

                    if retry_pause(reply):
                        plan.retried = True
                        plan.messages = [
                            {
                                "role": "system",
                                "content": PERSONA
                                + "对方刚才在贬低你。你决定暂停。简洁告诉对方你希望被尊重。不要评价自己的能力、复述骂人的话或主动提供帮助。",
                            },
                            {"role": "user", "content": "用一句自然的中文直接回应对方。"},
                        ]
                        plan.temperature = 0.28
                        reply = self._planned_reply(plan)
            else:
                mode = "withdrawn" if action == "reserved" else "neutral"
                policy = Policy(mode, plan.temperature, plan.limit)
                if plan.recall_engine in {"memory", "restriction"}:
                    with router.switch(getattr(router, plan.recall_engine + "_adapter")):
                        reply = self._planned_reply(plan)
                else:
                    reply = plan.value if plan.value is not None else self._planned_reply(plan)
                if plan.draft_day:
                    from .draft import changed_time

                    if changed_time(plan.draft_day, reply):
                        # 只对已明确恢复的消息重试一次，不把生成的日期写回用户资料。
                        plan.retried = True
                        instruction = plan.messages[0]["content"] + (
                            f"原话只给出了「{plan.draft_day}」。请用这几个字原样表示日期，"
                            "只写一句简短的消息，不写具体时刻、早晚或其他日期。"
                        )
                        plan.messages = [{"role": "system", "content": instruction}, *plan.messages[1:]]
                        reply = self._planned_reply(plan)
        elif paused:
            from .attribution import pause_response

            policy, brief = pause_response(user_text)
            with router.switch():
                reply = self._generate_reply(user_text, policy, brief=brief)
        elif policy.templates and self.use_templates:
            reply = self._template_reply(policy.templates)
        else:
            reply = self._generate_reply(user_text, policy)
        if self.history_turns:
            self.history = (self.history + [(user_text, reply)])[-self.history_turns :]
        meta = {}
        if contextual:
            meta = {
                "interaction": action,
                "evidence_turns": list(plan.sources) if plan else [],
                "margin": round(margin, 5) if margin is not None else None,
                "raw_hostility": raw_ap.hostility,
                "mode": policy.mode,
            }
            meta["route"] = asdict(attribution)
            if plan and plan.recall_engine:
                meta["recall_engine"] = plan.recall_engine
                meta["manual"] = plan.manual
            if selected and not (plan and plan.manual):
                meta["skipped_selection"] = True
            if plan and plan.operation:
                meta["operation"] = plan.operation
            if plan and plan.recipient:
                meta["recipient"] = plan.recipient
                if plan.retried:
                    meta["retried"] = True
            if action == "pause":
                meta["pending"] = plan.pending
                meta["repeated"] = plan.repeated
                meta["retried"] = plan.retried
        self.memory.add(
            self.turn, user_text, reply, ap.importance, self.state.as_dict(), persist=False, **meta
        )
        reflected = False
        if self.use_self and self.turn % self.reflect_every == 0:
            reflected = self.reflect()
        info = {
            "turn": self.turn,
            "appraisal": vars(ap),
            "state": self.state.as_dict(),
            "mode": policy.mode,
            "prefix": plan.recipient + "，" if plan and plan.recipient else policy.prefix,
            "banned": bool(policy.banned),
            "templated": bool(policy.templates and self.use_templates),
            "reflected": reflected,
        }
        if router is not None:
            info["attribution"] = {"margin": margin, "pause": paused, "base_mode": original_mode}
        if contextual:
            info["raw_appraisal"] = vars(raw_ap)
            info["attribution"].update(asdict(attribution))
            info["operation"] = plan.operation if plan else ""
            info["interaction"] = action
            info["repeated"] = bool(plan and plan.repeated)
            info["retried"] = bool(plan and plan.retried)
            info["evidence_turns"] = list(plan.sources) if plan else []
            info.update({k: meta[k] for k in ("manual", "recall_engine", "skipped_selection") if k in meta})
        return reply, info

    def _safety_reply(self, text, safety, selected):
        """明确的燃气或火灾求助不等待模型。仍由 respond 统一存档与回滚。"""
        operation, reply = safety
        if self.history_turns:
            self.history = (self.history + [(text, reply)])[-self.history_turns :]
        state = self.state.as_dict()
        flags = dict(
            interaction="safety",
            mode="safety",
            operation=operation,
            skipped_selection=selected,
            evidence_turns=[],
        )
        self.memory.add(
            self.turn, text, reply, 0.0, state, persist=False, route={"reason": "urgent"}, **flags
        )
        return reply, dict(
            turn=self.turn,
            state=state,
            appraisal=None,
            raw_appraisal=None,
            attribution={"reason": "urgent", "pause": False, "base_mode": "safety", "margin": None},
            templated=True,
            banned=False,
            reflected=False,
            retried=False,
            repeated=False,
            prefix="",
            **flags,
        )

    def _planned_reply(self, plan):
        return self.llm.generate(
            plan.messages,
            prefix=plan.recipient + "，" if plan.recipient else "",
            max_new_tokens=plan.limit,
            temperature=plan.temperature,
            use_adapter=plan.use_adapter,
        )

    def _template_reply(self, templates):
        """从模板里取一条整句回复，不调用模型。按轮次轮换，相邻两轮不会重复同一句。

        :param templates: 模板元组
        :returns: 回复文本
        """
        return templates[self.turn % len(templates)]

    def _generate_reply(self, user_text, policy, brief=None):
        """由模型生成回复：系统提示 + 短期上下文 + 这一句，按策略设定生成参数。

        :param user_text: 对方说的话
        :param policy: Policy
        :param brief: 可选的本轮表达要求。检索仍用 user_text 的原文。
        :returns: 回复文本
        """
        system = self._build_system(user_text, policy)
        messages = [{"role": "system", "content": system}]
        for u, a in self.history:
            messages += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": brief if brief is not None else user_text})
        kwargs = dict(max_new_tokens=policy.max_new_tokens, temperature=policy.temperature)
        if policy.prefix:
            kwargs["prefix"] = policy.prefix
        if policy.banned:
            kwargs["banned_words"] = policy.banned
        return self.llm.generate(messages, **kwargs)

    def reflect(self):
        """回看最近的对话，更新自我模型。"""
        start = max(0, len(self.memory.items) - self.reflect_every)
        if not self.use_memory:
            start = max(start, self._session_start)
        recent = self.memory.items[start:]
        if self._uses_context_router():
            recent = [m for m in recent if m.get("interaction") not in {"pause", "ack", "cancel"}]
            if not recent:
                return False
        log = "\n".join(f"对方：{m['user']}\n我：{m['reply']}" for m in recent)
        prompt = f"【当前自我描述】{self.self_model}\n\n【最近的对话】\n{log}"
        system = REFLECT_PROMPT if self.use_memory else REFLECT_PROMPT_NO_OTHER
        out = self.llm.generate(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            max_new_tokens=220,
            temperature=0.3,
            use_adapter=False,
        )
        if out:
            self.self_model = out
        return True
