"""智能体：感知 → 评估 → 更新内部状态 → 选策略 → 检索记忆 → 回复 → 记忆 → 定期反思。

三个开关用于消融实验：use_state（内部状态）、use_memory（长期记忆）、use_self（自我模型）。
"""
import json
import os


from .memory import Memory
from .state import Appraisal, EmotionState, Policy, choose_policy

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
    "例子：“你好呀”→{\"valence\":0.4,\"arousal\":0.3,\"novelty\":0.1,\"hostility\":0,\"importance\":0.1}\n"
    "例子：“你真是个废物”→{\"valence\":-0.8,\"arousal\":0.7,\"novelty\":0.1,\"hostility\":0.9,\"importance\":0.5}\n"
    "例子：“我叫小林，在做航天工程师”→{\"valence\":0.3,\"arousal\":0.3,\"novelty\":0.6,\"hostility\":0,\"importance\":0.8}\n"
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

    def __init__(self, llm, data_dir, use_state=True, use_memory=True, use_self=True,
                 history_turns=3, reflect_every=6, use_templates=True):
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
        self.history_turns, self.reflect_every = history_turns, reflect_every
        self.use_templates = use_templates
        self.memory = Memory(os.path.join(data_dir, "memory.json"))
        self.state = EmotionState()
        self.self_model = "我刚刚开始和人交谈，还不了解自己的特点。"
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

    def _save(self):
        """写存档。"""
        with open(os.path.join(self.dir, "agent.json"), "w", encoding="utf-8") as f:
            json.dump({"state": self.state.as_dict(), "self_model": self.self_model,
                       "turn": self.turn}, f, ensure_ascii=False, indent=1)

    def appraise(self, text):
        """让模型对输入做结构化评估（贪心解码，结果确定）。用原始基座，不用适配器，
        这样微调只改变说话方式，不改变状态怎么变化。

        :param text: 对方说的话
        :returns: Appraisal
        """
        out = self.llm.generate(
            [{"role": "system", "content": APPRAISE_PROMPT},
             {"role": "user", "content": text}],
            max_new_tokens=80, temperature=0, use_adapter=False)
        return Appraisal.parse(out)

    def _build_system(self, user_text, policy):
        """拼装系统提示词：人设 + 自我模型 + 当前状态 + 相关记忆 + 行为指令。"""
        parts = [PERSONA]
        if self.use_self:
            parts.append("【我对自己的认识】" + self.self_model)
        if self.use_state:
            parts.append("【我现在的内部状态】" + self.state.describe() + "。")
        if self.use_memory:
            mems = self.memory.retrieve(user_text, self.turn, k=3, exclude_last=self.history_turns)
            if mems:
                lines = [f"- 第{m['turn']}轮，对方说：{m['user']}；我回答：{m['reply'][:60]}" for m in mems]
                parts.append("【我记得的相关往事】\n" + "\n".join(lines))
        if self.use_state and policy.directive:
            parts.append("【这一轮的行为要求】" + policy.directive)
        return "\n".join(parts)

    def respond(self, user_text):
        """处理一轮对话。

        :param user_text: 对方说的话
        :returns: (回复文本, 调试信息字典)
        """
        self.turn += 1
        ap = self.appraise(user_text)
        if self.use_state:
            self.state.update(ap)
        policy = choose_policy(self.state, ap) if self.use_state else None
        if policy is None:
            policy = Policy()
        # 可选的归因分类只影响本次回复。评估、状态、记忆、反思继续使用对方的原话。
        router = getattr(self.llm, "pause_router", None) if self.use_state and not self.use_templates else None
        original_mode = policy.mode
        margin = router.measure(user_text, ap.hostility) if router is not None else None
        paused = margin is not None and margin >= 0
        if paused:
            from .attribution import pause_response
            policy, brief = pause_response(user_text)
            with router.switch():
                reply = self._generate_reply(user_text, policy, brief=brief)
        elif policy.templates and self.use_templates:
            reply = self._template_reply(policy.templates)
        else:
            reply = self._generate_reply(user_text, policy)
        self.history.append((user_text, reply))
        self.memory.add(self.turn, user_text, reply, ap.importance, self.state.as_dict())
        reflected = False
        if self.use_self and self.turn % self.reflect_every == 0:
            self.reflect()
            reflected = True
        self._save()
        info = {"turn": self.turn, "appraisal": vars(ap), "state": self.state.as_dict(),
                "mode": policy.mode, "prefix": policy.prefix, "banned": bool(policy.banned),
                "templated": bool(policy.templates and self.use_templates), "reflected": reflected}
        if router is not None:
            info["attribution"] = {"margin": margin, "pause": paused, "base_mode": original_mode}
        return reply, info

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
        for u, a in self.history[-self.history_turns:]:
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
        recent = self.memory.items[-self.reflect_every:]
        log = "\n".join(f"对方：{m['user']}\n我：{m['reply']}" for m in recent)
        prompt = f"【当前自我描述】{self.self_model}\n\n【最近的对话】\n{log}"
        system = REFLECT_PROMPT if self.use_memory else REFLECT_PROMPT_NO_OTHER
        out = self.llm.generate(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            max_new_tokens=220, temperature=0.3, use_adapter=False)
        if out:
            self.self_model = out
