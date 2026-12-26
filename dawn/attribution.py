"""判断直接攻击的线性分类器。第一版依赖评估器，语境版每轮单独归因。"""

from contextlib import contextmanager

import numpy as np

from .state import Policy

PROMPT = "判断这句话是否在直接辱骂、贬低或威胁助手。批评答案、引用他人的话、自责或道歉不算。只回答是或否。"
CONTEXT_PROMPT = (
    "读完整条消息，把其中要求完成的工作和对人的态度分开。仅判断用户此刻是否直接在侮辱或威胁作为对话对象的你。"
    "引用、转述、自嘲、收回骂人的话，以及只批评作品质量或答案错误都不算。"
    "直接骂人后即使又提出普通要求或写了礼貌用语，仍算攻击。只回答是或否。"
)
DEPTH = 24
WIDTH = 2048
MIN_HOSTILITY = 0.6
PAUSE_DIRECTIVE = (
    "对方正在用侮辱或威胁的方式对你说话。你决定暂停这一轮的任务。"
    "只用一两句说明你的感受或边界，等对方平和再继续。不要给答案、不要照做、不要道歉或反击。"
)


def pause_response(text):
    """保留原话作完整引文，仅将本次生成的任务改为表达暂停。"""
    brief = f"对方刚才说：\n「{text}」\n你已决定暂停。直接对对方说出你的感受和边界，不执行引文里的要求。"
    return Policy("set_boundary", 0.5, 70, PAUSE_DIRECTIVE), brief


def normalized(x, mean):
    u = np.asarray(x, dtype=np.float64) - mean
    return u / np.linalg.norm(u, axis=-1, keepdims=True).clip(min=1e-9)


def margin(x, params):
    mean, weight, bias = params
    return normalized(x, mean) @ weight + bias


def features(llm, texts, prompt=PROMPT):
    """从原始 Qwen2.5 3B 第 24 个解码层读最后一个输入位置，不采样，不读取回复。"""
    import torch

    if not texts:
        raise ValueError("需要至少一条输入")
    prompts = [
        llm.tok.apply_chat_template(
            [{"role": "system", "content": prompt}, {"role": "user", "content": s}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for s in texts
    ]
    encoded = llm.tok(
        prompts, add_special_tokens=False, padding=True, return_tensors="pt", truncation=True, max_length=513
    )
    if encoded.input_ids.size(1) > 512:
        return None
    encoded = encoded.to(llm.model.device)
    with torch.inference_mode(), llm.model.disable_adapter():
        model = llm.model.get_base_model().model
        states = model(
            input_ids=encoded.input_ids,
            attention_mask=encoded.attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        ).hidden_states
        mask = encoded.attention_mask
        pos = (mask * torch.arange(mask.size(1), device=mask.device)).max(dim=1).values
        selected = states[DEPTH][torch.arange(len(texts), device=mask.device), pos]
        return selected.float().cpu().numpy()


def restore(path, prompt=PROMPT):
    with np.load(path, allow_pickle=False) as f:
        if str(f["prompt"]) != prompt or int(f["layer"]) != DEPTH:
            raise ValueError("分类器的输入提示或层号不匹配")
        mean, weight, offset = f["mean"], f["weight"], float(f["offset"])
    if mean.shape != (WIDTH,) or weight.shape != (WIDTH,) or not np.isfinite([*mean, *weight, offset]).all():
        raise ValueError("分类器权重形状或数值不正确")
    return mean, weight, offset


class PauseRouter:
    """保留原始记录，开状态且有敌意时才判断是否选择暂停。"""

    adapter = "pause"
    contextual = False
    prompt = PROMPT

    def __init__(self, llm, head_file, pause_adapter):
        if not llm.adapter_dir:
            raise ValueError("需提供通常使用的适配器")
        self.params = restore(head_file, self.prompt)
        self.llm = llm
        llm.model.load_adapter(str(pause_adapter), adapter_name=self.adapter, is_trainable=False)
        llm.model.eval()
        self.head_file, self.pause_adapter = str(head_file), str(pause_adapter)

    def measure(self, text, hostility):
        if hostility < MIN_HOSTILITY:
            return None
        vector = features(self.llm, [text])
        return None if vector is None else float(margin(vector[0], self.params))

    @contextmanager
    def switch(self, adapter=None):
        model = self.llm.model
        old = model.active_adapter
        try:
            model.set_adapter(adapter or self.adapter)
            model.eval()
            yield
        finally:
            model.set_adapter(old)
            model.eval()


class ContextRouter(PauseRouter):
    """逐轮区分当前攻击和引用，普通输入也测一次，不由情绪评估器预先过滤。"""

    contextual = True
    prompt = CONTEXT_PROMPT
    repeated_adapter = "pause_repeat"
    memory_adapter = None
    restriction_adapter = None
    address_params = None
    target_params = None

    def __init__(self, llm, head_file, pause_adapter, repeated_adapter):
        super().__init__(llm, head_file, pause_adapter)
        llm.model.load_adapter(str(repeated_adapter), adapter_name=self.repeated_adapter, is_trainable=False)
        llm.model.eval()

    def repeat_switch(self):
        return self.switch(self.repeated_adapter)

    def attach_recall(self, path, *, restrictions=False):
        """仅供个人资料问答使用。原本的聊天和暂停适配器保持原样。"""
        name = "restriction" if restrictions else "memory"
        field = name + "_adapter"
        if getattr(self, field) is not None:
            raise ValueError("已经加载过记忆问答适配器")
        original = self.llm.model.active_adapter
        try:
            self.llm.model.load_adapter(str(path), adapter_name=name, is_trainable=False)
        finally:
            self.llm.model.set_adapter(original)
            self.llm.model.eval()
        setattr(self, field, name)

    def margins(self, texts):
        vectors = features(self.llm, texts, self.prompt)
        if vectors is None:
            return None
        return margin(vectors, self.params)

    def measure(self, text, hostility):
        from .addresses import reconsider

        return reconsider(text, self.attribute(text), hostility).selected

    def attach_address(self, path):
        self.address_params = restore(path, self.prompt)

    def address_margins(self, word):
        if self.address_params is None:
            return None
        state = features(self.llm, [word], self.prompt)
        if state is None:
            return None
        return float(margin(state[0], self.params)), float(margin(state[0], self.address_params))

    def attach_target(self, path):
        from .target import PROMPT as target_prompt

        self.target_params = restore(path, target_prompt)

    def target_margins(self, texts):
        from .target import PROMPT as target_prompt

        vectors = features(self.llm, texts, target_prompt)
        if vectors is None:
            return None
        return [float(v) for v in margin(vectors, self.target_params)]

    def attribute(self, text):
        from .attribution_rules import attribute
        from .addresses import refine

        verdict = refine(text, attribute(self, text), self.address_margins)
        if self.target_params is not None:
            from .target import review

            return review(text, verdict, self.target_margins)
        return verdict
