"""本地基座模型的薄封装：4 位量化加载 Qwen2.5-3B-Instruct，提供一个 generate 接口。

所有路径都在 E 盘。模型目录里只有权重和分词器文件，不执行其中的任何代码
（trust_remote_code 保持关闭）。
"""

import os
import time

# transformers 5.x 默认会从 Hugging Face 下载第三方优化内核并执行。本项目只运行本地模型文件
# 和自己的代码，所以必须在导入 transformers 之前关掉它（Windows 上也没有 triton，会直接报错）。
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    LogitsProcessor,
    LogitsProcessorList,
)

from .banwords import BanIndex, token_bytes_of

DEFAULT_MODEL_DIR = r"E:\claude\models\qwen2.5-3b-instruct"


class _BanWordsProcessor(LogitsProcessor):
    """每生成一步，把“选了就会拼出屏蔽词”的 token 的分数设为负无穷。"""

    def __init__(self, index, token_bytes, prompt_len, prefix):
        """
        :param index: BanIndex
        :param token_bytes: 每个 token 的原始字节（下标是 token id）
        :param prompt_len: 提示词的 token 数；这之后的才是模型生成的
        :param prefix: 固定开头（已在提示词里），它的结尾也可能是屏蔽词的前一段
        """
        self.index, self.token_bytes, self.prompt_len = index, token_bytes, prompt_len
        self.prefix = prefix.encode("utf-8")

    def __call__(self, input_ids, scores):
        """transformers 在每一步调用：input_ids 是到目前为止的序列，scores 是下一个 token 的分数。"""
        n = len(self.token_bytes)
        for row in range(input_ids.shape[0]):
            made = input_ids[row, self.prompt_len :].tolist()
            tail = b"".join(self.token_bytes[i] for i in made[-self.index.max_len :] if i < n)
            if len(made) <= self.index.max_len:
                # 只有刚开始生成时，固定开头的结尾才紧挨着生成的内容
                tail = self.prefix + tail
            ids = self.index.banned_ids(tail)
            if ids:
                scores[row, torch.tensor(ids, device=scores.device)] = float("-inf")
        return scores


class LocalLLM:
    """加载一次、反复调用的本地语言模型。"""

    def __init__(
        self,
        model_dir=DEFAULT_MODEL_DIR,
        adapter_dir=None,
        pause_on_insult=False,
        pause_v2=False,
        recall_adapter=None,
        target_head=None,
    ):
        """加载分词器和 4 位量化权重到 GPU。

        :param model_dir: 模型目录（含 config.json、tokenizer.json、safetensors）
        :param adapter_dir: LoRA 适配器目录（lora/train.py 的输出），可省略。
            加载后默认启用；generate 的 use_adapter=False 可以在单次生成里临时关掉它
        :param pause_on_insult: 实验开关，平时用 B，确认直接攻击时临时切到 v8。
            显式给出 adapter_dir 时替代平时的 B。评估、反思和归因始终用原始基座。
        :param pause_v2: 使用逐轮语境归因和暂停后恢复，互斥于第一版。
        :param recall_adapter: v2 专用的资料问答适配器。None 时从基座同级目录探测，
            若有 2.6 适配器，也会探测 2.5 的饮食限制问答。显式传路径时只用所选适配器。
            False 仅对照检索，不加载这两个适配器。显式路径找不到时抛错。
        :param target_head: 语境版独立对象复核分类器。None 自动查找，False 保留之前的分流。
        """
        model_root = os.path.dirname(os.path.abspath(model_dir))
        if pause_on_insult and pause_v2:
            raise ValueError("两版暂停策略不能同时开启")
        if recall_adapter and not pause_v2:
            raise ValueError("资料问答适配器需要启用语境分流")
        if target_head and not pause_v2:
            raise ValueError("对象复核需要启用语境分流")
        if pause_on_insult or pause_v2:
            adapter_dir = adapter_dir or os.path.join(model_root, "dawn-lora-ablB")
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            quantization_config=quant,
            dtype=torch.float16,
            device_map={"": 0},
        )
        self.model.eval()
        self.adapter_dir = adapter_dir
        if adapter_dir:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_dir)
            self.model.eval()
        self.pause_router = None
        if pause_on_insult:
            from .attribution import PauseRouter

            self.pause_router = PauseRouter(
                self,
                os.path.join(model_root, "dawn-attack-head.npz"),
                os.path.join(model_root, "dawn-lora-v8"),
            )
        if pause_v2:
            from .attribution import ContextRouter

            self.pause_router = ContextRouter(
                self,
                os.path.join(model_root, "dawn-context-scope.npz"),
                os.path.join(model_root, "dawn-lora-v8"),
                os.path.join(model_root, "dawn-lora-pause-adapted"),
            )
            auto_recall = recall_adapter is None
            if auto_recall:
                folder = os.path.join(model_root, "dawn-lora-bindings-v26")
                recall_adapter = folder if os.path.isdir(folder) else False
            if recall_adapter:
                self.pause_router.attach_recall(recall_adapter)
                preferred = os.path.join(model_root, "dawn-lora-remember-v25")
                if auto_recall and os.path.isdir(preferred):
                    self.pause_router.attach_recall(preferred, restrictions=True)
            address_file = os.path.join(model_root, "dawn-context-address.npz")
            if os.path.isfile(address_file):
                self.pause_router.attach_address(address_file)
            if target_head is None:
                candidate = os.path.join(model_root, "dawn-context-target.npz")
                target_head = candidate if os.path.isfile(candidate) else False
            if target_head:
                self.pause_router.attach_target(target_head)
        self._token_bytes = None  # 第一次用到屏蔽词时才建
        self._ban_cache = {}
        mem = torch.cuda.memory_allocated() / 2**30
        extra = f"，适配器 {adapter_dir}" if adapter_dir else ""
        if pause_v2:
            extra += "，启用语境分流 v2.7"
            extra += "，已启用贬低对象复核" if self.pause_router.target_params is not None else "，未启用贬低对象复核"
            extra += "，已加载记忆问答适配器" if self.pause_router.memory_adapter else "，资料问答使用基座"
            if self.pause_router.restriction_adapter:
                extra += "，已启用 2.5 饮食限制问答"
            extra += (
                "，已启用称呼复核"
                if self.pause_router.address_params is not None
                else "，未加载称呼复核分类器"
            )
        elif self.pause_router is not None:
            extra += "，启用直接攻击识别与 v8 暂停回复"
        print(f"[模型已加载] 用时 {time.time() - t0:.0f} 秒，显存占用 {mem:.2f} GB{extra}")

    def _ban_index(self, words):
        """取（或建）一组屏蔽词的索引；同一组词只建一次。

        :param words: 屏蔽词元组
        :returns: BanIndex
        """
        if self._token_bytes is None:
            self._token_bytes = token_bytes_of(self.tok)
        if words not in self._ban_cache:
            self._ban_cache[words] = BanIndex(self._token_bytes, words)
        return self._ban_cache[words]

    @torch.no_grad()
    def generate(
        self,
        messages,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.9,
        prefix="",
        banned_words=(),
        use_adapter=True,
    ):
        """根据对话消息生成一段回复。

        :param messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]
        :param max_new_tokens: 最多生成多少个 token
        :param temperature: 采样温度；小于等于 0 时贪心解码（结果确定）
        :param top_p: 核采样阈值
        :param prefix: 固定开头。它被直接接在助手回复的起点之后，模型只能接着往下写，
            所以回复一定以它开头（用来让“设边界”之类的行为不依赖模型是否听从指令）
        :param banned_words: 生成的部分里不允许出现的词。实现见 dawn/banwords.py：
            只挡字面上的词，挡不住换一种说法
        :param use_adapter: 加载了适配器时，False 表示这一次用原始基座生成（评估、反思用）
        :returns: 回复文本，含 prefix（已去掉首尾空白）
        """
        if self.adapter_dir and not use_adapter:
            with self.model.disable_adapter():
                return self._generate(messages, max_new_tokens, temperature, top_p, prefix, banned_words)
        return self._generate(messages, max_new_tokens, temperature, top_p, prefix, banned_words)

    def _generate(self, messages, max_new_tokens, temperature, top_p, prefix, banned_words):
        """generate 的实际实现，参数含义同 generate。"""
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefix
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
        if temperature <= 0:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        if banned_words:
            index = self._ban_index(tuple(banned_words))
            kwargs["logits_processor"] = LogitsProcessorList(
                [_BanWordsProcessor(index, self._token_bytes, inputs["input_ids"].shape[1], prefix)]
            )
        out = self.model.generate(**inputs, **kwargs)
        new_tokens = out[0, inputs["input_ids"].shape[1] :]
        return (prefix + self.tok.decode(new_tokens, skip_special_tokens=True)).strip()
