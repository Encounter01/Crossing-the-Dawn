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
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEFAULT_MODEL_DIR = r"E:\claude\models\qwen2.5-3b-instruct"


class LocalLLM:
    """加载一次、反复调用的本地语言模型。"""

    def __init__(self, model_dir=DEFAULT_MODEL_DIR):
        """加载分词器和 4 位量化权重到 GPU。

        :param model_dir: 模型目录（含 config.json、tokenizer.json、safetensors）
        """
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
        mem = torch.cuda.memory_allocated() / 2**30
        print(f"[模型已加载] 用时 {time.time() - t0:.0f} 秒，显存占用 {mem:.2f} GB")

    @torch.no_grad()
    def generate(self, messages, max_new_tokens=256, temperature=0.7, top_p=0.9):
        """根据对话消息生成一段回复。

        :param messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]
        :param max_new_tokens: 最多生成多少个 token
        :param temperature: 采样温度；小于等于 0 时贪心解码（结果确定）
        :param top_p: 核采样阈值
        :returns: 回复文本（已去掉首尾空白）
        """
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
        if temperature <= 0:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        out = self.model.generate(**inputs, **kwargs)
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self.tok.decode(new_tokens, skip_special_tokens=True).strip()
