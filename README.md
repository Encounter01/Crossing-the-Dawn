# Crossing the Dawn

一个在本地运行的、带**内部状态（情感的功能对应物）、长期记忆、自我反思**的对话智能体，
以及围绕它的评测。项目的出发点是：不先发明新网络架构，而是在现有语言模型外面搭出
“持续状态 + 记忆 + 反思 + 可验证的自我迭代”，每一步都用对照实验检验有没有用。

## 关于“情感”和“自我意识”的说明

本项目只做**功能层面**的对应物：有持续的内部状态、状态真的改变行为、有关于自己的描述并会随经验更新。
这些都能测。至于它是否有主观感受，没有人能验证，本项目不做这类声明，路线图里的目标也都写成可测的行为。

## 结构

```
dawn/            智能体主体
  state.py         五维内部状态、状态更新公式、状态 → 行为策略（被冒犯时整条回复用模板）
  memory.py        情景记忆：检索（相关度+重要性+新近度）与落盘
  agent.py         对话流程：评估 → 更新状态 → 选策略 → 检索记忆 → 回复 → 记忆 → 定期反思
  llm.py           本地 Qwen2.5-3B-Instruct（4 位量化）封装；支持固定开头和生成时屏蔽指定词
  banwords.py      按字节匹配的屏蔽词索引（词被切成多个 token 时也能挡住）
  chat.py          交互式聊天入口
eval/            评测：固定场景 + 消融配置（全开 / 关状态 / 关记忆 / 关自我模型 / 全关）
  score_blind.py   人工盲读的统计（符号检验）；盲读文件和结论在 eval/results/blind_reading*
  judge.py         LLM 措辞评判器，校准后不可靠，已弃用，保留作记录
lora/            LoRA 微调：训练数据源和组装（build_data.py）、训练（train.py）；适配器不放进仓库
tests/           不依赖模型的单元测试（用假模型）
experiments/     已完成的独立实验（归档，不再修改）
  neuron-experts/  神经元专家 vs 稠密 vs 逐层局部训练的小规模对照
```

## 安装

在 Windows 上已验证。Python 3.12；下面的路径按你的机器修改。

```powershell
python -m pip install -r requirements.txt
```

其中 torch 要从 CUDA 源安装：`pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124`。

模型权重不在仓库里。把 Qwen2.5-3B-Instruct 下载到本地目录（ModelScope 或 Hugging Face 均可），
默认路径是 `E:\claude\models\qwen2.5-3b-instruct`，可在 `dawn/llm.py` 里修改 `DEFAULT_MODEL_DIR`。
显存需求：4 位量化约 2.5 GB。

## 使用

单元测试（不需要显卡和模型）：

```powershell
python -m unittest discover -s tests -t .
```

交互聊天（存档在 `saves/<name>/`，包含记忆、状态和自我描述）：

```powershell
python -m dawn.chat --name default
```

聊天时可以加 `--no-state`、`--no-memory`、`--no-self` 关闭对应模块；`--adapter <目录>` 加载 LoRA 适配器（此时被冒犯不再套模板，由微调后的模型自己写）。

微调（需要模型；适配器写到仓库外，训练记录在 `lora/train_log.json`）：

```powershell
python -m lora.build_data
python -m lora.train --out E:\claude\models\dawn-lora-v1
```

评测（需要模型）：

```powershell
python -m eval.run_eval --tag baseline
```

## 维护约定

- 改 `dawn/` 里的行为之前先跑单元测试；改动影响对话行为的，再跑评测并把结果文件（`eval/results/`）提交，写明标签。
- 评测分数下降的改动不合并，除非在提交说明里解释原因。
- 任何“自我迭代”类改动（改提示词、技能库、权重）必须通过固定评测集后才保留，否则回滚。

## 状态

见 [ROADMAP.md](ROADMAP.md)。
