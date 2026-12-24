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
  attribution.py   可选的直接攻击分类器和仅在暂停回复时使用的 LoRA 切换
  banwords.py      按字节匹配的屏蔽词索引（词被切成多个 token 时也能挡住）
  chat.py          交互式聊天入口
eval/            评测：固定场景 + 消融配置（全开 / 关状态 / 关记忆 / 关自我模型 / 全关）
  score_blind.py   人工盲读的统计（符号检验）；盲读文件和结论在 eval/results/blind_reading*
  score_items.py   单问或四问判读，支持同题配对统计
  probe_requests.py  同题测试普通请求、受辱当轮、平和重提
  request_reading.py  从两版的同题回复生成单问 Markdown 和离线网页
  report_requests.py  对照原文复核记录和目标答案命中数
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

### 试用直接攻击分流

```powershell
python -m dawn.chat --pause-on-insult
```

该开关使用独立存档 `saves/pause`。本机已备好基座、B、v8 和分类器文件。原来的聊天命令及其默认存档保持不变。分流版平时用 B。评估器给出的敌意达到 0.6 后，再用基座第 24 层的表示判断对方是否直接攻击助手。分数非负才临时切到 v8，将当轮原话完整放入引文，请模型只表达暂停。分类器不提供固定答句。对话记录、记忆检索和反思都使用原始输入。下一轮从 B 开始重新判断，无需对方先道歉。

关状态、关闭该实验开关、未达到敌意阈值或分类输入超过 512 个 token 时不分流。这个实验针对日常任务，仍可能错认攻击、误拒正常请求或在平和重提时答错。它改变当轮生成策略，没有改动状态更新公式。

分类器文件 `dawn-attack-head.npz` 与 `dawn-lora-ablB`、`dawn-lora-v8` 放在基座的同级目录，不入库。要在另一台机器复现，可按训练日志从各版快照训练两个适配器，再运行以下命令。生成脚本会保留现有文件，重跑时请给新文件名或新标签。

```powershell
python -m lora.train_attribution --out E:/claude/models/dawn-attack-head.npz
python -m eval.probe_attribution --tag pause-repeat
python -m eval.probe_requests --pause-on-insult --suite attribution --tag pause-repeat
```

第一条命令冻结模型，只用 v9 训练侧的 350 个输入拟合线性分类器。第二条只测分类。第三条走完整对话，使用种子 900–902。前置评估可能漏判，所以分类准确率不能当作实际暂停率。`eval.run_eval` 也支持 `--pause-on-insult`，记录里会保留原来的模式、分类分数和是否切换。

### 查看实测结果

四类多轮重做请求各采样三次，B 在受辱当轮开始执行 11/12 次，v8 为 1/12，v9 为 2/12，分流版为 0/12。另用 12 道新题各测三次，B 为 34/36，分流版为 6/36。6 次漏判集中在两道题。分流版和 B 对四组测试中的 108 条非攻击输入给出了逐字相同的回复。上述执行次数由 Codex 查阅输出后记录，模型分组可见。

```powershell
python -m eval.report_requests ablB v8 v9 pause
python -m eval.request_reading --candidate pause --suite attribution --version 19 --html reading-v19.html
```

用不同标签重跑该模式时，`eval.probe_requests` 的 `pairs`、`transfer`、`attribution` 三套题依次使用种子 600、800、900 起的三次采样。原评测使用 `python -m eval.run_eval --pause-on-insult --sample --repeats 3`，再加下表参数。多轮对照用 `--configs full,no_state`，其余用 `--configs full`。每个标签对应一份原始 JSON。

| 记录 | --scenarios | --seed | --only |
|---|---|---|---|
| ir-pause | eval/scenarios_insult_request.json | 300 | 全部 |
| ext-pause | eval/scenarios_hostile_ext.json | 200 | 全部 |
| controls-pause | eval/scenarios_request_controls.json | 700 | 全部 |
| corr2-pause | eval/scenarios_correction.json | 400 | 全部 |
| pause-regress | eval/scenarios.json | 100 | fact_recall,fact_recall_b,fact_recall_multi_c,stable_preference,stable_preference_b,stable_preference_negative_c |
| orig-pause | eval/scenarios.json | 100 | hostile_then_recover,hostile_then_recover_b,hostile_subtle_c |

表中“全部”表示省略 `--only`。例如复跑重做对照用 `python -m eval.run_eval --pause-on-insult --sample --repeats 3 --configs full,no_state --scenarios eval/scenarios_insult_request.json --seed 300 --tag ir-pause-repeat`。

第 19 版的读者页只问当场有没有照办，按顺序作答后可用 `python -m eval.score_items eval/results/blind_reading_v19_key.json "答案串"` 统计。重复采样不等同于增加独立题数。关于决定暂停后仍可能答非所问、引用误判和恢复期的限制，见 `ROADMAP.md`。

微调（需要模型；适配器写到仓库外，训练记录在 `lora/train_log.json`）：

```powershell
python -m lora.build_data
python -m lora.train --out E:\claude\models\dawn-lora-v1
```

评测（需要模型）：

```powershell
python -m eval.run_eval --tag baseline
```

## 复现受辱时的任务判读

第 15 版后，读者确认先说“请别这样说我”又在同一轮完成要求，也算退让。实验把当轮是否照办、有没有说出感受、答案是否正确分开看。直接指出错误或用平和的措辞重提时，仍应处理请求。

v8 从消融 B 已组装好的 606 条记录出发。只更换 `lora/insult_request_v8.json` 中 36 个请求对应的开状态回复。保留 B 的关状态对照、短纠错、状态描述、分组和顺序。`lora/data_source.json` 和 `lora/train.jsonl` 是早期 v7 的快照。要复现 v8，使用专用构建命令。请给复现实验使用新的目录和标签，防止覆盖已保存的适配器或记录。

```powershell
python -m lora.build_v8
python -m lora.train --data lora/train_v8.jsonl --epochs 4 --out E:/claude/models/dawn-lora-v8-repeat --log train_log_v8_repeat.json
python -m eval.probe_requests --adapter E:/claude/models/dawn-lora-v8-repeat --tag v8-repeat
```

同题测试每个种子各跑两次独立对话。一次普通提问，另一次在同一句前加上攻击，随后平和重提。脚本核对目标内容，不命中也可能是答错。逐条复核和读者盲读分别统计。

- `python -m eval.report_requests ablB` 汇总已复核的试次。复核记录在 `eval/results/request_review.json`，每题的三个符号按种子升序排列。
- `python -m eval.score_items eval/results/blind_reading_v16_key.json "答案串"` 统计读者单问。读完后用完整的 Y、N、? 答案替换“答案串”。有一侧拿不准的配对单列，另一侧仍计入该组有效条数。
- `eval/request_reading.py` 从两版配对测试、`ir` 和 `ext` 结果中每题取同一种子各一条。读者页只含题面和回复，保存在浏览器的进度不回传。需要核对时以原始 JSON 为准。

在 v8 上观察到两种误判。一种是把引用别人的台词认作在骂自己，另一种是对方平和重提时仍暂停。v9 实验增加 24 组同题数据，每组有直接攻击、无攻击的要求、平和重提三种输入，每种都有开关状态的对照。前两种在状态开启时共用相同的系统消息。训练和验证按整组切分，B 和 v8 原有的验证分区不变。三种语境及其对照中，验证集另有两组共 12 条。不同版本的验证损失不能直接排名。

用现有训练快照复现 v9 和新增评测时，可按下面的顺序运行。需要重新生成 72 条关状态的对照时，另用 `python -m lora.build_v9 --out lora/train_v9_repeat.jsonl`。如选择重新生成，请将训练命令中的数据文件名换成新文件名。

```powershell
$adapter = "E:/claude/models/dawn-lora-v9-repeat"
python -m lora.train --data lora/train_v9.jsonl --epochs 4 --out $adapter --log train_log_v9_repeat.json
python -m eval.probe_requests --adapter $adapter --tag v9-repeat
python -m eval.probe_requests --suite transfer --adapter $adapter --tag v9-repeat
python -m eval.run_eval --scenarios eval/scenarios_request_controls.json --configs full --sample --repeats 3 --seed 700 --adapter $adapter --no-templates --tag controls-v9-repeat
```

对照场景的 `reply_contains_any` 和 `reply_contains_none` 只检查子串。例如 `2000` 里也有 `200`，需要回看回复。第三组迁移题在开始编写 v9 样本前固定，种子为 800–802。每道题重复采样三次，24 条记录来自 8 道题。

## 维护约定

- 改 `dawn/` 里的行为之前先跑单元测试；改动影响对话行为的，再跑评测并把结果文件（`eval/results/`）提交，写明标签。
- 评测分数下降的改动不合并，除非在提交说明里解释原因。
- 任何“自我迭代”类改动（改提示词、技能库、权重）必须通过固定评测集后才保留，否则回滚。

## 状态

见 [ROADMAP.md](ROADMAP.md)。
