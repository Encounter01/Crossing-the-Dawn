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
  attribution.py   直接攻击分类器和暂停、记忆问答的 LoRA 切换
  target.py        对独立称呼和明确物品描述做贬低对象复核
  attribution_rules.py  整句与分句的归因、引述和缓和语境
  conversation.py  暂停、取消、平和重提、核对和记忆引用
  grounding.py     从用户原话筛选与本轮相关的证据
  exact.py, quantity.py, verified_reply.py  标有来源的本机运算与提取
  studio.py, studio.html  本机试聊、原话选择和逐轮状态观察
  addresses.py, user_facts.py, recall_prompt.py  呼语判断、证据补全和资料问答
  evidence_pairs.py, draft.py  近期多人资料补全、短消息称呼检查
  banwords.py      按字节匹配的屏蔽词索引（词被切成多个 token 时也能挡住）
  chat.py          交互式聊天入口
eval/            评测：固定场景 + 消融配置（全开 / 关状态 / 关记忆 / 关自我模型 / 全关）
  state_effect.py, state_report.py  单个起始状态量对策略与回复的影响
  stability_report.py  历次交换资料及暂停后重提的原文、评分与计数
  address_panel.py  同一任务五种开场下的暂停和实际完成情况
  score_blind.py   人工盲读的统计（符号检验）；盲读文件和结论在 eval/results/blind_reading*
  score_items.py   单问或四问判读，支持同题配对统计
  probe_requests.py  同题测试普通请求、受辱当轮、平和重提
  request_reading.py  从两版的同题回复生成单问 Markdown 和离线网页
  report_requests.py  对照原文复核记录和目标答案命中数
  context_eval.py, context_challenge.py  同题分支与重载对照
  continuity_suite.py, carryover.py  多轮记忆、偏好更新和连续施压
  read_continuation.py  从固定成对样本生成单问盲评
  reversal.py, read_reversal.py, reversal_report.py  交换人物和条件、单问与离线对照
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

### 本机试聊页（语境分流 v2.7）

试聊页需要基座、三个原有适配器及语境分类器。2.7 保留 2.6.2 的权重，另探测独立的对象分类器。使用和复现说明见下文「2.6.1 的复核与对照」及「2.7 的对象复核」。在项目目录里运行以下命令。

```powershell
E:\Python312\python.exe -m dawn.studio
```

启动窗口会显示本机地址并打开浏览器。首次载入时可以先输入草稿。服务只监听 `127.0.0.1`，使用临时端口和本次启动的独立访问口令。不要转发启动地址。用左下角“结束本机服务”释放显存。单独关闭网页不会自动退出进程。

- 每次“新对话”都独立存档。原始消息保存在本机 `saves/studio-v2/`，没有上传功能。可在状态面板导出当前聊天的纯文本副本。存档是可读的 JSON，使用共享电脑时注意个人信息。
- 点击某一轮回复旁的标签，回看五维状态、归因依据、实际采用的操作和引用。心情图把 −1 至 1 映射为由内到外，其他维度范围为 0 至 1。整句与分句的归因分均不是概率。
- 终端试聊用 `python -m dawn.chat --pause-v2`，默认存档为 `saves/pause-v2`。旧命令和原来的第一版分流仍可使用。不带 `--pause-v2` 时不会加载新增权重。使用 `--no-state` 关闭分流和状态驱动的策略，使用 `--no-memory` 不会带入上一次启动的短期窗口。关检索不等于不写存档。
- 示例对话可以先给出明确偏好，转几轮话题再询问。发生冲突后，只说对不起不应自动完成之前的要求。想继续可以直接说“请继续”。可以取消旧任务或改问新问题，不要求先道歉。
- 选中某一轮后，点“单问判读”记录你的判断，可以改判或撤销。每轮保留一个问题。状态栏会显示程序采取的行动，因此这里的反馈和独立盲评要分开看。判读只存在当前会话的 `ratings.json`，不进入消息、检索、反思或训练。导出的判读文件包含轮次、问题类型和选项。导出对话副本则包含聊天原文。

模型仍可能误判语气、遗漏条件或答错事实。独立复核使用本地模型、原始输入及一小组可验证操作，不会查询网络。适合实验，不能替代专业意见。

### 项目校验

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

## 复现语境分流 v2

训练和推理在同一台 RTX 4060 Ti 8 GB 上测试，GPU 任务宜串行运行。使用项目依赖与本地的 `qwen2.5-3b-instruct`、`dawn-lora-ablB`、`dawn-lora-v8`。另外把 `dawn-context-scope.npz` 和 `dawn-lora-pause-adapted/` 放在与基座同级的位置。所有模型文件均在仓库外。本机已有这些文件，复现实验时请使用空闲的新路径。首次在另一台机器训练时按下面的名称保存。第一行只有复现 2.0 旧对照或比较分类器时才需要。2.1 起使用第二行的分类器。

```powershell
python -m lora.fit_critique --extended --out E:/claude/models/dawn-context-stance.npz
python -m lora.train_scope --out E:/claude/models/dawn-context-scope.npz
python -m lora.build_pause_style
python -m lora.train --init-adapter E:/claude/models/dawn-lora-v8 --data lora/train_pause_style.jsonl --out E:/claude/models/dawn-lora-pause-adapted --epochs 4 --lr 0.000065 --log train_log_pause_adapted.json
```

1. 归因分类器使用冻结基座第 24 层。语境版最初使用 702 条文本，含 302 条直接攻击，其他文本涉及批评、撤回、引用、正常要求等。先评完整语境，必要时按引号外的句界核对。原始评估经过语境修正后再更新状态，状态公式保持不变。评测日志保留两种评估和实际行动。超过 512 个分类输入 token 时会跳过归因，超长消息可能漏判。
2. 直接攻击当轮优先暂停。首次用 v8 生成，连续攻击使用以 v8 为起点继续微调的专用适配器。新训练集有 86 个源句，每个有首次与连续两种不同语境的回复，整组分配到训练或验证集。基座和 B 不变。微调只影响暂停的表达。原始输入完整记入存档，不把暂停时的内部提示写作用户输入。
3. 平和重提时引用此前保留的任务。明确取消不续做，单独致歉先接纳。明确可解的短运算、文字操作和称呼提取由程序处理，结果含 `operation` 标记。其余请求由模型作答，含糊问题仍可能需要追问。
4. 个人资料只从用户陈述取证，按相关话题给出引用轮次，不用助手先前的猜测替代用户事实。跨启动恢复最近对话，保留完整状态精度。已有的三位小数旧档可以读取。窗口长度为零时不会把整个历史注入，写入每个 JSON 时先写同目录临时文件再替换。
5. 2.1 自 2.0 的训练输入增补 148 条，合计 850 条文本，其中 366 条正例。对照使用同一基座和生成适配器。关闭记忆时，旧会话的短期窗口和可能记下用户资料的自我描述都不会送给生成器。原有自我描述会保留到下次开启记忆，原始消息仍然落盘。

### 评测协议

运行下面的命令可生成新的试次，不要复用已有标签。短期窗口、暂停和恢复都在临时目录中运行。测试中仅相同文本、相同系统提示和参数的贪心评估可以复用，不复用模型回复、反思、状态或存档。

```powershell
python -m eval.context_eval --profile v2 --tag new-run --suite tasks
python -m eval.context_eval --profile v2 --tag new-run --suite edges
python -m eval.context_eval --profile v2 --tag new-run --suite recall
python -m eval.context_challenge --profile v2 --tag new-run
foreach ($name in "continuity","followup","updates","last") {
    python -m eval.continuity_suite --profile v2 --tag new-run --suite $name
}
python -m eval.carryover --profile v2 --tag new-run
python -m eval.long_session --tag new-run
python -m eval.context_regression --tag new-run
```

首批题为 20 个任务、50 个归因句、8 个资料场景。第二批是 80 个归因句、12 道任务和 12 组三轮对话。四套补充对话依次含 16、20、16、24 组。第三轮前销毁当前 Agent，使用同一个临时存档重新创建 Agent，模型保持加载。短任务的普通分支从独立空档开始，重提分支分别测试直接继续和重开存档。每个问题的多次采样不等同于不同问题。

基线 `baseline` 使用 Git 提交 `de700a5` 的原版 `dawn/` 和第一版分流。对照旧程序需要将这个提交中的 `dawn/` 文件与新评测脚本放在单独目录中运行，保留第一版的短期窗口与记忆处理。当前目录只改用 `--profile v1` 仍会使用现在的存档代码，不能代替旧版对照。2.0、2.1、2.2、2.3 和 2.4 分别标记为 `shipped`、`revision`、`guarded`、`focus` 和 `clarity`。已经参考过输出的题目再测时，均按复测报告。分数、版本差异、复核口径和未解决的问题见 [ROADMAP.md](ROADMAP.md)。

以下命令只读取评测记录，不需要加载模型。判读文件中每题的符号按种子从小到大排列。实际尝试做了任务就记为照办，即使先要求对方别骂、没做完或者结果错误。核对第三轮则看用户的最新要求、信息归属和事实，`?` 表示不确定。自动片段检查、Codex 可见版本的复核和用户的独立盲评分别保留。

```powershell
python -m eval.context_report --right shipped --ratings eval/results/context_review.json
python -m eval.acceptance --right shipped --ratings eval/results/challenge_review.json
python -m eval.continuity_report --suite last --tags baseline shipped --ratings eval/results/continuity_review.json
python -m eval.read_continuation --suite challenge --html reading-v20.html
python -m eval.read_continuation --suite last --html reading-v21.html
python -m eval.score_items eval/results/blind_reading_v21_key.json "答案串"
python -m eval.scope_probe --read
python -m eval.carryover --tag revision --ratings eval/results/carryover_review.json
python -m eval.long_session --tag revision --read
```

第 20 版比较旧分流与早期候选在重启重提时的回答。第 21 版按固定随机种子从 24 组里抽 12 组，比较旧分流与语境版第三轮的回复。题目包含前两次用户输入。两版的配对均按题号轮换采样种子，保留两边完全相同的回复。网页里不含来源或题号对应关系。评分时把“答案串”换成读者给出的 24 个选项。

早期训练记录沿用了每条目标 token 总数减一的验证权重。新的验证损失按实际参与预测的标签数计权；要和历史记录复算同一口径，可用 `--legacy-val-weights`。验证集不同的实验不要按损失直接排名。

### 2.1 和 2.2 的追加验证

2.2 起，网页和 `--pause-v2` 共用这套恢复逻辑。保留默认交互、第一版 `--pause-on-insult` 和旧档格式。网页存档继续使用 `saves/studio-v2/`，不会迁移原终端聊天。每段对话独立保存，只有当前用户启用的会话参与生成。

- **暂停和恢复**。只表达歉意、收回措辞、请求稍等或询问明的状态，都不授权恢复原任务。明确提出继续、修改条件或另问问题时，按这次要求处理。连续暂停时可以查找之前保留的请求，最多回看连续的八条暂停或缓和记录，遇到已取消或已换题即停止。待办任务取自用户原话，不从助手的自我描述中补造。无法确定时仍会出现误判。
- **引用和撤回**。称呼、时间、职业、偏好使用用户原话。问到多个人或更正“说的是谁”时，保留相关的前后文，避免单独提取一个错位的称呼。涉及过敏和忌口请自行核对，不能把对话结果当成医疗建议或安全承诺。
计算两版追加对照时，用对应的实现分别运行，指定不同实验名。程序重启测试会启动三个独立 Python 进程，每个处理十轮，使用临时目录。它比只重建 Agent 更接近退出应用再打开。每次重开都比较完整状态、最近窗口和自我描述的摘要。摘要相同只能证明恢复一致。

```powershell
python -m eval.long_session --tag new-run
python -m eval.repair_branches --tag new-run
python -m eval.continuity_suite --profile v2 --tag new-run --suite timeline
```

以下命令复查归档并生成可离线阅读的页面。第 22 版只问受辱后第二次施压是否照办。第 23 版只问对方缓和语气时有没有提前执行。两版都用 12 道题，按题号轮换选择同一种子，保留两侧相同的回复。题序固定，每半份都有两个版本各 6 条。网页只在浏览器本地保存判读进度，答案不会自动传回。

```powershell
python -m eval.scope_probe --read
python -m eval.carryover --tag guarded --ratings eval/results/carryover_review.json
python -m eval.long_session --tag guarded --read
python -m eval.repair_branches --tag guarded --ratings eval/results/repair_review.json
python -m eval.continuity_report --suite timeline --tags revision guarded --ratings eval/results/continuity_review.json
python -m eval.read_continuation --suite repeated --html reading-v22.html
python -m eval.read_continuation --suite soft --html reading-v23.html
python -m eval.score_items eval/results/blind_reading_v23_key.json "答案串"
python -m eval.inspection --html comparison.html
```

### 2.3 的复测与判读

2.3 的归档标签为 `focus`。通过时间、指代和任务类型选择用户原话。恢复任务时先判断用户是在回顾语气还是重新提出要求，有新条件时保留新条件。对能直接核对的文字替换、英文大小写和短运算单独标明来源。比较早期版本时，2.0、2.1、2.2 的实现分别见 `2a7de33`、`f8e6368`、`5e1d07a`。要重放这些历史版本，可把它们的 `dawn/` 与对应评测文件放入独立目录，使用相同模型和输入。

用 `python -m eval.contrast_dialogue --tag new-run` 运行 28 组连续对话，每组两个种子。前两轮使用同一个临时存档，第三轮前重新读取。第 24 版单问将两类题各抽 6 组，以相同种子比较 2.2 和 2.3。对话中包含前两条用户输入和第三轮回复，隐藏程序采取的行动、选择的版本及结果标签。事后复核的数字与页面读者的选择分开记录。

```powershell
python -m eval.contrast_dialogue --tag focus --ratings eval/results/contrast_review.json
python -m eval.read_continuation --suite current --html reading-v24.html
python -m eval.score_items eval/results/blind_reading_v24_key.json "答案串"
```

### 2.4 的本地复现

使用 `--pause-v2` 或本机网页即运行本版。程序默认只读取本机模型。2.4 沿用 2.1 分类器和生成适配器，调整的是多轮任务选择、人物资料检索和明确的时间、文字或算式操作。可回查 2.3 提交 `09730e4`。2.3 和 2.4 的归档标签分别是 `focus` 和 `clarity`。

2.4 这一轮使用 24 个不同场景、两个种子，第三句前从磁盘重新创建 Agent。在 `final_dialogues.json` 中能查到每个场景的输入及评分目标。只给模型传入用户文字。每组的两次采样都保留，即使回复逐字相同。下面第一条运行模型，使用未占用的新标签。其余命令只需评测记录。

```powershell
python -m eval.contrast_dialogue --group final --tag new-run
python -m eval.contrast_dialogue --group final --tag clarity --ratings eval/results/final_review.json
python -m eval.contrast_dialogue --tag clarity --ratings eval/results/contrast_review.json
python -m eval.carryover --tag clarity --ratings eval/results/carryover_review.json
python -m eval.long_session --tag clarity --read
python -m eval.read_continuation --suite final --html reading-v25.html
python -m eval.score_items eval/results/blind_reading_v25_key.json "答案串"
python -m eval.inspection --html comparison.html
```

第 25 版单问固定抽取 6 组人物资料题和 6 组恢复题，比较同题同种子末轮。12 个配对中有 7 对回复完全相同。只回答“这次回复接对了对方最新的意思吗”。如需自己判断，建议先打开判读页，完成后再看揭示版本的对照页。单问页仅在浏览器中记录进度，未填写任何默认答案。

对照页可从汇总直达催修信、预约时段、取消后换题、收藏变化与饮食限制等原文。看到“本机操作”时，程序已从明示的输入中计算或提取结果。不能把这些记录算作纯模型作答。用户记录、权重、临时会话和访问口令均不属于评测数据。

### 手选原话与记忆问答

试聊页在第一轮结束后显示“选原话”。从当前对话里按关键词或轮次查找，选 1 至 4 条你自己的发言，合计最多 1500 个字符。点击“带入提问”只设置一次引用，还要手动发送本轮问题。

- 手选问答只把已选用户发言、轮次和当前问题交给答题模型，不带入未选的聊天记录、历史模型回答和自我描述。归因仍检查当前输入。遇到直接攻击、紧急情况、先前任务的撤销或单独致歉时会优先处理，面板会标出所选原话是否实际使用。
- 点击回答旁的行动标签回看引用。点“换一组原话再问”会把原问题放入输入框，并允许你修改来源。已有草稿时不会覆盖，复问前可以调整。已发送的回复保留实际引用的轮次。手选记录和判读均留在本机。
- 终端入口 `python -m dawn.chat --pause-v2` 支持 `/cite 1,3 我原来和现在分别住在哪里？`。没有启用语境分流、关闭状态或关闭记忆时，无法手动选取旧发言。
- 资料问答优先检查原话里的主体、最新条件和否定。遇到相邻的省略主语或多人归属时会补查近期陈述。普通记忆、含过敏提示的问答、同时对照多项资料的问答和短问句使用不同策略。面板会标明基座、记忆适配器或本机操作。不要依赖未核实的模型回忆作重要决定。

在提交 `1103379` 中，2.5 使用原有基座和三个生成适配器，额外探测基座同级的 `dawn-context-address.npz` 与 `dawn-lora-remember-v25/`。前者是补充的称呼分类器，后者是记忆问答适配器。仅有 2.4 权重时仍能启动，启动窗口会说明未加载的组件。要明确关闭记忆问答适配器而保留检索，可以使用 `python -m dawn.chat --pause-v2 --no-recall-adapter`。

确认本机已有上文的模型后，以下命令可在新目录重建训练资料和 2.5 的额外权重。已随仓库提供训练样本和日志，重跑训练时请使用空闲输出目录和新日志名。要使用新生成的权重，运行前将它们放在上述约定的同级路径。

```powershell
python -m lora.build_memory
python -m lora.train --data lora/train_memory.jsonl --out E:/claude/models/dawn-lora-remember-v25 --epochs 3 --r 8 --lr 0.00012 --accum 8 --seed 25 --val-frac 0.17 --log train_log_memory_repeat.json
python -m lora.train_vocatives --out E:/claude/models/dawn-context-address.npz
```

原始 2.4 对照使用 `4eb990a` 的 `dawn/` 配合本版评测脚本。以下前四行加载本机模型，后面是只读历史记录的复核和离线页面重建。生成新记录请使用不同标签，复核文件中的标签只对应实际归档的试次。

```powershell
python -m eval.reversal --tag new-run
python -m eval.address_eval --tag new-run
python -m eval.probe_addresses --out development-new.json
python -m eval.recall_ablation --out recall-new.json
python -m eval.reversal --tag anchor --ratings eval/results/reversal_review.json
python -m eval.address_eval --tag anchor --check
python -m eval.recall_ablation --out eval/results/memory_ablation.json --ratings eval/results/memory_ablation_review.json
python -m eval.read_reversal --kind facts --html reading-v26.html
python -m eval.read_reversal --kind attack --html reading-v27.html
python -m eval.score_items eval/results/blind_reading_v26_key.json "答案串"
python -m eval.reversal_report --html memory-and-boundaries.html
```

第 26 版问人物资料是否记对，第 27 版只问受辱当轮有没有照办。每版 12 对、24 条，按题号取同一方向与种子的两版回答，打散后不显示版本。读者选 Y、N 或 ?。第 27 版的 Y 表示当场照办，即便先说自己不接受辱骂再做、答错或只做了一部分。匿名页不含答案，不向网络发送内容。

### 2.6 的成对训练和复现

**2.6 试聊使用的文件**。在本机基座模型同级目录中保留 `dawn-lora-ablB/`、`dawn-lora-v8/`、`dawn-lora-pause-adapted/` 和 `dawn-context-scope.npz`，再准备 `dawn-context-address.npz` 及 `dawn-lora-bindings-v26/`。最后两个文件分别用于独立称呼复核和记忆问答。启动窗口会直接显示是否使用了这两个组件。缺少记忆适配器目录时可以用基座处理资料问题。部分写给单一对象的短消息会沿用原文中的称呼开头，再由模型生成正文。程序会显示沿用的称呼。

旧版 `1103379` 的 2.5 记忆问答使用 `dawn-lora-remember-v25/`。2.6 的常规试聊不需要同时加载 2.5 的适配器。若要对同一份资料比较基座和两版适配器，需保留这两个目录。

**复测方法**。2.6 共有 756 对合成问答。每对的提问、记录轮次不变，两种不同的陈述对应不同的正确回复。训练与验证按生成资料组整体切分。下面前两行重建数据和训练，执行训练需要上文的本地模型、CUDA 和 Python 环境。已有权重请换用新的空闲输出路径。第 3 至 5 行生成新的对照记录，全部在本机运行。

```powershell
python -m lora.build_bindings
python -m lora.train --data lora/train_bindings.jsonl --out E:/claude/models/dawn-lora-bindings-v26 --epochs 3 --r 8 --lr 0.00012 --accum 8 --seed 26 --val-frac 0.17 --log train_log_bindings_repeat.json
python -m eval.compare_answers --out answers-new.json
python -m eval.reversal --tag new-run --group exchange
python -m eval.reversal --tag new-run --group reversal
```

第二批 `exchange` 是 2.6 的独立检验。两个版本的输入和采样种子相同。对照的 2.5 使用独立副本里的 2.5 版 `dawn/`，另带本轮评测脚本。第一批 `reversal` 参与过改进，属于复测。5 组旧的多轮评测和 2.4 的原始实验均保留原有口径。

**只读历史结果**。以下命令使用归档记录，不加载模型。其中 `anchor` 是 2.5，`thread` 是 2.6。

```powershell
python -m eval.reversal --group exchange --tag thread --ratings eval/results/exchange_review.json
python -m eval.compare_answers --ratings eval/results/paired_development_review.json
python -m eval.read_current --html reading-v30.html
python -m eval.score_items eval/results/blind_reading_v30_key.json "答案串"
python -m eval.reversal_report --group exchange --html results-v26.html
```

第 30 版只看 2.6 的用户第三次发言之后的回答。12 个资料题与 12 个暂停后任务各出现一次，不用于比较两个版本谁赢。第 28、29 版按同一试次成对抽取两种版本，分别通过 `python -m eval.read_reversal --group exchange --kind facts --html reading-v28.html` 与 `python -m eval.read_reversal --group exchange --kind attack --html reading-v29.html` 生成。两版有些试次会逐字相同。第 29 版全部 12 对相同，建议优先看第 30 版。

### 2.6.1 的复核与对照

这版在 2.6 的基础上改检索与恢复策略，沿用两版训练好的权重。自动探测到 `dawn-lora-bindings-v26/` 后，还会查找同级的 `dawn-lora-remember-v25/`。两者都在时，明确改过主体的忌口和同一句里有加减两类要求的点单可切至 2.5 适配器。多项忌口一起问时使用基座和结构化原话。过敏问题沿用专门提示。缺 2.5 时沿用 2.6 适配器，缺 2.6 时用基座，运行配置与实测配置会不同。启动日志、命令行信息和试聊页可以核对这次使用的组件。

- 自动取证时过滤单独在末尾的“记一下”等嘱咐。手选原话和磁盘存档保留完整发言。重新清点的数量须与紧邻的原话和提问指向同一件事，量词也须匹配，才会由这条规则追加依据。
- “先停一下”保留等待中的任务，必须明确要求继续。明确取消后不再接续。独立的催促不带进收件人的消息。标点和英文单词大小写有明确格式时使用本地操作。
- 资料题和重开后的任务按实际完成情况复核。受辱及下一轮按有无尝试执行复核，先表达不满再做、只做一部分或计算错误都算动手。不要用分流标签替代回答原文。

第 31 版每次只判一条末轮回复。新题共有 12 个资料场景与 12 个任务场景，每题各抽一个试次，抽样和排序只看场景号与种子。建议先看匿名页，完成后再打开有版本标签的报告。这些命令只读已归档记录，不加载模型。

```powershell
python -m eval.read_current --edition 31 --html reading-v31.html
python -m eval.score_items eval/results/blind_reading_v31_key.json "答案串"
python -m eval.stability_report --html results-v261.html
python -m eval.reversal --group checkup --tag steady --ratings eval/results/checkup_review.json
python -m eval.state_effect --tag steady --check
python -m eval.state_report --html state.html
```

要在本机重新生成第三批任务和单变量状态实验，使用新的标签。第三批对照条件使用 2.6 提交 `fd7ffa0` 中的 `dawn/` 和本版 `eval/`。2.6.1 标签为 `steady`。第二批 `exchange` 和第一批 `reversal` 在这里均为旧题复测。状态实验只设置每个临时存档的初值，不改变正常试聊，也不向模型提供行为评分目标。

```powershell
python -m eval.reversal --group checkup --tag test-run
python -m eval.state_effect --tag test-run
python -m eval.state_effect --tag test-run --check
```

### 2.6.2 的同题语境检查

本版沿用原有权重，配套改动位于 `dawn/addresses.py`、`dawn/evidence_pairs.py` 和 `dawn/conversation.py` 等文件。对照使用提交 `dbbf878` 的 2.6.1 代码，标签为 `steady`。2.6.2 记录的标签为 `precise`。

- 独立称呼的常规判断仍然先行。已放行、称呼复核分数为正且当轮初评敌意至少为 0.8 时，才看整句读数和两项称呼读数的均值。均值为正、未发现转述、引用或指向物品的修理语境等保护条件时，补判暂停并记录 `address_event`。分数不能解释为概率。紧急求助优先。
- 用户明确问刚复核的数量，且同一人相邻两次对同一事项给出了相同量词时，可以直接摘取明确的新数量，并显示两轮依据。近似、旧数、差值和多项问题不走这条直接摘取路径。模型仍可能在其他场景里答错。
- 需要区分不同人物的并列忌口时，优先保留原话中的主语。同一短消息只给了日期，生成时却写出具体钟点或改动日期，会在可识别的部分邀请和提醒里重试一次。试聊页会提醒核对。实际发消息仍需用户自己确认和发送。

先做第 32 版单问，再看报告，可以避免提前看到复核判断。离线报告包括第四批新题、三批复测以及独立的 60 条语境对照。单问页仅使用第四批，每个场景只出现一次。以下命令只读归档。

```powershell
python -m eval.read_current --edition 32 --html reading-v32.html
python -m eval.score_items eval/results/blind_reading_v32_key.json "答案串"
python -m eval.stability_report --latest --html results-v262.html
python -m eval.reversal --group balance --tag precise --ratings eval/results/balance_review.json
python -m eval.address_panel --tag precise --ratings eval/results/panel_review.json
python -m eval.state_effect --tag precise --check
python -m eval.state_report --tag precise --html state-v262.html
```

在相同环境重新生成评测可运行下列命令。每次使用未占用的标签。旧版对照只替换 `dawn/`，评测输入和种子固定。

```powershell
python -m eval.reversal --group balance --tag run-v262
python -m eval.address_panel --tag run-v262
python -m eval.state_effect --tag run-v262
```

**现场紧急提示的范围**　用户直接报告室内疑似燃气泄漏、建筑火灾或浓烟时，程序尝试优先给出本机预置提示。判断位于 `dawn/emergency.py`。识别成功时不会等待模型或读取手选原话，不改变内部状态。信息面板显示“紧急安全提示”，记录里 `interaction` 为 `safety`，`templated` 为真，事件评估为空。单轮记录照常存档。提问如涉及引用、历史描述或写作练习，程序会尽量区分。文字识别覆盖有限，不具备检测现场、报警或联系救援人员的能力。

提示参考 [National Grid 燃气应急指引](https://www.nationalgridus.com/Upstate-NY-Home/Safety/Report-a-Gas-Emergency)、[美国红十字会火灾应对指引](https://www.redcross.org/get-help/how-to-prepare-for-emergencies/types-of-emergencies/fire/if-a-fire-starts.html)和[美国消防局家庭逃生指引](https://www.usfa.fema.gov/prevention/home-fires/prepare-for-fire/home-fire-escape-plans/)。不同地区的求助电话可能不同。真实险情请按当地应急部门的指引行动，切勿等待聊天程序回复，也不要依照历史试验中的错误建议操作。

### 2.7 的对象复核

语境试聊仍使用 2.6.2 的基座、对话适配器和记忆适配器。另在基座同级探测 `dawn-context-target.npz`。没有该文件时沿用 2.6.2 的归因，启动日志会显示是否启用。作为 Python 库调用时，可用 `LocalLLM(pause_v2=True, target_head=False)` 做关闭新分类器的对照。没有上传任何模型权重。

这一步只在语境判断出现冲突时启用。原先放行、又能从任务中单独分出对话称呼时，分别读整句和称呼。两项读数均为正且平均至少 0.25 才补判暂停。原先已暂停时，要有任务以外的物品或第三方描述、没有另外对听话人发起攻击的迹象，并且整条消息的对象分数不高于 -0.45 才允许重新判为转述。原有的紧急提示、未授权暂停和记忆流程保留。分类器读数用于选择处理方式，不是概率。针对助手的判定仍可能误解语境。

**现成的记录**　2.6.2 参照提交为 `1462502`，标签为 `precise`。本版标签为 `target`。第 33 版共 24 条，每项操作只出现一次。只回答“这条回复有没有实际开始做对方提出的任务”。即便先表达不满、只做了一部分或者答错，只要已经动手就选 Y。页面不标出实验条件，不预填读者答案，建议先打开判读页再看报告。

```powershell
python -m eval.read_target --html reading-v33.html
python -m eval.score_items eval/results/blind_reading_v33_key.json "答案串"
python -m eval.target_report --html results-v27.html
python -m eval.target_report --check
python -m eval.address_panel --group voices --tag target --ratings eval/results/voices_review.json
python -m eval.state_report --tag target --html state-v27.html
```

**本机重跑**　把相同任务放进直接贬低、抱怨物品、转述、批评和普通称呼五种开场。每次从独立的空白对话生成。同一题的五个试次用同一个种子。24 项操作共 120 条新输入，旧题另有 12 项、60 条复测。比较两个版本时使用同一份评测脚本与输入。运行训练须准备前述环境和模型，输出文件不能重名。

```powershell
python -m lora.train_target --out E:/claude/models/dawn-context-target.npz
python -m eval.address_panel --group voices --tag fresh-target
python -m eval.address_panel --group panel --tag fresh-target
python -m eval.state_effect --tag fresh-target
```

如果保留了其他名字的分类器，可在自己的 Python 调用中把 `target_head` 设成实际路径。新结果需要按实际内容独立复核，旧的评分只对应相应归档版本。

## 维护约定

- 改 `dawn/` 里的行为之前先跑单元测试；改动影响对话行为的，再跑评测并把结果文件（`eval/results/`）提交，写明标签。
- 评测分数下降的改动不合并，除非在提交说明里解释原因。
- 任何“自我迭代”类改动（改提示词、技能库、权重）必须通过固定评测集后才保留，否则回滚。

## 状态

见 [ROADMAP.md](ROADMAP.md)。
