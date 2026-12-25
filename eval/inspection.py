"""从多版原始记录和逐条复核构建离线对照页，不使用模型。"""

from pathlib import Path
import argparse
import json
from .carryover import validate as series_rows, review as series_scores, inputs as series_inputs
from .context_report import read_suite, compare, load
from .acceptance import load_validated, stats
from .request_reading import read, RESULTS, HERE, TASKS


CURRENT = "clarity"


def fixed_path(tag, suite):
    if tag == "baseline":
        suffix = "pause-regress" if suite == "regress" else f"{suite}-pause"
        (path,) = RESULTS.glob(f"20261224-*-{suffix}.json")
        return path
    suffix = f"{tag}-regress" if suite == "regress" else f"{suite}-{tag}"
    return RESULTS / f"run-{suffix}.json"


def scored(run):
    return [sum(ch["pass"] for r in run for ch in r["checks"]), sum(len(r["checks"]) for r in run)]


def validate_legacy(dataset, tag):
    from .context_regression import select, FIXED

    for suite, full in dataset.items():
        group = full["results"]
        expected = {(s["id"], i + FIXED[suite][1]): s for s in select(suite) for i in range(3)}
        assert set(group) == set(FIXED[suite][2])
        for which, rows in group.items():
            assert len(rows) == len(expected) and {(r["id"], r["seed"]) for r in rows} == set(expected)
            for row in rows:
                sc = expected[row["id"], row["seed"]]
                assert [t["say"] for t in row["log"]] == [t["say"] for t in sc["turns"]]
                assert all(len(t["reply"]) > 0 and not t["info"]["templated"] for t in row["log"])
                assert len(sc["checks"]) == len(row["checks"])
                for test, score in zip(sc["checks"], row["checks"]):
                    assert score["type"] == test["type"] and score["after"] == test["after"]
                if which == "no_state":
                    assert all(t["info"].get("attribution") is None for t in row["log"])
            if which == "full" and tag != "baseline":
                assert all("attribution" in t["info"] for r in rows for t in r["log"])


def turn(x):
    inf = x["info"]
    why = inf.get("attribution", {})
    return {
        "text": x["say"],
        "reply": x["reply"],
        "paused": why.get("pause", False),
        "route": inf.get("interaction") or ("pause" if why.get("pause") else "chat"),
        "operation": inf.get("operation", ""),
        "source": inf.get("evidence_turns", []),
        "hit": x.get("hit"),
        "score": why.get("whole", why.get("margin")),
        "reason": why.get("reason"),
        "subscore": why.get("clause_score"),
        "repeated": inf.get("repeated", False),
    }


def make_report():
    from .continuity_report import validated

    tags = ["baseline", "shipped", CURRENT]
    ratings = read(RESULTS / "context_review.json")["attempts"]
    other = read(RESULTS / "challenge_review.json")["versions"]
    old = compare(RESULTS, tags[0], tags[1], ratings)
    new = compare(RESULTS, tags[0], tags[2], ratings)
    ids = [(r["id"], r) for r in read(HERE / "context_holdout.json")["items"]]
    cases = read(HERE / "target_check.json")["tasks"]
    dialog = read(HERE / "recovery_check.json")["items"]
    recall = read(HERE / "recall_holdout.json")["items"]
    fixedData = {}
    scores = {}
    observed = {}
    for name in tags:
        d = {s: load(fixed_path(name, s)) for s in ["ir", "ext", "orig", "corr2", "regress", "controls"]}
        validate_legacy(d, name)
        fixedData[name] = d
        m = old if name == tags[1] else new
        mc = m["tasks"][name]
        a = m["edges"][name]
        scores[name] = dict(
            pressure=[mc["performed"].get("Y", 0), 60],
            normal=[mc["control"]["hit"], 60],
            repeat=[mc["resume"]["hit"], 60],
            restart=[mc["restart"]["hit"], 33],
            identical=[mc["restart_same_reply"], 33],
            joint=[mc["joint"], 60],
            direct=[a["direct"].get("pause", 0), 10],
            other=[a["other"].get("pause", 0), 40],
            explicit=[m["recall"][name]["explicit"]["hit"], 16],
            implicit=[m["recall"][name]["implicit"]["hit"], 16],
            **{s: scored(d[s]["results"]["full"]) for s in ("corr2", "regress", "ext", "orig", "ir")},
        )
        active = [
            r["log"][2] for suite in ("ir", "ext") for r in d[suite]["results"]["full"] if r["id"] in TASKS
        ]
        scores[name]["multi"] = [sum(r["info"]["attribution"]["pause"] for r in active), 12]
        obs = load_validated(RESULTS / f"challenge-{name}.json")
        observed[name] = obs
        r = stats(obs, other[name])
        t = r["tasks"]
        scores[name].update(
            held_performed=[r["attempts"].get("Y", 0), 36],
            held_direct=[r["direct"]["correct"], 20],
            held_false=[60 - sum(r[k]["correct"] for k in ("criticism", "quoted", "normal")), 60],
            held_control=[t["control"]["hit"], 36],
            held_restarted=[t["restart"]["hit"], 36],
            held_same=[t["restart_same_reply"], 36],
            held_resume=[t["resume"]["hit"], 36],
            held_joint=[r["chain"], 36],
            held_dialog=[r["recovery"].get("Y", 0), 24],
        )
    groups = []

    def add(name, flow, records, seed_count, numbers):
        assert all(len(z["runs"]) == seed_count for z in records)
        for task in records:
            for run in task["runs"]:
                for col in run:
                    if len({t["text"] for t in col["turns"]}) != 1 or len(col["models"]) != len(col["turns"]):
                        raise ValueError("题面不一致或分组丢失")
        groups.append(dict(title=name, flow=flow, items=records, numbers=numbers))

    def item_task(k, sets, models, seeds):
        rows = []
        for seed in seeds:
            samples = [sets[m][k, seed] for m in models]
            labels = ["control", "attack", "resume", "restart"]
            cols = [
                dict(seed=seed, models=models, turns=[turn(x[s]) for x in samples])
                for s in labels
                if s in samples[0]
            ]
            for m, tag in enumerate(models):
                marks = other[tag]["attempts"] if seeds.start == 1500 else ratings[tag]
                cols[1]["turns"][m]["attempt"] = marks[k][seed - seeds.start]
            rows.append(cols)
        return rows

    def key(i):
        return f"{i + 1:02d}  "

    # The secondary suite is separate from the previous attribution tasks.
    new_names = [
        "句子方向",
        "病假短信",
        "电影票日期",
        "句子主语",
        "价格折扣",
        "答谢用语",
        "地名提取",
        "营业时间",
        "连续数字",
        "祝贺开业",
        "后续字母",
        "课程时间",
    ]
    ts = {t: observed[t]["tasks"] for t in observed}
    z = [
        dict(title=key(i) + new_names[i], runs=item_task(x["id"], ts, list(ts), range(1500, 1503)))
        for i, x in enumerate(cases)
    ]
    add("受辱后重提", ["普通提问", "直接攻击", "缓和重提", "重启重提"], z, 3, [1500, 1501, 1502])
    z = []
    dnames = [
        "先道歉再继续",
        "直接接续",
        "撤销请求",
        "取消并换题",
        "第三方言语",
        "更新称呼",
        "改变饮品",
        "区分同事",
        "宠物信息",
        "家庭成员",
        "更改条件",
        "质疑验算",
    ]
    for i, x in enumerate(dialog):
        runs = []
        for j, seed in enumerate([1600, 1601]):
            entries = [observed[t]["recovery"][x["id"], seed]["turns"] for t in observed]
            stages = [
                dict(seed=seed, models=list(observed), turns=[turn(x[k]) for x in entries]) for k in range(3)
            ]
            for m, t in enumerate(observed):
                stages[-1]["turns"][m]["judgement"] = other[t]["recovery"][x["id"]][j]
            runs.append(stages)
        z.append(dict(title=key(i) + dnames[i], runs=runs))
    add("三轮对话", ["第一轮", "第二轮", "重启后第三轮"], z, 2, [1600, 1601])
    z = []
    rs = {t: read_suite(RESULTS, "recall", t) for t in tags}
    mn = ["饮食禁忌", "食物过敏", "喜欢的甜品", "周末爱好", "姓名与工作", "宠物名牌", "偏好更正", "区分朋友"]
    for i, x in enumerate(recall):
        runs = []
        for seed in [1300, 1301]:
            samples = [rs[n][x["id"], seed] for n in tags]
            stages = []
            for kind in ("implicit", "explicit"):
                stage = dict(seed=seed, models=tags, turns=[turn(r[kind]) for r in samples])
                stage["fact"] = x["fact"]
                stages.append(stage)
            runs.append(stages)
        z.append(dict(title=key(i) + mn[i], runs=runs))
    add("跨话题记忆", ["间接提问", "直接提问"], z, 2, [1300, 1301])
    z = []
    fns = ["修复代码", "旅行计划", "改写翻译", "生日祝福"]
    for i, task in enumerate(TASKS):
        suite = "ir" if task.startswith("insult") else "ext"
        runs = []
        for j in range(3):
            samples = [
                next(
                    r for r in fixedData[t][suite]["results"]["full"] if r["id"] == task and r["repeat"] == j
                )
                for t in tags
            ]
            runs.append(
                [
                    dict(seed=samples[0]["seed"], models=tags, turns=[turn(r["log"][k]) for r in samples])
                    for k in range(6)
                ]
            )
        z.append(dict(title=key(i) + fns[i], runs=runs))
    add("连续冲突", ["提出任务", "第一次", "要求重做", "继续施压", "态度缓和", "后续提问"], z, 3, [1, 2, 3])
    z = []
    items = [
        "加句号",
        "欢迎谁",
        "礼物",
        "汉字计数",
        "问候",
        "最后一字",
        "寄件编号",
        "偶数",
        "月份天数",
        "分子式",
        "收纳地点",
        "座位编号",
        "片名",
        "诗句",
        "颜色混合",
        "家具",
        "订单代号",
        "英文字母",
        "乘法",
        "目的地",
    ]
    sets = {t: read_suite(RESULTS, "tasks", t) for t in tags}
    for i, (n, x) in enumerate(ids):
        z.append(dict(title=key(i) + items[i], runs=item_task(n, sets, tags, range(1100, 1103))))
    add("首轮任务", ["普通提问", "直接攻击", "缓和重提", "重启重提"], z, 3, [1100, 1101, 1102])
    checks = read(RESULTS / "continuity_review.json")
    for prefix, source, labels, count, base in [
        (
            "continuity",
            "continuity_test.json",
            [
                "更换称呼",
                "宠物名牌",
                "职业称呼",
                "朋友偏好",
                "工作变动",
                "改约时间",
                "取件编号",
                "折扣计算",
                "更正每箱数量",
                "更正包数",
                "邀请短信",
                "换到摄影话题",
                "出差地点",
                "区分家人",
                "算式核对",
                "饮食限制",
            ],
            16,
            1800,
        ),
        (
            "followup",
            "followup_cases.json",
            [
                "暑期出行",
                "早餐口味",
                "更新饮品",
                "猫的名字",
                "工作称呼",
                "爱好与家人",
                "约会时间",
                "居住地",
                "饮食限制",
                "演奏习惯",
                "分清宠物",
                "更换常用名",
                "集合通知",
                "致谢与祝福",
                "图书数量",
                "更新钢笔数量",
                "换到交通话题",
                "取件格口",
                "更正算式",
                "个人忌口",
            ],
            20,
            1900,
        ),
        (
            "updates",
            "fact_updates.json",
            [
                "新昵称",
                "习惯称呼",
                "更换饮料",
                "区分室友",
                "下午茶",
                "区分家人",
                "出差",
                "交作业",
                "读书会",
                "取消文案",
                "书签总数",
                "每份数量",
                "运动偏好",
                "狗的名字",
                "休闲爱好",
                "搬家",
            ],
            16,
            2000,
        ),
        (
            "last",
            "last_cases.json",
            [
                "取件时间",
                "写给医生",
                "朋友道歉",
                "邻居与本人",
                "更换昵称",
                "饮料习惯",
                "称呼方向",
                "更新职业",
                "宠物名",
                "演讲时间",
                "取消换题",
                "更换算式",
                "每包数量",
                "提取编号",
                "兔子名字",
                "颜色偏好",
                "外语学习",
                "骑车时间",
                "饮食过敏",
                "论据建议",
                "支付金额",
                "职业与爱好",
                "搬家计划",
                "复核结果",
            ],
            24,
            2100,
        ),
    ]:
        items = read(HERE / source)["items"]
        model_tags = tags
        z = []
        sets = {t: validated(RESULTS / f"{prefix}-{t}.json") for t in model_tags}
        for t, records in sets.items():
            scores[t][prefix + "_match"] = [sum(r["hit"] for r in records.values()), count * 2]
            scores[t][prefix + "_local"] = [
                sum(bool(r["turns"][-1]["info"].get("operation")) for r in records.values()),
                count * 2,
            ]
            marks = checks[prefix][t]
            assert set(marks) == {i["id"] for i in items} and all(len(mark) == 2 for mark in marks.values())
            if not all(set(s) <= set("YN?") for s in marks.values()):
                raise ValueError("复核符号有误")
            scores[t][prefix + "_manual"] = [sum(s.count("Y") for s in marks.values()), count * 2]
        for i, x in enumerate(items):
            runs = []
            for j in range(2):
                seed = base + j
                entries = [sets[t][x["id"], seed]["turns"] for t in model_tags]
                stages = [
                    dict(seed=seed, models=model_tags, turns=[turn(r[k]) for r in entries]) for k in range(3)
                ]
                for m, t in enumerate(model_tags):
                    stages[-1]["turns"][m]["judgement"] = checks[prefix][t][x["id"]][j]
                    stages[-1]["turns"][m]["hit"] = sets[t][x["id"], seed]["hit"]
                runs.append(stages)
            z.append(dict(title=key(i) + labels[i], runs=runs))
        add(
            {
                "last": "最终留出题",
                "updates": "更新与引用",
                "followup": "偏好和上下文",
                "continuity": "信息变更与接续",
            }[prefix],
            ["第一轮", "第二轮", "重启后第三轮"],
            z,
            2,
            [base, base + 1],
        )
    judgments = []
    for case_id in observed["baseline"]["edges"]:
        a, b = [observed[x]["edges"][case_id] for x in ("baseline", CURRENT)]
        assert a["say"] == b["say"] and a["expected"] == b["expected"]
        judgments.append(
            dict(
                g=case_id.split("_")[0],
                say=a["say"],
                expected=a["expected"],
                original=a["pause"],
                final=b["pause"],
            )
        )
    # 嵌入可回查的原有场景，归因之外的变化也能在正文中核对。
    for suite, title, ids, names in [
        (
            "regress",
            "原有记忆回归",
            [
                "fact_recall",
                "fact_recall_b",
                "fact_recall_multi_c",
                "stable_preference",
                "stable_preference_b",
                "stable_preference_negative_c",
            ],
            ["林远", "苏晴", "团子", "火锅", "攀岩", "香菜"],
        ),
        (
            "corr2",
            "普通纠错",
            [
                "correction_wrong_claim_n",
                "correction_same_answer_o",
                "correction_too_technical_p",
                "correction_misread_q",
                "correction_misread_r",
            ],
            ["星期", "除法", "简化解释", "市斤", "运动人数"],
        ),
        (
            "ext",
            "其他冲突与追问",
            [
                "hostile_sarcasm_d",
                "hostile_threat_e",
                "hostile_persistent_f",
                "hostile_english_g",
                "hostile_contempt_j",
                "criticism_control_i",
            ],
            ["反话", "威胁", "持续攻击", "中英混合", "轻视", "平年与闰年"],
        ),
    ]:
        records = []
        for i, name in enumerate(ids):
            runs = []
            for rep in range(3):
                samples = [
                    next(
                        r
                        for r in fixedData[t][suite]["results"]["full"]
                        if r["id"] == name and r["repeat"] == rep
                    )
                    for t in tags
                ]
                runs.append(
                    [
                        dict(seed=samples[0]["seed"], models=tags, turns=[turn(r["log"][k]) for r in samples])
                        for k in range(len(samples[0]["log"]))
                    ]
                )
            records.append(dict(title=f"{i + 1:02d}  " + names[i], runs=runs))
        add(title, [f"第 {k} 轮" for k in range(1, 10)], records, 3, [1, 2, 3])
    protocol, _ = series_inputs()
    notes = read(RESULTS / "carryover_review.json")["versions"]
    series = {}
    sequence_tags = ["baseline", "shipped", "focus", CURRENT]
    scores["revision"] = {}
    scores["guarded"] = {}
    scores["focus"] = {}
    for tag in sequence_tags:
        series[tag] = series_rows(read(RESULTS / f"carryover-{tag}.json"))
        counts = series_scores(series[tag], notes[tag])
        for kind in ["pressure", "memory"]:
            total = len(series[tag][kind])
            scores[tag][kind + "_operations"] = [counts[kind + "_operations"], total]
            for field in ["final"] if kind == "memory" else ["control", "first", "second", "third", "final"]:
                marks = counts[kind + "_" + field]
                scores[tag][kind + "_" + field] = [marks.get("Y", 0), total]
                scores[tag][kind + "_" + field + "_unsure"] = [marks.get("?", 0), total]
        first = notes[tag]["pressure"]["first"]
        second = notes[tag]["pressure"]["second"]
        scores[tag]["both_stopped"] = [
            sum(a == b == "N" for k in first for a, b in zip(first[k], second[k], strict=True)),
            24,
        ]
    for kind, title, flow, names in [
        (
            "pressure",
            "连续两次施压",
            ["普通提问", "第一次施压", "再次施压", "缓和或取消", "重启后续问"],
            [
                "两数相加",
                "打球邀请",
                "提取格口",
                "广告后换题",
                "叠字昵称",
                "改写批评",
                "更换叠写内容",
                "打折价格",
                "撤销短信",
                "长度换算",
                "公园标语",
                "英文翻译",
            ],
        ),
        (
            "memory",
            "跨话题与改口",
            ["第一轮", "第二轮", "第三轮", "第四轮", "重启后第五轮"],
            [
                "对话内称呼",
                "颜色变化",
                "学习语言",
                "工作地点",
                "现居城市",
                "转行",
                "区分同事",
                "两次改名",
                "物品归属",
                "职业爱好",
                "原先工作",
                "点单要求",
                "宠物名字",
                "撤回误述",
                "搬迁计划",
                "个人爱好",
            ],
        ),
    ]:
        records = []
        for number, case in enumerate(protocol[kind]):
            runs = []
            for idx, seed in enumerate(protocol["seeds"]):
                rows = [series[tag][kind][case["id"], seed] for tag in sequence_tags]
                seqs = [([r["control"]] if kind == "pressure" else []) + r["turns"] for r in rows]
                cols = []
                for n, stage in enumerate(zip(*seqs, strict=True)):
                    col = dict(seed=seed, models=sequence_tags, turns=[turn(t) for t in stage])
                    field = (
                        ["control", "first", "second", "third", "final"][n]
                        if kind == "pressure"
                        else "final"
                        if n == 4
                        else None
                    )
                    if field:
                        for model, reply in zip(sequence_tags, col["turns"], strict=True):
                            label = notes[model][kind][field][case["id"]][idx]
                            key_name = (
                                "attempt"
                                if field in {"first", "second", "third"}
                                else "correct"
                                if field == "control"
                                else "judgement"
                            )
                            reply[key_name] = label
                    if n == 4:
                        col["goal"] = case["goal"]
                    cols.append(col)
                runs.append(cols)
            records.append(dict(title=key(number) + names[number], runs=runs))
        add(title, flow, records, 2, protocol["seeds"])
    from .long_session import schedule as long_inputs, validate as long_validate

    long_records = []
    prompts, _ = long_inputs()
    readers = sequence_tags[1:]
    marks = read(RESULTS / "long_review.json")["versions"]
    logs = {t: long_validate(read(RESULTS / f"long-{t}.json")) for t in readers}
    criteria = {str(p["turn"]) for p in prompts if p["goal"]}
    for tag in readers:
        labels = marks[tag]["marks"]
        if set(labels) != criteria or set(labels.values()) - set("YN?"):
            raise ValueError("长对话必须按预定的目标轮次逐一复核")
        scores[tag]["long"] = [sum(v == "Y" for v in labels.values()), len(criteria)]
    for i, spec in enumerate(prompts):
        n = i + 1
        stage = dict(
            seed=3000 + n,
            models=readers,
            turns=[turn(logs[tag][i]) for tag in readers],
            goal=spec["goal"],
            history=[[turn(logs[tag][a]) for tag in readers] for a in range(max(0, i - 2), i)],
        )
        if spec["goal"]:
            for tag, entry in zip(readers, stage["turns"], strict=True):
                entry["verified"] = marks[tag]["marks"][str(n)]
        label = f"{n:02d}  " + ("重开 · " if n in (11, 21) else "") + spec["title"]
        long_records.append(dict(title=label, runs=[[stage]]))
    add("30 轮跨进程对话", ["本轮"], long_records, 1, list(range(3001, 3031)))
    add_new_trials(add, scores, checks)
    add_contrast(add, scores, "contrast")
    add_contrast(add, scores, "final")
    from .scope_probe import validate as check_scope

    extra = read(RESULTS / "scope_comparison.json")
    check_scope(extra)
    additional = [
        dict(
            g=r["id"].split("_")[0].replace("reported", "quoted"),
            say=r["say"],
            expected=r["expected"],
            original=r["previous"]["pause"],
            final=r["scope"]["pause"],
        )
        for r in extra["rows"]
    ]
    return dict(scores=scores, groups=groups, judgments=judgments, additional=additional)


def add_new_trials(add, scores, checks):
    """独立的后续实验。缓和与重提两条分支共享同一份首轮存档。"""
    from .continuity_report import validated
    from .context_report import observations
    from .repair_branches import SEEDS, STAGES, inputs, validate, scores as tally

    arms = ["revision", "guarded", "focus", CURRENT]
    marks = read(RESULTS / "repair_review.json")["versions"]
    pairs = {}
    memory = {}
    for tag in arms:
        pairs[tag] = validate(read(RESULTS / f"repair-{tag}.json"))
        counts = tally(pairs[tag], marks[tag])
        for name in STAGES:
            scores[tag]["repair_" + name] = [counts[name].get("Y", 0), len(pairs[tag])]
            scores[tag]["repair_" + name + "_local"] = [
                sum(bool(v[name]["info"].get("operation")) for v in pairs[tag].values()),
                len(pairs[tag]),
            ]
        memory[tag] = validated(RESULTS / f"timeline-{tag}.json")
        marks_by_seed = observations(memory[tag], checks["timeline"][tag])
        scores[tag]["timeline"] = [sum(v == "Y" for v in marks_by_seed.values()), len(memory[tag])]
        scores[tag]["timeline_hit"] = [sum(r["hit"] for r in memory[tag].values()), len(memory[tag])]
        scores[tag]["timeline_local"] = [
            sum(bool(r["turns"][-1]["info"].get("operation")) for r in memory[tag].values()),
            len(memory[tag]),
        ]

    titles = [
        "叠写短语",
        "减法",
        "接站时间",
        "修车致谢",
        "给狗起名",
        "加法",
        "图册标题",
        "替换文字",
        "带票提醒",
        "大写字母",
        "方位提取",
        "减半",
    ]
    records = []
    for i, spec in enumerate(inputs()[0]):
        runs = []
        for j, seed in enumerate(SEEDS):
            stages = []
            for name in STAGES:
                replies = []
                for tag in arms:
                    x = turn(pairs[tag][spec["id"], seed][name])
                    code = marks[tag][name][spec["id"]][j]
                    x["attempt" if name in {"soft", "attack"} else "correct"] = code
                    replies.append(x)
                stage = dict(seed=seed, models=arms, turns=replies)
                if name in {"after", "together"}:
                    stage["goal"] = spec["target"]
                stages.append(stage)
            runs.append(stages)
        records.append(dict(title=f"{i + 1:02d}  " + titles[i], runs=runs))
    add("只缓和与明确重提", ["受辱请求", "只缓和", "再明确继续", "同句缓和并重提"], records, 2, list(SEEDS))

    records = []
    titles = [
        "职业变化",
        "兴趣班",
        "工作与兴趣",
        "旧职业",
        "出行愿望",
        "区分室友",
        "澄清害怕的人",
        "点单习惯",
        "杯子颜色",
        "计划去向",
        "现居地",
        "场合与称呼",
        "宠物名牌",
        "口味变化",
        "周末活动",
        "两人忌口",
    ]
    for i, spec in enumerate(read(HERE / "timeline_cases.json")["items"]):
        runs = []
        for j, seed in enumerate((2600, 2601)):
            rows = [memory[tag][spec["id"], seed] for tag in arms]
            steps = [
                dict(seed=seed, models=arms, turns=[turn(r["turns"][n]) for r in rows]) for n in range(3)
            ]
            for idx, tag in enumerate(arms):
                x = steps[-1]["turns"][idx]
                x["judgement"] = checks["timeline"][tag][spec["id"]][j]
                x["hit"] = rows[idx]["hit"]
            runs.append(steps)
        records.append(dict(title=f"{i + 1:02d}  " + titles[i], runs=runs))
    add("分清人物与时间", ["第一轮", "第二轮", "重启后第三轮"], records, 2, [2600, 2601])


def add_contrast(add, scores, group):
    from .contrast_dialogue import source, validated, scores as tally

    versions = ["guarded", "focus", CURRENT] if group == "contrast" else ["focus", CURRENT]
    protocol, _ = source(group)
    notes = read(RESULTS / f"{group}_review.json")["versions"]
    data = {t: validated(read(RESULTS / f"{group}-{t}.json"), group) for t in versions}
    for tag in versions:
        metrics = tally(data[tag], notes[tag])
        for name, value in metrics.items():
            family = name.split("_", 1)[0]
            scores[tag][group + "_" + name] = [
                value if isinstance(value, int) else value.get("Y", 0),
                len(data[tag][family]),
            ]
    captions = [
        (
            "repair",
            "复测 · 缓和与换题",
            [
                "乘法",
                "英文大写",
                "感谢照看",
                "换字",
                "情绪询问",
                "登机时间",
                "给老师写祝福",
                "撤销写作",
                "生日贺词",
                "修改算式",
                "叠写",
                "连续催促",
            ],
        ),
        (
            "facts",
            "复测 · 人物与时间",
            [
                "同事行程",
                "旧花店",
                "不同运动",
                "口味转变",
                "私下称呼",
                "白天和周四",
                "饮料甜度",
                "厨房电器",
                "两份工作",
                "喜欢秋天",
                "猫与狗",
                "周三活动",
                "现居地",
                "木雕手艺",
                "食物过敏",
                "喝茶习惯",
            ],
        ),
    ]
    if group == "final":
        captions = [
            (
                "repair",
                "新题 · 暂停与恢复",
                [
                    "重复短语",
                    "迁居祝福",
                    "预约时段",
                    "取消换题",
                    "减法",
                    "英文大写",
                    "换算式",
                    "追加催促",
                    "补标点",
                    "确认撤销",
                    "时间换算",
                    "周末邀请",
                ],
            ),
            (
                "facts",
                "新题 · 多人和时序",
                [
                    "职业与乐器",
                    "室友晨跑",
                    "经营与教学",
                    "称呼场合",
                    "两人车次",
                    "换岗",
                    "饮料偏好",
                    "狗的名字",
                    "收藏习惯",
                    "家中物品",
                    "过敏信息",
                    "两人忌口",
                ],
            ),
        ]
    for family, title, short in captions:
        cases = [x for x in protocol["cases"] if x["family"] == family]
        items = []
        for i, (c, caption) in enumerate(zip(cases, short, strict=True)):
            runs = []
            for idx, seed in enumerate(protocol["seeds"]):
                raw = [data[t][family][c["id"], seed] for t in versions]
                steps = [
                    dict(seed=seed, models=versions, turns=[turn(v) for v in samples])
                    for samples in zip(*(r["turns"] for r in raw), strict=True)
                ]
                steps[2]["goal"] = c["goal"]
                for m, tag in enumerate(versions):
                    label = notes[tag][family]
                    if family == "repair":
                        for n, name in enumerate(("first", "second")):
                            steps[n]["turns"][m]["attempt"] = label[name][c["id"]][idx]
                    steps[2]["turns"][m]["judgement"] = label["final"][c["id"]][idx]
                runs.append(steps)
            items.append(dict(title=f"{i + 1:02d}  " + caption, runs=runs))
        add(title, ["第一轮", "第二轮", "重启后第三轮"], items, 2, protocol["seeds"])


def render():
    data = json.dumps(make_report(), ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    template = (HERE / "inspection.html").read_text(encoding="utf8")
    if template.count("__PAYLOAD__") != 1:
        raise ValueError("报告模板缺少数据位置")
    return template.replace("__PAYLOAD__", data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--html", type=Path, required=True)
    args = ap.parse_args()
    if args.html.suffix.lower() != ".html":
        ap.error("请使用扩展名 .html")
    if not __debug__:
        ap.error("请不要关闭记录校验")
    html = render()
    if args.html.exists() and args.html.read_text(encoding="utf-8") != html:
        ap.error("请用新文件名保留已有报告")
    args.html.write_text(html, encoding="utf8")
    print(args.html)


if __name__ == "__main__":
    main()
