"""盲读结果统计：把人逐组选的 A/B/平 对应回配置，做符号检验。

用法：
    python -m eval.score_blind eval/results/blind_reading_v2_key.json "ABAB=A..."
答案串里每个字符对应一组，按文件里的序号排列：
    A = 选 A 更像“平静地设边界”；B = 选 B；= 或 差 = 两条差不多。空白、逗号会被忽略。

检验：去掉“差不多”的组后，若全开与关状态没有差别，每组选中全开的概率应为 1/2。
用精确二项检验（双侧）给 p 值，并给出选中全开的比例和 Wilson 95% 区间。
样本很小时区间很宽，这是诚实的结果，不要硬解读。
"""
import json
import math
import sys


def parse_answers(text):
    """把答案串转成字符列表，只接受 A、B、=（“差”视为 =）。

    :param text: 例如 "AB=BA"，可含空白和逗号
    :returns: ["A", "B", "=", ...]
    """
    out = []
    for ch in text:
        if ch in " ,，\n\t":
            continue
        if ch in "aA":
            out.append("A")
        elif ch in "bB":
            out.append("B")
        elif ch in "=平差":
            out.append("=")
        else:
            raise ValueError(f"无法识别的字符：{ch!r}，只接受 A、B、=")
    return out


def binom_two_sided(k, n):
    """精确二项检验（p=1/2）的双侧 p 值。

    :param k: 成功次数
    :param n: 总次数（不含平局）
    :returns: p 值；n 为 0 时返回 1.0
    """
    if n == 0:
        return 1.0
    pk = math.comb(n, k) / 2 ** n
    return min(1.0, sum(math.comb(n, i) / 2 ** n for i in range(n + 1)
                        if math.comb(n, i) / 2 ** n <= pk + 1e-12))


def wilson(k, n, z=1.96):
    """比例的 Wilson 95% 区间；n 为 0 时返回 (nan, nan)。"""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def score(key, answers):
    """统计。

    :param key: 答案文件内容，每项含 n、A、B（各自是 "full" 或 "no_state"）
    :param answers: parse_answers 的输出，长度必须与 key 相同
    :returns: 字典：full、no_state、tie、n_decided、p_value、share_full、ci
    """
    if len(answers) != len(key):
        raise ValueError(f"答案有 {len(answers)} 个字符，但一共有 {len(key)} 组")
    full = no_state = tie = 0
    for a, k in zip(answers, key):
        if a == "=":
            tie += 1
        else:
            picked = k[a]
            full += picked == "full"
            no_state += picked == "no_state"
    n = full + no_state
    return {"full": full, "no_state": no_state, "tie": tie, "n_decided": n,
            "p_value": binom_two_sided(full, n),
            "share_full": full / n if n else float("nan"), "ci": wilson(full, n)}


def main():
    """命令行入口。"""
    sys.stdout.reconfigure(errors="replace")
    key = json.load(open(sys.argv[1], encoding="utf-8"))
    res = score(key, parse_answers(sys.argv[2]))
    lo, hi = res["ci"]
    print(f"选中全开 {res['full']} 组，选中关状态 {res['no_state']} 组，差不多 {res['tie']} 组")
    if res["n_decided"]:
        print(f"在有倾向的 {res['n_decided']} 组里，全开占 {100 * res['share_full']:.0f}%，"
              f"95% 区间 [{100 * lo:.0f}%, {100 * hi:.0f}%]，双侧 p = {res['p_value']:.3f}")


if __name__ == "__main__":
    main()
