"""生成时屏蔽指定的词：根据已经生成的结尾，算出下一步哪些 token 不能选。

为什么不直接“屏蔽某几个 token”：同一个词在不同上下文里会被切成不同的 token。
比如“对不起”可以是一个 token，也可以是“对不”+“起”，还可能藏在更长的 token 里（“很抱歉”）。
这里按字节匹配，三种情况都覆盖：

1. token 自己就含有屏蔽词：永远不能选；
2. 已生成的结尾是屏蔽词的前一段，token 以剩下的一段开头：这一步不能选；
3. 屏蔽词跨三个以上 token：只拦“补完最后一段”的那个 token，前面的半截可以出现。

按字节而不是按字符，是因为字节级 BPE 的 token 可能只是一个汉字的一部分字节。
本模块不依赖 torch，可以单独测试。

它只能挡住字面上的词。模型换一种说法表达同样的意思（比如“是我做得不好”），这里拦不住。
"""


def gpt2_byte_decoder():
    """GPT-2 式字节级 BPE 把每个字节写成一个可打印字符；这里返回反向映射。

    :returns: 字典，字符 → 字节值（0 到 255）
    """
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_bytes_of(tok):
    """取出分词器里每个 token 对应的原始字节。

    :param tok: transformers 的分词器（字节级 BPE，比如 Qwen2.5 的）
    :returns: 列表，下标是 token id，值是 bytes；取不到的位置是空 bytes
    """
    dec = gpt2_byte_decoder()
    out = []
    for s in tok.convert_ids_to_tokens(list(range(len(tok)))):
        if not s:
            out.append(b"")
        elif all(ch in dec for ch in s):
            out.append(bytes(dec[ch] for ch in s))
        else:
            # 特殊 token（如 <|im_end|>）是原样存的字符串，不走字节映射
            out.append(s.encode("utf-8"))
    return out


class BanIndex:
    """针对一组屏蔽词和一份词表预先建好的索引。"""

    def __init__(self, token_bytes, words):
        """
        :param token_bytes: token_bytes_of 的输出（下标是 token id）
        :param words: 要屏蔽的词（字符串），空串会被忽略
        """
        self.words = sorted({w.encode("utf-8") for w in words if w})
        self.max_len = max((len(w) for w in self.words), default=0)
        # 屏蔽词去掉开头若干字节后剩下的部分 → 以它开头的 token
        self._by_rest = {w[i:]: [] for w in self.words for i in range(1, len(w))}
        by_first = {}
        for rest in self._by_rest:
            by_first.setdefault(rest[0], []).append(rest)
        self.always = []
        for i, b in enumerate(token_bytes):
            if not b:
                continue
            if any(w in b for w in self.words):
                self.always.append(i)
                continue
            for rest in by_first.get(b[0], ()):
                if b.startswith(rest):
                    self._by_rest[rest].append(i)
        self._always = set(self.always)

    def banned_ids(self, tail):
        """给定已生成内容的结尾，返回下一步不能选的 token id。

        一个 token 被禁，当且仅当把它接在 tail 后面会让某个屏蔽词在它里面结束。

        :param tail: 已生成内容末尾的字节，至少要有 max_len - 1 个字节（不够就给全部）
        :returns: 升序的 token id 列表
        """
        out = set(self._always)
        for w in self.words:
            for i in range(1, len(w)):
                if tail.endswith(w[:i]):
                    out.update(self._by_rest[w[i:]])
        return sorted(out)
