"""dawn/banwords.py 的测试：字节映射、屏蔽索引的几种情况，以及两条性质。

不需要模型和 torch。
"""
import random
import unittest

from dawn.banwords import BanIndex, gpt2_byte_decoder, token_bytes_of


class FakeTok:
    """只实现 token_bytes_of 用到的两个接口的假分词器。"""

    def __init__(self, tokens):
        """
        :param tokens: 列表，下标是 token id，值是分词器内部的 token 字符串（可以是 None）
        """
        self.tokens = tokens

    def __len__(self):
        return len(self.tokens)

    def convert_ids_to_tokens(self, ids):
        """
        :param ids: token id 列表
        :returns: 对应的 token 字符串列表
        """
        return [self.tokens[i] for i in ids]


def ends_inside(tail, tok, words):
    """参照实现：把 tok 接在 tail 后面，是否有屏蔽词在 tok 的范围内结束。

    :param tail: 已生成的字节
    :param tok: 候选 token 的字节
    :param words: 屏蔽词的字节串列表
    :returns: 布尔
    """
    s = tail + tok
    for w in words:
        for end in range(len(tail) + 1, len(s) + 1):
            if end >= len(w) and s[end - len(w):end] == w:
                return True
    return False


def has_word(data, words):
    """
    :param data: 字节串
    :param words: 屏蔽词的字节串列表
    :returns: data 里是否出现了任何一个屏蔽词
    """
    return any(w in data for w in words)


QIAN = "歉".encode("utf-8")

# 手工词表：下标就是 token id
VOCAB = [
    "对不起".encode("utf-8"),   # 0 整个屏蔽词
    "很抱歉".encode("utf-8"),   # 1 更长的 token 里藏着屏蔽词
    "对不".encode("utf-8"),     # 2
    "起".encode("utf-8"),       # 3
    "对".encode("utf-8"),       # 4
    "不".encode("utf-8"),       # 5
    "你好".encode("utf-8"),     # 6 无关
    QIAN[:1],                   # 7 “歉”的第一个字节
    QIAN[1:],                   # 8 “歉”的后两个字节
    "抱".encode("utf-8"),       # 9
    "起来".encode("utf-8"),     # 10 以“起”开头
    b"",                        # 11 取不到字节的位置
    "不起".encode("utf-8"),     # 12
]
WORDS = ("歉", "对不起")


class ByteDecoderTest(unittest.TestCase):
    def test_covers_all_bytes_once(self):
        dec = gpt2_byte_decoder()
        self.assertEqual(len(dec), 256)
        self.assertEqual(sorted(dec.values()), list(range(256)))

    def test_known_characters(self):
        dec = gpt2_byte_decoder()
        self.assertEqual(dec["Ġ"], 0x20)  # 空格
        self.assertEqual(dec["a"], ord("a"))
        self.assertEqual(bytes(dec[ch] for ch in "æĬ±"), "抱".encode("utf-8"))


class TokenBytesTest(unittest.TestCase):
    def test_decodes_byte_level_tokens(self):
        tok = FakeTok(["æĬ±", "Ġhello", "<特殊>", None, ""])
        self.assertEqual(token_bytes_of(tok), [
            "抱".encode("utf-8"),
            b" hello",
            "<特殊>".encode("utf-8"),  # 含映射表之外的字符：原样存
            b"",
            b"",
        ])


class BanIndexTest(unittest.TestCase):
    def setUp(self):
        self.index = BanIndex(VOCAB, WORDS)

    def test_max_len_is_longest_word_in_bytes(self):
        self.assertEqual(self.index.max_len, len("对不起".encode("utf-8")))

    def test_tokens_containing_a_word_are_always_banned(self):
        self.assertEqual(self.index.always, [0, 1])
        self.assertEqual(self.index.banned_ids(b""), [0, 1])
        self.assertEqual(self.index.banned_ids("你好".encode("utf-8")), [0, 1])

    def test_word_split_across_two_tokens(self):
        # 结尾是“对不”：以“起”开头的 token 都不能选，“不起”可以（拼出来是“对不不起”）
        self.assertEqual(self.index.banned_ids("对不".encode("utf-8")), [0, 1, 3, 10])
        # 结尾是“对”：只拦“不起”
        self.assertEqual(self.index.banned_ids("对".encode("utf-8")), [0, 1, 12])

    def test_word_split_across_three_tokens_blocks_only_the_last(self):
        tail = b""
        self.assertNotIn(4, self.index.banned_ids(tail))  # “对”可以出现
        tail += VOCAB[4]
        self.assertNotIn(5, self.index.banned_ids(tail))  # “不”也可以
        tail += VOCAB[5]
        self.assertIn(3, self.index.banned_ids(tail))     # “起”被拦

    def test_token_that_is_part_of_a_character(self):
        self.assertNotIn(7, self.index.banned_ids(b""))  # 半个“歉”本身可以出现
        self.assertIn(8, self.index.banned_ids("你好".encode("utf-8") + QIAN[:1]))
        # “抱”和“歉”的第一个字节相同，但结尾是完整的“抱”时不该拦
        self.assertNotIn(8, self.index.banned_ids("抱".encode("utf-8")))

    def test_unrelated_and_empty_tokens_are_never_banned(self):
        for tail in (b"", "对".encode("utf-8"), "对不".encode("utf-8"), QIAN[:1], QIAN[:2]):
            banned = self.index.banned_ids(tail)
            self.assertNotIn(6, banned)
            self.assertNotIn(11, banned)

    def test_no_words_bans_nothing(self):
        for words in ((), ("",)):
            index = BanIndex(VOCAB, words)
            self.assertEqual(index.max_len, 0)
            self.assertEqual(index.banned_ids("对不".encode("utf-8")), [])


def ascii_vocab():
    """字母表很小的词表，屏蔽词之间、token 之间有大量重叠。

    :returns: (token 字节列表, 屏蔽词元组)
    """
    vocab = [b""]
    for a in b"abc":
        vocab.append(bytes([a]))
        for b in b"abc":
            vocab.append(bytes([a, b]))
            for c in b"abc":
                vocab.append(bytes([a, b, c]))
    return vocab, ("ab", "bca", "ccc")


def fragment_vocab():
    """把一句中文的字节切成 1 到 4 字节的任意片段，模拟只含半个汉字的 token。

    :returns: (token 字节列表, 屏蔽词元组)
    """
    data = "对不起抱歉对不住你好".encode("utf-8")
    vocab = sorted({data[i:i + n] for i in range(len(data)) for n in range(1, 5)})
    return vocab, ("歉", "对不起", "对不住")


class BanIndexPropertyTest(unittest.TestCase):
    def test_banned_iff_a_word_would_end_inside_the_token(self):
        rng = random.Random(0)
        for vocab, words in (ascii_vocab(), fragment_vocab()):
            index = BanIndex(vocab, words)
            wbytes = [w.encode("utf-8") for w in words]
            for _ in range(300):
                tail = b"".join(rng.choice(vocab) for _ in range(rng.randint(0, 6)))
                banned = set(index.banned_ids(tail))
                for i, tok in enumerate(vocab):
                    self.assertEqual(i in banned, ends_inside(tail, tok, wbytes), (tail, tok))
                # 只给最后 max_len - 1 个字节，结果应该一样
                keep = index.max_len - 1
                if len(tail) >= keep:
                    self.assertEqual(set(index.banned_ids(tail[len(tail) - keep:])), banned)

    def test_generation_that_avoids_banned_tokens_never_spells_a_word(self):
        rng = random.Random(1)
        for vocab, words in (ascii_vocab(), fragment_vocab()):
            index = BanIndex(vocab, words)
            wbytes = [w.encode("utf-8") for w in words]
            # 固定开头的结尾是屏蔽词的前一段，这是最容易漏的情况
            for prefix in (b"", wbytes[0][:-1], wbytes[1][:1]):
                self.assertFalse(has_word(prefix, wbytes))
                for _ in range(40):
                    made = prefix
                    for _ in range(40):
                        banned = set(index.banned_ids(made))
                        allowed = [t for i, t in enumerate(vocab) if i not in banned]
                        self.assertTrue(allowed)
                        made += rng.choice(allowed)
                    self.assertFalse(has_word(made, wbytes), made)


if __name__ == "__main__":
    unittest.main()
