"""「实际听到的音」与「应读的音」逐字对比（基于 ZIPA 音素后验概率）。

为什么需要：Pronunciada 是按应读音素去打分的，只问"应该有的音在不在"，
看不到**多出来的音**（营 yíng → líng）、**变了的元音**（浓 nóng → néng）、
**多余的送气**（直 zhí → chí）等。

做法（对所有字一视同仁，没有针对具体字的规则）：
  1. ZIPA 音素识别器不看原文，给出每 20ms 每个音素的概率（后验）。
  2. 贪心解码出听到的音素串，与整句应读音素做编辑距离对齐 → 知道每个字听到了什么。
  3. 每类问题都给出一个 0~1 的「证据强度」：大致是"这个问题确实存在"的概率，
     直接取自音素后验（例如送气强度 = 声母处 /ʰ/ 的最大概率），
     而不是只看第一候选。这样第二候选里的问题也能被发现，
     且不同问题之间可以排序，报告只挑最显著的几条。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pronunciada.acoustic import greedy_tokens

# ZIPA 输出的是单个 IPA 字符（tɕʰ → t, ɕ, ʰ），两边都按字符比较
_CONS = set("pbtdkgmnŋfvszʂʐɕʑxhlɻʈɖʰ")
_NASAL_ONSET = {"n", "l", "m"}
_RHOTIC = {"ɻ", "ɚ"}
_CODA = {"n", "ŋ"}
_GLIDES = {"j", "w", "ɥ"}
# 元音按听感分大类；同类之间的差别（ə/ɤ、o/u…）多为音位变体，不报
_VCLASS = {**{v: "I" for v in "iɪ"}, "y": "Y", **{v: "U" for v in "uʊoɔ"},
           **{v: "E" for v in "əɤeɛœ"}, **{v: "A" for v in "aɑæɐ"}, "ɨ": "Z"}
_GLIDE_EQ = {"j": "jiɪ", "w": "wuʊ", "ɥ": "ɥy"}
# 不送气声母（首字符）→ 对应送气音的拼音
_UNASP = {"p": "p", "t": "t", "k": "k", "ʈ": "ch", "ts": "c", "tɕ": "q"}
# 声母里容易互相听混、对听感影响很小的，不报；
# p/t/k 之间的混淆在快语速下是识别器常见错误，人耳一般听不出
_LOOSE = {frozenset(p) for p in [("ʂ", "s"), ("ʈ", "t"), ("x", "h"), ("ʐ", "l"), ("ʐ", "ɻ"),
                                  ("p", "t"), ("t", "k"), ("p", "k")]}
# 鼻音尾被下一个字的声母同化是正常连读（信号 xìn→xìŋ hào），不报
_ASSIM = {"ŋ": set("kxhg"), "n": set("tdnlsʂɕʈz")}
_GLIDE_COST = {frozenset(p) for p in [("j", "i"), ("w", "u"), ("ɥ", "y"), ("w", "ʊ"), ("j", "ɪ")]}

MIN_SEV = 0.25   # 证据强度低于此的候选直接丢弃


@dataclass
class Finding:
    kind: str                 # extra_onset / rhotic / aspiration / initial / nasal / vowel / medial_drop / swallowed
    sev: float                # 证据强度 0~1
    zh: str                   # 中文描述
    detail: dict = field(default_factory=dict)   # 生成「听起来像 xx」用


class Posteriors:
    """ZIPA 的逐帧音素概率。"""

    def __init__(self, scorer, wav16: np.ndarray):
        lpa, _, _ = scorer._posteriors(wav16.astype(np.float32), {})
        self.P = np.exp(lpa)
        self.tokens = scorer.am.tokens
        self.idx = {t: i for i, t in enumerate(self.tokens)}
        self.fs = len(wav16) / 16000 / max(1, lpa.shape[0])
        self.greedy = [(t, s * self.fs, e * self.fs) for t, s, e in greedy_tokens(lpa, self.tokens)]

    def maxp(self, toks, a: float, b: float) -> float:
        """时间段 [a,b] 内这些音素（任一）的最大概率。"""
        ids = [self.idx[t] for t in toks if t in self.idx]
        if not ids:
            return 0.0
        fa, fb = max(0, int(a / self.fs)), max(int(a / self.fs) + 1, int(np.ceil(b / self.fs)))
        seg = self.P[fa:fb, ids]
        return float(seg.max()) if seg.size else 0.0


def _split(ipa: str) -> list[str]:
    return [ch for ch in ipa if not ch.isspace()]


def _cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if frozenset((a, b)) in _GLIDE_COST:
        return 0.2
    ca, cb = a in _CONS, b in _CONS
    if ca and cb:
        return 0.7
    if not ca and not cb:
        return 0.5
    return 1.0


def _align(exp: list[str], hrd: list[str]):
    """编辑距离对齐，返回 [(exp下标或None, hrd下标或None)]。"""
    n, m = len(exp), len(hrd)
    D = np.zeros((n + 1, m + 1), dtype=np.float32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ei = exp[i - 1]
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + _cost(ei, hrd[j - 1]), D[i - 1, j] + 1, D[i, j - 1] + 1)
    i, j, path = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and np.isclose(D[i, j], D[i - 1, j - 1] + _cost(exp[i - 1], hrd[j - 1])):
            path.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and np.isclose(D[i, j], D[i - 1, j] + 1):
            path.append((i - 1, None)); i -= 1
        else:
            path.append((None, j - 1)); j -= 1
    return path[::-1]


def _ops_per_char(expected_by_char, hrd):
    """对齐后，每个字的操作列表：('m',应读,听到) / ('d',应读,None) / ('i',None,听到)。"""
    exp, owner = [], []
    for ci, phs in enumerate(expected_by_char):
        for p in phs:
            for ch in _split(p):
                exp.append(ch)
                owner.append(ci)
    nC = len(expected_by_char)
    ops = [[] for _ in range(nC)]
    if not exp or not hrd:
        return ops
    pending = []
    for ei, hj in _align(exp, hrd):
        if ei is None:
            pending.append(hrd[hj])
            continue
        c = owner[ei]
        if pending:
            # 字间多出的音：卷舌音归前一个字的字尾（后字以辅音开头且自身无卷舌时），其余归后一个字的开头
            prev = owner[ei - 1] if ei > 0 else None
            c_exp = [e for e, o in zip(exp, owner) if o == c]
            if prev is not None and prev != c and c_exp[0] in _CONS \
                    and not any(e in _RHOTIC for e in c_exp):
                ops[prev] += [("i", None, h) for h in pending if h in _RHOTIC]
                pending = [h for h in pending if h not in _RHOTIC]
            ops[c] += [("i", None, h) for h in pending]
            pending = []
        ops[c].append(("m", exp[ei], hrd[hj]) if hj is not None else ("d", exp[ei], None))
    if pending and nC:
        ops[-1] += [("i", None, h) for h in pending]
    return ops


def check(post: Posteriors, expected_by_char: list[list[str]],
          spans: list[tuple[float, float]]) -> tuple[list[list[Finding]], list[str]]:
    """expected_by_char：每个字的应读音素（Pronunciada 的 IPA，如 ['tɕʰ','j','ɛ']）。
    spans：每个字的时间 (起, 止)。返回 (每个字的问题列表, 每个字听到的音素串)。"""
    nC = len(expected_by_char)
    ops = _ops_per_char(expected_by_char, [t for t, _, _ in post.greedy])
    out = [[] for _ in range(nC)]
    heard_str = []
    for c in range(nC):
        o, (a, b) = ops[c], spans[c]
        heard_str.append("".join(h for _, _, h in o if h is not None))
        exp_c = [e for _, e, _ in o if e is not None]
        if not exp_c:
            continue
        f = out[c]
        nxt = _split(expected_by_char[c + 1][0])[0] if c + 1 < nC and expected_by_char[c + 1] else ""
        init_ipa = expected_by_char[c][0] if expected_by_char[c] else ""
        zero_initial = exp_c[0] not in _CONS
        vowels_exp = [e for e in exp_c if e in _VCLASS]

        # 吞字：应读的音几乎都没对上
        matched = [x for x in o if x[0] == "m"]
        if not matched:
            sev = 1 - max((post.maxp([e], a, b) for e in exp_c), default=0)
            if sev >= MIN_SEV:
                f.append(Finding("swallowed", sev, "整个字几乎没读出来（吞字）"))
            continue

        # 1) 零声母字开头多出 n/l/m（营 yíng → líng）
        lead = []
        for k, e, h in o:
            if k != "i":
                break
            lead.append(h)
        onset = next((h for h in reversed(lead) if h in _NASAL_ONSET), None)
        if zero_initial and onset:
            sev = post.maxp([onset], a - 0.05, a + 0.12)
            if sev >= MIN_SEV:
                f.append(Finding("extra_onset", sev, f"开头多了 /{onset}/ 音", {"onset": onset}))

        # 2) 多了卷舌音（额 é → er）：用后验，第二候选也算
        if not any(e in _RHOTIC for e in exp_c):
            sev = post.maxp(["ɻ"], a, b)
            if sev >= MIN_SEV:
                f.append(Finding("rhotic", sev, "多了卷舌音（听起来像 er / 儿化）"))

        # 3) 送气过重：不送气的塞音/塞擦音声母，声母处出现 /ʰ/（直 zhí → chí）
        init_key = next((k for k in sorted(_UNASP, key=len, reverse=True)
                         if init_ipa.startswith(k)), None)
        if init_key and "ʰ" not in init_ipa:
            sev = post.maxp(["ʰ"], a, a + 0.15)
            if sev >= MIN_SEV:
                f.append(Finding("aspiration", sev, "声母送气过重", {"init_key": init_key}))

        # 4) 声母被读成别的声母
        first = next(((e, h) for k, e, h in o if k == "m"), None)
        if first and not zero_initial:
            e, h = first
            if (e != h and e in _CONS and h in _CONS and h not in _CODA and h != "ʰ"
                    and frozenset((e, h)) not in _LOOSE):
                sev = post.maxp([h], a, a + 0.15) * (1 - post.maxp([e], a, a + 0.15))
                if sev >= MIN_SEV:
                    f.append(Finding("initial", sev, f"声母 /{init_ipa}/ 听起来像 /{h}/",
                                     {"from": init_ipa, "to": h}))

        # 5) 介音丢失（nuǎn → nǎn）：识别器常把介音并进元音里输出，单看概率低会误报，
        #    所以要求对齐里确实缺了这个介音、且概率低，并按该检测的可靠性打折
        for g in (e for e in exp_c if e in _GLIDES):
            p_g = post.maxp(list(_GLIDE_EQ[g]), a, b)
            deleted = any(k == "d" and e == g for k, e, _ in o)
            if deleted and p_g < 0.5:
                sev = 0.7 * (1 - p_g)
                if sev >= MIN_SEV:
                    f.append(Finding("medial_drop", sev, f"介音 /{g}/ 丢失", {"glide": g}))

        # 6) 主元音变成另一类元音（浓 nóng → néng）
        for k, e, h in o:
            if k == "m" and e in _VCLASS and h in _VCLASS and _VCLASS[e] != _VCLASS[h]:
                sev = post.maxp([h], a, b) * (1 - post.maxp([e], a, b))
                if sev >= MIN_SEV:
                    f.append(Finding("vowel", sev, f"元音 /{e}/ 听起来像 /{h}/", {"from": e, "to": h}))
                break

        # 7) 前后鼻音（排除被下一个字声母同化的正常连读）
        if matched and matched[-1][1] in _CODA and matched[-1][2] in _CODA \
                and matched[-1][1] != matched[-1][2] and nxt not in _ASSIM[matched[-1][2]]:
            e, h = matched[-1][1], matched[-1][2]
            sev = post.maxp([h], a, b + 0.05) * (1 - post.maxp([e], a, b + 0.05))
            if sev >= MIN_SEV:
                name = {"n": "前鼻音 -n", "ŋ": "后鼻音 -ng"}
                f.append(Finding("nasal", sev, f"{name[e]} 读成了 {name[h]}", {"from": e, "to": h}))
    return out, heard_str


def competitor(post: Posteriors, expected: str, a: float, b: float) -> tuple[str, float]:
    """该时间段里除应读音以外概率最高的音素（用来说明"听起来像什么"）。"""
    fa, fb = max(0, int(a / post.fs)), max(int(a / post.fs) + 1, int(np.ceil(b / post.fs)))
    seg = post.P[fa:fb].max(axis=0) if fb > fa else post.P[fa]
    skip = set(_split(expected))
    for i in np.argsort(-seg):
        t = post.tokens[i]
        if i < 4 or t in skip or not t.strip():
            continue
        return t, float(seg[i])
    return "", 0.0


# ------------------------------------------------------------------ 英文
import unicodedata

# 英文元音按听感分类（ship/sheep 的 ɪ/i、bed/bad 的 ɛ/æ 都是有意义的区别）
_EN_VCLASS = {"i": "i", "ɪ": "ɪ", "e": "E", "ɛ": "E", "æ": "Æ", "a": "A", "ɑ": "A", "ɒ": "A",
              "ɔ": "A", "ʌ": "Ə", "ə": "Ə", "ɜ": "Ə", "ɚ": "Ə", "ʊ": "ʊ", "u": "u", "o": "O"}
_EN_CONS = set("pbtdkgmnŋfvθðszʃʒhlɹrwjɾɫ")
# 听感上几乎没区别、或识别器常混的，不报
_EN_LOOSE = {frozenset(p) for p in [("ɹ", "r"), ("l", "ɫ"), ("t", "ɾ"), ("d", "ɾ"), ("ð", "d"),
                                     ("n", "ŋ"), ("m", "n")]}


_DEVOICE = {"z": "s", "d": "t", "v": "f", "b": "p", "g": "k", "ð": "θ", "ʒ": "ʃ"}


def _en_split(ipa: str) -> list[str]:
    """拆成单个音素字符，去掉附加符号（l̴ → l），儿化符号 ˞ 保留。"""
    return [ch for ch in ipa if not ch.isspace() and (ch == "˞" or not unicodedata.combining(ch))]


def check_en(post: Posteriors, expected_by_word: list[list[str]],
             spans: list[tuple[float, float]]) -> tuple[list[list[Finding]], list[str]]:
    """英文逐词：辅音替换（th→s/f、v→b…）、词尾辅音丢失、元音变了、多出来的音、整个词被吞。"""
    exp_words = [[ch for p in phs for ch in _en_split(p)] for phs in expected_by_word]
    hrd = [ch for t, _, _ in post.greedy for ch in _en_split(t)]
    ops = _ops_per_char([["".join(w)] if w else [] for w in exp_words], hrd)
    nW = len(exp_words)
    out = [[] for _ in range(nW)]
    heard_str = []
    for c in range(nW):
        o, (a, b) = ops[c], spans[c]
        heard = "".join(h for _, _, h in o if h is not None)
        heard_str.append(heard)
        exp_c = [e for _, e, _ in o if e is not None]
        if not exp_c:
            continue
        f = out[c]
        like = f"/{heard}/" if heard else ""
        matched = [x for x in o if x[0] == "m"]
        if not matched:
            sev = 1 - max((post.maxp([e], a, b) for e in exp_c), default=0)
            if sev >= MIN_SEV:
                f.append(Finding("swallowed", sev, "整个词几乎没读出来（吞词）"))
            continue
        # 1) 辅音替换：取证据最强的一处
        best = None
        for k, e, h in o:
            if k == "m" and e != h and e in _EN_CONS and h in _EN_CONS and frozenset((e, h)) not in _EN_LOOSE:
                sev = post.maxp([h], a, b) * (1 - post.maxp([e], a, b))
                if best is None or sev > best[0]:
                    best = (sev, e, h)
        if best and best[0] >= MIN_SEV:
            f.append(Finding("sub", best[0], f"辅音 /{best[1]}/ 听起来像 /{best[2]}/",
                             {"from": best[1], "to": best[2], "like": like}))
        # 2) 词尾辅音丢失（bank → bang、shoes → shoe）
        tail = []
        for k, e, h in reversed(o):
            if k == "i":
                continue
            if k == "d" and e in _EN_CONS:
                tail.append(e)
                continue
            break
        if tail:
            # 词尾浊辅音清化（shoes 结尾 z 读得像 s）是英语的正常现象，清浊对也算"读出来了"
            p_last = max(post.maxp([e, _DEVOICE.get(e, e)], a + 0.6 * (b - a), b + 0.08) for e in tail)
            sev = 0.85 * (1 - p_last)
            if sev >= MIN_SEV:
                gone = "".join(reversed(tail))
                f.append(Finding("final_drop", sev, f"词尾 /{gone}/ 没读出来", {"gone": gone, "like": like}))
        # 3) 元音变成另一类（识别器对英文元音的细分不太稳，打八折）
        for k, e, h in o:
            if k == "m" and e in _EN_VCLASS and h in _EN_VCLASS and _EN_VCLASS[e] != _EN_VCLASS[h]:
                sev = 0.8 * post.maxp([h], a, b) * (1 - post.maxp([e], a, b))
                if sev >= MIN_SEV:
                    f.append(Finding("vowel", sev, f"元音 /{e}/ 听起来像 /{h}/", {"from": e, "to": h, "like": like}))
                break
        # 4) 词首多出来的辅音（不是上一个词词尾连读过来的）
        lead = []
        for k, e, h in o:
            if k != "i":
                break
            lead.append(h)
        prev_last = exp_words[c - 1][-1] if c and exp_words[c - 1] else ""
        extra = [h for h in lead if h in _EN_CONS and h != prev_last]
        if extra:
            sev = 0.7 * post.maxp([extra[-1]], a - 0.05, a + 0.1)
            if sev >= MIN_SEV:
                f.append(Finding("extra_sound", sev, f"开头多了 /{extra[-1]}/ 音", {"like": like}))
    return out, heard_str
