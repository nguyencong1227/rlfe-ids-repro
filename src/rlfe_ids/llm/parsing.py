"""Phân tích câu trả lời của LLM thành nhãn.

- strict (mặc định, dùng cho số chính): tên lớp xuất hiện SỚM NHẤT trong câu trả lời (so khớp sau khi bỏ ký tự
  không phải chữ/số; tên dài hơn thắng khi cùng vị trí). Không có tên lớp nào -> None (tính là sai).
- fallback (chỉ để phân tích): khi strict = None, lấy nhãn đa số của các mẫu truy hồi (hoà -> mẫu gần nhất = cuối).
- fuzzy / lenient: phân tích lại câu trả lời bằng difflib / từ đồng nghĩa benign (thí nghiệm 500 luồng).
"""
import re, difflib
from collections import Counter

BEN = re.compile(r"\b(benign|normal|legitimate|not (an )?attack|no attack|not malicious|safe)\b", re.I)


def canon(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


class LabelParser:
    def __init__(self, classes):
        self.classes = list(classes)
        self.CAN = sorted([(canon(c), c) for c in classes], key=lambda x: -len(x[0]))

    def __call__(self, out):
        o = canon(out); best = None
        for cc, c in self.CAN:
            p = o.find(cc) if cc else -1
            if p >= 0 and (best is None or p < best[0]): best = (p, c)
        return best[1] if best else None


def parse(out, classes):
    return LabelParser(classes)(out)


def vote(nb):
    """nhãn đa số của các mẫu truy hồi (danh sách theo thứ tự prompt: gần nhất ở cuối); hoà -> nhãn gần nhất"""
    if not nb: return None
    cnt = Counter(nb); top = max(cnt.values())
    return [l for l in nb if cnt[l] == top][-1]


def fuzzy(out, classes):
    p = parse(out, classes)
    if p: return p
    toks = re.findall(r"[A-Za-z][A-Za-z0-9_\-]+", out)
    m = {canon(c): c for c in classes}
    for t in toks:
        hit = difflib.get_close_matches(canon(t), list(m), n=1, cutoff=0.8)
        if hit: return m[hit[0]]
    return "BENIGN" if BEN.search(out) and "BENIGN" in classes else None


def lenient(out, classes):
    p = parse(out, classes)
    return p if p else ("BENIGN" if BEN.search(out) else None)
