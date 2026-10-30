"""Chỉ số từ file dự đoán jsonl (RAG / LLM-IDS).

Định nghĩa (bài không định nghĩa recall):
- accuracy           : tỉ lệ đúng nhãn (câu trả lời không có nhãn hợp lệ tính là SAI — chế độ strict)
- detection_recall   : tỉ lệ luồng tấn công được dự đoán thành MỘT lớp tấn công bất kỳ (không có nhãn = bỏ sót)
- benign_fpr         : tỉ lệ luồng benign bị dự đoán khác BENIGN
- accuracy_natural_weighted (tập con 500): Σ_c w_c·recall_c với w_c = tỉ lệ lớp c trong toàn bộ test
"""
import os, json, glob
from collections import Counter
import numpy as np
from ..llm.parsing import parse, vote, fuzzy, lenient


def _fb(r):
    """fallback: khi LLM không trả nhãn hợp lệ, lấy nhãn đa số của mẫu truy hồi (hoà -> mẫu gần nhất = cuối)"""
    nb = r.get("nbr") or []
    if not nb: return None
    cnt = Counter(nb); top = max(cnt.values()); cands = [l for l in nb if cnt[l] == top]
    return cands[-1]


def read_jsonl(path):
    return [json.loads(l) for l in open(path)]


def metrics_records(R, benign="BENIGN", fallback=False):
    if fallback: R = [dict(r, pred=r["pred"] if r["pred"] is not None else _fb(r)) for r in R]
    t = np.array([r["true"] for r in R]); p = np.array([r["pred"] if r["pred"] is not None else "__NONE__" for r in R])
    labs = sorted(set(t))
    acc = float((t == p).mean()); att = t != benign
    det = float((p[att] != benign).mean()) if att.any() else float("nan")
    fpr = float(((p[~att] != benign)).mean()) if (~att).any() else float("nan")
    rc = {l: float((p[t == l] == l).mean()) for l in labs}
    w = {l: float((t == l).mean()) for l in labs}
    prec = {}
    for l in labs:
        sel = p == l; prec[l] = float((t[sel] == l).mean()) if sel.any() else 0.0
    f1 = {l: (2 * prec[l] * rc[l] / (prec[l] + rc[l]) if prec[l] + rc[l] > 0 else 0.0) for l in labs}
    return {"n": len(R), "accuracy": acc, "detection_recall": det, "benign_fpr": fpr,
            "macro_recall": float(np.mean(list(rc.values()))), "weighted_precision": float(sum(w[l] * prec[l] for l in labs)),
            "weighted_recall": float(sum(w[l] * rc[l] for l in labs)), "weighted_f1": float(sum(w[l] * f1[l] for l in labs)),
            "macro_f1": float(np.mean(list(f1.values()))), "unparsed_rate": float((p == "__NONE__").mean()),
            "per_class_recall": rc, "class_counts": {l: int((t == l).sum()) for l in labs}}


def metrics(path, benign="BENIGN", nmax=None, fallback=False):
    R = read_jsonl(path)
    if nmax: R = R[:nmax]
    return metrics_records(R, benign, fallback)


# ---------------------------------------------------------------- tập con 500 luồng
def score(t, p, nat):
    t = np.array(t); p = np.array([x if x is not None else "__NONE__" for x in p]); labs = sorted(set(t))
    rc = {l: float((p[t == l] == l).mean()) for l in labs}
    att = t != "BENIGN"
    wsum = sum(nat.get(l, 0) for l in labs)
    return {"n": int(len(t)), "accuracy": float((t == p).mean()),
            "accuracy_natural_weighted": float(sum(nat.get(l, 0) * rc[l] for l in labs) / wsum) if wsum else None,
            "macro_recall": float(np.mean(list(rc.values()))), "detection_recall": float((p[att] != "BENIGN").mean()) if att.any() else None,
            "benign_fpr": float((p[~att] != "BENIGN").mean()) if (~att).any() else None, "unparsed_rate": float((p == "__NONE__").mean()),
            "per_class_recall": rc}


def natural_weights(ds, labelmap="none", sel="sel500"):
    from ..paths import ds_dir
    from ..rag.defaults import G8
    m = json.load(open(os.path.join(ds_dir(ds), f"{sel}_meta.json")))["natural_weight"]
    if labelmap == "none": return m
    out = {}
    for c, w in m.items(): out[G8(c)] = out.get(G8(c), 0) + w
    return out


def evaluate_subset_file(f, nat=None):
    """chỉ số cho một file rag500: strict + fallback + fuzzy + lenient + câu trả lời cắt 16/32 ký tự"""
    tag = os.path.basename(f)[:-6]; R = read_jsonl(f)
    dj = f[:-6] + ".done.json"; args = json.load(open(dj)).get("args", {}) if os.path.exists(dj) else {}
    if not R: return None
    ds = args.get("ds") or tag.split("_")[0]
    if nat is None: nat = natural_weights(ds, args.get("labelmap", "none"), args.get("sel", "sel500"))
    classes = sorted(set(nat)); t = [r["true"] for r in R]
    e = {"complete": os.path.exists(dj), "args": args, "strict": score(t, [r["pred"] for r in R], nat)}
    if args.get("engine", "llamacpp") in ("llamacpp", "hf"):
        e["fallback"] = score(t, [r["pred"] if r["pred"] is not None else vote(r["nbr"]) for r in R], nat)
        e["fuzzy"] = score(t, [fuzzy(r["out"], classes) for r in R], nat)
        e["lenient"] = score(t, [lenient(r["out"], classes) for r in R], nat)
        for n in (16, 32): e[f"trunc{n}"] = score(t, [parse(r["out"][:n], classes) for r in R], nat)
        e["top_unparsed_answers"] = Counter(r["out"][:40] for r in R if r["pred"] is None).most_common(8)
    return e


def evaluate_subset_glob(pattern):
    res = {}
    for f in sorted(glob.glob(pattern)):
        e = evaluate_subset_file(f)
        if e is not None: res[os.path.basename(f)[:-6]] = e
    return res
