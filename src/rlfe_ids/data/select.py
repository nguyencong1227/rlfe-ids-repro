"""Tập con đánh giá N luồng phân tầng (mặc định 500) — lựa chọn của nhóm tái hiện để chạy nhanh, KHÔNG phải protocol của bài.

Quy tắc: mỗi lớp có trong test nhận min(số luồng, Q) (Q=10, lớp hiếm lấy hết), phần còn lại chia theo
phân phối tự nhiên của test (largest remainder), seed 0, rồi xáo trộn (seed 0).
Lưu sel<N>.npy (danh sách truy vấn theo thứ tự) và sel<N>_meta.json (số luồng mỗi lớp + trọng số tự nhiên).
"""
import os, json
import numpy as np
from ..paths import ds_dir
from .io import load_split


def select_subset(ds, N=500, Q=10, seed=0):
    D = ds_dir(ds); rng = np.random.default_rng(seed)
    sp = load_split(ds); classes = sp["classes"]; ym = np.load(os.path.join(D, "y_mapped.npy"))
    te = np.load(os.path.join(D, "idx_test.npy")); yt = ym[te]
    cnt = np.bincount(yt, minlength=len(classes)).astype(np.int64)
    alloc = np.minimum(cnt, Q)
    rest = N - alloc.sum(); assert rest >= 0, "quá nhiều lớp so với N"
    w = cnt / cnt.sum(); spare = cnt - alloc
    ideal = w * rest; extra = np.minimum(np.floor(ideal).astype(np.int64), spare)
    left = rest - extra.sum(); order = np.argsort(-(ideal - np.floor(ideal)))
    while left > 0:
        for c in order:
            if left == 0: break
            if extra[c] < spare[c]: extra[c] += 1; left -= 1
    alloc = alloc + extra; assert alloc.sum() == N, alloc.sum()
    sel = []
    for c in range(len(classes)):
        if alloc[c] == 0: continue
        cand = te[yt == c]; sel.append(rng.choice(cand, alloc[c], replace=False))
    sel = rng.permutation(np.concatenate(sel))
    np.save(os.path.join(D, f"sel{N}.npy"), sel)
    meta = {"dataset": ds, "N": N, "Q": Q, "classes": classes, "alloc": {classes[c]: int(alloc[c]) for c in range(len(classes))},
            "natural_weight": {classes[c]: float(w[c]) for c in range(len(classes))}, "n_test": int(len(te))}
    json.dump(meta, open(os.path.join(D, f"sel{N}_meta.json"), "w"), indent=1)
    print(json.dumps(meta["alloc"]))
    return meta
