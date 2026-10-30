"""Ánh xạ nhãn + chia tập.

- CIC-IDS2017 (cic17, cic17o): chia 80/20 phân tầng (seed 0); KB ban đầu = 100 mẫu/lớp lấy từ phần train.
- Các bộ khác: KB ban đầu = 100 mẫu/lớp lấy từ toàn bộ dữ liệu, phần còn lại là test.
Lưu y_mapped.npy, idx_train.npy (cic17), idx_kbpool.npy, idx_test.npy, test_perm.npy (thứ tự ngẫu nhiên của test
cho các lần chạy LLM), split_meta.json.
"""
import os, re, json
import numpy as np
from ..paths import ds_dir
from .io import load_X

NFEAT = {"ciot23": 39}    # CICIoT2023: 39 đặc trưng của bản CSV hiện hành


def norm_label(lbl, ds):
    l = re.sub(r"\s+", " ", re.sub(r"[^\x20-\x7e]+", "-", lbl)).strip()
    l = re.sub(r"\s*-\s*", " - ", l) if l.startswith("Web Attack") else l
    if re.search(r"attempted", l, re.I): return "BENIGN"          # luồng 'Attempted' (Distrinet) -> benign (không có payload độc hại)
    if ds == "cic17":
        if l == "Infiltration - Portscan": return "Portscan"
    if ds == "cse18" and l.startswith("Infiltration"): return "Infiltration"
    if l.upper() in ("BENIGN", "BENIGNTRAFFIC", "BENIGN_TRAFFIC", "BENIGN_FINAL"): return "BENIGN"
    return l


def split(ds, kb_per_class=100, test_size=0.2, seed=0):
    D = ds_dir(ds); rng = np.random.default_rng(seed)
    X, m = load_X(ds); raw = np.array(m["classes"]); y = np.load(os.path.join(D, "y.npy"))
    mapped = np.array([norm_label(l, ds) for l in raw])
    classes = sorted(set(mapped), key=lambda s: (s != "BENIGN", s))
    cid = {c: i for i, c in enumerate(classes)}
    ym = np.array([cid[x] for x in mapped], dtype=np.int16)[y]
    np.save(os.path.join(D, "y_mapped.npy"), ym)
    nfeat = NFEAT.get(ds, len(m["feats"]))
    counts = {c: int((ym == i).sum()) for i, c in enumerate(classes)}
    info = {"dataset": ds, "classes": classes, "feats": m["feats"][:nfeat], "counts": counts, "raw_to_mapped": {r: norm_label(r, ds) for r in raw}}
    if ds in ("cic17", "cic17o"):
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(ym)); tr, te = train_test_split(idx, test_size=test_size, stratify=ym, random_state=seed)
        np.save(os.path.join(D, "idx_train.npy"), np.sort(tr)); np.save(os.path.join(D, "idx_test.npy"), np.sort(te))
        pool_src = np.sort(tr)
    else:
        pool_src = np.arange(len(ym))
    kb = []
    for i in range(len(classes)):
        cand = pool_src[ym[pool_src] == i]
        kb.append(rng.choice(cand, min(kb_per_class, len(cand)), replace=False))
    kb = np.sort(np.concatenate(kb)); np.save(os.path.join(D, "idx_kbpool.npy"), kb)
    if ds not in ("cic17", "cic17o"):
        te = np.setdiff1d(np.arange(len(ym)), kb); np.save(os.path.join(D, "idx_test.npy"), te)
    te = np.load(os.path.join(D, "idx_test.npy"))
    np.save(os.path.join(D, "test_perm.npy"), rng.permutation(te))
    info.update({"n_total": int(len(ym)), "n_test": int(len(te)), "n_kb": int(len(kb)),
                 "test_counts": {c: int((ym[te] == i).sum()) for i, c in enumerate(classes)}})
    json.dump(info, open(os.path.join(D, "split_meta.json"), "w"), indent=1)
    print(json.dumps({k: info[k] for k in ["n_total", "n_test", "n_kb"]}), len(classes), "classes")
    return info
