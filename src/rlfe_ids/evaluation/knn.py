"""Đối chứng không LLM: FE-Net + bỏ phiếu k-NN (k = 1, 3, 5, Euclid) với KB TĨNH 100 mẫu/lớp, trên TOÀN BỘ test
(chia khối). Không có trong bài; dùng để chứng minh hiệu năng chủ yếu đến từ truy hồi."""
import os, time, json
import numpy as np
import torch
from ..paths import out_dir, ds_dir
from ..data.io import load_X, load_split
from ..data.features import to_input
from ..models.fenet import embed, load_fenet
from ..utils import resolve_device


def knn_eval(ds, fenet="cic17o", device="cuda", chunk=1_000_000, max_test=0):
    dev = resolve_device(device); t0 = time.time()
    X, m = load_X(ds); sp = load_split(ds); nf = len(sp["feats"]); C = len(sp["classes"])
    ym = np.load(os.path.join(ds_dir(ds), "y_mapped.npy")); kb = np.load(os.path.join(ds_dir(ds), "idx_kbpool.npy"))
    te = np.load(os.path.join(ds_dir(ds), "idx_test.npy"))
    if max_test: te = te[:max_test]
    fe = load_fenet(out_dir(f"fenet_final_{fenet}.pt"), dev)
    kv = torch.from_numpy(embed(fe, to_input(X[kb][:, :nf]), dev)).to(dev); kl = torch.from_numpy(ym[kb].astype(np.int64)).to(dev)
    conf = {k: np.zeros((C, C), np.int64) for k in (1, 3, 5)}
    for s in range(0, len(te), chunk):
        idx = te[s:s + chunk]; v = torch.from_numpy(embed(fe, to_input(X[idx][:, :nf]), dev, bs=16384)).to(dev); yt = ym[idx].astype(np.int64)
        nn_ = torch.cat([torch.cdist(v[i:i + 65536], kv).topk(5, largest=False).indices for i in range(0, len(v), 65536)])
        for k in (1, 3, 5):
            votes = torch.zeros(len(v), C, device=dev); lab = kl[nn_[:, :k]]
            votes.scatter_add_(1, lab, torch.ones_like(lab, dtype=torch.float)); pred = votes.argmax(1).cpu().numpy()   # hoà -> id nhỏ hơn
            np.add.at(conf[k], (yt, pred), 1)
        print(s + len(idx), f"{time.time()-t0:.0f}s", flush=True)
    res = {"dataset": ds, "n_test": int(len(te)), "classes": sp["classes"], "sec": time.time() - t0}
    for k, M in conf.items():
        acc = np.trace(M) / M.sum(); rec_c = np.diag(M) / np.maximum(M.sum(1), 1)
        det = M[1:, 1:].sum() / max(M[1:].sum(), 1)
        res[f"k{k}"] = {"accuracy": float(acc), "macro_recall": float(rec_c.mean()), "detection_recall": float(det),
                        "benign_fpr": float(M[0, 1:].sum() / max(M[0].sum(), 1)), "confusion": M.tolist()}
    os.makedirs(out_dir("knn"), exist_ok=True)
    json.dump(res, open(out_dir("knn", f"knn_{ds}_fe{fenet}.json"), "w"))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "confusion"} for k, v in res.items() if k.startswith("k")}))
    return res
