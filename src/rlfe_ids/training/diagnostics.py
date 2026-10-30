"""Chẩn đoán FE-Net v1 (BatchNorm train/eval, prototype cũ trong checkpoint, hiệu chỉnh lại BN).

Dùng để giải thích vì sao huấn luyện đúng bài không ổn định: prototype tính ở chế độ eval cuối mỗi epoch
lệch với embedding chế độ train (BN thống kê theo batch 32).
"""
import os, json
import numpy as np
import torch
from ..paths import ds_dir
from ..data.io import load_X
from ..data.features import to_input
from ..models.fenet import FENet


def diag_bn(ds, ckpt, threads=6, n_sample=100000):
    torch.set_num_threads(threads); rng = np.random.default_rng(0)
    X, m = load_X(ds); ym = np.load(os.path.join(ds_dir(ds), "y_mapped.npy"))
    tr = np.load(os.path.join(ds_dir(ds), "idx_train.npy")); te = np.load(os.path.join(ds_dir(ds), "idx_test.npy"))
    C = int(ym.max()) + 1; s = torch.load(ckpt, map_location="cpu"); model = FENet(); model.load_state_dict(s["model"])
    tes = np.sort(rng.choice(te, min(n_sample, len(te)), replace=False)); Xte = to_input(X[tes]); yte = ym[tes]

    def protos(f):
        P = []
        for c in range(C):
            cand = tr[ym[tr] == c]; idx = np.sort(rng.choice(cand, min(100, len(cand)), replace=False)); P.append(f(to_input(X[idx])).mean(0))
        return torch.stack(P)

    @torch.no_grad()
    def f_eval(Z): model.eval(); return model(torch.from_numpy(Z))

    @torch.no_grad()
    def f_trainbn(Z):   # thống kê BN theo batch 32 mẫu (giống lúc huấn luyện)
        model.train(); out = [model(torch.from_numpy(Z[i:i+32])) for i in range(0, len(Z), 32)]; model.eval(); return torch.cat(out)

    res = {}
    trs = np.sort(rng.choice(tr, min(n_sample, len(tr)), replace=False)); Xtr_ = to_input(X[trs]); ytr_ = ym[trs]; pp = rng.permutation(len(trs))
    res["TRAIN_trainbn_stale"] = float((torch.cdist(f_trainbn(Xtr_[pp]), s["P"]).argmin(1).numpy() == ytr_[pp]).mean())
    res["TRAIN_eval_stale"] = float((torch.cdist(f_eval(Xtr_), s["P"]).argmin(1).numpy() == ytr_).mean())
    pe = torch.cdist(f_eval(Xte), s["P"]).argmin(1).numpy(); res["pred_hist_eval"] = np.bincount(pe, minlength=C).tolist(); res["true_hist"] = np.bincount(yte, minlength=C).tolist()
    res["P_norms"] = s["P"].norm(dim=1).tolist(); res["P_pairdist_min"] = float(torch.cdist(s["P"], s["P"]).add(torch.eye(C) * 1e9).min())
    z = f_eval(Xte[:2000]); res["z_norm_mean"] = float(z.norm(dim=1).mean())
    P = protos(f_eval); res["eval_running_stats"] = float((torch.cdist(f_eval(Xte), P).argmin(1).numpy() == yte).mean())
    res["stale_ckpt_protos_eval"] = float((torch.cdist(f_eval(Xte), s["P"]).argmin(1).numpy() == yte).mean())
    perm = rng.permutation(len(Xte)); Xp = Xte[perm]; yp = yte[perm]
    res["stale_ckpt_protos_trainbn_shuffled"] = float((torch.cdist(f_trainbn(Xp), s["P"]).argmin(1).numpy() == yp).mean())
    # hiệu chỉnh lại BN: trung bình tích luỹ thống kê của 3000 batch train ngẫu nhiên cỡ 32
    for mod in model.modules():
        if isinstance(mod, torch.nn.BatchNorm1d): mod.reset_running_stats(); mod.momentum = None
    model.train()
    with torch.no_grad():
        for _ in range(3000): model(torch.from_numpy(to_input(X[np.sort(rng.choice(tr, 32, replace=False))])))
    model.eval(); P2 = protos(f_eval); res["eval_recalibrated_bn"] = float((torch.cdist(f_eval(Xte), P2).argmin(1).numpy() == yte).mean())
    res["recal_with_stale_protos"] = float((torch.cdist(f_eval(Xte), s["P"]).argmin(1).numpy() == yte).mean())
    print(json.dumps(res))
    return res
