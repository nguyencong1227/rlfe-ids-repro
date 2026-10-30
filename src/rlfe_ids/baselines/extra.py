"""Thí nghiệm baseline bổ sung (CIC-IDS2017 gốc, cùng chia 80/20).

--part t5 : SVM / RF (cấu hình như supervised.py) huấn luyện lại, lưu dự đoán; chỉ số theo nhiều giả thuyết đánh giá:
            toàn bộ test (weighted / macro), nhị phân tấn công-vs-benign, tập 500 phân tầng, tập test cân bằng
            (≤1000/lớp), và RF max_depth=10.
--part bfs: BFS-NID gần hơn với Du et al. (TNSM 2024): ViT tự giám sát (SimCLR) rồi đóng băng, nhánh tái chiếu cho
            phiên cơ sở, nhánh mới cho phiên tăng dần trên dữ liệu 5-shot, hợp nhất nhánh (nối), phân loại NCM.
            Hai protocol: 'all5' (5-shot cho cả 15 lớp) và 'fscil' (lớp cơ sở dùng toàn bộ dữ liệu train cho prototype,
            chỉ 7 lớp mới là 5-shot)."""
import os, sys, time, json, copy, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from types import SimpleNamespace
from ..paths import out_dir, ds_dir
from ..data.io import load_X, load_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

DEFAULTS = dict(part=None, threads=6, steps=3000)


def run_extra(**kw):
    a = SimpleNamespace(**{**DEFAULTS, **{k: v for k, v in kw.items() if v is not None}})
    os.makedirs(out_dir("baselines"), exist_ok=True)
    torch.set_num_threads(a.threads); torch.manual_seed(0); np.random.seed(0); rng = np.random.default_rng(0)
    ds = "cic17o"; X, m = load_X(ds); sp = load_split(ds); ym = np.load(os.path.join(ds_dir(ds), "y_mapped.npy")); C = len(sp["classes"])
    tr = np.load(os.path.join(ds_dir(ds), "idx_train.npy")); te = np.load(os.path.join(ds_dir(ds), "idx_test.npy")); sel = np.load(os.path.join(ds_dir(ds), "sel500.npy"))
    def prep(Z): Z = np.asarray(Z, np.float32); return np.sign(Z) * np.log1p(np.abs(Z))
    Xtr = prep(X[tr]); Xte = prep(X[te]); mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6; Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    ytr = ym[tr].astype(np.int64); yte = ym[te].astype(np.int64); pos = {int(v): j for j, v in enumerate(te)}; sel_pos = np.array([pos[int(i)] for i in sel])
    bal = np.concatenate([rng.choice(np.where(yte == c)[0], min(1000, (yte == c).sum()), replace=False) for c in range(C)])
    def mets(y, p):
        r = {"accuracy": accuracy_score(y, p)}
        for av in ("weighted", "macro"):
            pr, rc, f, _ = precision_recall_fscore_support(y, p, average=av, zero_division=0); r.update({f"precision_{av}": pr, f"recall_{av}": rc, f"f1_{av}": f})
        pr, rc, f, _ = precision_recall_fscore_support(y != 0, p != 0, average="binary", zero_division=0); r.update({"precision_binary": pr, "recall_binary": rc, "f1_binary": f})
        return r
    def evalsets(p): return {"full_test": mets(yte, p), "sel500": mets(yte[sel_pos], p[sel_pos]), "balanced_le1000": mets(yte[bal], p[bal])}
    out = {}; t0 = time.time()
    if a.part == "t5":
        from sklearn.svm import LinearSVC
        from sklearn.ensemble import RandomForestClassifier
        for name, clf in [("svm", LinearSVC(C=1.0, dual=False, max_iter=2000)), ("rf", RandomForestClassifier(n_estimators=100, n_jobs=a.threads, random_state=0)),
                          ("rf_depth10", RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=a.threads, random_state=0))]:
            p = clf.fit(Xtr, ytr).predict(Xte); out[name] = evalsets(p); out[name]["sec"] = time.time() - t0; print(name, json.dumps(out[name]["full_test"]), flush=True)
            np.save(os.path.join(out_dir("baselines"), f"pred_{name}.npy"), p.astype(np.int16))
        json.dump(out, open(os.path.join(out_dir("baselines"), "t5_eval_hypotheses.json"), "w"), indent=1, default=float)
    else:
        cnt = np.bincount(ytr, minlength=C); base = list(np.argsort(-cnt)[:8]); novel = [c for c in range(C) if c not in base]
        bycls = [np.where(ytr == c)[0] for c in range(C)]; Xt = torch.from_numpy(Xtr); nf = Xtr.shape[1]; P_ = 8; npatch = (nf + P_ - 1) // P_
        class ViT(nn.Module):
            def __init__(s, dim=64, depth=4):
                super().__init__(); s.pe = nn.Linear(P_, dim); s.pos = nn.Parameter(torch.zeros(1, npatch + 1, dim)); s.cls = nn.Parameter(torch.zeros(1, 1, dim))
                s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 2 * dim, batch_first=True, dropout=0.0), depth)
            def forward(s, x):
                x = F.pad(x, (0, npatch * P_ - nf)).view(len(x), npatch, P_); h = torch.cat([s.cls.expand(len(x), -1, -1), s.pe(x)], 1) + s.pos
                return s.tr(h)[:, 0]
        vit = ViT(); head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32)); opt = torch.optim.Adam(list(vit.parameters()) + list(head.parameters()), 1e-3)
        aug = lambda x: (x + 0.1 * torch.randn_like(x)) * (torch.rand_like(x) > 0.2).float()
        bidx = np.concatenate([bycls[c] for c in base])
        for st in range(a.steps):        # tiền huấn luyện SimCLR tự giám sát trên dữ liệu phiên cơ sở (không dùng nhãn)
            vit.train(); x = Xt[rng.choice(bidx, 256)]; z = F.normalize(head(vit(torch.cat([aug(x), aug(x)]))), dim=1); n = len(x)
            s_ = z @ z.t() / 0.2; s_.fill_diagonal_(-1e9); loss = F.cross_entropy(s_, torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]))
            opt.zero_grad(); loss.backward(); opt.step()
            if st % 500 == 0: print("ssl", st, round(loss.item(), 3), f"{time.time()-t0:.0f}s", flush=True)
        vit.eval()
        for p_ in vit.parameters(): p_.requires_grad = False
        with torch.no_grad():
            Ftr = torch.cat([vit(Xt[i:i + 16384]) for i in range(0, len(Xt), 16384)]); Fte = torch.cat([vit(torch.from_numpy(Xte[i:i + 16384])) for i in range(0, len(Xte), 16384)])
        print("features", Ftr.shape, f"{time.time()-t0:.0f}s", flush=True)
        rp0 = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64)); clf0 = nn.Linear(64, len(base)); o = torch.optim.Adam(list(rp0.parameters()) + list(clf0.parameters()), 1e-3)
        bmap = {c: j for j, c in enumerate(base)}
        for st in range(a.steps):       # nhánh tái chiếu cơ sở (có giám sát, các lớp cơ sở)
            b = rng.choice(bidx, 512); l = F.cross_entropy(clf0(rp0(Ftr[b])), torch.tensor([bmap[int(c)] for c in ytr[b]])); o.zero_grad(); l.backward(); o.step()
        rp0.eval()
        for p_ in rp0.parameters(): p_.requires_grad = False
        def run(protocol, draws=5):
            accs = []; preds = []
            for d in range(draws):
                r = np.random.default_rng(100 + d); sup = np.stack([r.choice(bycls[c], 5, replace=len(bycls[c]) < 5) for c in range(C)])
                rp1 = copy.deepcopy(rp0); [p_.requires_grad_(True) for p_ in rp1.parameters()]; o1 = torch.optim.Adam(rp1.parameters(), 1e-3)
                ns = sup[novel].reshape(-1); yn = torch.arange(len(novel)).repeat_interleave(5)
                bex = np.concatenate([r.choice(bycls[c], 5) for c in base])     # tập mẫu đại diện nhỏ của lớp cơ sở để giữ liên kết giữa các nhánh
                for _ in range(100):      # nhánh phiên tăng dần: prototype loss trên 5-shot lớp mới + mẫu đại diện cơ sở
                    fz = rp1(Ftr[np.concatenate([ns, bex])]); yy = torch.cat([yn, len(novel) + torch.arange(len(base)).repeat_interleave(5)])
                    Pz = torch.stack([fz[yy == j].mean(0) for j in range(C)]); l = F.cross_entropy(-torch.cdist(fz, Pz), yy); o1.zero_grad(); l.backward(); o1.step()
                rp1.eval()
                with torch.no_grad():
                    fuse = lambda Fz: torch.cat([F.normalize(rp0(Fz), dim=1), F.normalize(rp1(Fz), dim=1)], 1)
                    Pr = []
                    for c in range(C):
                        if protocol == "fscil" and c in base: ix = r.choice(bycls[c], min(20000, len(bycls[c])), replace=False)
                        else: ix = sup[c]
                        Pr.append(fuse(Ftr[ix]).mean(0))
                    Pr = torch.stack(Pr); p = torch.cat([torch.cdist(fuse(Fte[i:i + 65536]), Pr).argmin(1) for i in range(0, len(Fte), 65536)]).numpy()
                accs.append(float((p == yte).mean())); preds.append(p)
            e = {"accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)), "accs": accs, "sel500_acc_mean": float(np.mean([(p[sel_pos] == yte[sel_pos]).mean() for p in preds])),
                 "macro_recall_mean": float(np.mean([np.mean([(p[yte == c] == c).mean() for c in range(C)]) for p in preds]))}
            print(protocol, json.dumps(e), flush=True); return e
        out = {"config": "ViT(4L,64d, patches of 8 features) SimCLR-pretrained on base session, frozen; base re-projection CE; novel branch (prototype loss, 5-shot); concat fusion; NCM",
               "base_classes": [sp["classes"][c] for c in base], "novel_classes": [sp["classes"][c] for c in novel], "all5": run("all5"), "fscil": run("fscil")}
        json.dump(out, open(os.path.join(out_dir("baselines"), "fs_cic17o_bfsnid_v2.json"), "w"), indent=1, default=float)
    print("sec", time.time() - t0)
    return out
