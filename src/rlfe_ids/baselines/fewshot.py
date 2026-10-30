"""Bảng 6 — baseline few-shot 5-shot trên CIC-IDS2017: FC-Net, FS-IDS, MAML, BFS-NID (TỰ CÀI LẠI theo mô tả, không có code công khai).

Protocol: meta-train theo episode trên 80% train; đánh giá trên TOÀN BỘ 20% test với support 5 mẫu/lớp rút từ train
(5 lần rút, mean ± std). Đặc trưng: signed log1p rồi chuẩn hoá z-score theo thống kê train."""
import os, sys, time, json, copy, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from types import SimpleNamespace
from ..paths import out_dir, ds_dir
from ..data.io import load_X, load_split

DEFAULTS = dict(model=None, ds='cic17o', episodes=3000, threads=8, shot=5, q=10)


def run(**kw):
    a = SimpleNamespace(**{**DEFAULTS, **{k: v for k, v in kw.items() if v is not None}})
    torch.set_num_threads(a.threads); torch.manual_seed(0); rng = np.random.default_rng(0); dev = torch.device("cpu")
    X, m = load_X(a.ds); sp = load_split(a.ds); ym = np.load(os.path.join(ds_dir(a.ds), "y_mapped.npy"))
    tr = np.load(os.path.join(ds_dir(a.ds), "idx_train.npy")); te = np.load(os.path.join(ds_dir(a.ds), "idx_test.npy"))
    def prep(Z): Z = np.asarray(Z, np.float32); return np.sign(Z) * np.log1p(np.abs(Z))
    Xtr = prep(X[tr]); Xte = prep(X[te]); mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    Xtr = torch.from_numpy((Xtr - mu) / sd); Xte = torch.from_numpy((Xte - mu) / sd); ytr = ym[tr].astype(np.int64); yte = ym[te].astype(np.int64)
    C = len(sp["classes"]); nf = Xtr.shape[1]; bycls = [np.where(ytr == c)[0] for c in range(C)]; t0 = time.time()
    def episode(classes, shot, q):
        S, Q, yq = [], [], []
        for j, c in enumerate(classes):
            idx = rng.choice(bycls[c], min(len(bycls[c]), shot + q), replace=len(bycls[c]) < shot + 1)
            S.append(idx[:shot]); Q.append(idx[shot:shot + q] if len(idx) > shot else idx[:1]); yq += [j] * len(Q[-1])
        return np.stack(S), np.concatenate(Q), torch.tensor(yq)
    class Enc(nn.Module):       # bộ trích đặc trưng CNN (kiểu F-Net)
        def __init__(s, out=64):
            super().__init__(); s.f = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(256, out))
        def forward(s, x): return s.f(x.unsqueeze(1))
    def evaluate(proto_fn, draws=5):
        accs, recs = [], []
        for d in range(draws):
            r = np.random.default_rng(100 + d); sup = np.stack([r.choice(bycls[c], a.shot, replace=len(bycls[c]) < a.shot) for c in range(C)])
            pred = proto_fn(sup); accs.append(float((pred == yte).mean())); att = yte != 0; recs.append(float((pred[att] != 0).mean()))
        return {"accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)), "detection_recall_mean": float(np.mean(recs)), "accs": accs}
    @torch.no_grad()
    def feats(enc, Z, bs=16384): enc.eval(); return torch.cat([enc(Z[i:i + bs]) for i in range(0, len(Z), bs)])
    res = {"model": a.model, "protocol": "15-way 5-shot support from train split; full 20% test"}
    if a.model in ("fcnet", "fsids"):
        if a.model == "fcnet":
            enc = Enc(64); rel = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid()); mods = [enc, rel]
        else:
            enc = Enc(64); ae = nn.Sequential(nn.Linear(nf, 64), nn.ReLU(), nn.Linear(64, 32)); dec = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, nf)); mods = [enc, ae, dec]
        opt = torch.optim.Adam([p for mm in mods for p in mm.parameters()], 1e-3)
        def embed_fs(Z):   # FS-IDS: nối đặc trưng CNN với mã AE (thống kê)
            return torch.cat([enc(Z), ae(Z)], 1)
        for e in range(a.episodes):
            for mm in mods: mm.train()
            S, Q, yq = episode(list(range(C)), a.shot, a.q)
            xs = Xtr[S.reshape(-1)]; xq = Xtr[Q]
            if a.model == "fcnet":
                fs = enc(xs).view(C, a.shot, -1).mean(1); fq = enc(xq)
                pair = torch.cat([fq.unsqueeze(1).expand(-1, C, -1), fs.unsqueeze(0).expand(len(fq), -1, -1)], 2)
                score = rel(pair).squeeze(-1); loss = F.mse_loss(score, F.one_hot(yq, C).float())
            else:
                fs = embed_fs(xs).view(C, a.shot, -1).mean(1); fq = embed_fs(xq)
                loss = F.cross_entropy(-torch.cdist(fq, fs) ** 2, yq) + F.mse_loss(dec(ae(torch.cat([xs, xq]))), torch.cat([xs, xq]))
            opt.zero_grad(); loss.backward(); opt.step()
            if e % 500 == 0: print(e, round(loss.item(), 4), f"{time.time()-t0:.0f}s", flush=True)
        for mm in mods: mm.eval()
        with torch.no_grad():
            if a.model == "fcnet":
                Fte = feats(enc, Xte)
                def pf(sup):
                    fs = enc(Xtr[sup.reshape(-1)]).view(C, a.shot, -1).mean(1); out = []
                    for i in range(0, len(Fte), 8192):
                        fq = Fte[i:i + 8192]; pair = torch.cat([fq.unsqueeze(1).expand(-1, C, -1), fs.unsqueeze(0).expand(len(fq), -1, -1)], 2); out.append(rel(pair).squeeze(-1).argmax(1))
                    return torch.cat(out).numpy()
            else:
                Fte = torch.cat([embed_fs(Xte[i:i + 16384]) for i in range(0, len(Xte), 16384)])
                pf = lambda sup: torch.cdist(Fte, embed_fs(Xtr[sup.reshape(-1)]).view(C, a.shot, -1).mean(1)).argmin(1).numpy()
            res.update(evaluate(pf))
    elif a.model == "maml":
        net = nn.Sequential(Enc(64), nn.ReLU(), nn.Linear(64, C)); meta = torch.optim.Adam(net.parameters(), 1e-3); inner_lr, inner_steps = 0.05, 5
        from torch.func import functional_call
        def adapt(params, xs, ys, steps):
            for _ in range(steps):
                loss = F.cross_entropy(functional_call(net, params, (xs,)), ys); g = torch.autograd.grad(loss, list(params.values()))
                params = {k: (v - inner_lr * gi).detach().requires_grad_() for (k, v), gi in zip(params.items(), g)}   # MAML bậc nhất
            return params
        for e in range(a.episodes):
            net.train(); S, Q, yq = episode(list(range(C)), a.shot, a.q); ys = torch.arange(C).repeat_interleave(a.shot)
            p0 = {k: v.detach().clone().requires_grad_() for k, v in net.named_parameters()}
            pa = adapt(p0, Xtr[S.reshape(-1)], ys, inner_steps)
            lq = F.cross_entropy(functional_call(net, pa, (Xtr[Q],)), yq); g = torch.autograd.grad(lq, list(pa.values()))
            meta.zero_grad()
            for (k, v), gi in zip(net.named_parameters(), g): v.grad = gi
            meta.step()
            if e % 500 == 0: print(e, round(lq.item(), 4), f"{time.time()-t0:.0f}s", flush=True)
        def pf(sup):
            net.train(); ys = torch.arange(C).repeat_interleave(a.shot)
            pa = adapt({k: v.detach().clone().requires_grad_() for k, v in net.named_parameters()}, Xtr[sup.reshape(-1)], ys, 10)
            net.eval()
            with torch.no_grad(): return torch.cat([functional_call(net, pa, (Xte[i:i + 16384],)).argmax(1) for i in range(0, len(Xte), 16384)]).numpy()
        res.update(evaluate(pf)); res["config"] = "first-order MAML, CNN, inner lr .05 x5 (eval x10)"
    elif a.model == "bfsnid":
        cnt = np.bincount(ytr, minlength=C); base = [c for c in np.argsort(-cnt)[:8]]; novel = [c for c in range(C) if c not in base]
        res["base_classes"] = [sp["classes"][c] for c in base]; res["novel_classes"] = [sp["classes"][c] for c in novel]
        enc = Enc(64); head = nn.Linear(64, C); opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3)
        bidx = np.concatenate([bycls[c] for c in base])
        for e in range(a.episodes):         # phiên cơ sở: CE có giám sát trên các lớp cơ sở (mini-batch)
            enc.train(); b = rng.choice(bidx, 512); loss = F.cross_entropy(head(enc(Xtr[b])), torch.from_numpy(ytr[b]))
            opt.zero_grad(); loss.backward(); opt.step()
            if e % 500 == 0: print(e, round(loss.item(), 4), f"{time.time()-t0:.0f}s", flush=True)
        def pf(sup):
            # phiên tăng dần: nhánh mới (bản sao encoder cơ sở) tinh chỉnh trên 5-shot lớp mới bằng prototype loss; hợp nhất đặc trưng hai nhánh (trung bình)
            br = copy.deepcopy(enc); o = torch.optim.Adam(br.parameters(), 1e-4); ns = sup[novel].reshape(-1); yn = torch.arange(len(novel)).repeat_interleave(a.shot)
            for _ in range(50):
                br.train(); f = br(Xtr[ns]); P = f.view(len(novel), a.shot, -1).mean(1); l = F.cross_entropy(-torch.cdist(f, P), yn); o.zero_grad(); l.backward(); o.step()
            br.eval(); enc.eval()
            with torch.no_grad():
                fuse = lambda Z: 0.5 * (F.normalize(enc(Z), dim=1) + F.normalize(br(Z), dim=1))
                P = fuse(Xtr[sup.reshape(-1)]).view(C, a.shot, -1).mean(1)
                return torch.cat([torch.cdist(fuse(Xte[i:i + 16384]), P).argmin(1) for i in range(0, len(Xte), 16384)]).numpy()
        res.update(evaluate(pf)); res["config"] = "base session CE on 8 largest classes; novel branch fine-tuned on 5-shot; feature fusion + NCM"
    res["sec"] = time.time() - t0
    os.makedirs(out_dir("baselines"), exist_ok=True)
    json.dump(res, open(os.path.join(out_dir("baselines"), f"fs_{a.ds}_{a.model}.json"), "w"), indent=1, default=float)
    print(json.dumps(res, default=float))
    return res
