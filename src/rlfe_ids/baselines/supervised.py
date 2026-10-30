"""Bảng 5 — baseline giám sát trên CIC-IDS2017 80/20: SVM, RF, DST-IDS*, SICNN*, CL-SKD*, BT-TPF*.

* = TỰ CÀI LẠI theo mô tả trong bài gốc của từng phương pháp (không có code công khai), cấu hình rút gọn, 1 seed.
Đặc trưng: signed log1p rồi z-score theo thống kê train. Đánh giá trên toàn bộ 20% test (565.576 luồng)."""
import os, sys, time, json, copy, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from types import SimpleNamespace
from ..paths import out_dir, ds_dir
from ..data.io import load_X, load_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

DEFAULTS = dict(model=None, ds='cic17o', epochs=10, threads=8, device='cpu', seed=0)


def run(**kw):
    a = SimpleNamespace(**{**DEFAULTS, **{k: v for k, v in kw.items() if v is not None}})
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = torch.device(a.device)
    X, m = load_X(a.ds); sp = load_split(a.ds); ym = np.load(os.path.join(ds_dir(a.ds), "y_mapped.npy"))
    tr = np.load(os.path.join(ds_dir(a.ds), "idx_train.npy")); te = np.load(os.path.join(ds_dir(a.ds), "idx_test.npy"))
    def prep(Z): Z = np.asarray(Z, np.float32); return np.sign(Z) * np.log1p(np.abs(Z))
    Xtr = prep(X[tr]); Xte = prep(X[te]); mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd; ytr = ym[tr].astype(np.int64); yte = ym[te].astype(np.int64)
    C = len(sp["classes"]); nf = Xtr.shape[1]; t0 = time.time()
    def metrics(pred):
        r = {"accuracy": accuracy_score(yte, pred)}
        for av in ("weighted", "macro"):
            p, rc, f, _ = precision_recall_fscore_support(yte, pred, average=av, zero_division=0)
            r.update({f"precision_{av}": p, f"recall_{av}": rc, f"f1_{av}": f})
        att = yte != 0; r["detection_recall"] = float((pred[att] != 0).mean()); r["benign_fpr"] = float((pred[~att] != 0).mean())
        return r
    def batches(n, bs, shuffle=True):
        idx = np.random.permutation(n) if shuffle else np.arange(n)
        for i in range(0, n, bs): yield idx[i:i + bs]
    @torch.no_grad()
    def predict_logits(model, Z, bs=8192):
        model.eval(); out = []
        for i in range(0, len(Z), bs): out.append(model(torch.from_numpy(Z[i:i + bs]).to(dev)).float().cpu())
        return torch.cat(out)
    def train_ce(model, epochs, lr=1e-3, bs=512, loss_fn=None, extra=None):
        opt = torch.optim.Adam(model.parameters(), lr=lr); Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr)
        for ep in range(epochs):
            model.train(); tl = 0
            for b in batches(len(Xt), bs):
                xb, yb = Xt[b].to(dev), yt[b].to(dev); out = model(xb)
                loss = loss_fn(out, yb, b) if loss_fn else F.cross_entropy(out, yb)
                if extra: loss = loss + extra()
                opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(b)
            print(f"ep {ep+1} loss {tl/len(Xt):.4f} {time.time()-t0:.0f}s", flush=True)
        return model
    class MLP(nn.Module):
        def __init__(s, i, o, h=256): super().__init__(); s.f = nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU()); s.o = nn.Linear(h, o)
        def forward(s, x, feat=False): z = s.f(x); return z if feat else s.o(z)
    class CNN1D(nn.Module):
        def __init__(s, o):
            super().__init__()
            s.f = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                                nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(8), nn.Flatten(),
                                nn.Linear(512, 128), nn.ReLU())
            s.o = nn.Linear(128, o)
        def forward(s, x, feat=False): z = s.f(x.unsqueeze(1)); return z if feat else s.o(z)
    res = {"model": a.model}
    if a.model == "svm":
        from sklearn.svm import LinearSVC
        clf = LinearSVC(C=1.0, dual=False, max_iter=2000).fit(Xtr, ytr); pred = clf.predict(Xte); res["config"] = "LinearSVC(C=1, primal), standardized signed-log1p features"
    elif a.model == "rf":
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=100, n_jobs=a.threads, random_state=a.seed).fit(Xtr, ytr); pred = clf.predict(Xte); res["config"] = "RF 100 trees default sklearn"
    elif a.model == "dstids":
        # hai bộ phát hiện cơ sở (bài gốc: theo gói + theo luồng; chỉ có đặc trưng luồng -> MLP + 1D-CNN), hợp nhất bằng luật Dempster-Shafer
        A = train_ce(MLP(nf, C).to(dev), a.epochs); B = train_ce(CNN1D(C).to(dev), a.epochs)
        pa = F.softmax(predict_logits(A, Xte), 1); pb = F.softmax(predict_logits(B, Xte), 1)
        def mass(p):  # khối lượng đơn tử nhân (1-u), u = entropy chuẩn hoá làm khối lượng trên Theta
            u = -(p * torch.log(p + 1e-12)).sum(1, keepdim=True) / np.log(C); return p * (1 - u), u
        ma, ua = mass(pa); mb, ub = mass(pb)
        comb = ma * mb + ma * ub + ua * mb                 # kết hợp Dempster (đơn tử); chuẩn hoá xung đột không đổi argmax
        pred = comb.argmax(1).numpy(); res["config"] = "MLP+1D-CNN, DS fusion (flow-only proxy for packet branch)"
    elif a.model == "sicnn":
        # CNN + điều chuẩn Synaptic Intelligence qua 3 khối dữ liệu tuần tự + loss cân bằng lớp
        model = CNN1D(C).to(dev); cnt = np.bincount(ytr, minlength=C); w = torch.tensor((1 / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32); w = (w / w.mean()).to(dev)
        params = [p for p in model.parameters()]; omega = [torch.zeros_like(p) for p in params]; star = [p.detach().clone() for p in params]
        opt = torch.optim.Adam(params, lr=1e-3); chunks = np.array_split(np.random.permutation(len(Xtr)), 3); c_si = 0.1; Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr)
        for t, ch in enumerate(chunks):
            Wacc = [torch.zeros_like(p) for p in params]; start = [p.detach().clone() for p in params]
            for ep in range(max(1, a.epochs // 3 + 1)):
                model.train()
                for bi in range(0, len(ch), 512):
                    b = ch[np.random.permutation(len(ch))[:512]] if False else ch[bi:bi + 512]
                    xb, yb = Xt[b].to(dev), yt[b].to(dev); loss = F.cross_entropy(model(xb), yb, weight=w)
                    si = sum((o * (p - s) ** 2).sum() for o, p, s in zip(omega, params, star)) if t > 0 else 0
                    old = [p.detach().clone() for p in params]
                    opt.zero_grad(); (loss + c_si * si).backward(); g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]; opt.step()
                    for k, p in enumerate(params): Wacc[k] -= g[k] * (p.detach() - old[k])
                print(f"task {t} ep {ep} {time.time()-t0:.0f}s", flush=True)
            for k, p in enumerate(params):
                omega[k] += Wacc[k] / ((p.detach() - start[k]) ** 2 + 1e-3); star[k] = p.detach().clone()
        pred = predict_logits(model, Xte).argmax(1).numpy(); res["config"] = "1D-CNN, SI (c=0.1) over 3 sequential chunks, class-balanced CE"
    elif a.model == "clskd":
        enc = MLP(nf, C).to(dev); proj = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64)).to(dev)
        opt = torch.optim.Adam(list(enc.parameters()) + list(proj.parameters()), lr=1e-3); Xt = torch.from_numpy(Xtr)
        aug = lambda x: (x + 0.1 * torch.randn_like(x)) * (torch.rand_like(x) > 0.2)
        for ep in range(max(1, a.epochs // 2)):   # giai đoạn 1: học tương phản tự giám sát (NT-Xent), không dùng nhãn
            for b in batches(len(Xt), 1024):
                x = Xt[b].to(dev); z1 = F.normalize(proj(enc(aug(x), feat=True)), dim=1); z2 = F.normalize(proj(enc(aug(x), feat=True)), dim=1)
                z = torch.cat([z1, z2]); s = z @ z.t() / 0.5; s.fill_diagonal_(-1e9); n = len(x)
                tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(dev); loss = F.cross_entropy(s, tgt)
                opt.zero_grad(); loss.backward(); opt.step()
            print(f"ssl ep {ep+1} {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
        prev = torch.zeros(len(Xtr), C); T = 4.0
        def skd(out, yb, b):   # tự chưng cất tri thức: nhãn mềm = dự đoán của chính mô hình ở epoch trước
            ce = F.cross_entropy(out, yb)
            if prev.abs().sum() == 0: return ce
            return 0.5 * ce + 0.5 * T * T * F.kl_div(F.log_softmax(out / T, 1), F.softmax(prev[b].to(dev) / T, 1), reduction="batchmean")
        opt2 = torch.optim.Adam(enc.parameters(), lr=1e-3); yt = torch.from_numpy(ytr)
        for ep in range(a.epochs):
            enc.train(); newprev = torch.zeros_like(prev)
            for b in batches(len(Xt), 512):
                out = enc(Xt[b].to(dev)); loss = skd(out, yt[b].to(dev), b); newprev[b] = out.detach().cpu()
                opt2.zero_grad(); loss.backward(); opt2.step()
            prev = newprev; print(f"skd ep {ep+1} {time.time()-t0:.0f}s", flush=True)
        pred = predict_logits(enc, Xte).argmax(1).numpy(); res["config"] = "MLP encoder; SimCLR stage + self-KD (T=4, alpha=.5)"
    elif a.model == "bttpf":
        # giảm chiều Siamese nf->64 ('ảnh' 8x8), thầy ViT, trò PoolFormer, chưng cất (KD)
        sia = nn.Sequential(nn.Linear(nf, 128), nn.ReLU(), nn.Linear(128, 64)).to(dev); opt = torch.optim.Adam(sia.parameters(), 1e-3)
        Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr)
        for ep in range(max(1, a.epochs // 3)):
            for b in batches(len(Xt), 512):
                b2 = np.random.permutation(b); x1, x2 = Xt[b].to(dev), Xt[b2].to(dev); same = (yt[b] == yt[b2]).float().to(dev)
                d = (sia(x1) - sia(x2)).norm(dim=1); loss = (same * d ** 2 + (1 - same) * F.relu(2.0 - d) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            print(f"siamese ep {ep+1} {time.time()-t0:.0f}s", flush=True)
        sia.eval()
        for p in sia.parameters(): p.requires_grad = False
        class ViT(nn.Module):
            def __init__(s, dim=64, depth=4):
                super().__init__(); s.pe = nn.Linear(4, dim); s.pos = nn.Parameter(torch.zeros(1, 16, dim)); s.cls = nn.Parameter(torch.zeros(1, 1, dim))
                s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 2 * dim, batch_first=True, dropout=0.0), depth); s.o = nn.Linear(dim, C)
            def forward(s, x):
                p = sia(x).view(-1, 8, 8).unfold(1, 2, 2).unfold(2, 2, 2).reshape(-1, 16, 4)
                h = torch.cat([s.cls.expand(len(p), -1, -1), s.pe(p) + s.pos], 1); return s.o(s.tr(h)[:, 0])
        class Pool(nn.Module):
            def __init__(s, dim=16, depth=2):
                super().__init__(); s.pe = nn.Conv2d(1, dim, 2, 2); s.blocks = nn.ModuleList([nn.ModuleDict({"n1": nn.GroupNorm(1, dim), "n2": nn.GroupNorm(1, dim),
                    "mlp": nn.Sequential(nn.Conv2d(dim, dim * 2, 1), nn.GELU(), nn.Conv2d(dim * 2, dim, 1))}) for _ in range(depth)]); s.o = nn.Linear(dim, C)
            def forward(s, x):
                h = s.pe(sia(x).view(-1, 1, 8, 8))
                for blk in s.blocks:
                    y = blk["n1"](h); h = h + (F.avg_pool2d(y, 3, 1, 1, count_include_pad=False) - y); h = h + blk["mlp"](blk["n2"](h))
                return s.o(h.mean((2, 3)))
        teacher = train_ce(ViT().to(dev), a.epochs)
        T = 3.0; tlog = None
        student = Pool().to(dev)
        def kd(out, yb, b):
            with torch.no_grad(): tl_ = teacher(torch.from_numpy(Xtr[b]).to(dev))
            return 0.5 * F.cross_entropy(out, yb) + 0.5 * T * T * F.kl_div(F.log_softmax(out / T, 1), F.softmax(tl_ / T, 1), reduction="batchmean")
        teacher.eval(); student = train_ce(student, a.epochs, loss_fn=kd)
        res["teacher"] = metrics(predict_logits(teacher, Xte).argmax(1).numpy())
        pred = predict_logits(student, Xte).argmax(1).numpy(); res["config"] = "Siamese(83->64) + ViT teacher (4L,64d) -> PoolFormer student (2 blocks,16d), KD T=3"
        res["student_params"] = sum(p.numel() for p in student.parameters() if p.requires_grad)
    res.update(metrics(pred)); res["sec"] = time.time() - t0; res["seed"] = a.seed
    os.makedirs(out_dir("baselines"), exist_ok=True)
    json.dump(res, open(os.path.join(out_dir("baselines"), f"sup_{a.ds}_{a.model}_s{a.seed}.json"), "w"), indent=1, default=float)
    print(json.dumps(res, default=float))
    return res
