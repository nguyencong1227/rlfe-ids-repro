"""Huấn luyện FE-Net bằng prototype loss (bài, mục 3.2.3, Eq. 1/3/4). Resume được qua checkpoint.

Ba chế độ (chọn bằng config/cờ CLI):
- strategy=episodic (v3, BẢN DÙNG CHÍNH, `n_support=5`): mỗi batch lấy thêm n_support mẫu/lớp làm support,
  prototype = trung bình embedding support (Eq. 1) tính trong cùng lượt forward nên gradient đi qua prototype
  (kiểu Prototypical Network [35]). Ổn định.
- strategy=epoch (v1, đúng mô tả bài): prototype = trung bình 100 mẫu ngẫu nhiên/lớp, tính lại cuối mỗi epoch,
  không có gradient qua prototype. KHÔNG ổn định (test accuracy dao động 18–98%), giữ lại để tham chiếu.
- strategy=refresh (v2): như v1 nhưng làm mới prototype mỗi `proto_every` bước. Cũng thất bại.
- train_fenet_l2: v1 + chuẩn hoá L2 embedding/prototype (x scale) — bước ổn định hoá tối thiểu, vẫn dao động.
"""
import os, sys, time, json
import numpy as np
import torch
import torch.nn.functional as F
from ..paths import out_dir, ds_dir
from ..data.io import load_X, load_split
from ..data.features import to_input
from ..models.fenet import FENet, embed
from ..utils import mem_avail_gb


def train_fenet(ds="cic17o", epochs=150, bs=32, lr=1e-3, proto_n=100, device="cuda", max_hours=1e9, bench=0,
                proto_every=0, n_support=0, tag="", threads=8, final_name=None, test_subset=0):
    """Tham số trùng với train_fenet.py gốc. final_name: tên checkpoint cuối fenet_final_<final_name>.pt
    (mặc định = ds, giống code gốc). test_subset>0: chỉ đánh giá trên test_subset luồng test đầu (dùng cho smoke test)."""
    torch.set_num_threads(threads); torch.manual_seed(0); st = {"rng": np.random.default_rng(0)}
    dev = torch.device(device)
    X, m = load_X(ds); sp = load_split(ds)
    tr = np.load(os.path.join(ds_dir(ds), "idx_train.npy")); te = np.load(os.path.join(ds_dir(ds), "idx_test.npy"))
    if test_subset: te = np.sort(te)[:test_subset]
    ymap = np.load(os.path.join(ds_dir(ds), "y_mapped.npy"))
    Xtr = torch.from_numpy(to_input(X[np.sort(tr)])); ytr = torch.from_numpy(ymap[np.sort(tr)].astype(np.int64))
    Xte = to_input(X[np.sort(te)]); yte = ymap[np.sort(te)].astype(np.int64)
    C = int(ymap.max()) + 1; print("train", Xtr.shape, "test", Xte.shape, "classes", C, flush=True)
    Xtr_d = Xtr.to(dev); ytr_d = ytr.to(dev)
    model = FENet().to(dev); opt = torch.optim.SGD(model.parameters(), lr=lr)
    os.makedirs(out_dir(), exist_ok=True)
    ck = out_dir(f"fenet_ckpt_{ds}{tag}.pt"); log = out_dir(f"fenet_train_log_{ds}{tag}.json")
    by_cls = [np.where(ytr.numpy() == c)[0] for c in range(C)]

    @torch.no_grad()
    def protos():
        """prototype = trung bình embedding của proto_n mẫu ngẫu nhiên mỗi lớp (Eq. 1)"""
        model.eval(); P = []
        for c in range(C):
            idx = st["rng"].choice(by_cls[c], min(proto_n, len(by_cls[c])), replace=False)
            P.append(model(Xtr_d[idx]).mean(0))
        model.train(); return torch.stack(P)

    cls_t = [torch.from_numpy(ix).to(dev) for ix in by_cls]
    hist = []; ep0 = 0; P = None
    if os.path.exists(ck) and not bench:
        s = torch.load(ck, map_location=dev); model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        ep0 = s["epoch"]; hist = json.load(open(log)); P = s["P"].to(dev); st["rng"] = np.random.default_rng(1000 + ep0)
        print("resume from epoch", ep0, flush=True)
    if P is None: P = protos()
    t_start = time.time(); N = len(Xtr)
    for ep in range(ep0, epochs):
        model.train(); perm = torch.randperm(N, device=dev); tl = torch.zeros((), device=dev); tc = torch.zeros((), device=dev); t0 = time.time()
        nsteps = (N + bs - 1) // bs if not bench else bench
        for i in range(nsteps):
            b = perm[i*bs:(i+1)*bs]; xb = Xtr_d[b]; yb = ytr_d[b]
            if n_support:
                # v3: prototype từ support ngẫu nhiên mỗi lớp, embed trong cùng lượt forward (gradient đi qua prototype)
                sidx = torch.cat([cls_t[c][torch.randint(len(cls_t[c]), (n_support,), device=dev)] for c in range(C)])
                zz = model(torch.cat([xb, Xtr_d[sidx]])); z = zz[:len(b)]; Pb = zz[len(b):].view(C, n_support, -1).mean(1)
                d = torch.cdist(z, Pb)
            else:
                z = model(xb); d = torch.cdist(z, P)      # khoảng cách Euclid tới prototype (Eq. 3)
            loss = F.cross_entropy(-d, yb)                 # CE trên âm khoảng cách (Eq. 4)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if proto_every and (i + 1) % proto_every == 0: P = protos()   # v2: làm mới prototype mỗi proto_every bước
            tl += loss.detach() * len(b); tc += (d.detach().argmin(1) == yb).sum()
            if i % 2000 == 0 and mem_avail_gb() < 4.0:
                print(json.dumps({"low_memory_stop": True, "epoch": ep, "step": i, "avail_gb": mem_avail_gb()}), flush=True); sys.exit(4)
        if bench:
            dt = time.time() - t0; print(f"bench {nsteps} steps {dt:.1f}s -> {nsteps/dt:.1f} it/s; epoch est {N/bs/(nsteps/dt)/60:.1f} min", flush=True); return None
        P = protos()                                       # cập nhật prototype sau mỗi epoch (Eq. 1)
        E = embed(model, Xte, dev); dte = torch.cdist(torch.from_numpy(E).to(dev), P).argmin(1).cpu().numpy()
        tl = tl.item(); tc = tc.item()
        zn = E[:5000]
        rec = {"mem_avail_gb": round(mem_avail_gb(), 1), "emb_norm": float(np.linalg.norm(zn, axis=1).mean()), "epoch": ep + 1,
               "train_loss": tl / N, "train_acc": tc / N, "test_acc_proto": float((dte == yte).mean()), "sec": time.time() - t0}
        hist.append(rec); print(json.dumps(rec), flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "P": P.cpu()}, ck)
        json.dump(hist, open(log, "w"), indent=0)
        if (time.time() - t_start) / 3600 > max_hours: print("time budget reached, exit for resume", flush=True); sys.exit(3)
    torch.save({"model": model.state_dict(), "P": P.cpu(), "classes": sp["classes"]}, out_dir(f"fenet_final_{final_name or ds}.pt"))
    print("done", flush=True)
    return hist


def train_fenet_l2(ds="cic17o", epochs=150, bs=32, lr=1e-3, proto_n=100, scale=10.0, max_hours=10.0, frac=1.0,
                   device="cuda", gpu_mem_frac=0.05, test_n=50000):
    """FE-Net huấn luyện đúng bài (prototype 100 mẫu/lớp tính lại mỗi epoch, không gradient qua prototype) + MỘT bước
    ổn định hoá: chuẩn hoá L2 embedding/prototype nhân hệ số scale. Test accuracy đo trên test_n luồng test ngẫu nhiên.
    Lưu fenet_final_<ds>_l2.pt (trọng số FENet thô; dùng với `rag --fenet <ds>_l2 --l2 1`)."""
    torch.manual_seed(0); rng = np.random.default_rng(0); dev = torch.device(device)
    if dev.type == "cuda": torch.cuda.set_per_process_memory_fraction(gpu_mem_frac)
    X, m = load_X(ds); sp = load_split(ds); ym = np.load(os.path.join(ds_dir(ds), "y_mapped.npy"))
    tr = np.sort(np.load(os.path.join(ds_dir(ds), "idx_train.npy")))
    te_all = np.load(os.path.join(ds_dir(ds), "idx_test.npy")); te = np.sort(rng.choice(te_all, min(test_n, len(te_all)), replace=False))
    Xtr = torch.from_numpy(to_input(X[tr])).to(dev); ytr = torch.from_numpy(ym[tr].astype(np.int64)).to(dev)
    Xte = to_input(X[te]); yte = ym[te].astype(np.int64); C = int(ym.max()) + 1
    model = FENet().to(dev); opt = torch.optim.SGD(model.parameters(), lr=lr)
    f = lambda x: F.normalize(model(x), dim=1) * scale
    by_cls = [torch.from_numpy(np.where(ym[tr] == c)[0]).to(dev) for c in range(C)]
    st = {"rng": rng}

    @torch.no_grad()
    def protos():
        model.eval(); P = []
        for c in range(C):
            ix = by_cls[c][torch.from_numpy(st["rng"].choice(len(by_cls[c]), min(proto_n, len(by_cls[c])), replace=False)).to(dev)]
            P.append(F.normalize(f(Xtr[ix]).mean(0), dim=0) * scale)
        model.train(); return torch.stack(P)

    os.makedirs(out_dir(), exist_ok=True)
    ck = out_dir(f"fenet_ckpt_{ds}_l2.pt"); log = out_dir(f"fenet_train_log_{ds}_l2.json")
    hist = []; ep0 = 0; P = None
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev); model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); ep0 = s["epoch"]; P = s["P"].to(dev)
        hist = json.load(open(log)); st["rng"] = np.random.default_rng(1000 + ep0); print("resume", ep0, flush=True)
    if P is None: P = protos()
    N = len(Xtr); t_start = time.time() - sum(h["sec"] for h in hist)
    for ep in range(ep0, epochs):
        model.train(); perm = torch.randperm(N, device=dev); t0 = time.time(); tl = torch.zeros((), device=dev); tc = torch.zeros((), device=dev)
        nst = int((N // bs) * frac) if frac < 1 else N // bs
        for i in range(nst):
            b = perm[i * bs:(i + 1) * bs]; z = f(Xtr[b]); d = torch.cdist(z, P); loss = F.cross_entropy(-d, ytr[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl += loss.detach() * len(b); tc += (d.detach().argmin(1) == ytr[b]).sum()
        P = protos()
        with torch.no_grad():
            E = torch.cat([F.normalize(model(torch.from_numpy(Xte[j:j + 8192]).to(dev)), dim=1) * scale for j in range(0, len(Xte), 8192)])
            acc = float((torch.cdist(E, P).argmin(1).cpu().numpy() == yte).mean())
        rec = {"epoch": ep + 1, "frac": frac, "train_loss": tl.item() / (nst * bs), "train_acc": tc.item() / (nst * bs), "test_acc_proto_50k": acc,
               "raw_emb_norm": float(model(torch.from_numpy(Xte[:2000]).to(dev)).norm(dim=1).mean()), "sec": time.time() - t0}
        hist.append(rec); print(json.dumps(rec), flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "P": P.cpu()}, ck); json.dump(hist, open(log, "w"), indent=0)
        torch.save({"model": model.state_dict(), "P": P.cpu(), "classes": sp["classes"], "epoch": ep + 1}, out_dir(f"fenet_final_{ds}_l2.pt"))
        if (time.time() - t_start) / 3600 > max_hours: print("time budget reached", flush=True); break
    print("done", flush=True)
    return hist
