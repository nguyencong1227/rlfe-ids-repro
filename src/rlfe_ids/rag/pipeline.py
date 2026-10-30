"""Pipeline RAG của RLFE-IDS (gộp rag.py và rag500.py gốc). Resume được: mỗi luồng ghi một dòng jsonl, KB động
được dựng lại từ jsonl khi chạy tiếp.

Hai protocol truy vấn:
- prefix : n luồng đầu (bắt đầu từ `start`) của hoán vị cố định test_perm.npy, phân phối tự nhiên -> OUT_DIR/rag/
           (các con số Bảng 4/7/8/9 trên 2.000 / 10.000 / toàn bộ test)
- subset : tập con cố định data/<ds>/<sel>.npy (ví dụ sel500 phân tầng) -> OUT_DIR/rag500/ (thí nghiệm giả thuyết)

Công tắc (mặc định = đúng bài):
  k                    số mẫu truy hồi (0 = không RAG, ablation Bảng 9)
  embed fenet|bge|raw|none ; bgetext full|values|nonzero ; fenet <tên checkpoint fenet_final_<tên>.pt> ; l2 0|1
  dist euclid|mahal ; cov kb|train|diag
  update 0|1|2         0 KB tĩnh, 1 thêm nhãn LLM (bài), 2 thêm NHÃN THẬT (giả thuyết, rò rỉ nhãn)
  kbn N                số mẫu KB ban đầu mỗi lớp (bài 100)
  align 0|1 ; norm none|target ; labelmap none|g8
  prompt paper|strict|sys ; norag list|paper ; grammar none|all|nbr
  engine llamacpp|hf|knn ; server ; bs ; max_new
"""
import os, sys, time, json, re
import numpy as np
import torch
from ..paths import out_dir, ds_dir, model_dir
from ..data.io import load_X, load_split
from ..data.features import feat_text, signed_log1p, align_map
from ..models.fenet import embed, load_fenet
from ..retrieval.kb import KnowledgeBase, mahalanobis_W
from ..llm.prompts import build_prompt
from ..llm.parsing import LabelParser, vote
from ..utils import mem_avail_gb, min_gb, resolve_device
from .defaults import DEFAULTS, G8  # noqa: F401

def auto_tag(a):
    if a["protocol"] == "prefix":
        return f"{a['ds']}_k{a['k']}_{a['embed']}_{a['dist']}_u{a['update']}" + ("" if a["prompt"] == "paper" else f"_p{a['prompt']}")
    return f"{a['ds']}_k{a['k']}_{a['embed']}_{a['engine']}"


def run_rag(engine_obj=None, **kw):
    """chạy pipeline; engine_obj: truyền engine dựng sẵn (ví dụ MockEngine trong pytest) thay cho a['engine']"""
    a = dict(DEFAULTS); a.update({k: v for k, v in kw.items() if v is not None})
    if a["ds"] is None: raise ValueError("cần ds")
    prefix = a["protocol"] == "prefix"
    tag = a["tag"] or auto_tag(a); a["tag"] = tag
    out_chars = a["out_chars"] or (80 if prefix else 300)
    dev = resolve_device(a["device"])
    OUTD = out_dir("rag" if prefix else "rag500"); os.makedirs(OUTD, exist_ok=True)
    outf = os.path.join(OUTD, tag + ".jsonl")
    ds = a["ds"]; D = ds_dir(ds)
    X, m = load_X(ds); sp = load_split(ds); feats = sp["feats"]; nf = len(feats); classes0 = sp["classes"]
    ym = np.load(os.path.join(D, "y_mapped.npy")); kb100 = np.load(os.path.join(D, "idx_kbpool.npy"))
    perm = np.load(os.path.join(D, "test_perm.npy"))[a["start"]:a["start"] + a["n"]] if prefix else np.load(os.path.join(D, a["sel"] + ".npy"))
    rng = np.random.default_rng(0)
    # ---------------- nhãn (tuỳ chọn gộp nhóm)
    lmap = (lambda c: c) if a["labelmap"] == "none" else G8
    classes = sorted(set(lmap(c) for c in classes0), key=lambda s: (s != "BENIGN", s))
    lab = lambda i: lmap(classes0[ym[i]])
    txt = lambda i: feat_text(feats, X[i, :nf])
    # ---------------- chỉ số KB ban đầu
    if a["kbn"] <= 100: kbidx = kb100
    else:
        selset = np.zeros(len(ym), bool); selset[perm] = True
        if ds.startswith("cic17"):
            ok = np.zeros(len(ym), bool); ok[np.load(os.path.join(D, "idx_train.npy"))] = True
        else: ok = ~selset
        kbl = []
        for c in range(len(classes0)):
            base = kb100[ym[kb100] == c]; cand = np.setdiff1d(np.where((ym == c) & ok)[0], base)
            more = rng.choice(cand, min(len(cand), a["kbn"] - len(base)), replace=False) if len(cand) else np.zeros(0, np.int64)
            kbl += [base, more]
        kbidx = np.sort(np.concatenate(kbl)).astype(np.int64)
    # ---------------- đầu vào FE-Net (căn chỉnh đặc trưng / chuẩn hoá theo dataset đích)
    AMAP = None
    if a["align"]:
        REF = load_split(a["ref_ds"])["feats"]; AMAP = align_map(feats, REF)
        print("align", json.dumps({r: (feats[j] if j >= 0 else None) for r, j in zip(REF, AMAP)}), flush=True)

    def raw_fe(idx):
        Z = np.asarray(X[np.asarray(idx)][:, :nf], np.float32)
        if AMAP is not None: Z = np.where(AMAP[None] >= 0, Z[:, np.maximum(AMAP, 0)], 0.0).astype(np.float32)
        return Z
    slog = signed_log1p
    if a["norm"] == "target":
        Xs, _ = load_X(a["ref_ds"]); trs = np.load(os.path.join(ds_dir(a["ref_ds"]), "idx_train.npy")); s_idx = np.sort(rng.choice(trs, 20000, replace=False))
        S = slog(np.asarray(Xs[s_idx], np.float32)); mu_s, sd_s = S.mean(0), S.std(0) + 1e-6
        t_idx = np.sort(np.concatenate([kbidx, rng.choice(np.setdiff1d(np.arange(len(ym)), perm), 20000, replace=False)]))
        T = slog(raw_fe(t_idx)); mu_t, sd_t = T.mean(0), T.std(0) + 1e-6
        d_ = T.shape[1]; MS = np.zeros(d_, np.float32); SS = np.ones(d_, np.float32); kk = min(d_, len(mu_s)); MS[:kk] = mu_s[:kk]; SS[:kk] = sd_s[:kk]

        def fe_in(idx):
            Z = (slog(raw_fe(idx)) - mu_t) / sd_t * SS + MS; out = np.zeros((len(Z), 128), np.float32); k_ = min(128, Z.shape[1]); out[:, :k_] = Z[:, :k_]; return out
    else:
        def fe_in(idx):
            Z = slog(raw_fe(idx)); out = np.zeros((len(Z), 128), np.float32); k_ = min(128, Z.shape[1]); out[:, :k_] = Z[:, :k_]; return out
    # ---------------- embedding
    t0 = time.time()
    if a["embed"] == "fenet":
        fe = load_fenet(out_dir(f"fenet_final_{a['fenet']}.pt"), dev)

        def emb(idx):
            E = embed(fe, fe_in(idx), dev)
            return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12) if a["l2"] else E
    elif a["embed"] == "bge":
        from sentence_transformers import SentenceTransformer
        bge = SentenceTransformer(model_dir("bge-large-en-v1.5"), device=str(dev))

        def btxt(i):
            if a["bgetext"] == "values": return ",".join(f"{float(v):g}" for v in X[i, :nf])
            if a["bgetext"] == "nonzero": return ",\n".join(f"{n.replace(' ', '')}:{float(v):g}" for n, v in zip(feats, X[i, :nf]) if float(v) != 0.0)
            return txt(i)
        emb = lambda idx: bge.encode([btxt(i) for i in idx], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    elif a["embed"] == "raw":      # chẩn đoán: không FE-Net, signed-log1p z-score theo thống kê KB ban đầu
        _R = slog(raw_fe(kbidx)); _mu, _sd = _R.mean(0), _R.std(0) + 1e-6
        emb = lambda idx: ((slog(raw_fe(idx)) - _mu) / _sd).astype(np.float32)
    else:
        emb = lambda idx: np.zeros((len(idx), 1), np.float32)
    v0 = torch.from_numpy(emb(kbidx)).float().to(dev)
    W = None
    if a["dist"] == "mahal":
        Vt = None
        if a["cov"] == "train":     # hiệp phương sai embedding của 20.000 luồng ngẫu nhiên phần train/pool
            pool = np.load(os.path.join(D, "idx_train.npy")) if ds.startswith("cic17") else np.setdiff1d(np.arange(len(ym)), perm)
            Vt = np.concatenate([emb(np.sort(c_)) for c_ in np.array_split(rng.choice(pool, 20000, replace=False), 10)])
        W = torch.from_numpy(mahalanobis_W(v0.cpu().numpy(), a["cov"], Vt)).to(dev)
    cap = len(kbidx) + (len(perm) if a["update"] else 0) + 16
    kb = KnowledgeBase(v0.shape[1], cap, dev, W); kb.add(v0, kbidx, [lab(i) for i in kbidx])
    t_kb = time.time() - t0
    # ---------------- engine
    if engine_obj is not None: eng = engine_obj
    elif a["engine"] == "knn":
        from ..llm.engines import KNNEngine; eng = KNNEngine()
    elif a["engine"] == "hf":
        from ..llm.engines import HFEngine, load_tokenizer
        tok = load_tokenizer(model_dir("chatglm3-6b")); eng = HFEngine(model_dir("chatglm3-6b"), tok, dev, a["max_new"])
    else:
        from ..llm.engines import LlamaCppEngine, load_tokenizer
        tok = load_tokenizer(model_dir("chatglm3-6b"))
        eng = LlamaCppEngine(tok, a["server"], a["bs"], a["max_new"], a["grammar"], sys_role=(a["prompt"] == "sys"))
    is_llm = getattr(eng, "is_llm", True)
    parse = LabelParser(classes)
    # ---------------- resume
    done = [json.loads(l) for l in open(outf)] if os.path.exists(outf) else []
    if done and a["update"]:
        recs = [r for r in done if r.get("pred") is not None]
        for c0 in range(0, len(recs), 200000):
            ch = recs[c0:c0 + 200000]
            kb.add(torch.from_numpy(emb([r["idx"] for r in ch])).float().to(dev), [r["idx"] for r in ch],
                   [r["true"] if a["update"] == 2 else r["pred"] for r in ch])
    if done: print("resume", len(done), flush=True)
    if len(done) >= len(perm): print("already complete", tag, flush=True); return outf
    DJ = os.path.join(OUTD, tag + ".done.json"); PROG = os.path.join(OUTD, tag + ".progress.json")
    sec_prev = 0.0
    if os.path.exists(DJ):
        dj = json.load(open(DJ)); sec_prev = dj.get("sec_cum", dj.get("sec_total_this_run", dj.get("sec", 0)))
    if os.path.exists(PROG): sec_prev = max(sec_prev, json.load(open(PROG)).get("sec_cum", 0))
    fo = open(outf, "a"); tstart = time.time()
    for b0 in range(len(done), len(perm), a["bs"]):
        tb = time.time(); bidx = perm[b0:b0 + a["bs"]]; qtexts = [txt(i) for i in bidx]; shots_all = [[] for _ in bidx]; qv = None
        if a["k"] > 0:
            qv = torch.from_numpy(emb(bidx)).float().to(dev); nn_ = kb.search(qv, a["k"])
            shots_all = [[(kb.src[j], kb.lab[j]) for j in row[::-1]] for row in nn_]      # mẫu gần nhất đặt cuối
        prompts = [build_prompt(q, [(txt(s_), l) for s_, l in s], a["k"], classes, a["prompt"], a["norag"]) for q, s in zip(qtexts, shots_all)]
        labsets = [[l for _, l in s] if (a["grammar"] == "nbr" and s) else classes for s in shots_all]
        outs, L = eng.generate(prompts, labsets)
        preds = [parse(o) for o in outs] if is_llm else [vote([l for _, l in s]) for s in shots_all]
        for j, i in enumerate(bidx):
            r = {"idx": int(i), "true": lab(i), "pred": preds[j], "out": outs[j][:out_chars], "nbr": [l for _, l in shots_all[j]], "plen": L}
            fo.write(json.dumps(r) + "\n")
        fo.flush()
        if a["update"] and a["k"] > 0:
            keep = [j for j, p in enumerate(preds) if p is not None]
            if keep: kb.add(qv[keep], [bidx[j] for j in keep], [lab(bidx[j]) if a["update"] == 2 else preds[j] for j in keep])
        if (b0 // a["bs"]) % 25 == 0:
            json.dump({"sec_cum": sec_prev + time.time() - tstart, "done": b0 + len(bidx)}, open(PROG, "w"))
            print(json.dumps({"done": b0 + len(bidx), "sec_batch": round(time.time() - tb, 2), "prompt_len": L, "kb": kb.n}), flush=True)
        if (time.time() - tstart) / 3600 > a["max_hours"]: print("time budget reached", flush=True); fo.close(); sys.exit(3)
        if (b0 // a["bs"]) % 10 == 0 and mem_avail_gb() < min_gb():
            print(json.dumps({"low_memory_stop": True, "done": b0 + len(bidx), "avail_gb": mem_avail_gb()}), flush=True); fo.close(); sys.exit(4)
    fo.close()
    json.dump({"tag": tag, "args": {k: v for k, v in a.items()}, "n": int(len(perm)), "sec_total_this_run": time.time() - tstart,
               "sec_cum": sec_prev + time.time() - tstart, "t_kb": t_kb, "kb_init": int(len(kbidx))}, open(DJ, "w"))
    print("finished", tag, f"{time.time()-tstart:.0f}s", flush=True)
    return outf
