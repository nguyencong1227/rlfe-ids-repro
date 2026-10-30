"""Gom mọi kết quả RLFE-IDS trong OUT_DIR thành một dict (summary.json). Chỉ đọc file, không chạy mô hình."""
import os, json, glob
from ..paths import out_dir
from ..evaluation.metrics import metrics


def summarize(R=None):
    R = R or out_dir(); out = {"baselines": {}, "rag": {}, "llmids": {}, "knn": {}, "fenet": {}}
    for f in glob.glob(f"{R}/baselines/*.json"):
        d = json.load(open(f)); d.pop("accs", None); out["baselines"][os.path.basename(f)[:-5]] = d
    for f in glob.glob(f"{R}/rag/*.jsonl"):
        n = sum(1 for _ in open(f)); t = os.path.basename(f)[:-6]
        if n == 0: continue
        e = {"all": metrics(f), "all_fallback": metrics(f, fallback=True)}
        if n > 2000: e["first2000"] = metrics(f, nmax=2000); e["first2000_fallback"] = metrics(f, nmax=2000, fallback=True)
        if n > 10000: e["first10000"] = metrics(f, nmax=10000)
        dj = f[:-6] + ".done.json"
        if os.path.exists(dj): e["done"] = json.load(open(dj))
        out["rag"][t] = e
    for d in glob.glob(f"{R}/llmids_*"):
        e = {}
        if os.path.exists(f"{d}/test_preds.jsonl"): e["test"] = metrics(f"{d}/test_preds.jsonl")
        for j in ("train_done.json", "test_done.json"):
            if os.path.exists(f"{d}/{j}"): e[j[:-5]] = json.load(open(f"{d}/{j}"))
        out["llmids"][os.path.basename(d)] = e
    for f in glob.glob(f"{R}/knn/*.json"):
        out["knn"][os.path.basename(f)[:-5]] = json.load(open(f))
    for f in glob.glob(f"{R}/fenet_train_log_*.json"):
        out["fenet"][os.path.basename(f)[:-5]] = json.load(open(f))
    return out
