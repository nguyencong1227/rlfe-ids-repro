"""Chuyển dữ liệu thô (CSV CICFlowMeter / parquet CICIoT2023) thành X.f32 (memmap float32) + y.npy (mã nhãn thô) + meta.json.

Bỏ các cột định danh (IP, Flow ID, Timestamp, cổng nguồn ...) để ẩn danh hoá; bỏ dòng có NaN/inf.
Nguồn dữ liệu thô của từng bộ lấy từ configs/data.yaml (đường dẫn tương đối theo RLFE_RAW_DIR).
"""
import os, glob, json, time
import numpy as np
from ..paths import ds_dir, expand, raw_dir

# cột bị bỏ cho các bộ CSV thông thường (prep.py gốc)
DROP = {"id", "Flow ID", "Src IP", "Src Port", "Dst IP", "Timestamp", "Attempted Category",
        "Source IP", "Source Port", "Destination IP", "Unnamed: 0", "SimillarHTTP", "Inbound"}
# CSE-CIC-IDS2018 bản gốc (Processed ML)
DROP_CSE18O = {"Flow ID", "Src IP", "Src Port", "Dst IP", "Timestamp"}


def _files(spec):
    """spec: danh sách đường dẫn hoặc glob (tương đối theo RLFE_RAW_DIR)"""
    out = []
    for s in ([spec] if isinstance(spec, str) else spec):
        s = expand(s)
        if not os.path.isabs(s): s = os.path.join(raw_dir(), s)
        hits = sorted(glob.glob(s, recursive=True))
        out += hits if any(ch in s for ch in "*?[") else [s]
    return out


class _LabelCoder:
    def __init__(self): self.map = {}

    def __call__(self, lab):
        u, inv = np.unique(lab, return_inverse=True)
        m = np.array([self.map.setdefault(x, len(self.map)) for x in u], dtype=np.int16)
        return m[inv]

    def classes(self): return np.array(sorted(self.map, key=self.map.get))


def _csv_job(files, out, coder, label_col="Label", chunksize=500_000, drop=DROP, as_str=False):
    import pandas as pd
    feats = None; n = 0; f = open(os.path.join(out, "X.f32"), "wb"); labs = []; dropped = 0; total = 0
    for fp in files:
        t = time.time()
        kw = dict(chunksize=chunksize, low_memory=False, encoding="latin1")
        if as_str: kw["dtype"] = str
        for ch in pd.read_csv(fp, **kw):
            ch.columns = [c.strip() for c in ch.columns]
            if feats is None:
                feats = [c for c in ch.columns if c not in drop and c != label_col]
                print("n_feats", len(feats), flush=True)
            lab = ch[label_col].astype(str).str.strip().values
            X = ch[feats].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            ok = np.isfinite(X).all(1)
            if as_str: ok &= (lab != label_col)          # dòng tiêu đề lặp lại trong CSE18 gốc
            total += len(X); dropped += int((~ok).sum())
            X = X[ok].astype(np.float32); lab = lab[ok]
            f.write(X.tobytes()); labs.append(coder(lab)); n += len(X)
        print(os.path.basename(fp), n, f"{time.time()-t:.0f}s", flush=True)
    f.close(); return feats, np.concatenate(labs), n, total, dropped


def _parquet_job(path, out, coder, label_col="fine_class"):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    skip = {label_col, "super_class", "global_row_id", "first_in_class", "label", "Label", "src_file", "file"}
    feats = [c for c in names if c not in skip and str(pf.schema_arrow.field(c).type) not in
             ("string", "large_string", "dictionary<values=string, indices=int32, ordered=0>")]
    print("feats", len(feats), feats)
    f = open(os.path.join(out, "X.f32"), "wb"); labs = []; n = 0; total = 0; dropped = 0
    for b in pf.iter_batches(batch_size=1_000_000, columns=feats + [label_col]):
        X = np.stack([b.column(c).to_numpy(zero_copy_only=False).astype(np.float64) for c in feats], 1)
        lab = np.array(b.column(label_col).to_pylist(), dtype=object).astype(str)
        ok = np.isfinite(X).all(1); total += len(X); dropped += int((~ok).sum())
        f.write(X[ok].astype(np.float32).tobytes()); labs.append(coder(lab[ok])); n += int(ok.sum())
    f.close(); return feats, np.concatenate(labs), n, total, dropped


def prepare(ds, spec):
    """spec (từ configs/data.yaml): {format: csv|csv_str|parquet, files: [...], label_col: ...}"""
    out = ds_dir(ds); os.makedirs(out, exist_ok=True); coder = _LabelCoder()
    fmt = spec.get("format", "csv")
    if fmt == "parquet":
        feats, labs, n, total, dropped = _parquet_job(_files(spec["files"])[0], out, coder, spec.get("label_col", "fine_class"))
    else:
        files = _files(spec["files"]); print(files)
        feats, labs, n, total, dropped = _csv_job(files, out, coder, spec.get("label_col", "Label"),
                                                  drop=DROP_CSE18O if fmt == "csv_str" else DROP, as_str=(fmt == "csv_str"))
    classes = coder.classes(); y = labs.astype(np.int16)
    np.save(os.path.join(out, "y.npy"), y)
    meta = {"feats": feats, "classes": classes.tolist(), "n": int(n), "total_rows": int(total), "dropped_nan_inf": int(dropped),
            "counts": {c: int((y == i).sum()) for i, c in enumerate(classes)}}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print("rows", n, "total", total, "dropped", dropped)
    return meta
