"""Dữ liệu giả tổng hợp nhỏ cho smoke test (không cần dataset thật)."""
import os, json
import numpy as np
import pytest

CLASSES = ["BENIGN", "DoS Hulk", "PortScan", "Web Attack \x96 XSS"]
FEATS = ["Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Fwd Packet Length Max", "Flow Bytes/s"]


def make_raw(ds_dir, n_per_class=(300, 120, 120, 60), seed=0):
    rng = np.random.default_rng(seed); os.makedirs(ds_dir, exist_ok=True)
    X, y = [], []
    for c, n in enumerate(n_per_class):
        mu = np.array([80 + 100 * c, 1e3 * (c + 1), 2 + c, 1 + 2 * c, 100 * (c + 1), 1e4 / (c + 1)], np.float64)
        X.append(np.abs(rng.normal(mu, mu * 0.1, size=(n, len(FEATS))))); y += [c] * n
    X = np.concatenate(X).astype(np.float32); y = np.array(y, np.int16)
    p = rng.permutation(len(y)); X, y = X[p], y[p]
    X.tofile(os.path.join(ds_dir, "X.f32")); np.save(os.path.join(ds_dir, "y.npy"), y)
    json.dump({"feats": FEATS, "classes": CLASSES, "n": int(len(y))}, open(os.path.join(ds_dir, "meta.json"), "w"))
    return X, y


@pytest.fixture()
def env_dirs(tmp_path, monkeypatch):
    d = {"data": tmp_path / "data", "out": tmp_path / "runs", "model": tmp_path / "models"}
    for v in d.values(): v.mkdir()
    monkeypatch.setenv("RLFE_DATA_DIR", str(d["data"])); monkeypatch.setenv("RLFE_OUT_DIR", str(d["out"]))
    monkeypatch.setenv("RLFE_MODEL_DIR", str(d["model"])); monkeypatch.setenv("RLFE_MIN_GB", "0")
    return d


@pytest.fixture()
def toy_cic(env_dirs):
    """bộ 'cic17o' giả: 4 lớp, 600 luồng, đã split + select(40)"""
    from rlfe_ids.data.split import split
    from rlfe_ids.data.select import select_subset
    make_raw(os.path.join(env_dirs["data"], "cic17o"))
    split("cic17o", kb_per_class=20); select_subset("cic17o", N=40, Q=5)
    return env_dirs
