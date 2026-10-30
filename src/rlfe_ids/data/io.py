"""Đọc dữ liệu đã tiền xử lý (định dạng: X.f32 memmap + meta.json + split_meta.json)."""
import os, json
import numpy as np
from ..paths import ds_dir


def load_X(ds):
    m = json.load(open(os.path.join(ds_dir(ds), "meta.json")))
    X = np.memmap(os.path.join(ds_dir(ds), "X.f32"), dtype=np.float32, mode="r").reshape(-1, len(m["feats"]))
    return X, m


def load_split(ds):
    return json.load(open(os.path.join(ds_dir(ds), "split_meta.json")))


def load_npy(ds, name):
    return np.load(os.path.join(ds_dir(ds), name))
