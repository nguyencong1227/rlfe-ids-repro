"""Biểu diễn đặc trưng: đầu vào FE-Net (signed log1p + đệm/cắt 128 chiều) và văn bản luồng cho prompt."""
import re
import numpy as np


def signed_log1p(Z):
    return np.sign(Z) * np.log1p(np.abs(Z))


def pad128(Z):
    out = np.zeros((Z.shape[0], 128), np.float32)
    k = min(128, Z.shape[1]); out[:, :k] = Z[:, :k]
    return out


def to_input(X):
    """tiền xử lý không phụ thuộc bộ dữ liệu: signed log1p rồi đệm 0 / cắt về 128 chiều (bài, mục 3.2.2)"""
    X = np.asarray(X, dtype=np.float32)
    X = np.sign(X) * np.log1p(np.abs(X))
    out = np.zeros((X.shape[0], 128), np.float32)
    k = min(128, X.shape[1]); out[:, :k] = X[:, :k]
    return out


def feat_text(names, row):
    """văn bản luồng: 'Tên:giá_trị' cho mọi đặc trưng (Bảng 2 của bài)"""
    return ",\n".join(f"{n.replace(' ', '')}:{float(v):g}" for n, v in zip(names, row))


def canon_feature(n):
    """chuẩn hoá tên đặc trưng để ánh xạ giữa các phiên bản CICFlowMeter (CIC17 <-> CSE18 ...)"""
    s = n.replace(".1", " dup").replace("TotLen", "Tot Len").replace("_", " ").lower()
    syn = {"packets": "pkt", "packet": "pkt", "pkts": "pkt", "length": "len", "total": "tot", "backward": "bwd", "bytes": "byt", "byts": "byt",
           "average": "avg", "segment": "seg", "count": "cnt", "variance": "var", "forward": "fwd", "destination": "dst", "flags": "flag",
           "cwr": "cwe", "bulk": "b", "blk": "b"}
    return frozenset(syn.get(w, w) for w in re.split(r"[^a-z0-9]+", s) if w and w != "of")


def align_map(feats, ref):
    """chỉ số cột của `feats` tương ứng với từng đặc trưng trong `ref` (-1 nếu không có)"""
    cf = {canon_feature(f): j for j, f in enumerate(feats)}
    amap = []
    for r in ref:
        cr = canon_feature(r); amap.append(cf.get(cr, cf.get(frozenset(cr - {"dup"}), -1)))
    return np.array(amap)
