"""Bước prepare trên CSV giả (định dạng CICFlowMeter)."""
import json, os
import numpy as np


def test_prepare_csv(env_dirs, tmp_path, monkeypatch):
    from rlfe_ids.data.prepare import prepare
    raw = tmp_path / "raw"; raw.mkdir(); monkeypatch.setenv("RLFE_RAW_DIR", str(raw))
    (raw / "a.csv").write_text(" Destination Port, Flow Duration,Src IP, Label\n80,10,1.1.1.1,BENIGN\n22,inf,1.1.1.1,SSH-Patator\n443,5,2.2.2.2,DoS Hulk\n")
    (raw / "b.csv").write_text(" Destination Port, Flow Duration,Src IP, Label\n53,7,3.3.3.3,BENIGN\n")
    m = prepare("toy", {"format": "csv", "files": ["*.csv"]})
    assert m["feats"] == ["Destination Port", "Flow Duration"] and m["n"] == 3 and m["dropped_nan_inf"] == 1
    X = np.fromfile(os.path.join(env_dirs["data"], "toy", "X.f32"), np.float32).reshape(-1, 2)
    y = np.load(os.path.join(env_dirs["data"], "toy", "y.npy"))
    assert X.tolist() == [[80, 10], [443, 5], [53, 7]] and [m["classes"][i] for i in y] == ["BENIGN", "DoS Hulk", "BENIGN"]
