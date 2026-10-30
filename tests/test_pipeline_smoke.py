"""Smoke test end-to-end trên dữ liệu giả: split -> select -> FE-Net (1 epoch, CPU) -> RAG (k-NN / LLM giả) -> đánh giá -> bảng."""
import os, json
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_split_select(toy_cic):
    from rlfe_ids.data.io import load_split
    sp = load_split("cic17o")
    assert sp["classes"][0] == "BENIGN" and "Web Attack - XSS" in sp["classes"]   # chuẩn hoá nhãn Web Attack
    assert sp["n_total"] == 600 and sp["n_test"] == 120 and sp["n_kb"] == 80
    d = os.path.join(toy_cic["data"], "cic17o")
    tr, te = np.load(f"{d}/idx_train.npy"), np.load(f"{d}/idx_test.npy")
    assert len(np.intersect1d(tr, te)) == 0 and np.isin(np.load(f"{d}/idx_kbpool.npy"), tr).all()
    assert len(np.load(f"{d}/sel40.npy")) == 40


def _train(toy_cic, strategy_kw):
    from rlfe_ids.training.fenet import train_fenet
    return train_fenet("cic17o", epochs=1, bs=32, device="cpu", threads=2, final_name="cic17o", **strategy_kw)


@pytest.mark.parametrize("kw", [dict(n_support=5), dict(), dict(proto_every=5)])
def test_train_fenet_strategies(toy_cic, kw):
    hist = _train(toy_cic, kw)
    assert len(hist) == 1 and np.isfinite(hist[0]["train_loss"])
    assert os.path.exists(os.path.join(toy_cic["out"], "fenet_final_cic17o.pt"))


def test_rag_knn_and_mock_llm(toy_cic):
    from rlfe_ids.rag.pipeline import run_rag
    from rlfe_ids.llm.engines import MockEngine
    from rlfe_ids.evaluation.metrics import metrics, evaluate_subset_glob
    _train(toy_cic, dict(n_support=5))
    f = run_rag(ds="cic17o", protocol="prefix", k=3, n=24, bs=8, engine="knn", device="cpu")
    R = [json.loads(l) for l in open(f)]
    assert len(R) == 24 and all(len(r["nbr"]) == 3 for r in R)
    m = metrics(f); assert m["n"] == 24 and 0 <= m["accuracy"] <= 1
    # LLM giả: chép nhãn mẫu gần nhất, nhưng 1/4 số câu trả lời không có nhãn hợp lệ
    cnt = {"i": 0}

    def fake(prompt, labs):
        cnt["i"] += 1
        return "PSH" if cnt["i"] % 4 == 0 else "The label:\n" + prompt.split("-The label:\n")[-1].split("\n")[0]
    f2 = run_rag(engine_obj=MockEngine(fake), ds="cic17o", protocol="subset", sel="sel40", k=1, bs=8, tag="mock_k1", device="cpu")
    R2 = [json.loads(l) for l in open(f2)]
    assert len(R2) == 40 and sum(r["pred"] is None for r in R2) == 10
    e = evaluate_subset_glob(os.path.join(toy_cic["out"], "rag500", "*.jsonl"))["mock_k1"]
    assert abs(e["strict"]["unparsed_rate"] - 0.25) < 1e-9 and e["fallback"]["unparsed_rate"] == 0
    # resume: chạy lại không thêm dòng
    run_rag(engine_obj=MockEngine(fake), ds="cic17o", protocol="subset", sel="sel40", k=1, bs=8, tag="mock_k1", device="cpu")
    assert sum(1 for _ in open(f2)) == 40


def test_rag_mahalanobis_and_norag(toy_cic):
    from rlfe_ids.rag.pipeline import run_rag
    from rlfe_ids.llm.engines import MockEngine
    _train(toy_cic, dict(n_support=5))
    f = run_rag(ds="cic17o", protocol="prefix", k=5, n=16, dist="mahal", engine="knn", device="cpu", tag="mahal")
    assert sum(1 for _ in open(f)) == 16
    f = run_rag(engine_obj=MockEngine(lambda p, l: "BENIGN"), ds="cic17o", k=0, n=8, embed="none", update=0, device="cpu", tag="norag")
    assert all(json.loads(l)["nbr"] == [] for l in open(f))


def test_knn_eval_and_reporting(toy_cic, tmp_path):
    from rlfe_ids.evaluation.knn import knn_eval
    from rlfe_ids.reporting.summarize import summarize
    from rlfe_ids.cli import main
    _train(toy_cic, dict(n_support=5))
    res = knn_eval("cic17o", device="cpu")
    assert res["n_test"] == 120 and np.array(res["k1"]["confusion"]).sum() == 120
    S = summarize(); assert "knn_cic17o_fecic17o" in S["knn"]
    sp = tmp_path / "summary.json"; sp.write_text(json.dumps(S))
    assert main(["build-results", "--summary", str(sp), "--results-dir", str(tmp_path / "res")]) == 0
    assert (tmp_path / "res" / "so_sanh_bai_vs_tai_hien.csv").exists()


def test_baselines_small(toy_cic):
    from rlfe_ids.baselines.supervised import run as sup
    from rlfe_ids.baselines.fewshot import run as fs
    r = sup(model="rf", threads=2); assert 0 <= r["accuracy"] <= 1
    r = fs(model="fcnet", episodes=3, threads=2); assert len(r["accs"]) == 5
