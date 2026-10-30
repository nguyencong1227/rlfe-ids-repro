"""Giao diện dòng lệnh `rlfe-ids`.

Ví dụ:
    rlfe-ids --data-dir data --out-dir runs split --ds cic17o
    rlfe-ids train-fenet --ds cic17o --strategy episodic --n_support 5 --tag _v3 --final_name cic17o
    rlfe-ids rag --ds cic17o --k 3 --n 2000 --server http://127.0.0.1:8090
    rlfe-ids run configs/table7_8_rag.yaml --only cic17o_k3
    rlfe-ids summarize --out runs/summary.json && rlfe-ids build-results --summary runs/summary.json --results-dir results
"""
import os, sys, json, argparse


def _add_rag_args(p):
    from .rag.defaults import DEFAULTS
    help_ = {"protocol": "prefix (n luồng đầu của test_perm) | subset (tập con cố định <sel>.npy)", "k": "số mẫu truy hồi (0 = không RAG)",
             "update": "0 KB tĩnh | 1 thêm nhãn LLM (bài) | 2 thêm nhãn thật", "engine": "llamacpp | hf | knn",
             "prompt": "paper | strict | sys", "norag": "k=0: list | paper", "grammar": "none | all | nbr",
             "embed": "fenet | bge | raw | none", "dist": "euclid | mahal", "cov": "kb | train | diag (Mahalanobis)",
             "kbn": "số mẫu KB ban đầu mỗi lớp", "align": "1 = sắp đặc trưng theo thứ tự ref_ds trước FE-Net",
             "norm": "none | target", "labelmap": "none | g8 (CICIoT2023 -> 8 nhóm)", "fenet": "tên checkpoint fenet_final_<tên>.pt",
             "out_chars": "số ký tự câu trả lời lưu vào jsonl (mặc định 80 prefix / 300 subset)"}
    for k, v in DEFAULTS.items():
        typ = float if k == "max_hours" else int if isinstance(v, int) else str
        if k == "out_chars": typ = int
        p.add_argument(f"--{k}", type=typ, default=None, required=(k == "ds"), help=help_.get(k, f"mặc định {v}"))


def build_parser():
    ap = argparse.ArgumentParser(prog="rlfe-ids", description="Tái hiện RLFE-IDS (RAG + LLM cho phát hiện xâm nhập few-shot)")
    ap.add_argument("--data-dir", help="thư mục dữ liệu đã tiền xử lý (ghi đè RLFE_DATA_DIR)")
    ap.add_argument("--out-dir", help="thư mục kết quả/checkpoint (ghi đè RLFE_OUT_DIR)")
    ap.add_argument("--model-dir", help="thư mục mô hình chatglm3-6b / bge (ghi đè RLFE_MODEL_DIR)")
    ap.add_argument("--raw-dir", help="thư mục dữ liệu thô (ghi đè RLFE_RAW_DIR)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="dữ liệu thô -> X.f32/y.npy/meta.json")
    p.add_argument("--ds", required=True); p.add_argument("--config", default="configs/data.yaml")
    p = sub.add_parser("split", help="ánh xạ nhãn + chia train/test/KB")
    p.add_argument("--ds", required=True); p.add_argument("--kb_per_class", type=int, default=100)
    p = sub.add_parser("select", help="tập con đánh giá N luồng phân tầng (sel<N>.npy)")
    p.add_argument("--ds", required=True); p.add_argument("--n", type=int, default=500); p.add_argument("--q", type=int, default=10)

    p = sub.add_parser("train-fenet", help="huấn luyện FE-Net")
    p.add_argument("--ds", default="cic17o")
    p.add_argument("--strategy", default="episodic", choices=["episodic", "epoch", "refresh", "l2"],
                   help="episodic = v3 (dùng chính) | epoch = v1 đúng bài | refresh = v2 | l2 = v1 + chuẩn hoá L2")
    for k, t, d in (("epochs", int, 150), ("bs", int, 32), ("lr", float, 1e-3), ("proto_n", int, 100), ("device", str, "cuda"),
                    ("max_hours", float, None), ("bench", int, 0), ("proto_every", int, 500), ("n_support", int, 5), ("tag", str, ""),
                    ("threads", int, 8), ("final_name", str, None), ("scale", float, 10.0), ("frac", float, 1.0), ("test_subset", int, 0)):
        p.add_argument(f"--{k}", type=t, default=d)

    p = sub.add_parser("knn-eval", help="FE-Net + k-NN không LLM trên toàn bộ test")
    p.add_argument("--ds", required=True); p.add_argument("--fenet", default="cic17o"); p.add_argument("--device", default="cuda")
    p.add_argument("--max_test", type=int, default=0, help="giới hạn số luồng test (0 = toàn bộ; chỉ dùng cho smoke test)")

    p = sub.add_parser("rag", help="pipeline RLFE-IDS (RAG + LLM)"); _add_rag_args(p)

    p = sub.add_parser("evaluate", help="chỉ số cho file jsonl (prefix protocol)")
    p.add_argument("pattern"); p.add_argument("--fallback", type=int, default=0); p.add_argument("--nmax", type=int, default=0)
    p = sub.add_parser("evaluate-subset", help="chỉ số cho file jsonl tập con 500 (strict/fallback/fuzzy/lenient)")
    p.add_argument("pattern"); p.add_argument("--out", default=None)

    p = sub.add_parser("llmids", help="LLM-IDS: LoRA ChatGLM3-6B")
    p.add_argument("mode", choices=["train", "test"])
    for k, t, d in (("ds", str, "cic17o"), ("n_train", int, 20000), ("n_test", int, 20000), ("quant", str, "none"), ("bs", int, 4), ("accum", int, 4),
                    ("lr", float, 2e-4), ("epochs", float, 1.0), ("max_hours", float, 22), ("min_per_class", int, 50), ("mem_frac", float, 0.2), ("tag", str, "")):
        p.add_argument(f"--{k}", type=t, default=d)

    p = sub.add_parser("baseline-sup", help="Bảng 5: svm | rf | dstids | sicnn | clskd | bttpf")
    p.add_argument("--model", required=True, choices=["svm", "rf", "dstids", "sicnn", "clskd", "bttpf"])
    for k, t, d in (("ds", str, "cic17o"), ("epochs", int, 10), ("threads", int, 8), ("device", str, "cpu"), ("seed", int, 0)):
        p.add_argument(f"--{k}", type=t, default=d)
    p = sub.add_parser("baseline-fs", help="Bảng 6: fcnet | fsids | maml | bfsnid")
    p.add_argument("--model", required=True, choices=["fcnet", "fsids", "maml", "bfsnid"])
    for k, t, d in (("ds", str, "cic17o"), ("episodes", int, 3000), ("threads", int, 8), ("shot", int, 5), ("q", int, 10)):
        p.add_argument(f"--{k}", type=t, default=d)
    p = sub.add_parser("baseline-extra", help="giả thuyết đánh giá Bảng 5 (t5) / BFS-NID v2 (bfs)")
    p.add_argument("--part", required=True, choices=["t5", "bfs"]); p.add_argument("--threads", type=int, default=6); p.add_argument("--steps", type=int, default=3000)

    p = sub.add_parser("diag-bn", help="chẩn đoán BatchNorm/prototype của checkpoint FE-Net")
    p.add_argument("--ds", default="cic17o"); p.add_argument("--ckpt", required=True); p.add_argument("--threads", type=int, default=6)

    p = sub.add_parser("summarize", help="gom kết quả OUT_DIR -> summary.json")
    p.add_argument("--out", default=None)
    p = sub.add_parser("build-results", help="dựng CSV tiếng Việt trong results/")
    p.add_argument("--summary", required=True); p.add_argument("--summary500", default=None); p.add_argument("--results-dir", default="results")

    p = sub.add_parser("run", help="chạy các run trong một file config YAML")
    p.add_argument("config"); p.add_argument("--only", nargs="*", default=None, help="chỉ chạy các run có tên này")
    p.add_argument("--dry-run", action="store_true", help="chỉ in lệnh tương đương")
    p.add_argument("--set", action="append", default=[], metavar="KHOA=GIATRI", help="ghi đè tham số của mọi run, ví dụ --set server=http://127.0.0.1:8091")
    return ap


def _set_dirs(a):
    for flag, env in (("data_dir", "RLFE_DATA_DIR"), ("out_dir", "RLFE_OUT_DIR"), ("model_dir", "RLFE_MODEL_DIR"), ("raw_dir", "RLFE_RAW_DIR")):
        v = getattr(a, flag, None)
        if v: os.environ[env] = os.path.abspath(os.path.expanduser(v))


def main(argv=None):
    a = build_parser().parse_args(argv); _set_dirs(a)
    if a.cmd == "prepare":
        from .config import load_config
        from .data.prepare import prepare
        cfg = load_config(a.config); prepare(a.ds, cfg["datasets"][a.ds])
    elif a.cmd == "split":
        from .data.split import split; split(a.ds, a.kb_per_class)
    elif a.cmd == "select":
        from .data.select import select_subset; select_subset(a.ds, a.n, a.q)
    elif a.cmd == "train-fenet":
        if a.strategy == "l2":
            from .training.fenet import train_fenet_l2
            train_fenet_l2(a.ds, a.epochs, a.bs, a.lr, a.proto_n, a.scale, 10.0 if a.max_hours is None else a.max_hours, a.frac, a.device)
        else:
            from .training.fenet import train_fenet
            train_fenet(a.ds, a.epochs, a.bs, a.lr, a.proto_n, a.device, 1e9 if a.max_hours is None else a.max_hours, a.bench,
                        proto_every=a.proto_every if a.strategy == "refresh" else 0, n_support=a.n_support if a.strategy == "episodic" else 0,
                        tag=a.tag, threads=a.threads, final_name=a.final_name, test_subset=a.test_subset)
    elif a.cmd == "knn-eval":
        from .evaluation.knn import knn_eval; knn_eval(a.ds, a.fenet, a.device, max_test=a.max_test)
    elif a.cmd == "rag":
        from .rag.pipeline import run_rag
        from .rag.defaults import DEFAULTS
        run_rag(**{k: getattr(a, k) for k in DEFAULTS})
    elif a.cmd == "evaluate":
        import glob
        from .evaluation.metrics import metrics
        print(json.dumps({os.path.basename(f): metrics(f, nmax=a.nmax or None, fallback=bool(a.fallback)) for f in sorted(glob.glob(a.pattern))}, indent=1))
    elif a.cmd == "evaluate-subset":
        from .evaluation.metrics import evaluate_subset_glob
        res = evaluate_subset_glob(a.pattern); s = json.dumps(res, indent=1)
        if a.out: open(a.out, "w").write(s)
        else: print(s)
    elif a.cmd == "llmids":
        from .llmids.lora import run_lora
        run_lora(a.mode, a.ds, a.n_train, a.n_test, a.quant, a.bs, a.accum, a.lr, a.epochs, a.max_hours, a.min_per_class, a.mem_frac, a.tag)
    elif a.cmd == "baseline-sup":
        from .baselines.supervised import run; print(json.dumps(run(**{k: getattr(a, k) for k in ("model", "ds", "epochs", "threads", "device", "seed")}), default=float))
    elif a.cmd == "baseline-fs":
        from .baselines.fewshot import run; print(json.dumps(run(**{k: getattr(a, k) for k in ("model", "ds", "episodes", "threads", "shot", "q")}), default=float))
    elif a.cmd == "baseline-extra":
        from .baselines.extra import run_extra; run_extra(part=a.part, threads=a.threads, steps=a.steps)
    elif a.cmd == "diag-bn":
        from .training.diagnostics import diag_bn
        from .paths import expand
        diag_bn(a.ds, expand(a.ckpt), a.threads)
    elif a.cmd == "summarize":
        from .reporting.summarize import summarize
        s = json.dumps(summarize())
        if a.out: open(a.out, "w").write(s)
        else: print(s)
    elif a.cmd == "build-results":
        from .reporting import tables as T
        os.makedirs(a.results_dir, exist_ok=True); S = json.load(open(a.summary))
        T.write_csv(os.path.join(a.results_dir, "ket_qua_chi_tiet.csv"), T.DETAIL_COLS, T.build_detail_rows(S))
        T.write_csv(os.path.join(a.results_dir, "so_sanh_bai_vs_tai_hien.csv"), T.COMPARE_COLS, T.build_comparison_rows(S))
        if a.summary500:
            S5 = json.load(open(a.summary500))
            T.write_csv(os.path.join(a.results_dir, "thi_nghiem_500_luong.csv"), T.SUBSET_COLS, T.build_subset_rows(S5))
            T.write_csv(os.path.join(a.results_dir, "recall_tung_lop_500_luong.csv"), T.PER_CLASS_COLS, T.build_per_class_rows(S5))
        print("đã ghi bảng vào", a.results_dir)
    elif a.cmd == "run":
        from .config import load_config, run_to_argv
        cfg = load_config(a.config); glob_argv = []
        for flag in ("data_dir", "out_dir", "model_dir", "raw_dir"):
            if getattr(a, flag): glob_argv += [f"--{flag.replace('_', '-')}", getattr(a, flag)]
        for r in cfg["runs"]:
            if a.only and r.get("name") not in a.only: continue
            r = dict(r, args={**(r.get("args") or {}), **dict(kv.split("=", 1) for kv in a.set)}) if a.set else r
            argv = run_to_argv(r, cfg.get("defaults"))
            print(f"=== {r.get('name')}: rlfe-ids {' '.join(argv)}", flush=True)
            if not a.dry_run: main(glob_argv + argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
