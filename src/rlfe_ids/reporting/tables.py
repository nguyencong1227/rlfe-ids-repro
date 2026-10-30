"""Dựng bảng kết quả tiếng Việt từ summary.json (prefix/full test) và summary500.json (tập con 500 luồng).

- build_detail_rows    : bảng chi tiết mọi bảng/hình (6 cột: Thiết lập, Chỉ số, Giá trị công bố, Giá trị tái hiện, Chênh lệch, Ghi chú)
- build_comparison_rows: bảng so sánh chính bài vs tái hiện (dùng số mới nhất, ghi rõ số luồng đánh giá)
- build_subset_rows / build_per_class_rows: thí nghiệm 500 luồng phân tầng (lựa chọn để chạy nhanh, không phải protocol của bài)
"""
import csv

DETAIL_COLS = ["Thiết lập", "Chỉ số", "Giá trị công bố", "Giá trị tái hiện (mean ± std nếu nhiều seed)", "Chênh lệch", "Ghi chú"]


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def build_detail_rows(S):
    """chuyển từ build_results.py gốc; thêm các dòng LLM-IDS 100k"""
    pct = lambda v: f"{100*v:.2f}%"
    rows = []
    def add(setting, metric, pub, rep, note=""):
        try: diff = f"{float(rep.split('%')[0].split(' ')[0]) - float(pub.rstrip('%')):+.2f} điểm %" if rep and pub and rep[0].isdigit() and pub[0].isdigit() else ""
        except Exception: diff = ""
        rows.append([setting, metric, pub, rep, diff, note])
    B = S["baselines"]; base = lambda m: B.get(f"sup_cic17o_{m}_s0")
    # ---- Table 5
    pub5 = {"svm": ("SVM", "98.18%", "95.63%", "98.74%", "97.16%"), "rf": ("RF", "96.76%", "97.62%", "97.96%", "97.78%"),
            "dstids": ("DST-IDS", "99.38%", "95.66%", "98.60%", "97.11%"), "sicnn": ("SICNN", "98.63%", "98.63%", "98.66%", "98.62%"),
            "clskd": ("CL-SKD", "99.33%", "99.33%", "97.38%", "97.34%"), "bttpf": ("BT-TPF", "99.60%", "99.60%", "99.60%", "99.60%")}
    for k, (name, a, r, p, f) in pub5.items():
        d = base(k); tag = f"Bảng 5 – {name} (CIC-IDS2017 gốc, test 20% = 565.576 luồng)"
        impl = "" if k in ("svm", "rf") else "Tự cài lại (không có code công khai): " + (d or {}).get("config", "")
        if d is None:
            for mt, pv in zip(("Accuracy", "Recall", "Precision", "F1-score"), (a, r, p, f)): add(tag, mt, pv, "đang chạy")
            continue
        add(tag, "Accuracy", a, pct(d["accuracy"]), impl)
        add(tag, "Recall (weighted)", r, pct(d["recall_weighted"]), f"detection recall (tấn công→mọi lớp tấn công) {pct(d['detection_recall'])}; macro recall {pct(d['recall_macro'])}")
        add(tag, "Precision (weighted)", p, pct(d["precision_weighted"]), f"macro precision {pct(d['precision_macro'])}")
        add(tag, "F1-score (weighted)", f, pct(d["f1_weighted"]), f"macro F1 {pct(d['f1_macro'])}; 1 seed (seed 0)")
    L = S["llmids"].get("llmids_cic17o", {}); t = L.get("test"); tr = L.get("train_done", {})
    tag = "Bảng 5 – LLM-IDS (LoRA ChatGLM3-6B, CIC-IDS2017 gốc)"
    if t:
        note = f"TẠM THỜI: train trên {tr.get('n_train','?')} luồng lấy mẫu từ 80% (bài: toàn bộ 80%), test {t['n']} luồng ngẫu nhiên của 20%"
        add(tag, "Accuracy", "99.36%", pct(t["accuracy"]), note)
        add(tag, "Recall", "99.67%", pct(t["detection_recall"]), f"detection recall; weighted recall {pct(t['weighted_recall'])}; macro recall {pct(t['macro_recall'])}")
        add(tag, "Precision (weighted)", "99.53%", pct(t["weighted_precision"]), "")
        add(tag, "F1-score (weighted)", "99.60%", pct(t["weighted_f1"]), f"macro F1 {pct(t['macro_f1'])}")
    for _tg, _lab in (("llmids_cic17o_100k", "Bảng 5 – LLM-IDS (LoRA ChatGLM3-6B, 100k luồng train, CIC-IDS2017 gốc)"),):
        _L = S["llmids"].get(_tg, {}); _t = _L.get("test"); _tr = _L.get("train_done", {})
        if _t:
            _note = f"train trên {_tr.get('n_train','?')} luồng lấy mẫu từ 80% (bài: toàn bộ 80%), test {_t['n']} luồng ngẫu nhiên của 20%"
            add(_lab, "Accuracy", "99.36%", pct(_t["accuracy"]), _note)
            add(_lab, "Recall", "99.67%", pct(_t["detection_recall"]), f"detection recall; weighted recall {pct(_t['weighted_recall'])}; macro recall {pct(_t['macro_recall'])}")
            add(_lab, "Precision (weighted)", "99.53%", pct(_t["weighted_precision"]), "")
            add(_lab, "F1-score (weighted)", "99.60%", pct(_t["weighted_f1"]), f"macro F1 {pct(_t['macro_f1'])}")
    # ---- Table 6
    pub6 = {"fcnet": ("FC-Net", "94.13%"), "fsids": ("FS-IDS", "97.51%"), "maml": ("MAML", "92.19%"), "bfsnid": ("BFS-NID", "93.17%")}
    for k, (name, a) in pub6.items():
        d = B.get(f"fs_cic17o_{k}"); tag = f"Bảng 6 – {name} 5-shot (CIC-IDS2017 gốc)"
        if d: add(tag, "Accuracy", a, f"{100*d['accuracy_mean']:.2f}% ± {100*d['accuracy_std']:.2f}", "Tự cài lại; 15-way 5-shot, support rút từ tập train, đánh giá trên toàn bộ 20% test, 5 lần rút support" + (f"; {d.get('config','')}" if d.get('config') else ""))
        else: add(tag, "Accuracy", a, "đang chạy")
    RG = S["rag"]
    def ragrow(tagname, ds_label, k, pub_acc, pub_rec, key="all", extra=""):
        e = RG.get(tagname)
        if e and e["all"]["n"] > 2000 and key == "all":
            _ragrow(e, f"{ds_label} – RLFE-IDS {k}-shot (2.000 luồng đầu)", pub_acc, pub_rec, "first2000", extra)
            _ragrow(e, f"{ds_label} – RLFE-IDS {k}-shot ({e['all']['n']} luồng, đang mở rộng)", pub_acc, pub_rec, "all", extra); return
        _ragrow(e, f"{ds_label} – RLFE-IDS {k}-shot", pub_acc, pub_rec, key, extra)
    def _ragrow(e, tag, pub_acc, pub_rec, key, extra):
        if not e: add(tag, "Accuracy", pub_acc, "chưa chạy / đang chạy", extra); add(tag, "Recall", pub_rec, "chưa chạy / đang chạy", extra); return
        m = e.get(key) or e["all"]
        fb = e.get(key + "_fallback") or e.get("all_fallback")
        note = f"TẠM THỜI: {m['n']} luồng test ngẫu nhiên đầu tiên (phân phối tự nhiên); KB động; ChatGLM3-6B q8_0 qua llama.cpp; {pct(m['unparsed_rate'])} câu trả lời không chứa nhãn hợp lệ (tính là sai); nếu lấy nhãn đa số của mẫu truy hồi khi LLM không trả nhãn: accuracy {pct(fb['accuracy'])}, detection recall {pct(fb['detection_recall'])}" + extra
        add(tag, "Accuracy", pub_acc, pct(m["accuracy"]), note)
        add(tag, "Recall", pub_rec, pct(m["detection_recall"]), f"detection recall; macro recall {pct(m['macro_recall'])}; benign FPR {pct(m['benign_fpr'])}")
    pub7 = {"cic17o": ("Bảng 7/8 – CIC-IDS2017 (gốc)", ["98.56%", "98.45%", "98.02%"], ["99.79%", "99.68%", "99.23%"]),
            "cse18": ("Bảng 7/8 – CSE-CIC-IDS2018 (improved)", ["93.68%", "93.25%", "92.42%"], ["98.46%", "98.56%", "98.12%"]),
            "ddos19": ("Bảng 7/8 – CIC-DDoS2019", ["99.00%", "98.81%", "98.87%"], ["99.01%", "99.88%", "98.68%"]),
            "ciot23": ("Bảng 7/8 – CICIoT2023", ["98.59%", "98.69%", "98.81%"], ["99.33%", "99.37%", "99.11%"])}
    for ds, (lab, pa, pr) in pub7.items():
        for j, k in enumerate((1, 3, 5)):
            ragrow(f"{ds}_k{k}_fenet_euclid_u1", lab, k, pa[j], pr[j])
            kn = S["knn"].get(f"knn_{ds}_fecic17o")
            if kn:
                m = kn[f"k{k}"]; add(f"{lab} – đối chứng không LLM: FE-Net + bỏ phiếu {k}-NN, TOÀN BỘ test", "Accuracy", pa[j], pct(m["accuracy"]), f"{kn['n_test']} luồng; KB tĩnh 100/lớp; detection recall {pct(m['detection_recall'])}; macro recall {pct(m['macro_recall'])} (không có trong bài)")
    for k in (1, 3, 5):
        e = RG.get(f"cic17o_k{k}_fenet_euclid_u1_pstrict")
        if e:
            m = e["all"]; fb = e["all_fallback"]
            add(f"Bổ sung – CIC-IDS2017 gốc {k}-shot, prompt Bảng 2 + 'Answer with one label from the samples only.'", "Accuracy", ["98.56%", "98.45%", "98.02%"][k // 2], pct(m["accuracy"]), f"phân tích bổ sung (không có trong bài); {m['n']} luồng; không nhãn {pct(m['unparsed_rate'])}; fallback {pct(fb['accuracy'])}")
    for k in (1, 3, 5):
        add(f"Bảng 7/8 – Real Environment {k}-shot", "Accuracy / Recall", ["98.25%", "98.34%", "98.58%"][k // 2] + " / " + ["98.23%", "98.45%", "98.76%"][k // 2], "không tái hiện được", "Dữ liệu mạng thật 48 h (~1 triệu luồng) của tác giả không công bố")
    for tg, lab in (("chk_llama_q8_k1", "llama.cpp GGUF q8_0"), ("chk_hf_bf16_k1", "HF transformers bf16")):
        e = RG.get(tg)
        if e: m = e["all"]; add(f"Kiểm tra engine – 1-shot, KB tĩnh, 300 luồng CIC17, {lab}", "Accuracy", "98.56% (1-shot)", pct(m["accuracy"]), f"không nhãn {pct(m['unparsed_rate'])}; hai engine trùng dự đoán 292/300")
    # ---- Table 4
    ragrow("cic17o_k5_fenet_euclid_u1", "Bảng 4 – Khoảng cách Euclid (CIC-IDS2017 gốc)", 5, "98.02%", "99.23%")
    ragrow("cic17o_k5_fenet_mahal_u1", "Bảng 4 – Khoảng cách Mahalanobis (CIC-IDS2017 gốc)", 5, "93.32%", "87.13%", extra="; Σ ước lượng Ledoit-Wolf trên KB ban đầu")
    # ---- Table 9
    e = RG.get("abl_cic17o_norag")
    if e: m = e["all"]; add("Bảng 9 – LLM, không RAG, không FE-Net (CIC-IDS2017 gốc)", "Accuracy", "26.83%", pct(m["accuracy"]), f"TẠM THỜI {m['n']} luồng; prompt có thêm danh sách nhãn để phân tích được câu trả lời; LLM gần như luôn trả 'DoS GoldenEye'")
    else: add("Bảng 9 – LLM, không RAG", "Accuracy", "26.83%", "đang chạy")
    e = RG.get("abl_cic17o_k5_bge")
    if e: m = e["all"]; add("Bảng 9 – LLM + RAG + bge-large-en-v1.5 (5-shot, CIC-IDS2017 gốc)", "Accuracy", "82.52%", pct(m["accuracy"]), f"TẠM THỜI {m['n']} luồng; văn bản đặc trưng bị cắt ở 512 token của bge")
    else: add("Bảng 9 – LLM + RAG + bge-large-en-v1.5 (5-shot)", "Accuracy", "82.52%", "đang chạy")
    e = RG.get("cic17o_k5_fenet_euclid_u1")
    add("Bảng 9 – LLM + RAG + FE-Net (5-shot)", "Accuracy", "98.02%", pct(e["all"]["accuracy"]) if e else "đang chạy", "cùng số liệu với dòng Bảng 7 5-shot")
    # ---- Figure 6/7 FE-Net
    F = S["fenet"].get("fenet_train_log_cic17o_v3")
    if F:
        best = max(F, key=lambda r: r["train_acc"]); last = F[-1]
        add("Hình 6/7 – FE-Net (v3, CIC-IDS2017 gốc)", "Train accuracy đỉnh", "97.55%", pct(best["train_acc"]), f"{len(F)}/150 epoch; epoch đỉnh {best['epoch']}; test acc (prototype) cuối {pct(last['test_acc_proto'])}; loss cuối {last['train_loss']:.4f}; v3 = prototype theo batch (lệch bài, xem report)")
    # ---- Table 10
    if tr: add("Bảng 10 – LLM-IDS", "Thời gian huấn luyện", "60 h (8×A800, toàn bộ 80%)", f"{tr['train_sec']/3600:.1f} h", f"1 GB10 dùng chung; {tr['n_train']} luồng, 1 epoch, LoRA r=8")
    if L.get("test_done"): add("Bảng 10 – LLM-IDS", "Thời gian kiểm thử", "16 h", "≈4,6 h cho 10.000 luồng (≈1,65 s/luồng) → ngoại suy ≈260 h cho 565.576 luồng", "cộng 2 lần chạy (6.480 s + 9.500 s); HF bf16 batch 16")
    if tr: add("Bảng 10 – LLM-IDS", "Bộ nhớ GPU đỉnh", "322,918 MB", f"{tr['gpu_peak_MB']:,.0f} MB", "torch.cuda.max_memory_allocated, bf16 + LoRA, gradient checkpointing không kích hoạt")
    # RLFE cost (Table 10)
    if F:
        tr_h = sum(r["sec"] for r in F) / 3600
        add("Bảng 10 – RLFE-IDS", "Thời gian huấn luyện (FE-Net)", "10 h (1×A800)", f"{tr_h:.1f} h", "FE-Net v3, 150 epoch, GPU GB10 dùng chung với người khác")
    e = RG.get("cic17o_k1_fenet_euclid_u1")
    if e and e.get("done"):
        d = e["done"]; sec = d.get("sec_cum", d.get("sec_total_this_run")); per = sec / d["n"]
        add("Bảng 10 – RLFE-IDS", "Thời gian kiểm thử (1-shot)", "6 h", f"{per:.2f} s/luồng → ngoại suy {per*565576/3600:.0f} h cho 565.576 luồng", f"đo trên {d['n']} luồng, 8 yêu cầu song song")
    add("Bảng 10 – RLFE-IDS", "Bộ nhớ GPU", "14,962 MB", "≈7.950 MB (llama-server ChatGLM3 q8_0, nvidia-smi) + ≈1–9 GB FE-Net/truy hồi", "HF bf16 thay cho llama.cpp: đỉnh 15.326 MB (torch.cuda.max_memory_allocated)")
    return rows


COMPARE_COLS = ["Bảng/Hình trong bài", "Bộ dữ liệu", "Phương pháp / thiết lập", "Chỉ số", "Giá trị trong bài", "Giá trị tái hiện",
                "Giá trị tái hiện nếu gán nhãn dự phòng", "Chênh lệch (tái hiện − bài)", "Mức khớp", "Số luồng đánh giá", "Ghi chú"]
DSNAME = {"cic17o": "CIC-IDS2017", "cse18": "CSE-CIC-IDS2018", "cse18o": "CSE-CIC-IDS2018 (bản gốc)", "ciot23": "CICIoT2023"}
PUB_RAG = {"cic17o": (["98.56%", "98.45%", "98.02%"], ["99.79%", "99.68%", "99.23%"]),
           "cse18": (["93.68%", "93.25%", "92.42%"], ["98.46%", "98.56%", "98.12%"]),
           "ciot23": (["98.59%", "98.69%", "98.81%"], ["99.33%", "99.37%", "99.11%"])}


def _p(v): return f"{100 * v:.2f}%"


def match_level(rep, pub):
    try: d = abs(float(rep) - float(pub))
    except (TypeError, ValueError): return "Không so được"
    return "Khớp (≤2 điểm %)" if d <= 2 else "Gần (≤5 điểm %)" if d <= 5 else "Lệch vừa (≤15 điểm %)" if d <= 15 else "Lệch lớn (>15 điểm %)"


def _num(s):
    try: return float(str(s).split("%")[0].split(" ")[0])
    except ValueError: return None


def _row(tbl, ds, method, metric, pub, rep, fb="", n="", note=""):
    pv, rv = _num(pub), _num(rep)
    diff = f"{rv - pv:+.2f} điểm %" if pv is not None and rv is not None else ""
    lvl = match_level(rv, pv) if pv is not None and rv is not None else "Không so được"
    return [tbl, ds, method, metric, pub, rep, fb, diff, lvl, n, note]


def _fmt_n(n): return f"{n:,}".replace(",", ".") + " luồng"


def build_comparison_rows(S):
    """bảng so sánh chính: số mới nhất (toàn bộ các luồng đã chạy của mỗi cấu hình)"""
    rows = []; RG = S["rag"]; B = S["baselines"]; KN = S["knn"]
    for ds, (pa, pr) in PUB_RAG.items():
        for j, k in enumerate((1, 3, 5)):
            e = RG.get(f"{ds}_k{k}_fenet_euclid_u1")
            if not e: continue
            m, fb = e["all"], e["all_fallback"]
            extra = ""
            if "first2000" in e:
                extra = f"; 2.000 luồng đầu: {_p(e['first2000']['accuracy'])} (fallback {_p(e['first2000_fallback']['accuracy'])})"
            note = f"prompt Bảng 2, KB động; {_p(m['unparsed_rate'])} câu trả lời không có nhãn hợp lệ (tính là sai){extra}"
            rows.append(_row("Bảng 7", DSNAME[ds], f"RLFE-IDS {k}-shot", "Accuracy", pa[j], _p(m["accuracy"]), _p(fb["accuracy"]), _fmt_n(m["n"]), note))
            rows.append(_row("Bảng 8", DSNAME[ds], f"RLFE-IDS {k}-shot", "Recall (detection recall)", pr[j], _p(m["detection_recall"]), "", _fmt_n(m["n"]),
                             f"macro recall {_p(m['macro_recall'])}; benign FPR {_p(m['benign_fpr'])}"))
    rows.append(_row("Bảng 7", "CIC-DDoS2019", "RLFE-IDS 1/3/5-shot", "Accuracy", "99.00%", "chưa chạy", "", "chưa có dữ liệu", "dữ liệu chưa có trên máy chạy"))
    for k in (1, 3, 5):
        e = RG.get(f"cic17o_k{k}_fenet_euclid_u1_pstrict")
        if e:
            m, fb = e["all"], e["all_fallback"]
            rows.append(_row("Bổ sung (không có trong bài)", "CIC-IDS2017", f"RLFE-IDS {k}-shot, prompt strict", "Accuracy", ["98.56%", "98.45%", "98.02%"][k // 2],
                             _p(m["accuracy"]), _p(fb["accuracy"]), _fmt_n(m["n"]), f"thêm 'Answer with one label from the samples only.'; không nhãn {_p(m['unparsed_rate'])}"))
    for tg, lab, pub, recp in (("cic17o_k5_fenet_euclid_u1", "Khoảng cách Euclid, 5-shot", "98.02%", "99.23%"),
                               ("cic17o_k5_fenet_mahal_u1", "Khoảng cách Mahalanobis (Σ Ledoit-Wolf trên KB ban đầu), 5-shot", "93.32%", "87.13%")):
        e = RG.get(tg)
        if e:
            m = e["all"]; rows.append(_row("Bảng 4", "CIC-IDS2017", lab, "Accuracy", pub, _p(m["accuracy"]), _p(e["all_fallback"]["accuracy"]), _fmt_n(m["n"]), f"detection recall {_p(m['detection_recall'])} (bài {recp})"))
    for tg, lab, ttl in (("llmids_cic17o_100k", "LLM-IDS (LoRA, 100k luồng train)", "Bảng 5"), ("llmids_cic17o", "LLM-IDS (LoRA, 10k luồng train)", "Bảng 5")):
        L = S["llmids"].get(tg, {}); t = L.get("test"); trd = L.get("train_done", {})
        if t:
            nt = trd.get("n_train", "?")
            rows.append(_row(ttl, "CIC-IDS2017", lab, "Accuracy", "99.36%", _p(t["accuracy"]), "", f"test {_fmt_n(t['n'])}", f"train {nt} luồng (bài: toàn bộ 80%)"))
            rows.append(_row(ttl, "CIC-IDS2017", lab, "F1-score (weighted)", "99.60%", _p(t["weighted_f1"]), "", f"test {_fmt_n(t['n'])}", f"macro F1 {_p(t['macro_f1'])}"))
    pub5 = {"svm": ("SVM", "98.18%"), "rf": ("RF", "96.76%"), "dstids": ("DST-IDS*", "99.38%"), "sicnn": ("SICNN*", "98.63%"),
            "clskd": ("CL-SKD*", "99.33%"), "bttpf": ("BT-TPF*", "99.60%")}
    for kk, (name, pa) in pub5.items():
        d = B.get(f"sup_cic17o_{kk}_s0")
        if d: rows.append(_row("Bảng 5", "CIC-IDS2017", name, "Accuracy", pa, _p(d["accuracy"]), "", "toàn bộ test (565.576 luồng)",
                               ("* tự cài lại theo mô tả (không có code công khai); " if "*" in name else "") + f"weighted F1 {_p(d['f1_weighted'])}; 1 seed"))
    pub6 = {"fcnet": ("FC-Net* 5-shot", "94.13%"), "fsids": ("FS-IDS* 5-shot", "97.51%"), "maml": ("MAML* 5-shot", "92.19%"), "bfsnid": ("BFS-NID* 5-shot", "93.17%")}
    for kk, (name, pa) in pub6.items():
        d = B.get(f"fs_cic17o_{kk}")
        if d: rows.append(_row("Bảng 6", "CIC-IDS2017", name, "Accuracy", pa, f"{100*d['accuracy_mean']:.2f}% ± {100*d['accuracy_std']:.2f}", "", "toàn bộ test, 5 lần rút support",
                               "* tự cài lại theo mô tả; 15-way 5-shot, support rút từ train"))
    for tg, lab, pub in (("abl_cic17o_norag", "LLM, không RAG (prompt có danh sách nhãn)", "26.83%"), ("abl_cic17o_k5_bge", "RAG + bge-large-en-v1.5, 5-shot", "82.52%"),
                         ("cic17o_k5_fenet_euclid_u1", "RAG + FE-Net, 5-shot", "98.02%")):
        e = RG.get(tg)
        if e: rows.append(_row("Bảng 9", "CIC-IDS2017", lab, "Accuracy", pub, _p(e["all"]["accuracy"]), _p(e["all_fallback"]["accuracy"]), _fmt_n(e["all"]["n"]), ""))
    F = S["fenet"].get("fenet_train_log_cic17o_v3")
    if F:
        best = max(F, key=lambda r: r["train_acc"])
        rows.append(_row("Hình 7", "CIC-IDS2017", "FE-Net v3 (prototype theo episode)", "Train accuracy đỉnh", "97.55%", _p(best["train_acc"]), "", f"{len(F)} epoch",
                         f"test accuracy (nearest prototype) cuối {_p(F[-1]['test_acc_proto'])}"))
    F1 = S["fenet"].get("fenet_train_log_cic17o")
    if F1:
        ta = [r["test_acc_proto"] for r in F1]
        rows.append(["Hình 6/7", "CIC-IDS2017", "FE-Net v1 (đúng mô tả bài: prototype cập nhật mỗi epoch)", "Test accuracy (min–max qua các epoch)", "—",
                     f"{100*min(ta):.2f}–{100*max(ta):.2f}%", "", "", "Không ổn định", f"{len(F1)} epoch", "không hội tụ; giữ làm bằng chứng"])
    for ds in ("cic17o", "cse18", "ciot23"):
        kn = KN.get(f"knn_{ds}_fecic17o")
        if not kn: continue
        for j, k in enumerate((1, 3, 5)):
            m = kn[f"k{k}"]
            rows.append(["Đối chứng (không có trong bài)", DSNAME[ds], f"FE-Net + {k}-NN, không dùng LLM", "Accuracy", f"{PUB_RAG[ds][0][j]} (RLFE-IDS {k}-shot)",
                         _p(m["accuracy"]), "", "", "Không so được", _fmt_n(kn["n_test"]) + " (toàn bộ test)", f"KB tĩnh 100/lớp; detection recall {_p(m['detection_recall'])}"])
    return rows


SUBSET_COLS = ["Tên thí nghiệm", "Bộ dữ liệu", "Số mẫu truy hồi (k)", "Engine", "Công tắc khác mặc định", "Số luồng đánh giá",
               "Accuracy trên 500 luồng (strict)", "Accuracy hiệu chỉnh theo phân phối tự nhiên", "Macro recall", "Detection recall",
               "Benign FPR", "Tỉ lệ câu trả lời không có nhãn", "Accuracy nếu gán nhãn dự phòng"]
SUB_DEFAULTS = dict(k=5, sel="sel500", embed="fenet", dist="euclid", cov="kb", update=1, max_new=48, fenet="cic17o", prompt="paper", grammar="none",
                    kbn=100, align=0, norm="none", labelmap="none", bgetext="full", norag="list", l2=0)


def build_subset_rows(S5):
    rows = []
    for t, e in sorted(S5.items()):
        a = e.get("args", {}); s = e["strict"]; fb = e.get("fallback")
        sw = ", ".join(f"{k}={v}" for k, v in a.items() if k in SUB_DEFAULTS and k != "k" and SUB_DEFAULTS[k] != v)
        pp = lambda v: "" if v is None else _p(v)
        rows.append([t, DSNAME.get(a.get("ds"), a.get("ds")), a.get("k"), "không LLM (k-NN)" if a.get("engine") == "knn" else "ChatGLM3-6B (llama.cpp q8_0)",
                     sw or "(mặc định)", s["n"], pp(s["accuracy"]), pp(s["accuracy_natural_weighted"]), pp(s["macro_recall"]), pp(s["detection_recall"]),
                     pp(s["benign_fpr"]), pp(s["unparsed_rate"]), pp(fb["accuracy"]) if fb else ""])
    return rows


PER_CLASS_COLS = ["Tên thí nghiệm", "Bộ dữ liệu", "Cách lấy nhãn dự đoán", "Lớp", "Recall của lớp trên 500 luồng", "Accuracy toàn bộ 500 luồng", "Macro recall"]


def build_per_class_rows(S5):
    rows = []
    for t, e in sorted(S5.items()):
        ds = DSNAME.get(e.get("args", {}).get("ds"), e.get("args", {}).get("ds"))
        for mode, name in (("strict", "nghiêm ngặt (strict)"), ("fallback", "dự phòng (fallback)")):
            s = e.get(mode)
            if not s: continue
            for c, r in s["per_class_recall"].items():
                rows.append([t, ds, name, c, round(r, 4), round(s["accuracy"], 4), round(s["macro_recall"], 4)])
    return rows
