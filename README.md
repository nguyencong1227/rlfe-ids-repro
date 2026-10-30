# rlfe-ids-repro — Tái hiện RLFE-IDS (RAG + LLM cho phát hiện xâm nhập few-shot)

Repo tái hiện bài báo:

> Li et al., **"RLFE-IDS: A framework of Intrusion Detection System based on Retrieval Augmented Generation and Large Language Model"**, *Computer Networks* **268** (2025) 111341.

RLFE-IDS phát hiện xâm nhập few-shot trên luồng CICFlowMeter theo ba bước: (1) **FE-Net** (CNN 1D, huấn luyện bằng prototype loss) ánh xạ mỗi luồng thành vector 1.024 chiều; (2) truy hồi *k* luồng gần nhất (k = 1/3/5) từ một **knowledge database** chứa 100 mẫu có nhãn mỗi lớp, cập nhật động bằng các luồng đã dự đoán; (3) ghép các mẫu truy hồi (dạng văn bản `Tên:giá_trị`) thành prompt in-context cho **ChatGLM3-6B**, và LLM trả về nhãn.

```bibtex
@article{li2025rlfeids,
  title   = {RLFE-IDS: A framework of Intrusion Detection System based on Retrieval Augmented Generation and Large Language Model},
  author  = {Li and others},
  journal = {Computer Networks},
  volume  = {268},
  pages   = {111341},
  year    = {2025}
}
```

## Kết quả chính (bài báo vs tái hiện)

Số mới nhất đọc lại từ kết quả thô ngày 2026-10-30. Cột "Số luồng" ghi rõ số luồng đánh giá của từng dòng. Bảng đầy đủ: [`results/so_sanh_bai_vs_tai_hien.csv`](results/so_sanh_bai_vs_tai_hien.csv) (52 dòng), [`results/ket_qua_chi_tiet.csv`](results/ket_qua_chi_tiet.csv).

**Bảng 7/8 — RLFE-IDS (prompt đúng Bảng 2, chấm strict: câu trả lời không có nhãn hợp lệ tính là sai)**

| Bộ dữ liệu | k | Accuracy bài | Accuracy tái hiện | Accuracy nếu gán nhãn dự phòng | Recall bài | Detection recall tái hiện | Số luồng | Mức khớp |
|---|---|---|---|---|---|---|---|---|
| CIC-IDS2017 | 1 | 98,56% | 77,82% | 99,55% | 99,79% | 99,41% | 5.312 | lệch lớn (21,8% câu trả lời không có nhãn) |
| CIC-IDS2017 | 3 | 98,45% | 98,85% | 99,55% | 99,68% | 100,00% | 2.000 | khớp |
| CIC-IDS2017 | 5 | 98,02% | 97,00% | 99,70% | 99,23% | 100,00% | 2.000 | khớp |
| CSE-CIC-IDS2018 | 1 / 3 / 5 | 93,68 / 93,25 / 92,42% | 62,45 / 88,83 / 68,86% | 95,02 / 88,88 / 69,41% | 98,46 / 98,56 / 98,12% | 100 / 100 / 100% | 10.000 | không tái hiện được |
| CICIoT2023 | 1 / 3 / 5 | 98,59 / 98,69 / 98,81% | 67,14 / 63,62 / 61,81% | 67,35 / 63,65 / 61,89% | 99,33 / 99,37 / 99,11% | 99,93 / 99,97 / 99,99% | 10.000 | không tái hiện được |
| CIC-DDoS2019 / Real Environment | 1 | 99,00% / 98,25% | không chạy | | | | | chưa có dữ liệu / dữ liệu riêng |

**Đối chứng không dùng LLM (không có trong bài): FE-Net + bỏ phiếu k-NN, KB tĩnh 100/lớp, TOÀN BỘ test**

| Bộ dữ liệu | 1-NN | 3-NN | 5-NN | Số luồng |
|---|---|---|---|---|
| CIC-IDS2017 | 99,50% | 99,60% | 99,62% | 565.576 |
| CSE-CIC-IDS2018 | 96,12% | 92,35% | 90,53% | 63.193.849 |
| CICIoT2023 | 67,92% | 68,44% | 68,54% | 46.772.260 |

**Các bảng khác (CIC-IDS2017)**

| Bảng | Thiết lập | Bài | Tái hiện | Số luồng | Mức khớp |
|---|---|---|---|---|---|
| 4 | Euclid, 5-shot | 98,02% | 97,00% | 2.000 | khớp |
| 4 | Mahalanobis (Σ trên KB ban đầu), 5-shot | 93,32% | 85,10% | 2.000 | lệch vừa (Σ trên 20.000 embedding train: 88,60% trên 500 luồng) |
| 5 | LLM-IDS, LoRA ChatGLM3-6B (100.631 luồng train) | 99,36% | 99,66% (F1w 99,66%) | test 10.000 | khớp |
| 5 | SVM / RF | 98,18 / 96,76% | 99,49 / 99,86% | 565.576 | khớp / gần |
| 5 | DST-IDS* / SICNN* / CL-SKD* / BT-TPF* | 99,38 / 98,63 / 99,33 / 99,60% | 99,79 / 99,50 / 99,76 / 99,64% | 565.576 | khớp |
| 6 | FC-Net* / FS-IDS* / MAML* / BFS-NID* 5-shot | 94,13 / 97,51 / 92,19 / 93,17% | 93,90 / 95,77 / 96,07 / 75,27% | 565.576 × 5 lần rút | khớp / khớp / gần / lệch lớn |
| 9 | LLM không RAG / RAG + bge / RAG + FE-Net | 26,83 / 82,52 / 98,02% | 1,60 / 74,70 / 97,00% | 2.000 | thứ tự giữ nguyên, giá trị thấp hơn |
| Hình 7 | FE-Net v3, train accuracy đỉnh | 97,55% | 99,80% (test 99,79%) | 150 epoch | |

\* baseline **tự cài lại** theo mô tả (không có code công khai), 1 seed.

**Kết luận**

1. CIC-IDS2017 3-shot / 5-shot, LLM-IDS và các baseline giám sát **khớp** bài (≤2 điểm %).
2. CIC-IDS2017 1-shot strict **thấp** (77,82%; bài 98,56%) vì ~22–24% câu trả lời của ChatGLM3-6B không chứa nhãn hợp lệ (ví dụ `PSH`, `NEUTRAL`). Nếu thay bằng nhãn đa số của mẫu truy hồi (fallback) thì đạt 99,55%. HF bf16 cho kết quả tương đương llama.cpp q8_0, nên đây là hành vi của mô hình, không phải lỗi lượng tử hoá.
3. **FE-Net + k-NN không dùng LLM ≥ RLFE-IDS** trên CIC-IDS2017 (99,50–99,62% trên toàn bộ test): hiệu năng chủ yếu đến từ truy hồi.
4. CSE-CIC-IDS2018 và CICIoT2023 **không tái hiện được** (lệch 4–37 điểm %); không giả thuyết nào trung thành với bài đóng được khoảng cách (xem mục 8 của báo cáo).
5. FE-Net huấn luyện **đúng mô tả của bài không ổn định** (prototype cập nhật mỗi epoch: test accuracy dao động 18–98%); bản **v3 episodic** (prototype từ support 5 mẫu/lớp mỗi batch) ổn định và được dùng cho mọi kết quả.
6. Chỉ số **strict** (số chính) và **fallback** (chỉ để phân tích) được báo song song. Các thí nghiệm 500 luồng phân tầng là lựa chọn của nhóm tái hiện để chạy nhanh, **không phải protocol của bài**.

Chi tiết: [`docs/bao_cao_tai_hien.md`](docs/bao_cao_tai_hien.md) · sai khác: [`docs/sai_khac_so_voi_bai.md`](docs/sai_khac_so_voi_bai.md).

![Hình 6/7 — FE-Net](docs/figures/fig6_7_fenet_curves.png)

## Cài đặt

Yêu cầu: Python ≥3.10, GPU CUDA (FE-Net, LLM). Môi trường đã dùng: Python 3.11.17, torch 2.14.1+cu130, NVIDIA GB10 (aarch64).

```bash
git clone <url-repo> rlfe-ids-repro && cd rlfe-ids-repro
# cài torch phù hợp CUDA của máy trước (https://pytorch.org), sau đó:
pip install -e ".[llm,dev]"          # thêm ",parquet" nếu cần tiền xử lý CICIoT2023
rlfe-ids --help
pytest -q                            # smoke test trên dữ liệu giả, không cần dataset thật
```

LLM (chỉ cần cho các bảng RAG / LLM-IDS): `bash scripts/setup_llm.sh` tải ChatGLM3-6B + bge-large-en-v1.5, build llama.cpp (CUDA) và chuyển sang GGUF q8_0.

Mọi đường dẫn lấy từ biến môi trường (hoặc cờ `--data-dir/--out-dir/--model-dir/--raw-dir`):

| Biến | Ý nghĩa | Mặc định |
|---|---|---|
| `RLFE_RAW_DIR` | dữ liệu thô CSV/parquet | `./raw` |
| `RLFE_DATA_DIR` | dữ liệu đã tiền xử lý | `./data` |
| `RLFE_OUT_DIR` | kết quả, checkpoint, log | `./runs` |
| `RLFE_MODEL_DIR` | chatglm3-6b, bge-large-en-v1.5, *.gguf | `./models` |
| `LLAMA_CPP_DIR` | llama.cpp (cho `scripts/serve_llm.sh`) | `./llama.cpp` |
| `RLFE_START_GB` / `RLFE_MIN_GB` | chờ RAM ≥ ngưỡng trước khi chạy / tự dừng (mã 4) khi RAM < ngưỡng | 25 / 8 |

## Chuẩn bị dữ liệu

Dữ liệu **không** nằm trong git. Xem [`scripts/download_data.md`](scripts/download_data.md) (nguồn tải) và [`docs/du_lieu.md`](docs/du_lieu.md) (định dạng, chuẩn hoá nhãn).

```bash
export RLFE_RAW_DIR=/duong/dan/raw
bash scripts/reproduce_data.sh       # = rlfe-ids run configs/data_pipeline.yaml  (prepare -> split -> select500)
```

## Checkpoint

Checkpoint không nằm trong git; chúng được đính kèm **GitHub Release `v1.0.0`** (danh sách đầy đủ + md5: [`docs/checkpoint_release.md`](docs/checkpoint_release.md), [`docs/checkpoints.md5`](docs/checkpoints.md5)):

| File | Kích thước | md5 | Nội dung |
|---|---|---|---|
| `fenet_final_cic17o.pt` | 42.058.797 byte (40,1 MiB) | `2d3d92192690e9b78b2c4c6ccfeeb26e` | FE-Net v3 — dùng cho mọi kết quả RAG / k-NN |
| `fenet_ckpt_cic17o_v3.pt` | 42.058.875 byte | `50b56f0889d6d93a93146ead4e74fb3c` | checkpoint resume của v3 (epoch 150) |
| `fenet_ckpt_cic17o_v1.pt` | 42.058.758 byte | `bca9ce41322d9acdeb8b7482c6781190` | v1 đúng bài (epoch 65, không ổn định) |
| `llmids_cic17o_100k_adapter_model.safetensors` | 3.908.392 byte (3,7 MiB) | `e1b4404fdfbae9ce83e3c7a9c7e0a06a` | LoRA LLM-IDS (100.631 luồng train) |

Đặt `fenet_final_cic17o.pt` vào `$RLFE_OUT_DIR/` để bỏ qua bước huấn luyện FE-Net (~24 h).

## Cách chạy từng bảng

Mỗi bảng/hình có một file config trong `configs/` (tham số lấy đúng từ lần chạy đã cho kết quả) và một script trong `scripts/`.
Lệnh tương đương của mọi run: `rlfe-ids run <config> --dry-run`. Chỉ chạy một phần: `--only <tên run>`; ghi đè tham số: `--set server=http://127.0.0.1:8091`.

| Bảng/Hình | Config | Script | Cần LLM | Ghi chú |
|---|---|---|---|---|
| Dữ liệu | `data_pipeline.yaml` | `reproduce_data.sh` | không | |
| Hình 6/7 (FE-Net) | `fenet.yaml` | `reproduce_fenet.sh` | không | v3 mặc định; `fenet_v1_paper`, `fenet_v2_refresh`, `fenet_l2`, `diag_bn_v1` để tham chiếu |
| Bảng 7/8 | `table7_8_rag.yaml` | `reproduce_table7_8.sh` | có | CIC17 2.000, CSE18/CICIoT23 10.000 luồng; `cic17o_k*_full` = toàn bộ test |
| Bảng 4 | `table4_distance.yaml` | `reproduce_table4.sh` | có | |
| Bảng 5 | `table5_supervised.yaml` | `reproduce_table5.sh` | LoRA cần GPU ~17 GB | baseline + LLM-IDS + giả thuyết đánh giá |
| Bảng 6 | `table6_fewshot.yaml` | `reproduce_table6.sh` | không | |
| Bảng 9 | `table9_ablation.yaml` | `reproduce_table9.sh` | có | |
| Đối chứng k-NN | `knn_full_test.yaml` | `reproduce_knn.sh` | không | toàn bộ test |
| Bổ sung: prompt strict | `prompt_strict.yaml` | `reproduce_prompt_strict.sh` | có | |
| Bổ sung: llama.cpp vs HF | `engine_check.yaml` | `reproduce_engine_check.sh` | có | |
| Thí nghiệm 500 luồng | `exp500_hypotheses.yaml` (102 run) | `reproduce_exp500.sh` | một phần | không phải protocol của bài |
| Bảng CSV | — | `build_results.sh` | không | chỉ đọc file kết quả |

Ví dụ:

```bash
bash scripts/serve_llm.sh                                   # llama-server ChatGLM3-6B q8_0, cổng 8090, 8 slot
rlfe-ids rag --ds cic17o --k 3 --n 2000                     # RLFE-IDS 3-shot trên 2.000 luồng test đầu
rlfe-ids rag --ds cic17o --k 5 --protocol subset --sel sel500 --engine knn --device cpu --tag thu_knn   # không cần LLM
rlfe-ids evaluate "runs/rag/*.jsonl" --fallback 1
bash scripts/build_results.sh                               # -> results/*.csv
```

Mọi job dài đều **resume được** (checkpoint FE-Net / LoRA, jsonl cho RAG); mã thoát 3 = hết ngân sách thời gian, 4 = thiếu RAM — chạy lại cùng lệnh để tiếp tục.

## Sai khác so với bài (tóm tắt)

- FE-Net: v3 episodic thay cho prototype cập nhật mỗi epoch (bản của bài không hội tụ).
- LLM chạy qua llama.cpp GGUF q8_0 (đã kiểm tra tương đương HF bf16 trên 300 luồng).
- RAG đo trên tiền tố 2.000 / 5.312 / 10.000 luồng của hoán vị test cố định, chưa phải toàn bộ test.
- LLM-IDS fine-tune trên 4,4% dữ liệu train (bài: toàn bộ).
- CSE-CIC-IDS2018 dùng bản improved (13 lớp); CICIoT2023 39 đặc trưng; không có CIC-DDoS2019 và dữ liệu mạng thật.
- Recall = detection recall (bài không định nghĩa); prompt không RAG có thêm danh sách nhãn.
- 8 baseline (* ở trên) tự cài lại; 1 seed.

Đầy đủ: [`docs/sai_khac_so_voi_bai.md`](docs/sai_khac_so_voi_bai.md). Kiểm tra package khớp code nghiên cứu gốc: [`docs/kiem_tra_khop_code_goc.md`](docs/kiem_tra_khop_code_goc.md).

## Cấu trúc thư mục

```
rlfe-ids-repro/
├── README.md                 # tài liệu này
├── pyproject.toml            # package `rlfe-ids`, phụ thuộc ghim phiên bản, entry point CLI `rlfe-ids`
├── environment.yml           # môi trường conda tham khảo
├── LICENSE                   # MIT
├── configs/                  # YAML cho từng bảng/hình (+ data.yaml: nguồn dữ liệu thô)
├── src/rlfe_ids/
│   ├── cli.py, config.py, paths.py, utils.py
│   ├── data/                 # prepare (CSV/parquet -> memmap), split, select (tập con phân tầng), features
│   ├── models/               # FE-Net
│   ├── training/             # huấn luyện FE-Net (v3 / v1 / v2 / l2), chẩn đoán BatchNorm
│   ├── retrieval/            # knowledge database, Mahalanobis
│   ├── llm/                  # prompt Bảng 2, phân tích câu trả lời, engine llama.cpp / HF / k-NN
│   ├── rag/                  # pipeline RLFE-IDS
│   ├── evaluation/           # chỉ số, FE-Net + k-NN
│   ├── llmids/               # LLM-IDS (LoRA)
│   ├── baselines/            # Bảng 5, Bảng 6, giả thuyết đánh giá
│   └── reporting/            # summary.json + bảng CSV tiếng Việt
├── scripts/                  # shell gọi CLI cho từng bảng, llama-server, hướng dẫn tải dữ liệu
├── results/                  # CSV kết quả tái hiện + bảng so sánh (tên cột tiếng Việt)
├── docs/                     # báo cáo, sai khác, dữ liệu, kiến trúc, checkpoint, kiểm tra khớp code gốc; figures/
└── tests/                    # pytest smoke test trên dữ liệu giả tổng hợp
```

## Giấy phép

MIT — xem [`LICENSE`](LICENSE). Dữ liệu CIC-IDS2017 / CSE-CIC-IDS2018 / CICIoT2023 và mô hình ChatGLM3-6B tuân theo giấy phép của nhà cung cấp tương ứng.
