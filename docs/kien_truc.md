# Kiến trúc mã nguồn

![FE-Net](figures/fenet_architecture.png)

## Luồng xử lý

```
CSV/parquet ──prepare──▶ X.f32 + y.npy ──split──▶ train/test/KB ──train-fenet──▶ fenet_final_cic17o.pt
                                                     │                                │
                                                     ▼                                ▼
                                    test_perm / sel500 ──▶ rag: FE-Net embedding → top-k KB (Euclid/Mahalanobis)
                                                              → prompt Bảng 2 → ChatGLM3-6B → nhãn → cập nhật KB
                                                              ▼
                                         runs/rag/*.jsonl ──summarize / evaluate-subset──▶ build-results ──▶ results/*.csv
```

## Module (`src/rlfe_ids/`)

| Module | Vai trò | Tương ứng code gốc |
|---|---|---|
| `paths.py` | thư mục từ biến môi trường `RLFE_DATA_DIR`, `RLFE_OUT_DIR`, `RLFE_MODEL_DIR`, `RLFE_RAW_DIR` | hằng `ROOT` |
| `data/prepare.py` | CSV/parquet → memmap float32 | `prep.py`, `prep_cse18o.py` |
| `data/split.py` | chuẩn hoá nhãn, chia tập, KB ban đầu, hoán vị test | `split.py` |
| `data/select.py` | tập con N luồng phân tầng | `sel500.py` |
| `data/features.py` | `to_input` (signed log1p + 128 chiều), `feat_text`, căn chỉnh tên đặc trưng | `common.py`, một phần `rag500.py` |
| `models/fenet.py` | `FENet`, `embed` | `common.py` |
| `training/fenet.py` | huấn luyện v3 episodic / v1 epoch / v2 refresh / l2 | `train_fenet.py`, `train_fenet_l2.py` |
| `training/diagnostics.py` | chẩn đoán BatchNorm / prototype | `diag_bn.py` |
| `retrieval/kb.py` | knowledge database, làm trắng Mahalanobis | `rag.py`, `rag500.py` |
| `llm/prompts.py`, `llm/parsing.py`, `llm/engines.py` | prompt Bảng 2 (+ strict / sys / norag), phân tích câu trả lời, engine llama.cpp / HF / k-NN / giả lập | `rag.py`, `rag500.py`, `eval500.py`, các bản sao trong `chk/`, `variant/` |
| `rag/pipeline.py`, `rag/defaults.py` | pipeline RAG resume được; protocol `prefix` (→ `runs/rag/`) và `subset` (→ `runs/rag500/`) | `rag.py` + `rag500.py` (gộp) |
| `evaluation/metrics.py` | chỉ số strict / fallback / fuzzy / lenient, accuracy hiệu chỉnh tự nhiên | `eval_jsonl.py`, `eval500.py` |
| `evaluation/knn.py` | FE-Net + k-NN không LLM trên toàn bộ test | `knn_eval.py` |
| `llmids/lora.py` | LLM-IDS LoRA | `lora_llmids.py` |
| `baselines/supervised.py`, `fewshot.py`, `extra.py` | Bảng 5, Bảng 6, giả thuyết đánh giá + BFS-NID v2 | `baselines_sup.py`, `baselines_fs.py`, `bl_extra.py` |
| `reporting/summarize.py`, `reporting/tables.py` | tổng hợp + bảng CSV tiếng Việt | `summarize.py`, `build_results.py`, `sumtab.py` |
| `config.py`, `cli.py` | config YAML → lệnh CLI | `repro_run.sh`, `job_*.sh`, `run_rag.sh` |

## Gộp các biến thể của code gốc thành cờ

| Biến thể gốc | Cờ/config trong repo |
|---|---|
| `chk/rag.py` (kiểm tra engine, KB tĩnh) | `rag --engine llamacpp|hf --update 0` — `configs/engine_check.yaml` |
| `variant/rag.py` (biến thể prompt) | `rag --prompt strict` — `configs/prompt_strict.yaml` |
| `rag.py --dist mahal` / `rag500.py --cov` | `--dist mahal --cov kb|train|diag` |
| `rag.py --embed bge|none`, `rag500.py --bgetext` | `--embed fenet|bge|raw|none --bgetext full|values|nonzero` |
| `rag.py --k 0` (không RAG) | `--k 0 --norag list|paper` |
| `rag500.py` (500 luồng) | `--protocol subset --sel sel500` — `configs/exp500_hypotheses.yaml` |
| `train_fenet.py` (v1/v2/v3), `train_fenet_l2.py` | `train-fenet --strategy epoch|refresh|episodic|l2` — `configs/fenet.yaml` |

## Định dạng một dòng jsonl kết quả RAG

```json
{"idx": 1234, "true": "BENIGN", "pred": "BENIGN", "out": "<câu trả lời LLM, cắt 80/300 ký tự>", "nbr": ["BENIGN", "DoS Hulk", "BENIGN"], "plen": 2710}
```
`pred = null` khi câu trả lời không chứa nhãn hợp lệ; `nbr` là nhãn của các mẫu truy hồi theo thứ tự trong prompt (gần nhất ở cuối).
