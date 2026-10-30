# Kiểm tra package khớp với code gốc (smoke test, 2026-10-30)

Mục tiêu: chứng minh CLI `rlfe-ids` chạy end-to-end và cho **cùng con số** với code nghiên cứu gốc trên cùng input nhỏ —
không chạy lại thí nghiệm đầy đủ. Code gốc được chạy nguyên trạng (không sửa) với thư mục gốc trỏ sang một thư mục tạm;
dữ liệu thật chỉ đọc. Tất cả chạy trên CPU, ≤4 luồng.

| Hạng mục | Input | Code gốc | Package | Kết quả |
|---|---|---|---|---|
| Truy hồi + bỏ phiếu k-NN (rag500, engine knn), cic17o k=1 | 500 luồng sel500 thật, FE-Net v3 | kết quả đã lưu: acc 97,20% | 97,20% | trùng 500/500 `pred`, 500/500 `nbr` |
| như trên, cic17o k=5 | 500 luồng | 98,00% | 98,00% | trùng 500/500 |
| như trên, cic17o k=5, `--update 2` | 500 luồng | 98,00% | 98,00% | trùng 500/500 |
| như trên, cse18 k=5, `--align 1` (căn chỉnh đặc trưng) | 500 luồng | 97,20% | 97,20% | trùng 500/500 |
| như trên, ciot23 k=1, `--labelmap g8` | 500 luồng | 71,00% | 71,00% | trùng 500/500 |
| chạy trực tiếp `rag500.py` gốc vs package, cic17o k=3 | 500 luồng | 97,80% | 97,80% | trùng 500/500 |
| `summarize` (toàn bộ jsonl/json kết quả thật) | 8.746 khoá | — | — | 8.582/8.582 giá trị số giống hệt |
| `evaluate-subset` vs `eval500.py` (102 file rag500) | 8.739 khoá | — | — | 7.014/7.014 giá trị số giống hệt |
| `split` (chia tập) | 2.468 luồng CIC17 thật (≤200/lớp, 15 lớp) | | | md5 trùng cho `y_mapped`, `idx_train`, `idx_test`, `idx_kbpool`, `test_perm`; `split_meta.json` trùng |
| `select` (sel200, Q=5) | như trên | | | md5 trùng |
| FE-Net v3 episodic, 2 epoch | như trên | loss 1,442819, train acc 62,16%, test acc 66,80% | giống hệt | chênh trọng số tối đa 0,0 |
| FE-Net v1 (đúng bài), 1 epoch | như trên | loss 2,689556, test acc 47,37% | giống hệt | chênh trọng số tối đa 0,0 |
| RAG knn với KB mở rộng `--kbn 150` | sel200 | 91,50% | 91,50% | trùng 200/200 |
| Baseline RF | như trên | acc 93,72%, F1w 93,65% | giống hệt | |
| Baseline LinearSVC | như trên | acc 89,07% | giống hệt | |
| Baseline FC-Net few-shot (30 episode) | như trên | 5 lần rút: 8,10% | giống hệt | |

Ghi chú:
- `--dist mahal --cov train` cần ≥20.000 luồng trong pool train; trên bộ 2.468 luồng **cả code gốc và package** đều báo lỗi giống nhau (`Cannot take a larger sample than population`), nên không so được trên input nhỏ.
- Không chạy smoke với LLM thật (không có `llama-server` đang chạy; không khởi động server mới trên máy dùng chung). Phần sinh/phân tích câu trả lời LLM được kiểm tra trong `tests/` bằng engine giả (`MockEngine`), và gián tiếp qua `summarize`/`evaluate-subset` trên toàn bộ câu trả lời LLM đã lưu.
- LoRA LLM-IDS và bước `prepare` trên dữ liệu thật không chạy lại (nặng / đọc NAS); `prepare` được kiểm tra trên CSV giả trong `tests/test_prepare.py`.

Kết quả thô: [`results/smoke_so_sanh_code_goc.json`](../results/smoke_so_sanh_code_goc.json).
