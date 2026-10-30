# Báo cáo tái hiện RLFE-IDS (Li et al., *Computer Networks* 268 (2025) 111341)

> Tài liệu này chuyển từ báo cáo tái hiện gốc (cập nhật 2026-10-27). Các lệnh đã được đổi sang CLI `rlfe-ids` của repo; số liệu mới nhất (đọc lại từ các file kết quả ngày 2026-10-30) nằm trong [`results/so_sanh_bai_vs_tai_hien.csv`](../results/so_sanh_bai_vs_tai_hien.csv). Khác biệt so với bản gốc của báo cáo: CIC17 1-shot nay có 5.312 luồng (77,82%), CICIoT2023 có 10.000 luồng cho cả 1/3/5-shot (67,14 / 63,62 / 61,81%).


**Trạng thái (2026-10-23):** đã tái hiện đủ chuỗi xử lý (dữ liệu → FE-Net → knowledge database → RAG với ChatGLM3-6B → ablation → LLM-IDS LoRA → 10 baseline). Mọi số RAG/LLM dưới đây là **TẠM THỜI**: chúng đo trên một tiền tố ngẫu nhiên của tập test (2.000 luồng đầu của một hoán vị cố định, phân phối tự nhiên), chưa phải toàn bộ tập test. Lần chạy toàn bộ tập test CIC-IDS2017 (565.576 luồng × 1/3/5-shot) dừng ở checkpoint 5.312 luồng (1-shot) và có thể tiếp tục được; ước tính mất khoảng 3 tháng trên GB10 dùng chung. Bảng chi tiết nằm trong [`results/ket_qua_chi_tiet.csv`](../results/ket_qua_chi_tiet.csv).

## 1. Kết luận chính

1. **CIC-IDS2017 3-shot/5-shot khớp bài trong khoảng ±1 điểm %:** accuracy 3-shot là 98,85% (bài 98,45%), 5-shot là 97,00% (bài 98,02%); detection recall 100% ở cả hai (bài 99,68% và 99,23%).
2. **1-shot lệch mạnh: 75,90% so với 98,56% của bài.** Nguyên nhân: 23,75% câu trả lời của ChatGLM3-6B (với prompt đúng Bảng 2) không chứa nhãn hợp lệ, ví dụ `"PSH"` (tên một đặc trưng) hay `"NEUTRAL"`. Nếu thay câu trả lời rỗng nhãn bằng nhãn của mẫu truy hồi thì accuracy là 99,55%. Kiểm tra 300 luồng cho thấy HF transformers bf16 cho kết quả tương đương llama.cpp q8_0 (77,00% so với 75,67%; trùng 292/300 dự đoán). Vậy đây là hành vi của chính mô hình, không phải lỗi lượng tử hoá.
3. **FE-Net đã tái hiện được, nhưng phải đổi chiến lược huấn luyện.** Huấn luyện đúng mô tả của bài (prototype tính lại mỗi epoch, gradient không đi qua prototype) không ổn định: test accuracy dao động 18–98% trong 65 epoch. Bản v3 tính prototype theo episode (5 mẫu/lớp mỗi batch, gradient đi qua prototype, Eq. 1/3/4 giữ nguyên) ổn định: sau 150 epoch, train accuracy 99,80% và test 99,79% (bài: đỉnh train 97,55%).
4. **FE-Net + k-NN không dùng LLM đạt 99,50–99,62% trên toàn bộ test CIC-IDS2017.** Con số này cao hơn RAG+LLM; trên dữ liệu này LLM chủ yếu thêm nhiễu.
5. **Tổng quát hoá sang dataset khác kém xa bài.** Trên 2.000 luồng đầu (số mới nhất với 5.312/10.000 luồng: xem `results/so_sanh_bai_vs_tai_hien.csv`):
   - CSE-CIC-IDS2018 (bản improved): 55,45 / 88,80 / 69,10% cho 1/3/5-shot (bài 93,68 / 93,25 / 92,42%).
   - CICIoT2023 (34 lớp): 67,40 / 63,35 / 61,55% (bài 98,59 / 98,69 / 98,81%).
   - Ngay cả FE-Net+kNN trên TOÀN BỘ test CICIoT2023 cũng chỉ đạt ≈68%: FE-Net huấn luyện trên CIC17 không tách được các biến thể DDoS/DoS của CICIoT.
6. **Ablation (Bảng 9) giữ đúng thứ tự** LLM-không-RAG < RAG+bge < RAG+FE-Net, nhưng giá trị thấp hơn bài: 1,60% (bài 26,83%), 74,70% (82,52%), 97,00% (98,02%).
7. **LLM-IDS khớp bài khi fine-tune trên 100.631 luồng:** accuracy 99,66% (bài 99,36%), detection recall 99,54% (99,67%), weighted precision 99,68% (99,53%), weighted F1 99,66% (99,60%), test trên 10.000 luồng. Với 10.652 luồng train: 98,68%.
8. **Baseline Bảng 5 (tự cài lại, test 20% đầy đủ) đều đạt 99,5–99,9% accuracy,** cao hơn số công bố. Bảng 6, 5-shot: FC-Net 93,90%, FS-IDS 95,77%, MAML 96,07%, BFS-NID 75,27%.
9. **Không tái hiện được:** dòng "Real Environment" (dữ liệu 48 h của tác giả không công bố), và CIC-DDoS2019 (chưa có dữ liệu trên NAS tại thời điểm báo cáo).

## 2. Dữ liệu

| Dataset (bản dùng) | Nguồn / vị trí | Số luồng sau bỏ NaN/inf | Đặc trưng | Lớp | Chia |
|---|---|---|---|---|---|
| CIC-IDS2017 **gốc** (MachineLearningCSV, UNB) — dữ liệu chính | `$RLFE_RAW_DIR/CICIDS2017_original_MachineLearningCSV/` | 2.827.876 (bỏ 2.867) | 78 (từ `Destination Port` tới `Idle Min`, khớp Bảng 2) | 15, tên nhãn khớp Bảng 3 | 80/20 phân tầng, seed 0; test 565.576 |
| CIC-IDS2017 improved (Distrinet) — chỉ dùng đối chiếu | `$RLFE_RAW_DIR/CICIDS2017_improved/` | 2.099.971 | 83 (bỏ id, Flow ID, IP, Src Port, Timestamp, Attempted Category) | 15 sau khi gộp `*-Attempted` → BENIGN, `Infiltration - Portscan` → Portscan | 80/20 |
| CSE-CIC-IDS2018 **improved** | `$RLFE_RAW_DIR/CSECICIDS2018_improved/` | 63.195.088 | 83 | 13 | KB 100/lớp; test = phần còn lại (63.193.849) |
| CICIoT2023 (bản CSV hiện hành, 39 đặc trưng) | `$RLFE_RAW_DIR/CIC_IOT_Dataset2023/rows.parquet` | 46.775.660 | 39 | 34 | KB 100/lớp; test 46.772.260 |
| CIC-DDoS2019 | chưa có | — | — | — | không chạy |

**Khác biệt nhãn so với Bảng 3 của bài:**
- CIC-IDS2017 gốc: 15 lớp khớp (Web Attack được chuẩn hoá thành `Web Attack - Brute Force/Sql Injection/XSS`).
- CSE-CIC-IDS2018 improved:
  - Không có `DoS attacks-SlowHTTPTest`.
  - `FTP-BruteForce` chỉ có dạng `Attempted` (gộp vào BENIGN).
  - Có `DoS Hulk`, lớp này không có trong Bảng 3.
  - `Infiltration - NMAP Portscan / Communication Victim Attacker / Dropbox Download` được gộp thành `Infiltration`.
  - Kết quả: 13 lớp, so với 14 lớp của bài.
- CICIoT2023: 34 lớp khớp Bảng 3. Bản phát hành CSV hiện tại có 39 đặc trưng (bản cũ có 46).
- Ẩn danh hoá: bỏ IP, Flow ID, Timestamp và cổng nguồn; giữ cổng đích như ví dụ ở Bảng 2.

## 3. Môi trường và cài đặt

- Máy: NVIDIA GB10 ( bộ nhớ hợp nhất ~121 GB, aarch64, CUDA 13), **dùng chung** với người khác. Trong thời gian chạy có ~58 GB bị một server sglang chiếm; RAM khả dụng thường chỉ 5–45 GB, và máy từng mất phản hồi SSH vì thiếu bộ nhớ. Bài dùng 8×A800 cho LLM-IDS và 1×A800 cho RLFE-IDS.
- Môi trường: Python 3.11, torch 2.14.1+cu130; transformers 4.40.2, peft 0.11.1, sentence-transformers 2.7.0, numpy 1.26.4 (ghim đầy đủ trong `pyproject.toml`).
- LLM: `THUDM/chatglm3-6b` (HF), phục vụ bằng llama.cpp (build CUDA bằng `scripts/setup_llm.sh`) với GGUF **q8_0** (6,6 GB) qua `llama-server` (8 slot song song, ctx 7.168/slot). Prompt gửi dưới dạng token id do tokenizer HF tạo (`build_chat_input`), nên trùng chính xác định dạng chat ChatGLM3. Giải mã greedy, tối đa 48 token. LoRA và kiểm tra engine dùng HF bf16.
- Embedding đối chứng: `BAAI/bge-large-en-v1.5`; văn bản đặc trưng (~900 token) bị cắt ở 512 token.
- Code: package `rlfe_ids` (CLI `rlfe-ids`). Chạy lại từng bảng: `scripts/reproduce_*.sh`, hoặc `rlfe-ids run configs/<bảng>.yaml`. Mọi bước resume được và có chốt RAM (chờ ≥`RLFE_START_GB` = 25 GB, tự dừng khi <`RLFE_MIN_GB` = 8 GB).

### 3.1 FE-Net
- Đầu vào: vector đặc trưng → `sign(x)·log1p(|x|)` (giả định; bài không nêu chuẩn hoá) → đệm 0/cắt về 128 chiều.
- Kiến trúc: 4×[Conv1d(k=1) + BatchNorm + ReLU] (kênh 1→16→32→64→64) → AvgPool1d(2) → 64×64 = 4.096 → FC 4.096→2.048 → ReLU → FC 2.048→1.024. Số kênh conv là giả định, chọn để khớp đúng kích thước 4.096 mà bài nêu.
- Huấn luyện: SGD lr 1e-3, batch 32, 150 epoch, trên 80% CIC-IDS2017 gốc; loss = CE trên −khoảng cách Euclid.
  - **v1 (đúng bài):** prototype là trung bình của 100 mẫu/lớp lấy ngẫu nhiên, tính lại cuối mỗi epoch. Không ổn định: test accuracy dao động 18,0–98,0% qua 65 epoch; chuẩn embedding tăng tới ~10⁴ trong khi khoảng cách nhỏ nhất giữa các prototype chỉ ~68. Đã dừng ở epoch 65; checkpoint giữ làm bằng chứng.
  - **v2:** như v1 nhưng làm mới prototype mỗi 500 bước. Vẫn hỏng: chuẩn embedding 38 → 232 → 7.586 sau 3 epoch, test 55,09 / 41,65 / 47,75%.
  - **v3 (dùng cho mọi kết quả):** kiểu Prototype Network [35]. Mỗi batch lấy thêm 5 mẫu/lớp làm support; prototype = trung bình embedding của support (Eq. 1), tính trong cùng lượt forward nên gradient đi qua prototype. Ổn định: chuẩn embedding ~5, test accuracy 99,5% từ epoch 1, cuối cùng 99,79%. Thời gian huấn luyện 23,6 h trên GPU dùng chung (bài 10 h).
- Hình 6/7: ![FE-Net](figures/fig6_7_fenet_curves.png) (đường v3, kèm đường test v1 làm đối chiếu).

### 3.2 Knowledge database và RAG
- KB ban đầu: 100 mẫu/lớp (lấy hết nếu lớp có <100 mẫu). Với CIC17, KB lấy từ phần train; với các dataset khác, lấy ngẫu nhiên từ toàn dataset và loại khỏi test. Mỗi mục KB lưu vector FE-Net 1.024 chiều, văn bản `Tên:giá_trị` và nhãn.
- **Cập nhật động:** sau mỗi batch 8 luồng, các luồng vừa được LLM gán nhãn hợp lệ được thêm vào KB với nhãn LLM (nhãn có thể sai). Vì phải chạy theo batch nên luồng thứ i chỉ thấy các dự đoán của batch trước đó.
- Truy hồi top-k theo Euclid; Mahalanobis dùng Σ ước lượng Ledoit-Wolf trên KB ban đầu, sau đó làm trắng (whitening). Trong prompt, mẫu gần nhất được đặt cuối, ngay trước câu hỏi.
- Prompt theo đúng Bảng 2: `You are the Intrusion Detection System.` + các khối `-Input:\n<text>\n-The label:\n<label>` + `There is a network data, please prdict its label:\n<text>` (giữ nguyên chữ "prdict").
- Phân tích câu trả lời: chọn tên lớp xuất hiện sớm nhất trong câu trả lời (so khớp sau khi bỏ ký tự không phải chữ/số). Không có tên lớp nào thì tính là sai (chế độ **nghiêm ngặt**). Chế độ **fallback** (chỉ để phân tích) lấy nhãn đa số của mẫu truy hồi.
- **Recall:** bài không định nghĩa. Báo cáo dùng *detection recall* — tỉ lệ luồng tấn công bị dự đoán thành một lớp tấn công bất kỳ — vì ở Bảng 7/8 recall luôn cao hơn accuracy. Macro recall và benign FPR được ghi kèm trong CSV.

## 4. Kết quả (TẠM THỜI với RAG/LLM)

### 4.1 Bảng 7/8 — RAG + FE-Net (2.000 luồng test đầu, prompt Bảng 2)

| Dataset | k | Accuracy (nghiêm ngặt) | Bài | Detection recall | Bài | Câu trả lời không có nhãn | Accuracy fallback | Benign FPR |
|---|---|---|---|---|---|---|---|---|
| CIC-IDS2017 gốc | 1 | 75,90% | 98,56% | 99,22% | 99,79% | 23,75% | 99,55% | 29,56% |
| | 3 | 98,85% | 98,45% | 100,00% | 99,68% | 0,70% | 99,55% | 0,68% |
| | 5 | 97,00% | 98,02% | 100,00% | 99,23% | 2,70% | 99,70% | 3,65% |
| CSE-CIC-IDS2018 improved | 1 | 55,45% | 93,68% | 100,00% | 98,46% | 40,85% | 96,25% | 46,76% |
| | 3 | 88,80% | 93,25% | 100,00% | 98,56% | 0,15% | 88,85% | 11,78% |
| | 5 | 69,10% | 92,42% | 100,00% | 98,12% | 0,70% | 69,70% | 32,46% |
| CICIoT2023 | 1 | 67,40% | 98,59% | 100,00% | 99,33% | 0,50% | 67,65% | 80,85% |
| | 3 | 63,35% | 98,69% | 100,00% | 99,37% | 0,10% | 63,35% | 91,49% |
| | 5 | 61,55% | 98,81% | 100,00% | 99,11% | 0,30% | 61,75% | 97,87% |
| CIC-DDoS2019 | 1/3/5 | chưa có dữ liệu | 99,00/98,81/98,87% | — | 99,01/99,88/98,68% | | | |
| Real Environment | 1/3/5 | không tái hiện được | 98,25/98,34/98,58% | — | 98,23/98,45/98,76% | | | |

**CSE-CIC-IDS2018 mở rộng tới 10.000 luồng** (nghiêm ngặt | fallback; benign FPR): 1-shot 62,45% | 95,02% (FPR 39,55%; 32,58% câu trả lời không có nhãn); 3-shot 88,83% | 88,88% (11,78%); 5-shot 68,86% | 69,41% (32,80%). Detection recall 100% cả ba; bài 93,68 / 93,25 / 92,42%. Các giá trị này nhất quán với số trên 2.000 luồng.

Đối chứng không LLM — FE-Net + bỏ phiếu k-NN, KB tĩnh 100/lớp, **toàn bộ** test:
- CIC17: k=1 99,50%, k=3 99,60%, k=5 99,62% (detection recall 99,94–99,95%).
- CSE18: 96,12 / 92,35 / 90,53% (benign FPR 4,08 / 8,02 / 9,94%).
- CICIoT23: 67,92 / 68,44 / 68,54% (benign FPR 73,19 / 52,35 / 51,69%).

Nguyên nhân chênh lệch:
- *1-shot (CIC17, CSE18):* LLM thường bỏ qua nhãn của mẫu duy nhất và trả nhãn bịa. Khi có ≥3 mẫu, nó chủ yếu chép nhãn (tỉ lệ không có nhãn giảm còn 0,15–2,7%).
- *CSE18:* benign bị gán `Infiltration` (426/2.000 ở 5-shot), `DoS Hulk`, `DDoS-HOIC`. Lớp Infiltration trong bản improved chủ yếu là luồng NMAP/nạn nhân, rất giống benign. Cập nhật KB động còn khuếch đại lỗi: nhãn sai được thêm vào KB rồi tiếp tục được truy hồi. Bằng chứng: kNN tĩnh đạt 96,12%, trong khi RAG với KB động chỉ đạt 55–89%.
- *CICIoT2023:* FE-Net học trên CIC17 không phân biệt được DDoS và DoS cùng giao thức (DDoS-TCP→DoS-TCP 171 lần, DDoS-UDP→DoS-UDP 139, SynonymousIP→SYN 151), cũng không tách được Mirai-greeth và Mirai-greip. Benign chỉ có 47/2.000 luồng nhưng hầu hết bị gán thành tấn công.
- *Khác về dữ liệu:* bài dùng bản gốc của CSE18 (có thể có cách gộp/chọn mẫu khác, không được mô tả); ở đây dùng bản improved.
- *Dynamic KB trên tiền tố 2.000 luồng:* mật độ KB thấp hơn so với khi chạy toàn bộ test, nên số trên toàn test có thể khác.

Ma trận nhầm lẫn (Hình 8–10): [CIC17](figures/fig8_confusion_cic17.png), [CSE18](figures/fig9_confusion_cse18.png), [CICIoT23](figures/fig10_confusion_ciot23.png). Hình 10 của bài là CIC-DDoS2019; ở đây thay bằng CICIoT2023 vì chưa có dữ liệu DDoS2019.

### 4.2 Bảng 4 — Euclid và Mahalanobis (5-shot, CIC17, 2.000 luồng)
- Euclid: 97,00% / recall 100% (bài 98,02 / 99,23).
- Mahalanobis: 85,10% / 96,87% (bài 93,32 / 87,13).
- Thứ tự Euclid > Mahalanobis về accuracy được tái hiện.

### 4.3 Bảng 9 — Ablation (CIC17 gốc, 2.000 luồng)
- **LLM không RAG: 1,60%** (bài 26,83%). Prompt có thêm danh sách nhãn hợp lệ để phân tích được câu trả lời; dù vậy, ChatGLM3 gần như luôn trả `DoS GoldenEye`.
- **RAG + bge-large-en-v1.5 (5-shot): 74,70%** (fallback 75,45%; bài 82,52%).
- **RAG + FE-Net (5-shot): 97,00%** (bài 98,02%).

### 4.4 Phân tích bổ sung: biến thể prompt
Thêm câu `Answer with one label from the samples only.` vào cuối prompt Bảng 2 (2.000 luồng):
- 1-shot: 49,80% (fallback 99,45%).
- 3-shot: 97,60% (fallback 99,80%).
- 5-shot: 69,85% (fallback 99,65%).

Biến thể **tệ hơn** prompt gốc: mô hình bịa nhãn như `PACKET_LOSS_DETECTED`, `COMMUNICATION`, `PSH`. Lần chạy toàn bộ test vẫn dùng prompt Bảng 2 theo giao thức của bài.

### 4.5 Bảng 5 — LLM-IDS và baseline (CIC17 gốc)

| Mô hình | Accuracy | Bài | Weighted recall | Weighted precision | Weighted F1 | Ghi chú |
|---|---|---|---|---|---|---|
| SVM (LinearSVC) | 99,49% | 98,18% | 99,49% | 99,38% | 99,42% | test 565.576 luồng |
| RF (100 cây) | 99,86% | 96,76% | 99,86% | 99,86% | 99,86% | |
| DST-IDS* | 99,79% | 99,38% | 99,79% | 99,77% | 99,77% | thay nhánh gói tin bằng 1D-CNN trên đặc trưng luồng |
| SICNN* | 99,50% | 98,63% | 99,50% | 99,56% | 99,51% | |
| CL-SKD* | 99,76% | 99,33% | 99,76% | 99,74% | 99,74% | |
| BT-TPF* | 99,64% | 99,60% | 99,64% | 99,62% | 99,62% | học sinh 2.607 tham số (bài 788) |
| LLM-IDS (LoRA r=8, 10.652 luồng train) | 98,68% | 99,36% | 98,68% (detection recall 98,35%; bài recall 99,67%) | 98,79% (bài 99,53%) | 98,70% (bài 99,60%) | test 10.000 luồng ngẫu nhiên |
| **LLM-IDS** (LoRA r=8, **100.631** luồng train, 6.289 bước, 1 epoch) | **99,66%** | 99,36% | 99,66% (detection recall 99,54%) | 99,68% | 99,66% | cùng 10.000 luồng test; macro F1 85,13% |

\* tự cài lại theo mô tả bài gốc (không có code công khai), 1 seed. Recall/precision/F1 là weighted; macro nằm trong CSV.

Chênh lệch và nguyên nhân:
- Baseline cao hơn bài vì đánh giá trên phân phối tự nhiên (~80% benign); bài không nêu giao thức đánh giá của chúng.
- LLM-IDS chỉ fine-tune trên ~0,5% dữ liệu train (bài dùng toàn bộ 80%; bài tốn 60 h trên 8×A800).
- Khi tăng từ 10k lên 100k luồng train, accuracy tăng từ 98,68% lên 99,66% và khớp bài. Khoảng chênh của bản 10k chủ yếu do thiếu dữ liệu fine-tune.

### 4.6 Bảng 6 — Few-shot 5-shot (CIC17 gốc, toàn bộ 20% test, 5 lần rút support từ tập train)
- FC-Net*: 93,90 ± 0,46% (bài 94,13).
- FS-IDS*: 95,77 ± 0,41% (bài 97,51).
- MAML* (first-order): 96,07 ± 0,31% (bài 92,19).
- BFS-NID*: 75,27 ± 5,41% (bài 93,17). Cài đặt đơn giản hoá: phiên cơ sở dùng 8 lớp lớn, nhánh mới tinh chỉnh trên 5-shot, hợp nhất đặc trưng và phân loại NCM.
- RLFE-IDS 5-shot: 97,00% (2.000 luồng, bài 98,02%).

Giao thức few-shot của bài không được mô tả; ở đây phân loại 15-way bằng support 5 mẫu/lớp.

### 4.7 Bảng 10 — Chi phí
- **LLM-IDS (100k):** huấn luyện 36,8 h, kiểm thử 3,5 h cho 10.000 luồng (1,27 s/luồng, ngoại suy ≈200 h cho toàn test), GPU đỉnh 17.197 MB.
- **LLM-IDS (10k):** huấn luyện 5,2 h (10.652 luồng, 1 epoch; bài 60 h trên toàn bộ 80%). Kiểm thử ≈4,6 h cho 10.000 luồng (≈1,65 s/luồng), ngoại suy ≈260 h cho toàn test (bài 16 h). Bộ nhớ GPU đỉnh 17.216 MB (bài 322.918 MB trên 8 GPU).
- **RLFE-IDS:** huấn luyện FE-Net 23,6 h (bài 10 h). Kiểm thử 1-shot 1,73 s/luồng, ngoại suy 272 h cho 565.576 luồng (bài 6 h). Bộ nhớ GPU ≈7.950 MB cho llama-server q8_0 (HF bf16: đỉnh 15.326 MB; bài 14.962 MB).
- Thời gian dài hơn bài chủ yếu vì GPU dùng chung (người khác chiếm 90–96% GPU) và vì prompt dài (~900 token/luồng; 5-shot ~5.300 token).

## 5. Sai khác so với bài và các giả định

1. FE-Net dùng huấn luyện v3 (prototype theo episode) thay cho prototype cập nhật mỗi epoch. Phiên bản đúng bài (v1/v2) không hội tụ; log và checkpoint được giữ làm bằng chứng.
2. LLM chạy qua llama.cpp q8_0 thay vì bf16. Đã kiểm tra tương đương với HF bf16 trên 300 luồng (trùng 292/300 dự đoán).
3. **RAG báo trên 2.000 luồng test đầu (hoán vị cố định) cho mọi thiết lập**, chưa phải toàn bộ test. Trạng thái (2026-10-23 00:10 UTC): CSE18 đã đủ 10.000 luồng cho cả 1/3/5-shot; CICIoT23 đang ở 2.128/10.000 (k1); CIC17 toàn bộ (565.576 × 3) chưa bắt đầu. Ước tính: ~1,5 ngày để CICIoT23 đạt 10k, rồi ~85 ngày GPU cho toàn bộ CIC17.
4. **LLM-IDS: train 100.631/2.262.300 luồng (4,4%; thêm bản 10.652)**, test 10.000/565.576 luồng ngẫu nhiên.
5. CSE-CIC-IDS2018 dùng bản improved (13 lớp) thay cho bản gốc (14 lớp). CICIoT2023 có 39 đặc trưng. **CIC-DDoS2019 chưa có.**
6. Không tái hiện thí nghiệm mạng thật (dữ liệu riêng của tác giả).
7. Các giả định: chuẩn hoá `signed log1p`; số kênh Conv; recall = detection recall; định dạng số `{:g}`; KB cập nhật theo batch 8; prompt no-RAG có thêm danh sách nhãn; bge cắt ở 512 token.
8. Baseline DST-IDS, SICNN, CL-SKD, BT-TPF, FC-Net, FS-IDS, MAML, BFS-NID được tự cài lại theo mô tả (không tìm thấy code công khai), 1 seed, cấu hình rút gọn (DST-IDS không có nhánh gói tin; BT-TPF không có cơ chế BERT-of-Theseus).
9. Mỗi thiết lập chỉ chạy 1 seed; chưa có std, trừ Bảng 6 có 5 lần rút support.

## 6. Tệp
- [`results/ket_qua_chi_tiet.csv`](../results/ket_qua_chi_tiet.csv) — bảng 6 cột tiếng Việt (công bố / tái hiện / chênh lệch / ghi chú) cho mọi bảng/hình.
- [`results/so_sanh_bai_vs_tai_hien.csv`](../results/so_sanh_bai_vs_tai_hien.csv) — bảng so sánh chính (số mới nhất, kèm số luồng đánh giá).
- [`results/thi_nghiem_500_luong.csv`](../results/thi_nghiem_500_luong.csv), [`results/recall_tung_lop_500_luong.csv`](../results/recall_tung_lop_500_luong.csv) — thí nghiệm 500 luồng.
- `docs/figures/` — Hình 6/7, ma trận nhầm lẫn Hình 8–10, sơ đồ FE-Net.
- Kết quả thô (không đưa vào git) trong `$RLFE_OUT_DIR`: `rag/*.jsonl` (dự đoán từng luồng), `rag500/*.jsonl`, `baselines/*.json`, `knn/*.json`, `llmids_*`, log FE-Net. Tổng hợp: `bash scripts/build_results.sh`.

## 7. Tiếp tục và cập nhật kết quả
Pipeline RAG chạy nối tiếp và resume được: mỗi luồng ghi một dòng jsonl; KB động được dựng lại từ jsonl khi chạy tiếp.
- Chạy tiếp toàn bộ test CIC17 (k=1→3→5, prompt Bảng 2): `bash scripts/reproduce_table7_8.sh cic17o_k1_full cic17o_k3_full cic17o_k5_full`.
- Kiểm tra tiến độ: `wc -l $RLFE_OUT_DIR/rag/*_fenet_euclid_u1.jsonl; free -g`.
- Cập nhật số: `bash scripts/build_results.sh` (chỉ đọc jsonl/json, tự thêm dòng ≥10.000 luồng và toàn bộ test khi có).
- Lưu ý vận hành: trên máy dùng chung, script chờ RAM ≥25 GB trước khi khởi động và tự dừng khi <8 GB. Sau khi huỷ job cần kiểm tra `ps` vì có thể còn tiến trình `llama-server` mồ côi.


## 8. Lần cố gắng khớp bài (tháng 10/2026)

**Quy mô (lựa chọn của nhóm tái hiện để chạy nhanh, không phải giao thức của bài):** mỗi thí nghiệm RAG/LLM chạy trên **cùng một tập 500 luồng test** cho mỗi dataset. Tập này lấy mẫu phân tầng: mỗi lớp có trong test nhận min(10, số luồng có); phần còn lại chia theo tỉ lệ tự nhiên; seed 0. Lớp có toàn bộ mẫu nằm trong KB ban đầu thì không còn trong test (CSE18 improved: `Web Attack - SQL`; CSE18 gốc: `SQL Injection`). Vì tập 500 luồng nhiều lớp hiếm hơn phân phối tự nhiên, bảng báo ba số: accuracy trên 500 luồng, **accuracy hiệu chỉnh theo phân phối tự nhiên** (Σ_c w_c·recall_c, với w_c là tỉ lệ của lớp trong test) và macro recall. Recall từng lớp nằm trong `per_class_RLFE_500.csv` và sheet "Recall từng lớp" của xlsx. **Mọi số dưới đây là tạm thời**, vì mỗi số chỉ dựa trên 500 luồng, 1 seed; sai số chuẩn của accuracy khoảng ±1–2 điểm %.

**Job RAG toàn bộ test CIC-IDS2017:** lúc bắt đầu phiên không còn tiến trình nào chạy. Job đã dừng 2026-10-23 20:41 khi máy hết RAM, ở mức 5.312/565.576 luồng (k=1). Checkpoint vẫn giữ nguyên. Chạy tiếp bằng `bash scripts/reproduce_table7_8.sh cic17o_k1_full ...` (resume từ jsonl, dựng lại KB động; nên chạy khi `free -g` cho ≥25 GB khả dụng).

Code (trong repo): `rlfe-ids select` chọn 500 luồng; `rlfe-ids rag --protocol subset` với các công tắc giả thuyết `--prompt sys`, `--grammar all`, `--update 2`, `--kbn`, `--align`, `--norm`, `--labelmap g8`, `--cov`, `--bgetext`, `--norag`, `--engine knn`; `rlfe-ids evaluate-subset` đánh giá; `rlfe-ids prepare --ds cse18o` tiền xử lý CSE18 bản gốc; `rlfe-ids train-fenet --strategy l2`; `rlfe-ids baseline-extra`. Toàn bộ 102 cấu hình (tham số lấy đúng từ `done.json` của từng lần chạy) nằm trong `configs/exp500_hypotheses.yaml`; chạy lại bằng `bash scripts/reproduce_exp500.sh`. Kết quả thô nằm ở `$RLFE_OUT_DIR/rag500/`.

### 8.1 RAG 1-shot CIC-IDS2017 và 5-shot CSE18: prompt, chat template, giải mã, phân tích câu trả lời

| Biến thể (CIC-IDS2017 gốc) | Accuracy 500 | Hiệu chỉnh tự nhiên | Macro recall | Không có nhãn | Trung thành Bảng 2? |
|---|---|---|---|---|---|
| 1-shot, prompt Bảng 2 (mốc) | 73.40% | 70.18% | 79.63% | 24.80% | có |
| 1-shot, câu vai trò vào system message (chat template HF) | 72.40% | 69.54% | 77.61% | 26.00% | gần |
| 1-shot, grammar GBNF ép đầu ra ∈ nhãn KB | 48.60% | 43.94% | 59.70% | 0.00% | không |
| 1-shot, khớp mờ / từ đồng nghĩa benign (phân tích lại cùng câu trả lời) | 73.40% (không đổi) | | | | có |
| 1-shot, nhãn dự phòng = nhãn mẫu truy hồi | 97.20% | | | 0% | không (thay câu trả lời LLM) |
| 3-shot, Bảng 2 | 97.20% | 99.37% | 91.58% | 0.40% | có |
| 5-shot, Bảng 2 | 95.40% | 97.57% | 89.90% | 1.80% | có |
| 5-shot, grammar | 86.60% | 86.20% | 88.76% | 0% | không |

Bài báo cáo 98,56 / 98,45 / 98,02%.

Lần chạy trước đã dùng sẵn giải mã greedy (nhiệt độ 0) và `build_chat_input` của ChatGLM3, nên hai giả thuyết đó đã có sẵn trong mốc. Kết quả của các giả thuyết còn lại:
- **Đưa câu vai trò vào system message:** không thay đổi gì.
- **Khớp mờ tên nhãn:** không thêm được câu nào. Câu trả lời không có nhãn thực sự là nhãn bịa, ví dụ `"URGENT"`, `"PSH"`.
- **Giới hạn token:** cắt câu trả lời còn 16/32 ký tự chỉ làm giảm accuracy. Với giải mã greedy, câu trả lời ngắn hơn là tiền tố của câu trả lời dài.
- **Grammar ép đầu ra về tập nhãn:** tệ hơn hẳn (benign FPR 67.87%). Khi bị ép chọn, token đầu tiên của mô hình thường rơi vào một nhãn tấn công.

**Kết luận:** khoảng cách 1-shot **không đóng được** bằng biến thể nào trung thành với Bảng 2. Chỉ có cách thay câu trả lời rỗng nhãn bằng nhãn của mẫu truy hồi là đạt mức của bài (97.20%); đây là **GIẢ THUYẾT GIẢI THÍCH** (bài có thể đã hậu xử lý theo cách tương tự), không phải tái hiện trung thực. 3-/5-shot vẫn khớp bài trong khoảng ~1–3 điểm %.

### 8.2 Tổng quát hoá: CSE-CIC-IDS2018 và CICIoT2023

**CSE-CIC-IDS2018 improved** (13 lớp; bài 93,68 / 93,25 / 92,42%):

| Giả thuyết | 1-shot | 5-shot | Ghi chú |
|---|---|---|---|
| Mốc (KB 100/lớp, cập nhật bằng nhãn LLM) | 58.00% | 76.40% (3-shot 85.20%) | 1-shot: 38.20% câu trả lời không có nhãn |
| (b) KB động cập nhật bằng NHÃN THẬT | 58.60% | 90.40% | rò rỉ nhãn (giả thuyết giải thích) |
| (c) KB 1.000 mẫu/lớp từ chính dataset | 69.20% (dự phòng 98.60%) | **94.60%** | lệch bài (bài: 100/lớp) |
| (d) Sắp đặc trưng theo thứ tự CIC17 trước FE-Net | — | 77.00% | kNN: 89,2 → 97,2%, nhưng LLM không cải thiện |
| (d') Chuẩn hoá đặc trưng fit trên dataset đích | — | kNN 87.20% | tệ hơn mốc kNN 89.20% |
| Grammar | 37.00% | 67.40% | tệ hơn |
| KB 1.000 + nhãn thật + grammar | — | 94.60% | |

**CSE-CIC-IDS2018 GỐC** (a; tải từ S3 công khai, xem `scripts/download_data.md`; 16.137.183 luồng, 15 lớp, 78 đặc trưng):

| Biến thể | Kết quả |
|---|---|
| 1-shot | 56.00% |
| 5-shot | 59.80% |
| 5-shot, nhãn thật | 70.60% |
| 5-shot, KB 1.000/lớp | 66.80% |
| kNN không LLM | 64–84% |

Bản gốc **khó hơn** bản improved. Benign recall chỉ ~60% và `Infilteration` / `FTP-BruteForce` chỉ ~40–64%. Lỗi nhãn của bản gốc đã được ghi nhận: nhiều luồng mang nhãn tấn công nhưng giống hệt benign, và đây là lý do Distrinet làm lại bản improved. Vậy giả thuyết (a) **không giải thích** được khoảng cách; nó còn làm khoảng cách rộng thêm.

**CICIoT2023** (34 lớp; bài 98,59 / 98,81%):

| Biến thể | Accuracy 500 | Ghi chú |
|---|---|---|
| 1-shot, mốc | 53.60% | |
| 5-shot, mốc | 51.80% | |
| (e) 8 nhóm | 67.40% | |
| (c) KB 1.000 | 58.60% | |
| (b) nhãn thật | 52.80% | |
| (d) chuẩn hoá theo dataset đích (kNN) | 56.60% | |
| kNN không LLM, KB 5.000/lớp | 65.00% | |
| kNN trên đặc trưng z-score không qua FE-Net, KB 5.000/lớp | 66.40% | → FE-Net không phải điểm nghẽn duy nhất |

Với 39 đặc trưng của bản CSV hiện hành, các biến thể DDoS/DoS cùng giao thức không tách được bằng truy hồi vài mẫu. **Không giả thuyết nào đóng được khoảng cách 31–47 điểm.** Lưu ý: tập 500 luồng chỉ có 14 luồng benign, nên benign FPR ở CICIoT rất nhiễu.

**Kết luận mục 2:**
- Chỉ (c) KB lớn hơn (1.000/lớp) đưa CSE18 5-shot lên ngang bài (94.60% so với 92,42%). Thay đổi này lệch mô tả của bài.
- (b) nhãn thật giúp một phần (90.40%). Đây có thể là cách bài thực sự cập nhật KB, vì câu "stores its information, feature vector, and label" không nói rõ nhãn nào; vẫn là giả thuyết.
- (a), (d), (e) không đóng được khoảng cách.

### 8.3 Mahalanobis, ablation không RAG, bge (CIC-IDS2017 gốc, 5-shot)

**Bảng 4 (bài: Euclid 98,02% / recall 99,23%; Mahalanobis 93,32% / 87,13%):** Euclid đạt 95.40% / 98.97%.

| Cách ước lượng Σ | Accuracy | Detection recall |
|---|---|---|
| Ledoit-Wolf trên KB ban đầu (như lần trước) | 77.60% | 97.44% |
| **Ledoit-Wolf trên 20.000 embedding train** | **88.60%** | **84.62%** |
| Σ đường chéo | 95.40% | 98.97% |

Với Σ ước lượng trên embedding train, cả mẫu hình và độ lớn đều giống bài: accuracy thấp hơn Euclid khoảng 7 điểm (bài: 4,7 điểm), và recall thấp hơn accuracy (bài 87,13 < 93,32). Đây là giả thuyết hợp lý về cách bài ước lượng Σ (bài không nói), và nó **đóng phần lớn khoảng cách** của dòng Mahalanobis.

**Bảng 9 — không RAG (bài 26,83%):**

| Prompt | Accuracy | Ghi chú |
|---|---|---|
| Đúng như bài (vai trò + câu hỏi) | 0.00% | 96.40% câu trả lời không có nhãn; mô hình mô tả dữ liệu hoặc trả `"Attack"` |
| Có danh sách nhãn | 2.60% | |
| Grammar | 1.40% | |
| Từ đồng nghĩa benign (lenient) | 0% | |

ChatGLM3 không bao giờ trả `benign/normal`. **Không đóng được.** Con số 26,83% của bài có thể đến từ một cách chấm khác, chẳng hạn binary, hoặc từ một tập test khác.

**Bảng 9 — RAG + bge (bài 82,52%):**
- Văn bản đầy đủ (cắt 512 token): 76.00%.
- **Văn bản chỉ gồm đặc trưng khác 0: 77.40%.**

Khoảng cách thu hẹp từ ~8 xuống ~5 điểm nhưng chưa đóng. Thứ tự ablation (không RAG < bge < FE-Net) vẫn giữ nguyên.

### 8.4 Bảng 5 và Bảng 6

**Bảng 5 — giả thuyết metric macro: BỊ BÁC.** Macro recall trên test đầy đủ thấp hơn bài nhiều:
- SVM: 58,12%.
- RF: 85,71%.

**Bảng 5 — giả thuyết bài đánh giá trên tập test cân bằng (≤1.000 luồng/lớp), cùng mô hình:**

| Mô hình | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|
| RF (tái hiện) | **97,26%** | 97,26% | 97,28% | 97,17% |
| RF (bài) | 96,76% | 97,62% | 97,96% | 97,78% |
| SVM (tái hiện) | 88,64% | | | |
| SVM (bài) | 98,18% | | | |

Với RF, khoảng cách còn **≤0,8 điểm cho cả 4 chỉ số**. Với SVM thì không khớp. Kết luận: giả thuyết khớp với RF nhưng không giải thích được SVM, nên bài có thể dùng giao thức hoặc cài đặt khác nhau cho từng baseline. RF với max_depth=10 không khớp (88,5% trên tập cân bằng). Với DST-IDS/SICNN/CL-SKD/BT-TPF: BT-TPF gốc báo ">99%" trên CIC-IDS2017, phù hợp với khả năng bài **trích số từ bài gốc** thay vì chạy lại. Đây là kiểm tra tài liệu, không phải thí nghiệm.

**Bảng 6 — BFS-NID v2** (bài 93,17%), cài lại theo mô tả trong tóm tắt (abstract) của Du et al., IEEE Trans. Network and Service Management 21 (2024) 2389–2401 — không có full-text/code gốc, nên chỉ bám được ở mức kiến trúc: ViT tự giám sát (SimCLR) đóng băng, nhánh tái chiếu cho phiên cơ sở và phiên mới, hợp nhất nhánh, phân loại NCM.
- Protocol 5-shot cho cả 15 lớp: 67,05 ± 2,84%.
- Protocol FSCIL (lớp cơ sở dùng toàn bộ dữ liệu train): 73,07 ± 2,14%.

Cả hai thấp hơn bản cũ (75,27%). **Không đóng được.** Không có code gốc, và dòng 93,17% của bài nhiều khả năng cũng được trích lại.

### 8.5 FE-Net: huấn luyện đúng bài với một bước ổn định hoá tối thiểu

Thiết lập: prototype 100 mẫu/lớp tính lại mỗi epoch, không gradient qua prototype, SGD lr 1e-3, batch 32. Bước thêm duy nhất là chuẩn hoá L2 embedding và prototype (×10).

Kết quả: train accuracy 90–98,6%, nhưng test accuracy (nearest prototype, 50.000 luồng) **vẫn dao động**: 87,0 → 96,6% (epoch 5) → **19,5%** (epoch 6) → 97,3% (epoch 7) → 19,6% (epoch 11) → 50,3% (epoch 12).

Đã dừng ở epoch 12/150 (~1,6 h), vì hai lý do: RAM khả dụng của máy dùng chung giảm còn ~10 GB, và mẫu hình bất ổn đã rõ. **Không dùng hết ngân sách 10 h.** Kết luận: chuẩn hoá L2 không ổn định hoá được cách huấn luyện của bài. Nguyên nhân khả dĩ: chênh lệch BatchNorm giữa chế độ train (batch 32) và eval (dùng để tính prototype). Các kết quả RAG tiếp tục dùng FE-Net v3.

### 8.6 CIC-DDoS2019
Chưa có dữ liệu CIC-DDoS2019, nên **chưa chạy**. Cần tải dữ liệu từ UNB (cần đăng ký).

### 8.7 Tóm tắt khoảng cách

| Phần | Kết quả |
|---|---|
| CIC17 1-shot | không đóng (trung thực); chỉ đóng bằng nhãn dự phòng (giả thuyết giải thích) |
| CIC17 3/5-shot | khớp như trước |
| CSE18 5-shot | đóng được, nhưng chỉ khi lệch bài (KB 1.000/lớp); nhãn thật đóng một phần |
| CSE18 1-shot | không đóng (strict); fallback đạt 96–98,6% |
| CSE18 gốc | không giúp |
| CICIoT2023 | không đóng |
| Mahalanobis | gần như đóng với Σ trên embedding train |
| Không RAG | không đóng |
| bge | thu hẹp (77,4%) |
| Bảng 5 | RF khớp với giả thuyết test cân bằng; SVM không; macro bị bác |
| BFS-NID | không đóng |
| FE-Net đúng bài | vẫn không ổn định |
| CIC-DDoS2019 | chưa có dữ liệu |
