# Sai khác so với bài báo và các giả định

Bài: Li et al., "RLFE-IDS: A framework of Intrusion Detection System based on Retrieval Augmented Generation and Large Language Model", *Computer Networks* 268 (2025) 111341.

## 1. Sai khác có chủ đích (bài không đủ chi tiết hoặc cách của bài không chạy được)

| Hạng mục | Bài báo | Tái hiện | Lý do / ảnh hưởng |
|---|---|---|---|
| Huấn luyện FE-Net | Prototype = trung bình 100 mẫu/lớp, cập nhật sau mỗi epoch, không có gradient qua prototype | **v3 episodic**: mỗi batch lấy 5 mẫu/lớp làm support, prototype tính trong cùng lượt forward (gradient đi qua prototype); Eq. 1/3/4 giữ nguyên | Bản đúng bài (v1) không ổn định: test accuracy dao động 18,0–98,0% qua 65 epoch; v2 (làm mới mỗi 500 bước) và v1 + chuẩn hoá L2 cũng dao động. Nguyên nhân chính: prototype tính một lần mỗi epoch ở chế độ eval nên lệch với embedding lúc huấn luyện (BatchNorm theo batch 32), và chuẩn embedding tăng không kiểm soát. v3 ổn định từ epoch 1 (test 99,79% sau 150 epoch). v1/v2/l2 giữ lại qua `--strategy epoch/refresh/l2` |
| Tiền xử lý đầu vào FE-Net | không nêu | `sign(x)·log1p(|x|)`, đệm 0/cắt về 128 chiều | giả định |
| Số kênh Conv | không nêu | 1→16→32→64→64, AvgPool1d(2) → 4.096 | chọn để khớp kích thước 4.096 của bài |
| Engine LLM | ChatGLM3-6B (HF) | llama.cpp GGUF q8_0 qua `llama-server`, prompt là token id do tokenizer HF tạo | nhanh hơn trên GPU dùng chung; kiểm tra 300 luồng: HF bf16 77,00% vs q8_0 75,67%, trùng 292/300 dự đoán |
| Cập nhật KB động | sau mỗi luồng | sau mỗi batch 8 luồng (luồng thứ i chỉ thấy dự đoán của các batch trước) | cần chạy song song 8 yêu cầu |
| Phân tích câu trả lời | không nêu | tên lớp xuất hiện sớm nhất; không có tên lớp → SAI (**strict**). Cột **fallback** (nhãn đa số của mẫu truy hồi) chỉ để phân tích | ở 1-shot ~22–25% câu trả lời của ChatGLM3 không chứa nhãn hợp lệ ("PSH", "NEUTRAL"...) → strict thấp, fallback ~99,5% |
| Định nghĩa Recall (Bảng 8) | không định nghĩa | *detection recall*: tỉ lệ luồng tấn công được dự đoán thành một lớp tấn công bất kỳ | ở Bảng 7/8 recall luôn > accuracy nên khả năng cao là recall nhị phân |
| Prompt không RAG (Bảng 9) | vai trò + câu hỏi | có thêm danh sách nhãn hợp lệ (`--norag list`) | để phân tích được câu trả lời; bản đúng bài (`--norag paper`) cho 0,00% trên 500 luồng |
| bge-large-en-v1.5 | không nêu cách cắt | văn bản đặc trưng (~900 token) bị cắt ở 512 token | giới hạn của mô hình |
| Mahalanobis | không nêu cách ước lượng Σ | Ledoit-Wolf trên KB ban đầu (số chính); thí nghiệm 500 luồng thêm Σ trên 20.000 embedding train và Σ đường chéo | Σ trên embedding train cho 88,60% / recall 84,62% — gần mẫu hình của bài nhất |

## 2. Giới hạn về quy mô (không phải protocol của bài)

- **RAG/LLM không chạy trên toàn bộ test.** Số chính dùng tiền tố của một hoán vị cố định (`test_perm.npy`, seed 0, phân phối tự nhiên): CIC17 2.000 luồng (1-shot: 5.312), CSE18 và CICIoT23 10.000 luồng. Toàn bộ test CIC17 (565.576 luồng × 3 thiết lập) ước tính ~3 tháng GPU trên máy dùng chung; job đã dừng ở checkpoint 5.312 luồng (1-shot) và resume được.
- **Thí nghiệm 500 luồng phân tầng** (`sel500.npy`, mục 8 của báo cáo) là lựa chọn của nhóm tái hiện để thử nhanh các giả thuyết, KHÔNG phải protocol của bài. Mỗi số chỉ dựa trên 500 luồng, 1 seed (sai số chuẩn accuracy ±1–2 điểm %).
- **LLM-IDS**: fine-tune trên 10.652 và 100.631 luồng (0,5% và 4,4% của 80% train); bài dùng toàn bộ 80%. Test trên 10.000 luồng ngẫu nhiên.
- Mỗi thiết lập 1 seed (trừ Bảng 6: 5 lần rút support).

## 3. Dữ liệu

- CIC-IDS2017: dùng bản **gốc** MachineLearningCSV (15 lớp khớp Bảng 3).
- CSE-CIC-IDS2018: số chính dùng bản **improved** (Distrinet, 13 lớp sau gộp: không có `DoS attacks-SlowHTTPTest`, `FTP-BruteForce` chỉ ở dạng Attempted → BENIGN, có thêm `DoS Hulk`, gộp các Infiltration). Bản gốc (15 lớp) đã thử trong mục 8 — khó hơn, không đóng được khoảng cách.
- CICIoT2023: bản CSV hiện hành 39 đặc trưng (bài có thể dùng 46).
- CIC-DDoS2019 và dữ liệu "Real Environment" của tác giả: **không tái hiện** (chưa có dữ liệu / dữ liệu riêng không công bố).

## 4. Baseline tự cài lại

DST-IDS*, SICNN*, CL-SKD*, BT-TPF* (Bảng 5) và FC-Net*, FS-IDS*, MAML*, BFS-NID* (Bảng 6) **không có code công khai**, được tự cài lại theo mô tả trong bài gốc của từng phương pháp với cấu hình rút gọn (DST-IDS không có nhánh gói tin; BT-TPF không có cơ chế BERT-of-Theseus; MAML bậc nhất; BFS-NID đơn giản hoá). Chỉ SVM và RF dùng thư viện chuẩn (scikit-learn). Các baseline Bảng 5 đạt 99,5–99,9% trên toàn bộ test phân phối tự nhiên — cao hơn số công bố; với RF, giả thuyết "tập test cân bằng ≤1.000/lớp" cho 97,26% (bài 96,76%).

## 5. Kết luận chính rút ra

1. CIC17 3-shot / 5-shot, LLM-IDS (100k) và các baseline giám sát **khớp** bài (≤2 điểm %).
2. CIC17 1-shot strict **thấp** (77,82% trên 5.312 luồng; 75,90% trên 2.000 luồng đầu; bài 98,56%) vì ~22–24% câu trả lời không có nhãn hợp lệ; với fallback là 99,55%.
3. **FE-Net + k-NN không dùng LLM** đạt 99,50 / 99,60 / 99,62% trên TOÀN BỘ test CIC17 — **≥ RLFE-IDS**: hiệu năng chủ yếu đến từ truy hồi, LLM chủ yếu thêm nhiễu.
4. CSE-CIC-IDS2018 và CICIoT2023 **không tái hiện được** (lệch 4–37 điểm %).
5. FE-Net theo đúng mô tả của bài **không ổn định**; bản v3 episodic ổn định.
