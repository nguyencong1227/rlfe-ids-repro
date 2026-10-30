# Dữ liệu

Dữ liệu và checkpoint **không** nằm trong git. Hướng dẫn tải: [`scripts/download_data.md`](../scripts/download_data.md).

## Định dạng sau tiền xử lý (`$RLFE_DATA_DIR/<ds>/`)

| File | Nội dung | Sinh bởi |
|---|---|---|
| `X.f32` | ma trận float32 (số luồng × số đặc trưng), memmap | `rlfe-ids prepare` |
| `y.npy` | mã nhãn thô (int16) theo `meta.json["classes"]` | `prepare` |
| `meta.json` | tên đặc trưng, tên nhãn thô, số dòng, số dòng bỏ do NaN/inf | `prepare` |
| `y_mapped.npy` | mã nhãn sau chuẩn hoá (BENIGN = 0) | `rlfe-ids split` |
| `idx_train.npy`, `idx_test.npy` | CIC17: chia 80/20 phân tầng seed 0; bộ khác: test = mọi luồng ngoài KB | `split` |
| `idx_kbpool.npy` | KB ban đầu: 100 mẫu/lớp (CIC17 lấy từ train) | `split` |
| `test_perm.npy` | hoán vị cố định của test (seed 0) — protocol prefix | `split` |
| `split_meta.json` | lớp, đặc trưng dùng, số luồng mỗi lớp, ánh xạ nhãn thô → nhãn | `split` |
| `sel500.npy`, `sel500_meta.json` | tập 500 luồng phân tầng + trọng số tự nhiên | `rlfe-ids select` |

## Các bộ dữ liệu

| Tên (`--ds`) | Bộ | Số luồng sau bỏ NaN/inf | Đặc trưng | Lớp | Chia |
|---|---|---|---|---|---|
| `cic17o` | CIC-IDS2017 bản gốc (MachineLearningCSV) — **dữ liệu chính** | 2.827.876 (bỏ 2.867) | 78 | 15 | 80/20 phân tầng; test 565.576 |
| `cic17` | CIC-IDS2017 improved (Distrinet) — đối chiếu | 2.099.971 | 83 | 15 | 80/20 |
| `cse18` | CSE-CIC-IDS2018 improved | 63.195.088 | 83 | 13 | KB 100/lớp; test 63.193.849 |
| `cse18o` | CSE-CIC-IDS2018 bản gốc (Processed ML) | 16.137.183 | 78 | 15 | KB 100/lớp; test còn lại |
| `ciot23` | CICIoT2023 (CSV hiện hành) | 46.775.660 | 39 | 34 | KB 100/lớp; test 46.772.260 |

Cột bị bỏ (ẩn danh hoá): IP nguồn/đích, Flow ID, Timestamp, cổng nguồn (giữ cổng đích như ví dụ Bảng 2), `Attempted Category`, cột chỉ số.

## Chuẩn hoá nhãn (`rlfe_ids.data.split.norm_label`)

- Ký tự không phải ASCII (ví dụ `Web Attack \x96 XSS`) → `-`; chuẩn hoá thành `Web Attack - XSS`.
- Mọi nhãn chứa `Attempted` (Distrinet) → `BENIGN`; `BENIGN_TRAFFIC`, `BenignTraffic`... → `BENIGN`.
- CIC17 improved: `Infiltration - Portscan` → `Portscan`. CSE18 improved: mọi `Infiltration - *` → `Infiltration`.
- Lớp được sắp: `BENIGN` đầu tiên, sau đó theo thứ tự chữ cái.

## Văn bản luồng trong prompt

`Tên:giá_trị` cho từng đặc trưng (bỏ khoảng trắng trong tên, số theo định dạng `{:g}`), nối bằng `,\n` — đúng ví dụ Bảng 2. Một luồng CIC17 ≈ 900 token ChatGLM3.
