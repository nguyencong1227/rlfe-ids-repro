# Tải dữ liệu (KHÔNG đưa vào git)

Đặt dữ liệu thô dưới một thư mục gốc và trỏ `RLFE_RAW_DIR` tới đó. Cấu trúc mong đợi (khớp `configs/data.yaml`):

```
$RLFE_RAW_DIR/
  CICIDS2017_original_MachineLearningCSV/   # CIC-IDS2017 bản gốc, 8 file *.csv (MachineLearningCVE)
  CICIDS2017_improved/{monday..friday}.csv  # CIC-IDS2017 improved (Distrinet) — tuỳ chọn, chỉ để đối chiếu
  CSECICIDS2018_improved/*.csv              # CSE-CIC-IDS2018 improved (Distrinet)
  CSE-CIC-IDS2018_original_ProcessedML/*.csv# CSE-CIC-IDS2018 bản gốc (Processed Traffic Data for ML)
  CIC_IOT_Dataset2023/rows.parquet          # CICIoT2023 gộp thành một parquet, cột nhãn `fine_class`
```

| Bộ dữ liệu | Nguồn |
|---|---|
| CIC-IDS2017 (gốc) | UNB CIC: https://www.unb.ca/cic/datasets/ids-2017.html (file `MachineLearningCSV.zip`, cần đăng ký) |
| CIC-IDS2017 / CSE-CIC-IDS2018 improved | Distrinet (KU Leuven): https://intrusion-detection.distrinet-research.be/CNS2022/ |
| CSE-CIC-IDS2018 (gốc) | AWS Open Data: `aws s3 sync --no-sign-request "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/" CSE-CIC-IDS2018_original_ProcessedML/` |
| CICIoT2023 | UNB CIC: https://www.unb.ca/cic/datasets/iotdataset-2023.html (bản CSV 39 đặc trưng; gộp các CSV thành parquet với cột `fine_class` = nhãn 34 lớp) |
| CIC-DDoS2019 | UNB CIC: https://www.unb.ca/cic/datasets/ddos-2019.html — chưa dùng trong lần tái hiện này |

Sau khi có dữ liệu thô:

```bash
export RLFE_RAW_DIR=/duong/dan/raw RLFE_DATA_DIR=$PWD/data
bash scripts/reproduce_data.sh            # prepare + split + select500 cho cic17o, cse18, cse18o, ciot23
```

Kích thước sau tiền xử lý (float32): CIC-IDS2017 gốc ~0,9 GB (2.827.876 luồng x 78), CSE18 improved ~21 GB
(63.195.088 x 83), CICIoT2023 ~7,3 GB (46.775.660 x 39). Xem `docs/du_lieu.md`.
