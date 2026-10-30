# Kết quả tái hiện (CSV, UTF-8 có BOM — mở trực tiếp bằng Excel)

| File | Nội dung |
|---|---|
| `so_sanh_bai_vs_tai_hien.csv` | bảng so sánh chính: giá trị trong bài, giá trị tái hiện (strict), giá trị nếu gán nhãn dự phòng, chênh lệch, mức khớp, **số luồng đánh giá** |
| `ket_qua_chi_tiet.csv` | bảng chi tiết mọi bảng/hình (Thiết lập, Chỉ số, Giá trị công bố, Giá trị tái hiện, Chênh lệch, Ghi chú) |
| `thi_nghiem_500_luong.csv` | 95 thí nghiệm giả thuyết trên 500 luồng phân tầng (không phải protocol của bài) |
| `recall_tung_lop_500_luong.csv` | recall từng lớp của các thí nghiệm 500 luồng (strict và fallback) |
| `smoke_so_sanh_code_goc.json` | kết quả kiểm tra package khớp code gốc trên input nhỏ (xem `docs/kiem_tra_khop_code_goc.md`) |

Dựng lại từ kết quả thô: `bash scripts/build_results.sh` (chỉ đọc `$RLFE_OUT_DIR`). Số liệu ở đây được dựng ngày 2026-10-30.
