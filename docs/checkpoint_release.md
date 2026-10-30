# Checkpoint (đính kèm GitHub Release, không nằm trong git)

Các checkpoint dưới đây sẽ được đính kèm vào GitHub Release `v1.0.0` của repo. Kích thước và md5 tính trên máy đã chạy thí nghiệm (2026-10-30).

| Tên file trên Release | Kích thước | md5 | Nội dung | Đặt vào |
|---|---|---|---|---|
| `fenet_final_cic17o.pt` | 42058797 byte (40.1 MiB) | `2d3d92192690e9b78b2c4c6ccfeeb26e` | **FE-Net v3 (dùng cho MỌI kết quả RAG/k-NN)** — trọng số + prototype + tên lớp | `$RLFE_OUT_DIR/fenet_final_cic17o.pt` |
| `fenet_ckpt_cic17o_v3.pt` | 42058875 byte (40.1 MiB) | `50b56f0889d6d93a93146ead4e74fb3c` | checkpoint resume của v3 (epoch 150, kèm trạng thái SGD) | `$RLFE_OUT_DIR/fenet_ckpt_cic17o_v3.pt` |
| `fenet_ckpt_cic17o_v1.pt` | 42058758 byte (40.1 MiB) | `bca9ce41322d9acdeb8b7482c6781190` | v1 đúng bài (dừng ở epoch 65) — bằng chứng không ổn định, dùng cho `diag-bn` | `$RLFE_OUT_DIR/fenet_ckpt_cic17o.pt` (đổi tên khi tải về) |
| `fenet_ckpt_cic17o_v2.pt` | 42058875 byte (40.1 MiB) | `0c350d15f28dc82b15007d8654b06930` | v2 (làm mới prototype mỗi 500 bước, 3 epoch) — tham chiếu | `$RLFE_OUT_DIR/fenet_ckpt_cic17o_v2.pt` |
| `fenet_final_cic17o_l2.pt` | 42058978 byte (40.1 MiB) | `96cc83671ce90df7bdae46c59fb68264` | v1 + chuẩn hoá L2 (epoch 12) — tham chiếu | `$RLFE_OUT_DIR/fenet_final_cic17o_l2.pt` |
| `llmids_cic17o_100k_adapter_model.safetensors` | 3908392 byte (3.7 MiB) | `e1b4404fdfbae9ce83e3c7a9c7e0a06a` | LoRA LLM-IDS, 100.631 luồng train (số chính Bảng 5) | `$RLFE_OUT_DIR/llmids_cic17o_100k/lora_adapter/adapter_model.safetensors` |
| `llmids_cic17o_100k_adapter_config.json` | 661 byte (661 B) | `9c552afeaa90754e97d2fbc6660a867b` | cấu hình LoRA (r=8, alpha 32, query_key_value) | `$RLFE_OUT_DIR/llmids_cic17o_100k/lora_adapter/adapter_config.json` |
| `llmids_cic17o_10k_adapter_model.safetensors` | 3908392 byte (3.7 MiB) | `3125716f2a441fdceeaf28a65bf1b5c3` | LoRA LLM-IDS, 10.652 luồng train | `$RLFE_OUT_DIR/llmids_cic17o/lora_adapter/adapter_model.safetensors` |
| `llmids_cic17o_10k_adapter_config.json` | 661 byte (661 B) | `9c552afeaa90754e97d2fbc6660a867b` | cấu hình LoRA (giống bản 100k) | `$RLFE_OUT_DIR/llmids_cic17o/lora_adapter/adapter_config.json` |
| `chatglm3-6b-q8_0.gguf (KHÔNG đính kèm)` | 6636363168 byte (6.18 GiB) | `8a5314b25c6613885f9dce7a5e74e1d2` | ChatGLM3-6B GGUF q8_0 — tự tạo lại bằng `scripts/setup_llm.sh` (bản chuyển đổi phụ thuộc commit llama.cpp nên md5 có thể khác) | `$RLFE_MODEL_DIR/chatglm3-6b-q8_0.gguf` |

Kiểm tra sau khi tải: `md5sum -c checkpoints.md5` (file `checkpoints.md5` đính kèm cùng Release).

Dùng FE-Net v3 đã huấn luyện thay vì huấn luyện lại (~24 h):

```bash
mkdir -p "$RLFE_OUT_DIR" && cp fenet_final_cic17o.pt "$RLFE_OUT_DIR/"
rlfe-ids knn-eval --ds cic17o            # FE-Net + k-NN, không cần LLM
```

LoRA LLM-IDS: đặt `adapter_model.safetensors` + `adapter_config.json` vào `$RLFE_OUT_DIR/llmids_cic17o_100k/lora_adapter/` rồi chạy `rlfe-ids llmids test --tag _100k --n_test 10000`.
