#!/bin/bash
# Biến môi trường dùng chung cho các script (ghi đè bằng cách export trước khi gọi).
export RLFE_DATA_DIR=${RLFE_DATA_DIR:-$PWD/data}        # dữ liệu đã tiền xử lý
export RLFE_OUT_DIR=${RLFE_OUT_DIR:-$PWD/runs}          # kết quả + checkpoint
export RLFE_MODEL_DIR=${RLFE_MODEL_DIR:-$PWD/models}    # chatglm3-6b, bge-large-en-v1.5, *.gguf
export RLFE_RAW_DIR=${RLFE_RAW_DIR:-$PWD/raw}           # dữ liệu thô CSV/parquet
export LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-$PWD/llama.cpp}   # mã nguồn + build llama.cpp
export RLFE_LOG_DIR=${RLFE_LOG_DIR:-$RLFE_OUT_DIR/logs}
export RLFE_START_GB=${RLFE_START_GB:-25}               # chờ RAM khả dụng >= ngưỡng này trước khi chạy job nặng
export RLFE_MIN_GB=${RLFE_MIN_GB:-8}                    # job tự dừng (mã thoát 4) khi RAM < ngưỡng; chạy lại để tiếp tục
mkdir -p "$RLFE_OUT_DIR" "$RLFE_LOG_DIR"
memwait() { local need=${1:-$RLFE_START_GB}; for i in $(seq 1 2880); do a=$(free -g | awk '/Mem:/{print $7}'); [ "$a" -ge "$need" ] && return 0; sleep 60; done; return 1; }
