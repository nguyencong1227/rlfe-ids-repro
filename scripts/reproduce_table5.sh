#!/bin/bash
# Bảng 5: baseline giám sát (CPU, 6 luồng) + LLM-IDS LoRA (GPU) + giả thuyết đánh giá.
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rlfe-ids run configs/table5_supervised.yaml "$@"
