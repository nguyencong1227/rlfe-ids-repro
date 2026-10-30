#!/bin/bash
# Kiểm tra llama.cpp q8_0 vs HF bf16 (300 luồng).
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
memwait; bash scripts/serve_llm.sh "$RLFE_MODEL_DIR/chatglm3-6b-q8_0.gguf" 4 7168 8093
rlfe-ids run configs/engine_check.yaml --only llamacpp_q8; kill $(cat "$RLFE_LOG_DIR/server_8093.pid"); sleep 10
memwait; rlfe-ids run configs/engine_check.yaml --only hf_bf16
