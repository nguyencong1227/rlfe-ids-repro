#!/bin/bash
# Khởi động llama-server ChatGLM3-6B (OpenAI-compatible + /completion) ở nền và chờ /health.
# usage: bash scripts/serve_llm.sh [gguf] [n_parallel=8] [ctx_per_slot=7168] [port=8090]
source "$(dirname "$0")/env.sh"
M=${1:-$RLFE_MODEL_DIR/chatglm3-6b-q8_0.gguf}; NP=${2:-8}; CTX=${3:-7168}; PORT=${4:-8090}
"$LLAMA_CPP_DIR/build/bin/llama-server" -m "$M" -ngl 99 -c $((NP*CTX)) -np $NP --port $PORT -fa on -b 2048 -ub 512 --no-webui \
  > "$RLFE_LOG_DIR/server_$PORT.log" 2>&1 &
echo $! > "$RLFE_LOG_DIR/server_$PORT.pid"
for i in $(seq 1 120); do curl -s localhost:$PORT/health | grep -q ok && break; sleep 5; done
curl -s localhost:$PORT/health; echo
