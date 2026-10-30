#!/bin/bash
# Chạy lần lượt các run (dạng RAG) của một config, mỗi run: chờ RAM -> bật llama-server -> rlfe-ids run -> tắt server.
# Nếu job dừng vì thiếu RAM (mã 4) thì tự chạy lại (resume từ jsonl), tối đa 50 vòng.
# usage: bash scripts/run_with_server.sh <config.yaml> <port> <n_parallel> [tên run ...]
set +e
source "$(dirname "$0")/env.sh"
CFG=$1; PORT=$2; NP=$3; shift 3
NAMES="$@"; [ -z "$NAMES" ] && NAMES=$(python -c "import yaml,sys;print(' '.join(r['name'] for r in yaml.safe_load(open(sys.argv[1]))['runs']))" "$CFG")
for name in $NAMES; do
  LG="$RLFE_LOG_DIR/rag_$(basename "$CFG" .yaml)_$name.log"
  for round in $(seq 1 50); do
    memwait
    bash "$(dirname "$0")/serve_llm.sh" "$RLFE_MODEL_DIR/chatglm3-6b-q8_0.gguf" $NP 7168 $PORT
    echo "=== $name (round $round, $(date))"
    rlfe-ids run "$CFG" --only "$name" --set server=http://127.0.0.1:$PORT --set bs=$NP >> "$LG" 2>&1; ec=$?
    echo "exit $ec"; tail -n 2 "$LG"
    kill $(cat "$RLFE_LOG_DIR/server_$PORT.pid"); sleep 5
    [ $ec -eq 4 ] || break
  done
done
