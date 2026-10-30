#!/bin/bash
# Tổng hợp kết quả (chỉ đọc file) và dựng các bảng CSV tiếng Việt trong results/.
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
rlfe-ids summarize --out "$RLFE_OUT_DIR/summary.json"
[ -d "$RLFE_OUT_DIR/rag500" ] && rlfe-ids evaluate-subset "$RLFE_OUT_DIR/rag500/*.jsonl" --out "$RLFE_OUT_DIR/rag500/summary500.json"
S500=""; [ -f "$RLFE_OUT_DIR/rag500/summary500.json" ] && S500="--summary500 $RLFE_OUT_DIR/rag500/summary500.json"
rlfe-ids build-results --summary "$RLFE_OUT_DIR/summary.json" $S500 --results-dir results
