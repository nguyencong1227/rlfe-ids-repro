#!/bin/bash
# Thí nghiệm giả thuyết trên 500 luồng phân tầng (không phải protocol của bài).
# Các run engine=knn không cần LLM; các run còn lại cần llama-server (cổng 8094).
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
KNN=$(python -c "import yaml;print(' '.join(r['name'] for r in yaml.safe_load(open('configs/exp500_hypotheses.yaml'))['runs'] if r['args'].get('engine')=='knn'))")
LLM=$(python -c "import yaml;print(' '.join(r['name'] for r in yaml.safe_load(open('configs/exp500_hypotheses.yaml'))['runs'] if r['args'].get('engine')!='knn' and 'note' not in r))")
rlfe-ids run configs/exp500_hypotheses.yaml --only $KNN
bash scripts/run_with_server.sh configs/exp500_hypotheses.yaml 8094 8 $LLM
rlfe-ids evaluate-subset "$RLFE_OUT_DIR/rag500/*.jsonl" --out "$RLFE_OUT_DIR/rag500/summary500.json"
