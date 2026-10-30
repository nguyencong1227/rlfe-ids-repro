#!/bin/bash
# Phân tích bổ sung: prompt strict (1/3/5-shot, 2.000 luồng).
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
bash scripts/run_with_server.sh configs/prompt_strict.yaml 8091 8 "$@"
