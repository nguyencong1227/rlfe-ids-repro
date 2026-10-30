#!/bin/bash
# Bảng 6: baseline few-shot 5-shot (CPU, 6 luồng).
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
rlfe-ids run configs/table6_fewshot.yaml "$@"
