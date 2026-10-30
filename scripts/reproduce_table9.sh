#!/bin/bash
# Bảng 9: ablation (không RAG / RAG+bge / RAG+FE-Net).
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
bash scripts/run_with_server.sh configs/table9_ablation.yaml 8092 8 "$@"
