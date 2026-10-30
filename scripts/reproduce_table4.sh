#!/bin/bash
# Bảng 4: Euclid vs Mahalanobis (5-shot, CIC17, 2.000 luồng).
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
bash scripts/run_with_server.sh configs/table4_distance.yaml 8092 8 "$@"
