#!/bin/bash
# Đối chứng không LLM: FE-Net + k-NN trên toàn bộ test (cic17o, cse18, ciot23).
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
memwait 12; rlfe-ids run configs/knn_full_test.yaml "$@"
