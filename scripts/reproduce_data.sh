#!/bin/bash
# Bước dữ liệu: prepare -> split -> select500 cho cic17o, cse18, cse18o, ciot23 (ciot23 cần pyarrow).
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
rlfe-ids run configs/data_pipeline.yaml "$@"
