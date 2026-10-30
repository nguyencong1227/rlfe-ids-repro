#!/bin/bash
# Chạy lại toàn bộ theo thứ tự (mỗi bước resume được).
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
for s in data fenet knn table7_8 table4 table9 prompt_strict engine_check table5 table6 exp500; do bash scripts/reproduce_$s.sh; done
bash scripts/build_results.sh
