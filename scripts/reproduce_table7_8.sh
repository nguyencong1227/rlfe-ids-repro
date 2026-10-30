#!/bin/bash
# Bảng 7/8: RAG 1/3/5-shot. Mặc định: CIC17 2.000 luồng, CSE18/CICIoT23 10.000 luồng.
# Toàn bộ test CIC17 (565.576 luồng x 3, ước tính ~3 tháng trên GB10 dùng chung): bash scripts/reproduce_table7_8.sh cic17o_k1_full cic17o_k3_full cic17o_k5_full
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
NAMES=${@:-cic17o_k1_2000 cic17o_k3_2000 cic17o_k5_2000 cse18_k1_10000 cse18_k3_10000 cse18_k5_10000 ciot23_k1_10000 ciot23_k3_10000 ciot23_k5_10000}
bash scripts/run_with_server.sh configs/table7_8_rag.yaml 8090 8 $NAMES
