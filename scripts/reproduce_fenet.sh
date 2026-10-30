#!/bin/bash
# Hình 6/7: huấn luyện FE-Net v3 (bản dùng chính, ~24 h GPU dùng chung). Thêm tên run để chạy v1/v2/l2: fenet_v1_paper fenet_v2_refresh fenet_l2
set +e
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
memwait 16
NAMES=${@:-fenet_v3}
for round in $(seq 1 30); do   # resume sau khi dừng do hết thời gian (mã 3) hoặc thiếu RAM (mã 4)
  rlfe-ids run configs/fenet.yaml --only $NAMES; ec=$?; [ $ec -eq 3 ] || [ $ec -eq 4 ] || break; memwait 16
done
