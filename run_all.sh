#!/usr/bin/env bash
set -euo pipefail
mkdir -p outputs/logs
exec > >(tee -a outputs/logs/run_all.log) 2>&1

echo "[1/4] Check dataset pairing and dimensions"
python -m src.training.check_dataset_pair_integrity

echo "[2/4] Train UDARNet with the recorded training configuration"
python -m src.training.train_udar --epochs 10 --batch-size 2 --size 128 --lr 0.0001 --device auto

echo "[3/4] Evaluate paired pixel metrics (PSNR/SSIM)"
python -m src.training.evaluate_udar

echo "[4/4] Evaluate detector consistency"
if [[ ! -f yolo11n.pt ]]; then
  echo "YOLO11n weights not found; asking Ultralytics to download its standard yolo11n.pt weights."
  python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
fi
python -m src.training.evaluate_full_test_yolo_udar

echo "Completed. Tables and visualizations are under outputs/; execution log: outputs/logs/run_all.log"
