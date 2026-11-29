#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root after installing dependencies and placing
# the Raindrop dataset under data/raw/raindrop.
echo "[1/3] Dataset pairing and dimension integrity"
python -m src.training.check_dataset_pair_integrity
echo "[2/3] Train UDARNet using the recorded configuration"
python -m src.training.train_udar --epochs 10 --batch-size 2 --size 128 --lr 0.0001 --device auto
echo "[3/3] Evaluate UDARNet pixel metrics"
python -m src.training.evaluate_udar
echo "For the YOLO detector-consistency table, install/download YOLO11n weights and run:"
echo "python -m src.training.evaluate_full_test_yolo_udar"
echo "Note: the original recorded YOLO run used a separately downloaded yolo11n.pt model."
