#!/bin/bash
set -e

python scripts/01_collect_ai2thor.py --num-images 300
python scripts/02_predict_baseline.py
python scripts/03_export_compress.py
python scripts/06_prune_yolo.py --amount 0.3
python scripts/04_benchmark.py
python scripts/05_compare_visual.py

echo "Demo finished. Please check outputs/benchmark.csv and outputs/compare_visual/"
