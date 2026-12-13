#!/usr/bin/env bash
# Usage: bash scripts/run_all.sh [config]. Completed runs are skipped on restart.
set -euo pipefail
CONFIG="${1:-configs/default.yaml}"
cd "$(dirname "$0")/.."

python scripts/01_prepare_data.py --config "$CONFIG"
python scripts/02_check_leakage.py --config "$CONFIG"
python scripts/04_run_e1_detection.py --config "$CONFIG"
python scripts/05_run_e2_ablation.py --config "$CONFIG"
python scripts/06_run_e3_transmission.py --config "$CONFIG"
python scripts/07_run_e4_overhead.py --config "$CONFIG"
python scripts/09_run_e5_encoding.py --config "$CONFIG"
python scripts/10_run_e6_clockfree.py --config "$CONFIG"
python scripts/08_make_report.py --config "$CONFIG"
