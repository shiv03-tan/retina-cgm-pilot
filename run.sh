#!/usr/bin/env bash
# bash run.sh /path/to/aireadi [output_folder]
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$1; OUT=${2:-work}
python build_table.py --root "$ROOT" --out "$OUT" --workers 16
python extract_features.py --root "$ROOT" --out "$OUT" --batch 64 --workers 16
python run_pilot.py --out "$OUT" --outcome tir --clinical tabpfn                          # primary
python run_pilot.py --out "$OUT" --outcome cv  --clinical tabpfn                          # secondary
python run_pilot.py --out "$OUT" --outcome tir --clinical tabpfn --clinical-set extended  # adds lab glucose, insulin, C-peptide
python run_pilot.py --out "$OUT" --outcome tir --clinical gbm                             # different clinical model
