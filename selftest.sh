#!/usr/bin/env bash
# bash selftest.sh            checks GPU, model downloads and the full pipeline on fake data
# EXTRA=--random-weights CLINICAL=ridge bash selftest.sh     same, without any downloads
set -uo pipefail
cd "$(dirname "$0")"
T=selftest_work; LOG=selftest_log.txt; rm -rf "$T"; mkdir -p "$T"
{
  set -e
  echo "== GPU"; python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU FOUND')"
  echo "== Disk"; df -h . | tail -1
  echo "== Fake data"; python make_fake_data.py "$T/data"
  echo "== Step 1"; python build_table.py --root "$T/data" --out "$T"
  echo "== Step 2"; time python extract_features.py --root "$T/data" --out "$T" --batch 32 --workers 4 ${EXTRA:-}
  echo "== Step 3"; python run_pilot.py --out "$T" --clinical "${CLINICAL:-gbm}" --repeats 1 --boot 100 --components 8
  echo "SELF-TEST PASSED (fake data, so ignore the numbers)"
} 2>&1 | tee "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || echo "SELF-TEST FAILED. Send me $LOG" | tee -a "$LOG"
