#!/bin/bash
# Fill gaps in the previous AMG sweep. Use the identical production API.
set -euo pipefail
d=results/m5-pro-amg-fast
export AMG_BIN=build/m5-bicg-half
export OUT=${OUT:-results/m5-pro-bicg-half}/amg
export SCRATCH=${SCRATCH:-$AMG_BIN}/amg
unset FIXED32 HALF_TEST_RESTART
bash "$d/public.sh" 20 16
bash "$d/public.sh" 24 1 2
bash "$d/public.sh" 32 1
python3 -B "$d/verify_public.py" --dir "$OUT" --hash "$SCRATCH"
