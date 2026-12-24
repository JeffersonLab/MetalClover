#!/bin/bash
# Independent rerun on the smallest lattice, reversing batch order.
set -euo pipefail
export OUT=${OUT:-results/m5-pro-bicg-half}/repeat
export SCRATCH=${SCRATCH:-build/m5-bicg-half}/repeat
bash results/m5-pro-bicg-half/run.sh 20 store12 16 8 4 2 1
