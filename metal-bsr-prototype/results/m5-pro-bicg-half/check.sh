#!/bin/bash
# Exercise default and tuned paths with mixed scales, exact solutions and tails.
set -euo pipefail
export METALCLOVER_AMG_MODE=baseline
export VECLIB_MAXIMUM_THREADS=1 METALCLOVER_BLOCK_LDL=1 METALCLOVER_GAUGE12=0
out=${OUT:-results/m5-pro-bicg-half}/tests
mkdir -p "$out"
caffeinate -is -w "$$" &
for mode in store12 math12 fast32 store18 stock amg; do
    export METALCLOVER_BICGSTAB_MODE=$mode METALCLOVER_AMG_HALF=1
    method=bi
    if [[ $mode == amg ]]; then method=mg; fi
    if [[ ! -e "$out/$mode.log" ]]; then
        build/m5-bicg-half/api_contract_test build/field/m5real.bridge "$method" 2>&1 | tee "$out/$mode.log"
    fi
    grep -q '^PASS C ABI' "$out/$mode.log"
done
