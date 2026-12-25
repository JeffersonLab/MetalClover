#!/bin/bash
# Use a small local Chroma bridge to exercise scalar, odd, array, and error cases.
set -euo pipefail
export METALCLOVER_AMG_MODE=baseline
export METALCLOVER_BLOCK_LDL=1 VECLIB_MAXIMUM_THREADS=1
out=${OUT:-results/m5-pro-amg-fast/public}
mkdir -p "$out"
caffeinate -i -w "$$" &
for choice in 00 10 11; do
    export METALCLOVER_AMG_HALF=${choice:0:1}
    export METALCLOVER_GAUGE12=${choice:1:1}
    file="$out/contract-$choice.log"
    if [[ ! -f "$file" ]]; then
        build/m5-amg-half/api_contract_test build/field/m5real.bridge mg 2>&1 | tee "$file"
    fi
    grep -q '^PASS C ABI' "$file"
done
