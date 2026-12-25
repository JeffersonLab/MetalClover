#!/bin/bash
set -euo pipefail
export VECLIB_MAXIMUM_THREADS=1 METALCLOVER_AMG_HALF=1 METALCLOVER_BLOCK_LDL=1 METALCLOVER_GAUGE12=0
out=${OUT:-results/m5-pro-amg-arnoldi}/tests
mkdir -p "$out"
expect_rejection() {
    local log="$out/reject-$1-$2.log"
    if METALCLOVER_AMG_MODE=$1 METALCLOVER_AMG_HALF=$2 \
        build/m5-amg-arnoldi/api_contract_test build/field/m5real.bridge mg > "$log" 2>&1; then
        echo "Unexpected success for mode $1, AMG_HALF=$2" >&2
        exit 1
    fi
    grep -Fx "ERROR $3" "$log"
}
expect_rejection one 0 'tuned AMG requires METALCLOVER_AMG_HALF=1'
expect_rejection unknown 1 'invalid METALCLOVER_AMG_MODE'
if [[ ${1:-} == --errors-only ]]; then exit 0; fi
caffeinate -is -w "$$" &
for mode in one two baseline; do
    export METALCLOVER_AMG_MODE=$mode
    build/m5-amg-arnoldi/api_contract_test build/field/m5real.bridge mg 2>&1 | tee "$out/$mode.log"
    grep -q '^PASS C ABI' "$out/$mode.log"
done
