#!/bin/bash
# Run from metal-bsr-prototype.
set -euo pipefail
export VECLIB_MAXIMUM_THREADS=1 METALCLOVER_BLOCK_LDL=1 METALCLOVER_GAUGE12=0
out=${OUT:-results/m5-pro-amg-smoother}/tests
mkdir -p "$out"
test_api() {
    build/m5-amg-smoother/api_contract_test build/field/m5real.bridge mg
}
expect_rejection() {
    local log="$out/reject-$1-$2.log"
    if METALCLOVER_AMG_MODE=baseline METALCLOVER_AMG_SMOOTHER=$1 METALCLOVER_AMG_HALF=$2 test_api > "$log" 2>&1; then
        echo "Unexpected success for smoother $1, AMG_HALF=$2" >&2
        exit 1
    fi
    grep -Fx "ERROR $3" "$log"
}
expect_rejection simple 0 'simple smoother requires METALCLOVER_AMG_HALF=1'
expect_rejection unknown 1 'invalid METALCLOVER_AMG_SMOOTHER'
export METALCLOVER_AMG_MODE=one METALCLOVER_AMG_HALF=1
for smoother in simple standard; do
    export METALCLOVER_AMG_SMOOTHER=$smoother
    test_api 2>&1 | tee "$out/$smoother.log"
    grep -q '^PASS C ABI' "$out/$smoother.log"
done
