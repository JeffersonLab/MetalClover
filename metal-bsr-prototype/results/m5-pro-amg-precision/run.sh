#!/bin/bash
# From metal-bsr-prototype, after build.sh and Chroma field preparation.
set -euo pipefail
export METALCLOVER_AMG_MODE=baseline
export METALCLOVER_AMG_HALF=0 METALCLOVER_GAUGE12=0 VECLIB_MAXIMUM_THREADS=1 METALCLOVER_BLOCK_LDL=1
export OMP_NUM_THREADS=12 OMPI_MCA_btl=self
bin=build/m5-amg-precision
out=${OUT:-results/m5-pro-amg-precision}
work=${SCRATCH:-$bin}
mkdir -p "$out" "$work"
caffeinate -i -w "$$" &
run_field() {
    local L=$1 mode p="$work/L$1" data="build/field/L$1" log="$out/L$1.log"
    if [[ ! -e "$log" ]]; then
        "$bin/precision" "$data/cfg1000.bridge" "$p" 2>&1 | tee "$log"
    fi
    grep -q "^FINISHED L=$L$" "$log"
    cp "$p.csv" "$out/"
    for mode in fp32 gauge12 store16 math16; do
        local v="$out/L$L-$mode.native"
        if [[ ! -e "$v.log" ]]; then
            build/low_memory_verify "$data/action.xml" "$data/cfg1000" "$p-$mode" \
                metal-mg 2 "$v.csv" 2>&1 | tee "$v.log"
        fi
        grep -q '^PASS original Chroma' "$v.log"
    done
    echo "VERIFIED L=$L"
}
if [[ $# == 0 ]]; then set -- 20 24 32; fi
for L in "$@"; do
    case "$L" in 20|24|32) run_field "$L";; *) exit 2;; esac
done
