#!/bin/bash
# Run after build.sh from metal-bsr-prototype with the three prepared bridges.
set -euo pipefail
export VECLIB_MAXIMUM_THREADS=1 METALCLOVER_BLOCK_LDL=1
export METALCLOVER_BICGSTAB_MODE=stock METALCLOVER_AMG_HALF=0 METALCLOVER_GAUGE12=0
export OMP_NUM_THREADS=12 OMPI_MCA_btl=self
bin=build/m5-bicg-wide
out=${OUT:-results/m5-pro-bicg-wide}
work=${SCRATCH:-$bin}
mkdir -p "$out" "$work"
caffeinate -i -w "$$" &
record_vm() {
    date -u '+%Y-%m-%dT%H:%M:%SZ'
    vm_stat | grep -E 'page size|Swapins|Swapouts|occupied by compressor'
    sysctl vm.swapusage
}
run_field() {
    local L=$1 n=$2 w p="$work/L$1" data="build/field/L$1"
    if [[ ! -e "$out/L$L.log" ]]; then
        record_vm > "$out/L$L.vm.txt"
        "$bin/sweep" "$data/cfg1000.bridge" "$p" "$n" 2>&1 | tee "$out/L$L.log"
        record_vm >> "$out/L$L.vm.txt"
    fi
    grep -q "^RESULT L=$L width=$n " "$out/L$L.log"
    cp "$p.tiles.csv" "$p.columns.csv" "$out/"
    for ((w=n/2;w<=n;w*=2)); do
        local v="$out/L$L-w$w.native"
        if [[ ! -e "$v.log" ]]; then
            build/low_memory_verify "$data/action.xml" "$data/cfg1000" "$p-w$w" \
                metal-bicgstab "$n" "$v.csv" 2>&1 | tee "$v.log"
        fi
        grep -q '^PASS original Chroma' "$v.log"
    done
}
run_field 20 16
run_field 24 8
run_field 32 4
