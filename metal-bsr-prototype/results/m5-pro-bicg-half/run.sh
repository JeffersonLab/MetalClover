#!/bin/bash
# From metal-bsr-prototype after build.sh. Use fresh OUT and SCRATCH.
# Example: bash results/m5-pro-bicg-half/run.sh 20 store12 1 2 4 8 16
set -euo pipefail
export METALCLOVER_GAUGE12=0 METALCLOVER_BLOCK_LDL=1 METALCLOVER_AMG_HALF=0
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=12 OMPI_MCA_btl=self
bin=build/m5-bicg-half
out=${OUT:-results/m5-pro-bicg-half}
work=${SCRATCH:-$bin}
mkdir -p "$out" "$work"
L=$1
export METALCLOVER_BICGSTAB_MODE="$2"
shift 2
data=build/field/L$L
caffeinate -is -w "$$" &
snapshot() {
    date -u '+%Y-%m-%dT%H:%M:%SZ'
    vm_stat | grep -E 'page size|Swapins|Swapouts|occupied by compressor'
}
for w in "$@"; do
    key=L$L-$METALCLOVER_BICGSTAB_MODE-w$w
    log="$out/$key"
    p="$work/$key"
    if [[ ! -e "$log.log" ]]; then
        snapshot > "$log.vm.txt"
        if ! "$bin/sweep" "$data/cfg1000.bridge" "$p" "$w" 2>&1 | tee "$log.log"; then
            snapshot >> "$log.vm.txt"
            exit 1
        fi
        snapshot >> "$log.vm.txt"
    fi
    grep -q "^RESULT L=$L mode=$METALCLOVER_BICGSTAB_MODE width=$w " "$log.log"
    if [[ ! -f "$log.tile.csv" ]]; then
        cp "$p.columns.csv" "$p.tile.csv" "$out/"
    fi
    if [[ ! -e "$log.native.log" ]]; then
        build/low_memory_verify "$data/action.xml" "$data/cfg1000" "$p" metal-bicgstab \
            "$w" "$log.native.csv" 2>&1 | tee "$log.native.log"
    fi
    grep -q '^PASS original Chroma' "$log.native.log"
    echo "VERIFIED $key"
done
