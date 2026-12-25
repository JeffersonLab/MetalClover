#!/bin/bash
# Run from metal-bsr-prototype, after build.sh and preparation of the Chroma bridges.
# Arguments are lattice, width and a list of distinct variant names.
set -euo pipefail
export METALCLOVER_AMG_MODE=baseline
export METALCLOVER_AMG_HALF=0 METALCLOVER_GAUGE12=0 VECLIB_MAXIMUM_THREADS=1 METALCLOVER_BLOCK_LDL=1
export OMP_NUM_THREADS=12 OMPI_MCA_btl=self
bin=build/m5-amg-fast
out=${OUT:-results/m5-pro-amg-fast}
work=${SCRATCH:-$bin}
mkdir -p "$out" "$work"
caffeinate -i -w "$$" &
L=$1
width=$2
shift 2
name="L$L-w$width"
prefix="$work/$name"
data="build/field/L$L"
if [[ ! -e "$out/$name.log" ]]; then
    date -u > "$out/$name.vm.txt"
    vm_stat | grep -E 'page size|Swapins|Swapouts|occupied by compressor' >> "$out/$name.vm.txt"
    "$bin/fast" "$data/cfg1000.bridge" "$prefix" "$width" "$@" 2>&1 | tee "$out/$name.log"
    date -u >> "$out/$name.vm.txt"
    vm_stat | grep -E 'page size|Swapins|Swapouts|occupied by compressor' >> "$out/$name.vm.txt"
fi
cp "$prefix.tiles.csv" "$prefix.columns.csv" "$out/"
for mode in "$@"; do
    grep -q "^RESULT L=$L mode=$mode width=$width " "$out/$name.log"
    v="$out/$name-$mode.native"
    if [[ ! -e "$v.log" ]]; then
        build/low_memory_verify "$data/action.xml" "$data/cfg1000" "$prefix-$mode" metal-mg "$width" "$v.csv" 2>&1 | tee "$v.log"
    fi
    grep -q '^PASS original Chroma' "$v.log"
done
echo "VERIFIED $name"
