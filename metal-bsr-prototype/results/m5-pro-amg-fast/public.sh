#!/bin/bash
# Run from metal-bsr-prototype, after build_public.sh.
set -euo pipefail
export METALCLOVER_AMG_MODE=baseline
export METALCLOVER_AMG_HALF=1 METALCLOVER_BLOCK_LDL=1 METALCLOVER_GAUGE12=0
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=12 OMPI_MCA_btl=self
bin=${AMG_BIN:-build/m5-amg-half}
exe="$bin/public"
if [[ ${FIXED32:-0} == 1 ]]; then
    exe="$bin/fixed32"
    : "${OUT:?Use a separate log directory for fixed32}"
    : "${SCRATCH:?Use a separate scratch directory for fixed32}"
fi
out=${OUT:-results/m5-pro-amg-fast/public}
work=${SCRATCH:-$bin}
mkdir -p "$out" "$work"
caffeinate -is -w "$$" &
L=$1
shift
p="$work/L$L"
data="build/field/L$L"
snapshot() {
    date -u
    vm_stat | grep -E 'page size|Swapins|Swapouts|occupied by compressor'
}
if [[ ! -e "$out/L$L.log" ]]; then
    snapshot > "$out/L$L.vm.txt"
    "$exe" "$data/cfg1000.bridge" "$p" "$@" 2>&1 | tee "$out/L$L.log"
    snapshot >> "$out/L$L.vm.txt"
fi
cp "$p.csv" "$out/"
i=0
for w in "$@"; do
    ((i+=1))
    grep -q "^PUBLIC result call=$i width=$w " "$out/L$L.log"
    v="$out/L$L-c$i.native"
    if [[ ! -e "$v.log" ]]; then
        build/low_memory_verify "$data/action.xml" "$data/cfg1000" "$p-c$i" metal-mg "$w" "$v.csv" 2>&1 | tee "$v.log"
    fi
    grep -q '^PASS original Chroma' "$v.log"
done
echo "VERIFIED public API L=$L"
