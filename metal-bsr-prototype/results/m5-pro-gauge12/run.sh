#!/bin/bash
set -euo pipefail
export VECLIB_MAXIMUM_THREADS=1 METALCLOVER_BLOCK_LDL=1
export OMP_NUM_THREADS=12 OMPI_MCA_btl=self
bin=build/m5-gauge12
out=${OUT:-results/m5-pro-gauge12}
work=${SCRATCH:-$bin}
mkdir -p "$out" "$work"
caffeinate -i -w "$$" &
if [[ ! -e "$out/test_bc.log" ]]; then
    "$bin/test_bc" 2>&1 | tee "$out/test_bc.log"
fi
grep -q '^PASS 36 hopping probes' "$out/test_bc.log"
for L in 20 24 32; do
    if [[ ! -e "$out/L$L.log" ]]; then
        "$bin/schur" "build/field/L$L/cfg1000.bridge" "$out/L$L.csv" 2>&1 | tee "$out/L$L.log"
    fi
    grep -q "^PASS matched Schur products L=$L$" "$out/L$L.log"
done
# Real public API option during hierarchy construction as well as the solve.
data=build/field/L20
p="$work/setup20"
if [[ ! -e "$out/setup20.log" ]]; then
    METALCLOVER_GAUGE12=1 "$bin/setup" "$data/cfg1000.bridge" "$p" 1 2>&1 | tee "$out/setup20.log"
fi
grep -q '^RESULT L=20 width=1' "$out/setup20.log"
cp "$p.columns.csv" "$p.tiles.csv" "$out/"
if [[ ! -e "$out/setup20.native.log" ]]; then
    build/low_memory_verify "$data/action.xml" "$data/cfg1000" "$p-w1" metal-mg 1 \
        "$out/setup20.native.csv" 2>&1 | tee "$out/setup20.native.log"
fi
grep -q '^PASS original Chroma' "$out/setup20.native.log"
echo 'PASS full compressed hierarchy validation'
