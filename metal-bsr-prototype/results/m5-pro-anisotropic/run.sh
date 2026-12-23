#!/bin/bash
# Run from metal-bsr-prototype. The prepared Chroma bridges are in build/field.
# Use a fresh output directory for a new run.
set -euo pipefail
bin=build/m5-pro-bench
scratch=${SCRATCH:-$bin}
out=${OUT:-results/m5-pro-anisotropic}
mkdir -p "$scratch" "$out"
export VECLIB_MAXIMUM_THREADS=1 METALCLOVER_BLOCK_LDL=1
export OMP_NUM_THREADS=12 OMPI_MCA_btl=self
run_case() {
    local size=$1 method=$2
    local name=L$size-$method data=build/field/L$size blocks restart second bottom batch
    local native=metal-bicgstab
    local args=()
    case "$size" in
        20) blocks=5,5,5,2 ;;
        24) blocks=3,3,3,8 ;;
        32) blocks=4,4,4,4 ;;
        *) return 2 ;;
    esac
    restart=8 second=64 bottom=8 batch=4
    if [[ "$method" == mg ]]; then
        native=metal-mg
        if [[ "$size" != 32 ]]; then
            restart=12 second=16 bottom=4 batch=0
        fi
        args=(--basis near-null-svd --null-vectors 24 --null-iters 128
              --null-restart "$restart" --null-warm 32 --null-tol 0.001 --null-batch "$batch")
    fi
    local prefix="$scratch/$name"
    if [[ ! -e "$out/$name.log" ]]; then
        echo "Running $name"
        "$bin/low_memory_solve" "$data/cfg1000" "$prefix" "$method" 1 \
            "$blocks" "$restart" 256 "$second" "$bottom" ${args[@]+"${args[@]}"} \
            2>&1 | tee "$out/$name.log"
    fi
    grep -q '^PASS all full FP64' "$out/$name.log"
    cp "$prefix.$method.csv" "$out/$name.csv"
    cp "$prefix.$method.trace.csv" "$out/$name.trace.csv"
    if [[ "$method" == mg ]]; then cp "$prefix.near-null.csv" "$out/$name.near-null.csv"; fi
    if [[ ! -e "$out/$name.native.log" ]]; then
        echo "Verifying $name"
        build/low_memory_verify "$data/action.xml" "$data/cfg1000" \
            "$prefix" "$native" 1 "$out/$name.native.csv" 2>&1 | tee "$out/$name.native.log"
    fi
    grep -q '^PASS original Chroma FP64' "$out/$name.native.log"
}
for L in 20 24 32; do
    run_case "$L" bicg
    run_case "$L" mg
done
