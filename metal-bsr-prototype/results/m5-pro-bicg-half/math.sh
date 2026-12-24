#!/bin/bash
# Preserve failed modes as a separate outcome. No alternate precision retry.
set -euo pipefail
d=results/m5-pro-bicg-half
out=${OUT:-$d}
caffeinate -is -w "$$" &
for L in 20 24 32; do
    case "$L" in
        20) widths=(1 2 4 8 16);;
        24) widths=(1 2 4 6 8);;
        32) widths=(1 2 4);;
    esac
    for w in "${widths[@]}"; do
        if ! bash "$d/run.sh" "$L" math12 "$w"; then
            grep -q '^FAIL GPU BiCGStab scalar breakdown' "$out/L$L-math12-w$w.log"
            echo "BREAKDOWN L=$L width=$w"
        fi
    done
done
