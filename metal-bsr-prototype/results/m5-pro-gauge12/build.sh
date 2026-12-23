#!/bin/bash
# From metal-bsr-prototype.
set -eu
out=build/m5-gauge12
src=results/m5-pro-gauge12
mkdir -p "$out"
make M5=1 API_BUILD="$out" "$out/metalclover_shaders.hpp"
if [[ $# == 0 ]]; then set -- test_bc schur setup; fi
for name in "$@"; do
    file="$src/$name.mm"
    if [[ "$name" == setup ]]; then file=results/m5-pro-amg-batch/sweep.mm; fi
    xcrun clang++ -std=c++17 -O3 -ffp-contract=fast -Wall -Wextra -fobjc-arc -fblocks \
      -DACCELERATE_NEW_LAPACK -mcpu=apple-m5 -DMETALCLOVER_M5 -I. -I"$out" \
      "$file" -o "$out/$name" \
      -framework Metal -framework CoreGraphics -framework Foundation -framework Accelerate
done
