#!/bin/bash
# Run from metal-bsr-prototype.
set -eu
bin=build/m5-amg-direct
target=${1:-direct}
case "$target" in direct|synthetic) ;; *) exit 2 ;; esac
make M5=1 API_BUILD="$bin" "$bin/metalclover_shaders.hpp"
xcrun clang++ -std=c++17 -O3 -ffp-contract=fast -Wall -Wextra -fobjc-arc -fblocks \
    -DACCELERATE_NEW_LAPACK -mcpu=apple-m5 -DMETALCLOVER_M5 -I. -I"$bin" \
    results/m5-pro-amg-direct/"$target.mm" -o "$bin/$target" \
    -framework Metal -framework CoreGraphics -framework Foundation -framework Accelerate
