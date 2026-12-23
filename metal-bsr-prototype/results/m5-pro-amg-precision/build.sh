#!/bin/bash
# Run from metal-bsr-prototype.
set -eu
out=build/m5-amg-precision
src=results/m5-pro-amg-precision
mkdir -p "$out"
make M5=1 API_BUILD="$out" "$out/metalclover_shaders.hpp"
{
    echo 'static const char extra_shaders[] = R"MC_HALF('
    cat "$src/fine16.metal" "$src/coarse16.metal"
    echo ')MC_HALF";'
} > "$out/half_shaders.hpp"
xcrun clang++ -std=c++17 -O3 -ffp-contract=fast -Wall -Wextra -fobjc-arc -fblocks \
  -DACCELERATE_NEW_LAPACK -mcpu=apple-m5 -DMETALCLOVER_M5 -I. -I"$out" \
  "$src/precision.mm" -o "$out/precision" \
  -framework Metal -framework CoreGraphics -framework Foundation -framework Accelerate
