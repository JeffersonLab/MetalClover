#!/bin/bash
set -eu
src=results/m5-pro-amg-fast
prec=results/m5-pro-amg-precision
out=build/m5-amg-fast
mkdir -p "$out"
make M5=1 API_BUILD="$out" "$out/metalclover_shaders.hpp"
{
    echo 'static const char extra_shaders[] = R"MC_HALF('
    cat "$prec/fine16.metal" "$prec/coarse16.metal" "$src/hop.metal" "$src/coarse.metal" "$src/krylov.metal"
    echo ')MC_HALF";'
} > "$out/half_shaders.hpp"
xcrun clang++ -std=c++17 -O3 -ffp-contract=fast -Wall -Wextra -fobjc-arc -fblocks \
  -DACCELERATE_NEW_LAPACK -mcpu=apple-m5 -DMETALCLOVER_M5 -I. -I"$out" \
  "$src/fast.mm" -o "$out/fast" \
  -framework Metal -framework CoreGraphics -framework Foundation -framework Accelerate
