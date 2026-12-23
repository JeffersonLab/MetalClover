#!/bin/bash
set -eu
out=build/m5-bicg-batch
mkdir -p "$out"
make M5=1 API_BUILD="$out" "$out/metalclover_shaders.hpp"
xcrun clang++ -std=c++17 -O3 -ffp-contract=fast -Wall -Wextra -fobjc-arc -fblocks \
  -DACCELERATE_NEW_LAPACK -mcpu=apple-m5 -DMETALCLOVER_M5 -I. -I"$out" \
  results/m5-pro-bicg-batch/sweep.mm -o "$out/sweep" \
  -framework Metal -framework CoreGraphics -framework Foundation -framework Accelerate
