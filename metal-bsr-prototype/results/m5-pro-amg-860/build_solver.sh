#!/bin/bash
set -eu
bin=build/m5-amg-860
make M5=1 API_BUILD="$bin" "$bin/metalclover_shaders.hpp"
xcrun clang++ -std=c++17 -O3 -ffp-contract=fast -Wall -Wextra -fobjc-arc -fblocks \
    -DACCELERATE_NEW_LAPACK -mcpu=apple-m5 -DMETALCLOVER_M5 -I. -I"$bin" \
    -c results/m5-pro-amg-860/solver.mm -o "$bin/solver.o"
