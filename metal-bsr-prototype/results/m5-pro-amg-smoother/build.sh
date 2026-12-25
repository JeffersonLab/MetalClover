#!/bin/bash
# Run from metal-bsr-prototype.
set -eu
bin=build/m5-amg-smoother
make M5=1 API_BUILD="$bin" library "$bin/api_contract_test"
xcrun clang++ -std=c++17 -O3 -ffp-contract=fast -Wall -Wextra -fobjc-arc -fblocks \
    -DACCELERATE_NEW_LAPACK -mcpu=apple-m5 -DMETALCLOVER_M5 -I. -I"$bin" \
    results/m5-pro-amg-arnoldi/sweep.mm -o "$bin/sweep" \
    -framework Metal -framework CoreGraphics -framework Foundation -framework Accelerate
