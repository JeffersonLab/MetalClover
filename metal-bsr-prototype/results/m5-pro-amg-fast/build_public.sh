#!/bin/bash
set -eu
bin=build/m5-amg-half
make M5=1 API_BUILD="$bin" library "$bin/api_contract_test"
xcrun clang++ -std=c++17 -O3 -Wall -Wextra -I. results/m5-pro-amg-fast/public.cc \
    -L"$bin" -lmetalclover -Wl,-rpath,"$PWD/$bin" -o "$bin/public"
xcrun clang++ -x objective-c++ -std=c++17 -O3 -ffp-contract=fast -Wall -Wextra \
    -fobjc-arc -fblocks -DACCELERATE_NEW_LAPACK -mcpu=apple-m5 -DMETALCLOVER_M5 \
    -DMC_FIXED32 -I. -I"$bin" results/m5-pro-amg-fast/public.cc -o "$bin/fixed32" \
    -framework Metal -framework CoreGraphics -framework Foundation -framework Accelerate
