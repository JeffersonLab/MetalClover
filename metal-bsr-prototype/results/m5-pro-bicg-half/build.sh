#!/bin/bash
# From metal-bsr-prototype
set -eu
bin=build/m5-bicg-half
make M5=1 API_BUILD="$bin" library "$bin/api_contract_test"
xcrun clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -I. results/m5-pro-bicg-half/sweep.mm \
    -L"$bin" -lmetalclover -Wl,-rpath,"$PWD/$bin" -o "$bin/sweep" \
    -framework Metal -framework Foundation
xcrun clang++ -std=c++17 -O3 -Wall -Wextra -I. results/m5-pro-amg-fast/public.cc \
    -L"$bin" -lmetalclover -Wl,-rpath,"$PWD/$bin" -o "$bin/public"
