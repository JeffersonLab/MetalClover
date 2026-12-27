#!/bin/bash
# Run from metal-bsr-prototype. Pass CHROMA_CONFIG and CHROMA_SOURCE to use
# another matching FP64 installation, as for Makefile.production.
set -euo pipefail
root=${CHROMAFORM_ROOT:-"$HOME/Downloads/chromaform.devel-datalib-reorg"}
src=${CHROMA_SOURCE:-"$root/src/chroma-devel-datalib-reorg"}
config=${CHROMA_CONFIG:-}
if [[ -z "$config" ]]; then
    configs=("$root"/install/chroma-devel-datalib-reorg-*-double-nd4-*/bin/chroma-config)
    if [[ ${#configs[@]} == 1 && -x "${configs[0]}" ]]; then
        config=${configs[0]}
    else
        config=chroma-config
    fi
fi
mkdir -p build/m5-amg-860
"$("$config" --cxx)" $("$config" --cxxflags) -DBASE_PRECISION=64 \
    -I. -I"$src/lib" results/m5-pro-amg-860/stream.cc \
    "$src/lib/io/aniso_io.cc" \
    "$src/lib/actions/ferm/fermacts/clover_fermact_params_w.cc" \
    "$src/lib/actions/ferm/linop/unprec_clover_linop_w.cc" \
    "$src/lib/util/gauge/stout_utils.cc" build/m5-amg-860/solver.o \
    -framework Metal -framework Foundation -framework Accelerate -framework CoreGraphics \
    -o build/m5-amg-860/stream $("$config" --ldflags) $("$config" --libs)
