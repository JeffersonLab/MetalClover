#!/usr/bin/env python3
"""Embed the runtime Metal library so an installed dylib needs no source tree."""
from pathlib import Path
import sys
names = ('kernels.metal','bicgstab.metal','clover.metal','multigrid.metal',
         'sparse_coarse.metal','compact_clover.metal','mg_real_tune.metal',
         'packed_clover.metal','gauge12.metal')
root = Path(__file__).resolve().parent
source = '\n'.join((root / name).read_text() for name in names)
# Half arithmetic in the fine preconditioner. Widen the packed coarse
# matrices and transfer weights to float for their multiply-accumulates.
half = root / 'amg-half'
extra = '\n'.join((
    '#ifndef MC_HALF_MATH',
    '#define MC_HALF_MATH 1',
    '#endif',
    (half / 'fine16.metal').read_text(),
    (half / 'hop.metal').read_text(),
    '#undef MC_HALF_MATH',
    '#define MC_HALF_MATH 0',
    (half / 'coarse16.metal').read_text(),
    (half / 'coarse.metal').read_text(),
    (half / 'krylov.metal').read_text(),
    '#undef MC_HALF_MATH',
))
assert ')MC_SHADER"' not in source + extra
Path(sys.argv[1]).write_text(
    'namespace MetalCloverEnv {\n'
    'static const char metalclover_shader[] = R"MC_SHADER(\n' + source + ')MC_SHADER";\n'
    'static const char metalclover_half_shader[] = R"MC_SHADER(\n' + extra + '\n)MC_SHADER";\n'
    '} // namespace MetalCloverEnv\n')
