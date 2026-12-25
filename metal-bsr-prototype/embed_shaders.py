#!/usr/bin/env python3
"""Generate the embedded shader header or the mixed AMG source for offline checks."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--mixed-source', action='store_true',
                    help='emit the Metal source used by mixed-precision AMG')
parser.add_argument('output', type=Path)
args = parser.parse_args()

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
# Preserve the exact strings concatenated by the mixed AMG context.
source = '\n' + source
extra = '\n' + extra + '\n'
assert ')MC_SHADER"' not in source + extra
if args.mixed_source:
    args.output.write_text(source + extra)
else:
    args.output.write_text(
        'namespace MetalCloverEnv {\n'
        'static const char metalclover_shader[] = R"MC_SHADER(' + source + ')MC_SHADER";\n'
        'static const char metalclover_half_shader[] = R"MC_SHADER(' + extra + ')MC_SHADER";\n'
        '} // namespace MetalCloverEnv\n')
