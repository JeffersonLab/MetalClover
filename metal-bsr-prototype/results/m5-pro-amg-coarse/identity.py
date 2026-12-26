#!/usr/bin/env python3
"""CPU check of the two level-1 unit-weight block Jacobi identities.

Three sorted block rows put the diagonal first, middle and last. Synthetic
corrections stand in for prolongation. The mixed model approximates Metal
rounding and does not test GPU indexing, transfers or solver convergence.
"""

from math import sqrt
from random import Random
from struct import Struct


def inverse(a):
    """Invert a well-conditioned synthetic diagonal block in FP64."""
    n = len(a)
    b = [row + [int(i == j) for j in range(n)] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda j: abs(b[j][i]))
        b[i], b[p] = b[p], b[i]
        b[i] = [z / b[i][i] for z in b[i]]
        for j in range(n):
            if i != j:
                b[j] = [x - b[j][i] * y for x, y in zip(b[j], b[i])]
    return [row[n:] for row in b]


def rounded(fmt):
    pair = Struct(fmt * 2)
    return lambda z: complex(*pair.unpack(pair.pack(z.real, z.imag)))


def check(mixed):
    rng = Random(1011)
    bs = 16
    n = 3 * bs
    f = rounded("f") if mixed else complex
    half = rounded("e") if mixed else complex

    def sample():
        return complex(rng.uniform(-1, 1), rng.uniform(-1, 1))

    # As in BlockMatrix::finish, invert before packing A and D^{-1} separately.
    a = [[(1.5 if i == j else 0) + 0.04 * sample() for j in range(n)] for i in range(n)]
    inv = []
    for k in range(0, n, bs):
        inv.extend(inverse([row[k:k+bs] for row in a[k:k+bs]]))
    a = [[half(f(z)) for z in row] for row in a]
    inv = [[half(f(z)) for z in row] for row in inv]

    def product(x, off=False):
        y = []
        for i, row in enumerate(a):
            s = 0j
            for j, w in enumerate(row):
                if off and i // bs == j // bs:
                    continue
                # fast_sc_apply accumulates the two terms separately.
                s = f(f(s + w.real * x[j]) + (1j * w.imag) * x[j])
            y.append(s)
        return y

    def solve(x):
        y = []
        for i, row in enumerate(inv):
            start = i // bs * bs
            s = 0j
            for w, v in zip(row, x[start:start+bs]):
                s = f(s + f(w.real * v + f((1j * w.imag) * v)))
            y.append(s)
        return y

    def add(x, y, sign=1):
        return [f(a + sign * b) for a, b in zip(x, y)]

    def norm(x):
        return sqrt(sum(abs(z)**2 for z in x))

    pre, post = [], []
    for i in range(48):
        scale = 2.0 ** -(i % 16)
        v = [f(scale * sample()) for _ in range(n)]
        z0 = solve(v)
        z = add(z0, [f((i // 16) * scale * sample()) for _ in range(n)])
        # A = D + E. Compare v - Az0 with -Ez0 before restriction.
        pre.append(norm(add(add(v, product(z0), -1), product(z0, off=True))) / norm(v))
        original = add(z, solve(add(v, product(z), -1)))
        simplified = solve(add(v, product(z, off=True), -1))
        post.append(norm(add(original, simplified, -1)) / max(norm(v), norm(z)))

    mode = "FP16/32" if mixed else "FP64"
    print(f"{mode} maximum scaled errors   pre {max(pre):.3e}   post {max(post):.3e}")
    limit = 0.003 if mixed else 5e-15
    if not all(e < limit for e in pre + post):
        raise SystemExit(f"{mode} error exceeded {limit}")


if __name__ == "__main__":
    check(False)
    check(True)
