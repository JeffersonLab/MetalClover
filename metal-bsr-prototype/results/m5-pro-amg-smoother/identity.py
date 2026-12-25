#!/usr/bin/env python3
"""CPU check of one unit-weight pre/post sweep on a synthetic chiral block.

The mixed case models rounded complex products, half LDL arithmetic, and
float hop sums and vector updates. Metal FMA rounding can differ.
"""

from math import sqrt
from random import Random
from struct import Struct


def rounded(fmt):
    pair = Struct(fmt * 2)
    return lambda x: complex(*pair.unpack(pair.pack(x.real, x.imag)))


def check(mixed):
    rng = Random(1011)
    q = rounded("e") if mixed else complex
    f = rounded("f") if mixed else complex
    scale = 256 if mixed else 1
    rows = range(6)

    def vector(size):
        return [f(size * complex(rng.uniform(-1, 1), rng.uniform(-1, 1))) for _ in rows]

    def block():
        # C = L D L†, with a unit lower triangular L and positive diagonal D.
        lower = [[q(x) for x in vector(0.08)[:i]] for i in rows]
        diag = [q(rng.uniform(1, 2)).real for _ in rows]

        def apply(x, solve=False):
            v = [q(t * scale) for t in x]
            w = v.copy()
            if solve:
                for i in rows:
                    for k in range(i):
                        w[i] = q(w[i] - q(lower[i][k] * w[k]))
                w = [q(w[i] / diag[i]) for i in rows]
                for i in reversed(rows):
                    for k in range(i + 1, 6):
                        w[i] = q(w[i] - q(lower[k][i].conjugate() * w[k]))
            else:
                for i in rows:
                    for k in range(i + 1, 6):
                        w[i] = q(w[i] + q(lower[k][i].conjugate() * v[k]))
                    w[i] = q(diag[i] * w[i])
                for i in reversed(rows):
                    for k in range(i):
                        w[i] = q(w[i] + q(lower[i][k] * w[k]))
            return [f(t / scale) for t in w]
        return apply

    def hop(h, x):
        y = [0j] * 6
        for i in rows:
            for k in rows:
                y[i] = f(y[i] + q(q(h[i][k]) * q(x[k] * scale)))
        return [f(t / scale) for t in y]

    def add(a, b, sign=1):
        return [f(x + sign * y) for x, y in zip(a, b)]

    def norm(x):
        return sqrt(sum(abs(t)**2 for t in x))

    odd, even = block(), block()
    eo, oe = [[vector(0.2) for _ in rows] for _ in range(2)]

    def K(x):
        return hop(oe, even(hop(eo, x), solve=True))

    def S(x):
        return add(odd(x), K(x), -1)

    pre, post = [], []
    for i in range(48):
        v = vector(2.0 ** -(i % 16))
        z0 = odd(v, solve=True)
        z = add(z0, vector((i // 16) * norm(v)))  # arbitrary prolonged correction
        pre.append(norm(add(add(v, S(z0), -1), K(z0), -1)) / norm(v))
        original = add(z, odd(add(v, S(z), -1), solve=True))
        simplified = odd(add(v, K(z)), solve=True)
        post.append(norm(add(original, simplified, -1)) / max(norm(v), norm(z)))

    mode = "FP16/32" if mixed else "FP64"
    print(f"{mode} maximum scaled errors   pre {max(pre):.3e}   post {max(post):.3e}")
    limit = 0.005 if mixed else 5e-15
    if not all(e < limit for e in pre + post):
        raise SystemExit(f"{mode} error exceeded {limit}")


if __name__ == "__main__":
    check(False)
    check(True)
