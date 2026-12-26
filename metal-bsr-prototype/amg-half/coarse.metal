// sc_apply with binary16 matrix entries and FP32 vector data. Each float4
// carries two adjacent complex RHS. Preserve the original order of the two
// real FMAs and the two imaginary FMAs at every matrix entry.
inline float4 fast_sc_madd(float4 sum, float2 z, float4 x) {
  sum = fma(float4(z.x), x, sum);
  return fma(float4(-z.y, z.y, -z.y, z.y), x.yxwz, sum);
}

// The normal product uses aux for bottom-solver lane masks. The simplified
// level-1 smoother skips the diagonal block and uses aux for the post RHS.
template <bool smooth>
inline void fast_sc_product(device const uint *row, device const uint *col,
                            device const half2 *a, device const float2 *x,
                            device float2 *y, device const float2 *aux,
                            constant SCParams &p, uint gid) {
  // Keep the original scalar mapping for odd RHS counts or other block sizes.
  if ((RHS & 1u) || p.bs != 16) {
    if (gid >= p.n * RHS)
      return;
    uint r = gid % RHS, q = gid / RHS, ar = q / p.bs, i = q % p.bs;
    float2 sum = 0;
    if (smooth || !p.mode || aux[6 * RHS + r].x != 0) {
      for (uint e = row[ar]; e < row[ar + 1]; ++e) {
        if (smooth && col[e] == ar)
          continue;
        for (uint j = 0; j < p.bs; ++j) {
          float2 z = float2(a[(e * p.bs + i) * p.bs + j]);
          float2 v = x[(col[e] * p.bs + j) * RHS + r];
          sum.x = fma(z.x, v.x, sum.x);
          sum.x = fma(-z.y, v.y, sum.x);
          sum.y = fma(z.x, v.y, sum.y);
          sum.y = fma(z.y, v.x, sum.y);
        }
      }
    }
    y[gid] = smooth ? (p.mode ? aux[gid] - sum : -sum) : sum;
    return;
  }

  // A thread owns two consecutive matrix rows and two RHS. Each weight
  // feeds both RHS. Each input vector load feeds both rows. The first
  // quarter of the standard dispatch covers all output tiles.
  const uint pairs = (RHS + 1u) / 2u;
  if (gid >= (p.n / 2u) * pairs)
    return;
  const uint pair = gid % pairs, q = gid / pairs;
  const uint ar = q / 8u, i = 2u * (q % 8u);
  const uint dst = 2u * q * pairs + pair;
  // Offset-zero Metal buffers, even RHS count and dense 16-wide blocks
  // guarantee alignment. Reinterpreting the views requires no repacking.
  device const half4 *weights = reinterpret_cast<device const half4 *>(a);
  device const float4 *src = reinterpret_cast<device const float4 *>(x);
  device float4 *out = reinterpret_cast<device float4 *>(y);
  bool left = true, right = true;
  if (!smooth && p.mode) {
    left = aux[6 * RHS + 2 * pair].x != 0;
    right = aux[6 * RHS + 2 * pair + 1].x != 0;
    if (!left && !right) {
      out[dst] = 0;
      out[dst + pairs] = 0;
      return;
    }
  }

  float4 s0 = 0, s1 = 0;
  const uint end = row[ar + 1];
  for (uint e = row[ar]; e < end; ++e) {
    if (smooth && col[e] == ar)
      continue;
    device const half4 *block = weights + e * 128u + i * 8u;
    device const float4 *v = src + col[e] * 16u * pairs + pair;
#pragma unroll
    for (uint j = 0; j < 8; ++j) {
      const float4 z0 = float4(block[j]), z1 = float4(block[8 + j]);
      const float4 x0 = v[(2 * j) * pairs], x1 = v[(2 * j + 1) * pairs];
      s0 = fast_sc_madd(s0, z0.xy, x0);
      s1 = fast_sc_madd(s1, z1.xy, x0);
      s0 = fast_sc_madd(s0, z0.zw, x1);
      s1 = fast_sc_madd(s1, z1.zw, x1);
    }
  }
  if (smooth) {
    device const float4 *r = reinterpret_cast<device const float4 *>(aux);
    out[dst] = p.mode ? r[dst] - s0 : -s0;
    out[dst + pairs] = p.mode ? r[dst + pairs] - s1 : -s1;
    return;
  }
  // Mask each member independently, including a possible NaN in a finished
  // column. The other member's products never mix with its neighbor.
  if (!left) {
    s0.xy = float2(0);
    s1.xy = float2(0);
  }
  if (!right) {
    s0.zw = float2(0);
    s1.zw = float2(0);
  }
  out[dst] = s0;
  out[dst + pairs] = s1;
}

kernel void fast_sc_apply(
    device const uint *row [[buffer(0)]], device const uint *col [[buffer(1)]],
    device const half2 *a [[buffer(2)]], device const float2 *x [[buffer(3)]],
    device float2 *y [[buffer(4)]], device const float2 *scalars [[buffer(5)]],
    constant SCParams &p [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  fast_sc_product<false>(row, col, a, x, y, scalars, p, gid);
}

kernel void fast_sc_smooth(
    device const uint *row [[buffer(0)]], device const uint *col [[buffer(1)]],
    device const half2 *a [[buffer(2)]], device const float2 *x [[buffer(3)]],
    device float2 *y [[buffer(4)]], device const float2 *r [[buffer(5)]],
    constant SCParams &p [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  fast_sc_product<true>(row, col, a, x, y, r, p, gid);
}
