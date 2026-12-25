// Append after the stock shaders. Only the fine V-cycle uses these kernels.
// Both variants store gauge links and packed LDL factors in binary16.
// Scale normalized vectors locally to protect small entries in half arithmetic.
#if MC_HALF_MATH
typedef half mc16_real;
typedef half2 mc16_complex;
inline mc16_complex mc16_load(float2 z) { return half2(z * 256.0f); }
inline float2 mc16_unscale(float2 z) { return z * (1.0f / 256.0f); }
#else
typedef float mc16_real;
typedef float2 mc16_complex;
inline mc16_complex mc16_load(float2 z) { return z; }
inline float2 mc16_unscale(float2 z) { return z; }
#endif

inline mc16_complex mc16_mul(mc16_complex a, mc16_complex b) {
  return mc16_complex(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

kernel void compact_hop_rect_fp16(device const half2 *links [[buffer(0)]],
                                  device const uint *neighbors [[buffer(1)]],
                                  device const uint *map [[buffer(2)]],
                                  device const uint *perm [[buffer(3)]],
                                  device const float2 *phase [[buffer(4)]],
                                  device const float2 *x [[buffer(5)]],
                                  device float2 *y [[buffer(6)]],
                                  constant CompactRectParams &p [[buffer(7)]],
                                  uint gid [[thread_position_in_grid]]) {
  if (gid >= p.rows * 12 * RHS)
    return;
  uint r = gid % RHS, q = gid / RHS, s = q % 4, c = q / 4 % 3,
       site = map[q / 12], time = site / p.time_stride;
  float2 sum = 0;
  for (uint d = 0; d < 8; ++d) {
    uint mu = d / 2, n = neighbors[site * 8 + d], si = perm[mu * 4 + s];
    bool f = d % 2 == 0;
    mc16_complex ph = mc16_complex(phase[mu * 4 + s]);
    if (f)
      ph = -ph;
    bool wrap = p.antiperiodic && mu == 3 &&
                ((f && time == p.time_extent - 1) || (!f && time == 0));
    mc16_real scale = mc16_real(wrap ? .5f : -.5f);
    for (uint k = 0; k < 3; ++k) {
      uint idx = ((f ? site : n) * 4 + mu) * 9 + (f ? c * 3 + k : k * 3 + c);
      mc16_complex a = mc16_complex(links[idx]);
      if (!f)
        a.y = -a.y;
      a *= scale;
      uint base = (n / 2) * 12 + k * 4;
      mc16_complex v = mc16_load(x[(base + s) * RHS + r]) +
                       mc16_mul(ph, mc16_load(x[(base + si) * RHS + r]));
      // Preserve FP32 accumulation across all eight directions and three
      // colors.
      sum += float2(mc16_mul(a, v));
    }
  }
  y[gid] = mc16_unscale(sum);
}

inline mc16_complex mc16_lower(device const half *f, uint i, uint j) {
  uint p = 6 + i * (i - 1) + 2 * j;
  return mc16_complex(mc16_real(f[p]), mc16_real(f[p + 1]));
}

// Each thread handles one six-component chiral block in one RHS.
template <bool sum>
inline void mc16_ldl_block(device const half *a, device const float2 *x,
                           device float2 *y, uint rows, uint gid, bool solve,
                           float beta, device const float2 *add) {
  uint block = gid / RHS, site = block / 2, ch = block % 2, r = gid % RHS;
  if (site >= rows)
    return;
  device const half *f = a + size_t(block) * 36;
  mc16_complex v[6], w[6];
  for (uint i = 0; i < 6; ++i) {
    size_t index = ldl6_index(site, ch, r, i);
    v[i] = mc16_load(sum ? x[index] + add[index] : x[index]);
  }
  if (solve) {
    // Forward solve with L, diagonal solve with D, backward solve with L†.
    for (uint i = 0; i < 6; ++i) {
      mc16_complex z = v[i];
      for (uint k = 0; k < i; ++k)
        z -= mc16_mul(mc16_lower(f, i, k), w[k]);
      w[i] = z;
    }
    for (uint i = 0; i < 6; ++i)
      w[i] /= mc16_real(f[i]);
    for (int i = 5; i >= 0; --i) {
      mc16_complex z = w[i];
      for (uint k = uint(i) + 1; k < 6; ++k) {
        mc16_complex l = mc16_lower(f, k, uint(i));
        l.y = -l.y;
        z -= mc16_mul(l, w[k]);
      }
      w[i] = z;
    }
  } else {
    // Form D L† x before the final multiplication by L.
    for (uint i = 0; i < 6; ++i) {
      mc16_complex z = v[i];
      for (uint k = i + 1; k < 6; ++k) {
        mc16_complex l = mc16_lower(f, k, i);
        l.y = -l.y;
        z += mc16_mul(l, v[k]);
      }
      w[i] = mc16_real(f[i]) * z;
    }
  }
  for (uint i = 0; i < 6; ++i) {
    size_t index = ldl6_index(site, ch, r, i);
    mc16_complex z = w[i];
    if (!solve)
      for (uint k = 0; k < i; ++k)
        z += mc16_mul(mc16_lower(f, i, k), w[k]);
    // The other Schur term is already in FP32 and at the original scale.
    float2 result = mc16_unscale(float2(z));
    if (beta != 0)
      result = fma(float2(beta), y[index], result);
    y[index] = result;
  }
}

kernel void clover_ldl_multiply_block_fp16(
    device const half *a [[buffer(0)]], device const float2 *x [[buffer(1)]],
    device float2 *y [[buffer(2)]], constant CloverParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  mc16_ldl_block<false>(a, x, y, p.rows, gid, false, p.beta, x);
}

kernel void clover_ldl_solve_block_fp16(device const half *a [[buffer(0)]],
                                        device const float2 *x [[buffer(1)]],
                                        device float2 *y [[buffer(2)]],
                                        constant CloverParams &p [[buffer(3)]],
                                        uint gid [[thread_position_in_grid]]) {
  mc16_ldl_block<false>(a, x, y, p.rows, gid, true, 0, x);
}

kernel void mg3_diagonal_ldl_solve_block_fp16(
    device const half *a [[buffer(0)]], device const float2 *x [[buffer(1)]],
    device float2 *y [[buffer(2)]], constant MG3Params &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  mc16_ldl_block<false>(a, x, y, p.rows, gid, true, 0, x);
}

// Add the original RHS and the two-hop term in FP32, then perform the
// ordinary scaled half solve without an intermediate global vector.
kernel void mg3_diagonal_ldl_solve_sum_fp16(
    device const half *a [[buffer(0)]], device const float2 *x [[buffer(1)]],
    device const float2 *r [[buffer(2)]], device float2 *y [[buffer(3)]],
    constant MG3Params &p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  mc16_ldl_block<true>(a, x, y, p.rows, gid, true, 0, r);
}
