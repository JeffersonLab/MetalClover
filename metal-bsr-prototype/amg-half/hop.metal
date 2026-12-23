// Triplet Wilson hops. Append after the stock shader library and fine16.metal.
// One thread projects the three input colors once per neighbor, then computes
// all three output colors at a fixed spin and RHS. Sum in FP32 in d,k order.
template <typename V> inline V triplet_mul(V a, V b) {
  return V(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

template <typename V> inline V triplet_conj(V a) { return V(a.x, -a.y); }

template <typename V, typename Stored, bool two_rows>
inline void triplet_hop(device const Stored *links,
                        device const uint *neighbors, device const uint *map,
                        device const uint *perm, device const float2 *phase,
                        device const float2 *x, device float2 *y, uint rows,
                        uint time_stride, uint time_extent, uint antiperiodic,
                        float spatial_weight, float spinor_scale,
                        float inverse_scale, uint gid) {
  if (gid >= rows * 4 * RHS)
    return;
  const uint r = gid % RHS, q = gid / RHS, s = q % 4, row = q / 4;
  const uint site = map[row], last_slice = (time_extent - 1) * time_stride;
  float2 sum[3] = {float2(0), float2(0), float2(0)};
  for (uint mu = 0; mu < 4; ++mu) {
    const uint si = perm[mu * 4 + s];
    const V ph = V(phase[mu * 4 + s]);
    // The two passes use fixed matrix indexing for U and U-dagger.
#pragma unroll
    for (uint back = 0; back < 2; ++back) {
      const uint n = neighbors[site * 8 + 2 * mu + back];
      const uint link = (back ? n : site) * 4 + mu;
      device const Stored *u = links + link * (two_rows ? 6 : 9);
      V a[9];
#pragma unroll
      for (uint i = 0; i < (two_rows ? 6u : 9u); ++i)
        a[i] = V(u[i]);
      if (two_rows) {
        // These rows are unphased SU(3). Restore the last row before applying
        // either the boundary sign or the spatial anisotropy.
        a[6] = triplet_conj(triplet_mul(a[1], a[5]) - triplet_mul(a[2], a[4]));
        a[7] = triplet_conj(triplet_mul(a[2], a[3]) - triplet_mul(a[0], a[5]));
        a[8] = triplet_conj(triplet_mul(a[0], a[4]) - triplet_mul(a[1], a[3]));
      }
      const bool wrap = antiperiodic && mu == 3 &&
                        (back ? site < time_stride : site >= last_slice);
      const float weight =
          mu == 3 ? (wrap ? .5f : -.5f) : -.5f * spatial_weight;
      const V scale = V(float2(weight));
      const V gamma = back ? ph : -ph;
      const uint base = (n / 2) * 12 * RHS + r;
#pragma unroll
      for (uint k = 0; k < 3; ++k) {
        const uint idx = base + (k * 4) * RHS;
        const V v = V(x[idx + s * RHS] * spinor_scale) +
                    triplet_mul(gamma, V(x[idx + si * RHS] * spinor_scale));
#pragma unroll
        for (uint c = 0; c < 3; ++c) {
          const V z = back ? triplet_conj(a[k * 3 + c]) : a[c * 3 + k];
          sum[c] += float2(triplet_mul(z * scale, v));
        }
      }
    }
  }
#pragma unroll
  for (uint c = 0; c < 3; ++c)
    y[(row * 12 + c * 4 + s) * RHS + r] = sum[c] * inverse_scale;
}

#if MC_HALF_MATH
constant float triplet_scale = 256.f;
constant float triplet_inverse = 1.f / 256.f;
#else
constant float triplet_scale = 1.f;
constant float triplet_inverse = 1.f;
#endif

kernel void fast12(device const half2 *links [[buffer(0)]],
                   device const uint *neighbors [[buffer(1)]],
                   device const uint *map [[buffer(2)]],
                   device const uint *perm [[buffer(3)]],
                   device const float2 *phase [[buffer(4)]],
                   device const float2 *x [[buffer(5)]],
                   device float2 *y [[buffer(6)]],
                   constant CompactRect12Params &p [[buffer(7)]],
                   uint gid [[thread_position_in_grid]]) {
  triplet_hop<mc16_complex, half2, true>(
      links, neighbors, map, perm, phase, x, y, p.rows, p.time_stride,
      p.time_extent, p.antiperiodic, p.spatial_weight, triplet_scale,
      triplet_inverse, gid);
}

// Both 18-real formats already contain the spatial hopping weights.
kernel void fast18(device const half2 *links [[buffer(0)]],
                   device const uint *neighbors [[buffer(1)]],
                   device const uint *map [[buffer(2)]],
                   device const uint *perm [[buffer(3)]],
                   device const float2 *phase [[buffer(4)]],
                   device const float2 *x [[buffer(5)]],
                   device float2 *y [[buffer(6)]],
                   constant CompactRectParams &p [[buffer(7)]],
                   uint gid [[thread_position_in_grid]]) {
  triplet_hop<mc16_complex, half2, false>(
      links, neighbors, map, perm, phase, x, y, p.rows, p.time_stride,
      p.time_extent, p.antiperiodic, 1.f, triplet_scale, triplet_inverse, gid);
}

kernel void fast32(device const float2 *links [[buffer(0)]],
                   device const uint *neighbors [[buffer(1)]],
                   device const uint *map [[buffer(2)]],
                   device const uint *perm [[buffer(3)]],
                   device const float2 *phase [[buffer(4)]],
                   device const float2 *x [[buffer(5)]],
                   device float2 *y [[buffer(6)]],
                   constant CompactRectParams &p [[buffer(7)]],
                   uint gid [[thread_position_in_grid]]) {
  triplet_hop<float2, float2, false>(links, neighbors, map, perm, phase, x, y,
                                     p.rows, p.time_stride, p.time_extent,
                                     p.antiperiodic, 1.f, 1.f, 1.f, gid);
}
