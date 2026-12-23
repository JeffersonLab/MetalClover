// Fine-grid Wilson hop with two unweighted SU(3) rows per link. The fermion
// boundary phase and anisotropic weights are applied to all three rows below.
struct CompactRect12Params {
  uint rows, time_stride, time_extent, antiperiodic;
  float spatial_weight;
};

inline float2 gauge12_conj(float2 z) { return float2(z.x, -z.y); }

kernel void compact_hop_rect12(device const float2 *links [[buffer(0)]],
                               device const uint *neighbors [[buffer(1)]],
                               device const uint *map [[buffer(2)]],
                               device const uint *perm [[buffer(3)]],
                               device const float2 *phase [[buffer(4)]],
                               device const float2 *x [[buffer(5)]],
                               device float2 *y [[buffer(6)]],
                               constant CompactRect12Params &p [[buffer(7)]],
                               uint gid [[thread_position_in_grid]]) {
  // One thread computes a complete color triplet at fixed spin and RHS.
  if (gid >= p.rows * 4 * RHS)
    return;
  const uint r = gid % RHS, q = gid / RHS, s = q % 4, row = q / 4;
  const uint site = map[row], time = site / p.time_stride;
  float2 sum[3] = {float2(0), float2(0), float2(0)};
  for (uint d = 0; d < 8; ++d) {
    uint mu = d / 2, n = neighbors[site * 8 + d], si = perm[mu * 4 + s];
    bool forward = d % 2 == 0;
    float2 ph = (forward ? -1.f : 1.f) * phase[mu * 4 + s];
    device const float2 *u = links + ((forward ? site : n) * 4 + mu) * 6;
    float2 a[9];
#pragma unroll
    for (uint k = 0; k < 6; ++k)
      a[k] = u[k];
    a[6] = gauge12_conj(cmul(a[1], a[5]) - cmul(a[2], a[4]));
    a[7] = gauge12_conj(cmul(a[2], a[3]) - cmul(a[0], a[5]));
    a[8] = gauge12_conj(cmul(a[0], a[4]) - cmul(a[1], a[3]));
    bool wrap = p.antiperiodic && mu == 3 &&
                (forward ? time == p.time_extent - 1 : time == 0);
    float scale = mu == 3 ? (wrap ? .5f : -.5f) : -.5f * p.spatial_weight;
#pragma unroll
    for (uint k = 0; k < 3; ++k) {
      uint base = (n / 2) * 12 + k * 4;
      float2 v = x[(base + s) * RHS + r] + cmul(ph, x[(base + si) * RHS + r]);
#pragma unroll
      for (uint c = 0; c < 3; ++c) {
        float2 z = forward ? a[c * 3 + k] : gauge12_conj(a[k * 3 + c]);
        sum[c] += cmul(z * scale, v);
      }
    }
  }
#pragma unroll
  for (uint c = 0; c < 3; ++c)
    y[(row * 12 + c * 4 + s) * RHS + r] = sum[c];
}
