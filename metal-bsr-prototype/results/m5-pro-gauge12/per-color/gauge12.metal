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
  if (gid >= p.rows * 12 * RHS)
    return;
  uint r = gid % RHS, q = gid / RHS, s = q % 4, c = q / 4 % 3,
       site = map[q / 12], time = site / p.time_stride;
  uint j = c == 2 ? 0 : c + 1, k = c == 0 ? 2 : c - 1;
  float2 sum = 0;
  for (uint d = 0; d < 8; ++d) {
    uint mu = d / 2, n = neighbors[site * 8 + d], si = perm[mu * 4 + s];
    bool forward = d % 2 == 0;
    float2 ph = (forward ? -1.f : 1.f) * phase[mu * 4 + s];
    device const float2 *u = links + ((forward ? site : n) * 4 + mu) * 6;
    float2 a[3];
    if (forward) {
      if (c < 2) {
        a[0] = u[c * 3];
        a[1] = u[c * 3 + 1];
        a[2] = u[c * 3 + 2];
      } else {
        // U[2,:] = conjugate(U[0,:] cross U[1,:]).
        float2 x0 = u[0], x1 = u[1], x2 = u[2];
        float2 y0 = u[3], y1 = u[4], y2 = u[5];
        a[0] = gauge12_conj(cmul(x1, y2) - cmul(x2, y1));
        a[1] = gauge12_conj(cmul(x2, y0) - cmul(x0, y2));
        a[2] = gauge12_conj(cmul(x0, y1) - cmul(x1, y0));
      }
    } else {
      // Row c of U† needs only one cross-product component. The two
      // conjugations on that component cancel.
      a[0] = gauge12_conj(u[c]);
      a[1] = gauge12_conj(u[3 + c]);
      a[2] = cmul(u[j], u[3 + k]) - cmul(u[k], u[3 + j]);
    }
    bool wrap = p.antiperiodic && mu == 3 &&
                (forward ? time == p.time_extent - 1 : time == 0);
    float scale = mu == 3 ? (wrap ? .5f : -.5f) : -.5f * p.spatial_weight;
#pragma unroll
    for (uint color = 0; color < 3; ++color) {
      uint base = (n / 2) * 12 + color * 4;
      float2 v = x[(base + s) * RHS + r] + cmul(ph, x[(base + si) * RHS + r]);
      sum += cmul(a[color] * scale, v);
    }
  }
  y[gid] = sum;
}
