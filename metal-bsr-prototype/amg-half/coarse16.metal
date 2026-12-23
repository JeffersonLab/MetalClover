// Appended to the stock Metal library. Both modes read packed half2
// coefficients. The FP16-math mode rounds the scaled input and each complex
// product to half. Accumulations and communication between kernels always use
// float2.
inline float2 mc_product(half2 w, float2 x) {
#if MC_HALF_MATH
  half2 z = half2(256.f * x);
  half2 product = half2(fma(w.x, z.x, -w.y * z.y), fma(w.x, z.y, w.y * z.x));
  return float2(product) * (1.f / 256.f);
#else
  return cmul(float2(w), x);
#endif
}

kernel void mg3_restrict_fp16(device const float2 *x [[buffer(0)]],
                              device const half2 *basis [[buffer(1)]],
                              device const uint *offsets [[buffer(2)]],
                              device const uint *sites [[buffer(3)]],
                              device float2 *y [[buffer(4)]],
                              constant MG3Params &p [[buffer(5)]],
                              uint gid [[thread_position_in_grid]]) {
  if (gid >= p.coarse * RHS)
    return;
  uint r = gid % RHS, row = gid / RHS, ag = row / (2 * p.nvec),
       ch = row % (2 * p.nvec) / p.nvec, v = row % p.nvec;
  float2 sum = 0;
  for (uint j = offsets[ag]; j < offsets[ag + 1]; ++j)
    for (uint q = 0; q < p.inbs; ++q) {
      uint c = p.spin ? q % 4 / 2 : q / (p.inbs / 2);
      if (c == ch) {
        uint i = sites[j] * p.inbs + q;
        half2 w = basis[i * p.nvec + v];
        w.y = -w.y;
        sum += mc_product(w, x[i * RHS + r]);
      }
    }
  y[gid] = sum;
}

kernel void mg3_prolong_fp16(device const float2 *x [[buffer(0)]],
                             device const half2 *basis [[buffer(1)]],
                             device const uint *aggregate [[buffer(2)]],
                             device float2 *y [[buffer(3)]],
                             constant MG3Params &p [[buffer(4)]],
                             uint gid [[thread_position_in_grid]]) {
  if (gid >= p.rows * p.inbs * RHS)
    return;
  uint q = gid / RHS, r = gid % RHS,
       ch = p.spin ? q % 4 / 2 : (q % p.inbs) / (p.inbs / 2),
       base = aggregate[q / p.inbs] * 2 * p.nvec + ch * p.nvec;
  float2 sum = 0;
  for (uint v = 0; v < p.nvec; ++v)
    sum += mc_product(basis[q * p.nvec + v], x[(base + v) * RHS + r]);
  y[gid] += sum;
}

// This smoother is used only on level 1, the 16-component block grid.
kernel void mg3_diagonal_fp16(device const half2 *a [[buffer(0)]],
                              device const float2 *x [[buffer(1)]],
                              device float2 *y [[buffer(2)]],
                              constant MG3Params &p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
  if (gid >= p.rows * p.inbs * RHS)
    return;
  uint r = gid % RHS, q = gid / RHS, site = q / p.inbs, i = q % p.inbs;
  float2 sum = 0;
  for (uint k = 0; k < p.inbs; ++k)
    sum += mc_product(a[(site * p.inbs + i) * p.inbs + k],
                      x[(site * p.inbs + k) * RHS + r]);
  y[gid] = sum;
}

kernel void sc_apply_fp16(
    device const uint *row [[buffer(0)]], device const uint *col [[buffer(1)]],
    device const half2 *a [[buffer(2)]], device const float2 *x [[buffer(3)]],
    device float2 *y [[buffer(4)]], device const float2 *scalars [[buffer(5)]],
    constant SCParams &p [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= p.n * RHS)
    return;
  uint r = gid % RHS, q = gid / RHS, ar = q / p.bs, i = q % p.bs;
  float2 sum = 0;
  if (p.mode && scalars[6 * RHS + r].x == 0) {
    y[gid] = 0;
    return;
  }
  for (uint e = row[ar]; e < row[ar + 1]; ++e)
    for (uint j = 0; j < p.bs; ++j) {
      half2 w = a[(e * p.bs + i) * p.bs + j];
      float2 v = x[(col[e] * p.bs + j) * RHS + r];
#if MC_HALF_MATH
      sum += mc_product(w, v);
#else
      float2 z = float2(w);
      sum.x = fma(z.x, v.x, sum.x);
      sum.x = fma(-z.y, v.y, sum.x);
      sum.y = fma(z.x, v.y, sum.y);
      sum.y = fma(z.y, v.x, sum.y);
#endif
    }
  y[gid] = sum;
}

kernel void sc_diagonal_fp16(device const half2 *a [[buffer(0)]],
                             device const float2 *x [[buffer(1)]],
                             device float2 *y [[buffer(2)]],
                             constant SCParams &p [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
  if (gid >= p.n * RHS)
    return;
  uint r = gid % RHS, q = gid / RHS, ar = q / p.bs, i = q % p.bs;
  float2 sum = 0;
  for (uint j = 0; j < p.bs; ++j)
    sum +=
        mc_product(a[(ar * p.bs + i) * p.bs + j], x[(ar * p.bs + j) * RHS + r]);
  y[gid] = sum;
}
