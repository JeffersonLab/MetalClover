// Scaled binary16 V and Z. Arnoldi and its final combination must see the
// same preconditioned vectors, so round zcur to the value later read from Z.
kernel void hk_store(device float2 *x [[buffer(0)]],
                     device half2 *stack [[buffer(1)]],
                     constant GMParams &p [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
  if (i < p.components * RHS && p.stage == 0) {
    half2 z = half2(x[i] * 256.f);
    stack[size_t(p.k) * p.components * RHS + i] = z;
    x[i] = float2(z) / 256.f;
  }
}
kernel void hk_extract(device const half2 *stack [[buffer(0)]],
                       device float2 *x [[buffer(1)]],
                       constant GMParams &p [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
  if (i < p.components * RHS)
    x[i] = float2(stack[size_t(p.k) * p.components * RHS + i]) / 256.f;
}
kernel void hk_normalize(device const float2 *x [[buffer(0)]],
                         device half2 *stack [[buffer(1)]],
                         device const float *factor [[buffer(2)]],
                         constant GMParams &p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  if (i < p.components * RHS)
    stack[size_t(p.k) * p.components * RHS + i] =
        half2(x[i] * (factor[i % RHS] * 256.f));
}
kernel void hk_orthogonalize(device const half2 *stack [[buffer(0)]],
                             device const float2 *h [[buffer(1)]],
                             device float2 *w [[buffer(2)]],
                             constant GMParams &p [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
  if (i >= p.components * RHS)
    return;
  float2 z = w[i];
  for (uint k = 0; k < p.k; ++k)
    z -= cmul(float2(stack[size_t(k) * p.components * RHS + i]),
              h[k * RHS + i % RHS] / 256.f);
  w[i] = z;
}
kernel void hk_combine(device const half2 *stack [[buffer(0)]],
                       device const float2 *y [[buffer(1)]],
                       device float2 *delta [[buffer(2)]],
                       constant GMParams &p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
  if (i >= p.components * RHS)
    return;
  float2 z = delta[i];
  for (uint k = 0; k < p.k; ++k)
    z += cmul(float2(stack[size_t(k) * p.components * RHS + i]),
              y[k * RHS + i % RHS] / 256.f);
  delta[i] = z;
}

// Interleaving the partial sums makes neighboring threads load adjacent values.
template <typename T>
inline float2 fast_dot(device const T *stack, device const float2 *w,
                       constant GMParams &p, uint i) {
  uint n = p.parts * RHS, k = i / n;
  device const T *v = stack + size_t(k) * p.components * RHS;
  float2 z = 0;
  for (uint q = i % n; q < p.components * RHS; q += n) {
    float2 a = float2(v[q]), b = w[q];
    z.x = fma(a.x, b.x, z.x);
    z.x = fma(a.y, b.y, z.x);
    z.y = fma(a.x, b.y, z.y);
    z.y = fma(-a.y, b.x, z.y);
  }
  return z;
}
kernel void hk_dots(device const half2 *stack [[buffer(0)]],
                    device const float2 *w [[buffer(1)]],
                    device float2 *partial [[buffer(2)]],
                    constant GMParams &p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
  if (i < p.k * p.parts * RHS)
    partial[i] = fast_dot(stack, w, p, i) / 256.f;
}
// Compute up to four basis projections of a single RHS together. Preserve
// fast_dot's accumulation order and the partial layout expected by fk_reduce.
kernel void hk_dots_tile(device const half2 *stack [[buffer(0)]],
                         device const float2 *w [[buffer(1)]],
                         device float2 *partial [[buffer(2)]],
                         constant GMParams &p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  const uint n = p.parts * RHS, k = 4 * (i / n), lane = i % n;
  if (k >= p.k)
    return;
  const uint stride = p.components * RHS;
  float2 z[4] = {float2(0), float2(0), float2(0), float2(0)};
  for (uint q = lane; q < stride; q += n) {
    const float2 b = w[q];
#pragma unroll
    for (uint j = 0; j < 4; ++j)
      if (k + j < p.k) {
        float2 a = float2(stack[size_t(k + j) * stride + q]);
        z[j].x = fma(a.x, b.x, z[j].x);
        z[j].x = fma(a.y, b.y, z[j].x);
        z[j].y = fma(a.x, b.y, z[j].y);
        z[j].y = fma(-a.y, b.x, z[j].y);
      }
  }
  for (uint j = 0; j < 4 && k + j < p.k; ++j)
    partial[(k + j) * n + lane] = z[j] / 256.f;
}
kernel void fk_dots(device const float2 *stack [[buffer(0)]],
                    device const float2 *w [[buffer(1)]],
                    device float2 *partial [[buffer(2)]],
                    constant GMParams &p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
  if (i < p.k * p.parts * RHS)
    partial[i] = fast_dot(stack, w, p, i);
}
kernel void fk_norm(device const float2 *x [[buffer(0)]],
                    device float *partial [[buffer(1)]],
                    constant GMParams &p [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
  if (i >= p.parts * RHS)
    return;
  float sum = 0;
  for (uint q = i; q < p.components * RHS; q += p.parts * RHS) {
    float2 z = x[q];
    sum = fma(z.x, z.x, sum);
    sum = fma(z.y, z.y, sum);
  }
  partial[i] = sum;
}

// One 128-thread group per output, with four SIMD groups on Apple M5.
kernel void fk_reduce(device const float2 *partial [[buffer(0)]],
                      device float2 *coefficients [[buffer(1)]],
                      device float2 *h [[buffer(2)]],
                      constant GMParams &p [[buffer(3)]],
                      uint i [[threadgroup_position_in_grid]],
                      uint l [[thread_index_in_threadgroup]]) {
  threadgroup float2 tmp[4];
  uint k = i / RHS, r = i % RHS;
  float2 sum = 0;
  for (uint j = l; j < p.parts; j += 128)
    sum += partial[(k * p.parts + j) * RHS + r];
  sum = simd_sum(sum);
  if (l % 32 == 0)
    tmp[l / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (l == 0) {
    sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    coefficients[i] = sum;
    h[i] = p.stage == 0 ? sum : h[i] + sum;
  }
}
kernel void fk_norm_reduce(device const float *partial [[buffer(0)]],
                           device float *norms [[buffer(1)]],
                           constant GMParams &p [[buffer(2)]],
                           uint r [[threadgroup_position_in_grid]],
                           uint l [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[4];
  float sum = 0;
  for (uint j = l; j < p.parts; j += 128)
    sum += partial[j * RHS + r];
  sum = simd_sum(sum);
  if (l % 32 == 0)
    tmp[l / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (l == 0)
    norms[r] = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
}
