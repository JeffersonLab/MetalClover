// Time-slice cyclic reduction. A SIMD group owns one dense output row
// across all resident RHS. Accumulate in float for either storage format.
#include <metal_stdlib>
using namespace metal;

constant uint width [[function_constant(0)]];
struct Level {
  uint slices, s, stride;
};

template <uint W, typename C>
inline void product(device const C *a, device const float2 *x, uint n,
                    uint lane, thread float2 *sum) {
  for (uint k = lane; k < n; k += 32) {
    float2 z = float2(a[k]);
#pragma unroll
    for (uint r = 0; r < W; ++r) {
      float2 v = x[k * W + r];
      sum[r] = fma(float2(z.x), v, sum[r]);
      sum[r] = fma(float2(-z.y, z.y), v.yx, sum[r]);
    }
  }
}

// op 0 reduces to the retained even slices, op 1 solves the last two
// together, op 2 fills in the eliminated odd slices in reverse order.
template <uint W, typename C, uint op>
inline void stage(device const C *weights, device const float2 *b,
                  device float2 *x, constant Level &p, uint q, uint lane) {
  float2 sum[W];
#pragma unroll
  for (uint r = 0; r < W; ++r)
    sum[r] = 0;
  uint s = p.s, i = q / s, row = q % s, t = p.slices;
  uint dst;
  if (op == 1) {
    product<W>(weights + q * (2 * s), b, 2 * s, lane, sum);
    dst = (i * p.stride * s + row) * W;
  } else {
    uint area = s * s;
    device const C *a = weights + 5 * i * area + row * s;
    if (op == 0) {
      uint left = (2 * i + t - 1) % t, right = 2 * i + 1;
      product<W>(a, b + left * s * W, s, lane, sum);
      product<W>(a + area, b + right * s * W, s, lane, sum);
      dst = q * W;
    } else {
      uint left = 2 * i, right = (left + 2) % t;
      product<W>(a + 2 * area, b + (left + 1) * s * W, s, lane, sum);
      product<W>(a + 3 * area, x + left * p.stride * s * W, s, lane, sum);
      product<W>(a + 4 * area, x + right * p.stride * s * W, s, lane, sum);
      dst = ((left + 1) * p.stride * s + row) * W;
    }
  }
#pragma unroll
  for (uint r = 0; r < W; ++r) {
    float2 z = simd_sum(sum[r]);
    if (!lane) {
      if (op == 0)
        z += b[(2 * i * s + row) * W + r];
      x[dst + r] = z;
    }
  }
}

constant uint operation [[function_constant(1)]];

template <uint W, typename C>
inline void dispatch_stage(device const C *a, device const float2 *b,
                           device float2 *x, constant Level &p, uint gid) {
  if (operation == 0)
    stage<W, C, 0>(a, b, x, p, gid / 32, gid % 32);
  else if (operation == 1)
    stage<W, C, 1>(a, b, x, p, gid / 32, gid % 32);
  else
    stage<W, C, 2>(a, b, x, p, gid / 32, gid % 32);
}

template <typename C>
inline void apply_stage(device const C *a, device const float2 *b,
                        device float2 *x, constant Level &p, uint gid) {
  if (width == 1)
    dispatch_stage<1>(a, b, x, p, gid);
  else if (width == 2)
    dispatch_stage<2>(a, b, x, p, gid);
  else if (width == 4)
    dispatch_stage<4>(a, b, x, p, gid);
  else if (width == 6)
    dispatch_stage<6>(a, b, x, p, gid);
  else if (width == 8)
    dispatch_stage<8>(a, b, x, p, gid);
}

kernel void direct32(device const float2 *a [[buffer(0)]],
                     device const float2 *b [[buffer(1)]],
                     device float2 *x [[buffer(2)]],
                     constant Level &p [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
  apply_stage(a, b, x, p, gid);
}
kernel void direct16(device const half2 *a [[buffer(0)]],
                     device const float2 *b [[buffer(1)]],
                     device float2 *x [[buffer(2)]],
                     constant Level &p [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
  apply_stage(a, b, x, p, gid);
}
