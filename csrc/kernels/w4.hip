// SPDX-License-Identifier: Apache-2.0
// 4-bit weight, 16-bit activation (W4A16) decode kernels for gfx1151 (RDNA 3.5, wave32).
//
// Weight layout ("NK4", the same one vLLM's MoeWNA16 Triton path uses, so MoE experts need no
// second copy):
//   qweight  uint8 [E][N][K/2]     byte j of a row holds k=2j (low nibble) and k=2j+1 (high)
//   scales   T     [E][N][K/G]     T = f16 or bf16, G = group size (multiple of 32)
//   zeros    zmode 0: none, zero point 8 (symmetric GPTQ / compressed-tensors)
//            zmode 1: uint8 [E][N/2][K/G], nibble-packed along N (MoeWNA16 / AWQ MoE)
//            zmode 2: uint8 [E][N][K/G], one byte per zero (our dense AWQ/GPTQ repack)
//
// Decode is a pure weight stream, so the kernels are built around 16-byte weight loads:
// 8 lanes cover one 256-element (128-byte) stretch of a row, a wave works on 4 rows at once and
// a 256-thread block on 32 rows. A lane's 32 consecutive k always fall into one quantisation
// group, so scale and zero are fetched once per load. Nibbles are turned into 16-bit floats with
// the exponent trick (0x6400|n is 1024+n in f16, 0x4300|n is 128+n in bf16), the zero point is
// subtracted exactly, and v_dot2_f32_{f16,bf16} accumulates in f32. Activations are read
// straight from global memory (L0/L2 resident: a few KiB per token).
//
// Every kernel is deterministic: partial sums are reduced in a fixed lane order and MoE slots
// are accumulated in ascending slot order inside one block (no atomics).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef __bf16 b2 __attribute__((ext_vector_type(2)));

constexpr int kThreads = 256;
constexpr int kLanesPerRow = 8;                        // 8 lanes x 16 B = 128 B of a row per step
constexpr int kRowsPerWave = 32 / kLanesPerRow;        // 4
constexpr int kRowsPerBlock = (kThreads / 32) * kRowsPerWave;  // 32
constexpr int kKPerLane = 32;                          // 16 bytes = 32 nibbles
constexpr int kKPerStep = kKPerLane * kLanesPerRow;    // 256

template <bool BF>
struct Fmt;
template <>
struct Fmt<false> {  // f16
  static constexpr std::uint32_t magic = 0x64006400u;  // 1024 + n
  static constexpr std::uint32_t base = 0x6400u;
  __device__ static inline float dot(std::uint32_t a, std::uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
  }
  __device__ static inline std::uint32_t sub(std::uint32_t a, std::uint32_t zz) {
    return __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(h2, a) - __builtin_bit_cast(h2, zz));
  }
  __device__ static inline float to_f(std::uint16_t v) { return static_cast<float>(__builtin_bit_cast(_Float16, v)); }
  __device__ static inline std::uint16_t from_f(float v) { return __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(v)); }
};
template <>
struct Fmt<true> {  // bf16
  static constexpr std::uint32_t magic = 0x43004300u;  // 128 + n
  static constexpr std::uint32_t base = 0x4300u;
  __device__ static inline float dot(std::uint32_t a, std::uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(b2, a), __builtin_bit_cast(b2, b), c, false);
  }
  __device__ static inline std::uint32_t sub(std::uint32_t a, std::uint32_t zz) {
    // (128+n) - (128+z) is exact in bf16 for n,z in 0..15; do it in f32 and repack.
    const float a0 = __uint_as_float(a << 16), a1 = __uint_as_float(a & 0xFFFF0000u);
    const float z0 = __uint_as_float(zz << 16);
    const std::uint32_t r0 = __float_as_uint(a0 - z0) >> 16, r1 = __float_as_uint(a1 - z0) & 0xFFFF0000u;
    return r0 | r1;
  }
  __device__ static inline float to_f(std::uint16_t v) { return __uint_as_float(static_cast<std::uint32_t>(v) << 16); }
  __device__ static inline std::uint16_t from_f(float v) {
    std::uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);  // round to nearest even (inputs are finite)
    return static_cast<std::uint16_t>(u >> 16);
  }
};

// Unpack one 32-bit word of the NK4 layout (k0..k7, low nibble first per byte) into four
// 16-bit-float pairs (k0,k1) (k2,k3) (k4,k5) (k6,k7), each lane value = base + nibble.
__device__ inline void unpack8(std::uint32_t w, std::uint32_t magic, std::uint32_t out[4]) {
  out[0] = ((w & 0x0000000Fu) | ((w & 0x000000F0u) << 12)) | magic;
  out[1] = (((w >> 8) & 0x0000000Fu) | ((w & 0x0000F000u) << 4)) | magic;
  out[2] = (((w >> 16) & 0x0000000Fu) | ((w >> 4) & 0x000F0000u)) | magic;
  out[3] = (((w >> 24) & 0x0000000Fu) | ((w >> 12) & 0x000F0000u)) | magic;
}

__device__ inline int zero_of(const std::uint8_t* zeros, int zmode, std::int64_t z_e, int n, int groups, int g) {
  if (zmode == 0) return 8;
  if (zmode == 1) return (zeros[z_e + static_cast<std::int64_t>(n >> 1) * groups + g] >> ((n & 1) * 4)) & 0xF;
  return zeros[z_e + static_cast<std::int64_t>(n) * groups + g];
}

// Partial dot of one 32-element stretch of a weight row with MT activation rows.
template <bool BF, int MT>
__device__ inline void dot32(const uint4 wv, std::uint32_t zz, float scale, const std::uint16_t* const* xrow,
                             int k0, int mcount, float* acc) {
  std::uint32_t wq[16];
  const std::uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    std::uint32_t p[4];
    unpack8(words[i], Fmt<BF>::magic, p);
#pragma unroll
    for (int j = 0; j < 4; ++j) wq[i * 4 + j] = Fmt<BF>::sub(p[j], zz);
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    if (m >= mcount) break;
    const uint4* xp = reinterpret_cast<const uint4*>(xrow[m] + k0);
    float part = 0.f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 xv = xp[v];
      part = Fmt<BF>::dot(wq[v * 4 + 0], xv.x, part);
      part = Fmt<BF>::dot(wq[v * 4 + 1], xv.y, part);
      part = Fmt<BF>::dot(wq[v * 4 + 2], xv.z, part);
      part = Fmt<BF>::dot(wq[v * 4 + 3], xv.w, part);
    }
    acc[m] += part * scale;
  }
}

__device__ inline float reduce8(float v) {
  v += __shfl_xor(v, 1, 8);
  v += __shfl_xor(v, 2, 8);
  v += __shfl_xor(v, 4, 8);
  return v;
}

// Accumulate row n of expert-offset weights against `mcount` activation rows.
template <bool BF, int MT>
__device__ inline void row_dot(const std::uint8_t* __restrict__ w_row, const std::uint16_t* __restrict__ s_row,
                               const std::uint8_t* zeros, int zmode, std::int64_t z_e, int n, int K, int G,
                               const std::uint16_t* const* xrow, int mcount, int lane, float* acc) {
  const int groups = K / G;
#pragma unroll 4
  for (int k0 = lane * kKPerLane; k0 < K; k0 += kKPerStep) {
    const uint4 wv = *reinterpret_cast<const uint4*>(w_row + (k0 >> 1));
    const int g = k0 / G;
    const float scale = Fmt<BF>::to_f(s_row[g]);
    const std::uint32_t zb = Fmt<BF>::base + static_cast<std::uint32_t>(zero_of(zeros, zmode, z_e, n, groups, g));
    dot32<BF, MT>(wv, zb | (zb << 16), scale, xrow, k0, mcount, acc);
  }
}

// ---------------------------------------------------------------------------------------------
// Dense GEMV: out[m][n] = sum_k x[m][k] * W[n][k] (+ bias[n]) for M <= MT tokens per launch slice.
template <bool BF, int MT>
__global__ __launch_bounds__(kThreads) void w4_gemv_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::uint8_t* __restrict__ w,
    const std::uint16_t* __restrict__ scales, const std::uint8_t* __restrict__ zeros, int zmode,
    const std::uint16_t* __restrict__ bias, std::uint16_t* __restrict__ out, std::int64_t out_stride, int M, int N,
    int K, int G) {
  const int lane = threadIdx.x % kLanesPerRow;
  const int n = blockIdx.x * kRowsPerBlock + threadIdx.x / kLanesPerRow;
  const int m0 = blockIdx.y * MT;
  const int mcount = min(MT, M - m0);
  const std::uint16_t* xrow[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) xrow[m] = x + static_cast<std::int64_t>(m0 + min(m, mcount - 1)) * x_stride;
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
  if (n < N) {
    row_dot<BF, MT>(w + static_cast<std::int64_t>(n) * (K / 2), scales + static_cast<std::int64_t>(n) * (K / G), zeros,
                    zmode, 0, n, K, G, xrow, mcount, lane, acc);
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = reduce8(acc[m]);
  if (n < N && lane == 0) {
    const float b = bias ? Fmt<BF>::to_f(bias[n]) : 0.f;
#pragma unroll
    for (int m = 0; m < MT; ++m)
      if (m < mcount) out[static_cast<std::int64_t>(m0 + m) * out_stride + n] = Fmt<BF>::from_f(acc[m] + b);
  }
}

// ---------------------------------------------------------------------------------------------
// MoE gate_up + activation. One block = 32 intermediate rows of one (token, slot) pair.
// w13 rows [0, I) are the gate projection, [I, 2I) the up projection.
// inter[p][i] = act(gate_i) * up_i, act = silu (0) or gelu_tanh (1).
template <bool BF>
__global__ __launch_bounds__(kThreads) void moe_w4_gate_up_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int top_k, const std::uint8_t* __restrict__ w13,
    const std::uint16_t* __restrict__ s13, const std::uint8_t* __restrict__ z13, int zmode,
    std::uint16_t* __restrict__ inter, int I, int H, int G, int act) {
  const int pair = blockIdx.y;
  int e = topk_ids[pair];
  if (expert_map) e = e < 0 ? -1 : expert_map[e];
  const int lane = threadIdx.x % kLanesPerRow;
  const int i = blockIdx.x * kRowsPerBlock + threadIdx.x / kLanesPerRow;
  std::uint16_t* dst = inter + static_cast<std::int64_t>(pair) * I;
  if (e < 0) {  // expert owned by another rank: contributes nothing
    if (i < I && lane == 0) dst[i] = 0;
    return;
  }
  const std::uint16_t* xr[1] = {x + static_cast<std::int64_t>(pair / top_k) * x_stride};
  const std::int64_t rows = 2LL * I;
  const std::int64_t groups = H / G;
  const std::uint8_t* we = w13 + static_cast<std::int64_t>(e) * rows * (H / 2);
  const std::uint16_t* se = s13 + static_cast<std::int64_t>(e) * rows * groups;
  const std::int64_t ze = zmode == 1 ? static_cast<std::int64_t>(e) * (rows / 2) * groups
                                     : static_cast<std::int64_t>(e) * rows * groups;
  float g_acc[1] = {0.f}, u_acc[1] = {0.f};
  if (i < I) {
    row_dot<BF, 1>(we + static_cast<std::int64_t>(i) * (H / 2), se + i * groups, z13, zmode, ze, i, H, G, xr, 1, lane, g_acc);
    row_dot<BF, 1>(we + static_cast<std::int64_t>(i + I) * (H / 2), se + (i + I) * groups, z13, zmode, ze, i + I, H, G, xr,
                   1, lane, u_acc);
  }
  const float gs = reduce8(g_acc[0]);
  const float us = reduce8(u_acc[0]);
  if (i < I && lane == 0) {
    // Round the projections to the activation dtype first, as the unfused path does.
    const float gv = Fmt<BF>::to_f(Fmt<BF>::from_f(gs));
    const float uv = Fmt<BF>::to_f(Fmt<BF>::from_f(us));
    float a;
    if (act == 0) {
      a = gv / (1.f + __expf(-gv));
    } else {
      const float c = 0.7978845608028654f;
      a = 0.5f * gv * (1.f + tanhf(c * (gv + 0.044715f * gv * gv * gv)));
    }
    dst[i] = Fmt<BF>::from_f(a * uv);
  }
}

// MoE down projection + weighted combine over the token's slots (ascending slot order).
// out[t][h] = sum_s topk_w[t][s] * sum_i W2[e_s][h][i] * inter[t*top_k+s][i]
template <bool BF>
__global__ __launch_bounds__(kThreads) void moe_w4_down_kernel(
    const std::uint16_t* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const std::int32_t* __restrict__ expert_map, int top_k,
    const std::uint8_t* __restrict__ w2, const std::uint16_t* __restrict__ s2, const std::uint8_t* __restrict__ z2,
    int zmode, std::uint16_t* __restrict__ out, std::int64_t out_stride, int I, int H, int G) {
  const int t = blockIdx.y;
  const int lane = threadIdx.x % kLanesPerRow;
  const int h = blockIdx.x * kRowsPerBlock + threadIdx.x / kLanesPerRow;
  const std::int64_t groups = I / G;
  float total = 0.f;
  for (int s = 0; s < top_k; ++s) {
    const int pair = t * top_k + s;
    int e = topk_ids[pair];
    if (expert_map) e = e < 0 ? -1 : expert_map[e];
    if (e < 0) continue;
    const std::uint16_t* xr[1] = {inter + static_cast<std::int64_t>(pair) * I};
    const std::uint8_t* we = w2 + static_cast<std::int64_t>(e) * H * (I / 2);
    const std::uint16_t* se = s2 + static_cast<std::int64_t>(e) * H * groups;
    const std::int64_t ze = zmode == 1 ? static_cast<std::int64_t>(e) * (H / 2) * groups
                                       : static_cast<std::int64_t>(e) * H * groups;
    float acc[1] = {0.f};
    if (h < H) row_dot<BF, 1>(we + static_cast<std::int64_t>(h) * (I / 2), se + h * groups, z2, zmode, ze, h, I, G, xr, 1, lane, acc);
    // Each lane scales its own partial: the sum over lanes is linear, so this equals scaling
    // the row total, and it keeps the slot order fixed.
    total += acc[0] * topk_w[pair];
  }
  total = reduce8(total);
  if (h < H && lane == 0) out[static_cast<std::int64_t>(t) * out_stride + h] = Fmt<BF>::from_f(total);
}

// ---------------------------------------------------------------------------------------------
// Dequantise NK4 weights of one expert to a dense [N][K] 16-bit matrix (prefill path).
template <bool BF>
__global__ __launch_bounds__(kThreads) void w4_dequant_kernel(const std::uint8_t* __restrict__ w,
                                                              const std::uint16_t* __restrict__ scales,
                                                              const std::uint8_t* __restrict__ zeros, int zmode,
                                                              std::uint16_t* __restrict__ out, int N, int K, int G) {
  const std::int64_t bytes_per_row = K / 2;
  const std::int64_t idx = (blockIdx.x * static_cast<std::int64_t>(kThreads) + threadIdx.x);  // one byte pair = 8 k
  const std::int64_t words_per_row = K / 8;
  const std::int64_t n = idx / words_per_row;
  if (n >= N) return;
  const int k0 = static_cast<int>(idx % words_per_row) * 8;
  const std::uint32_t wv = *reinterpret_cast<const std::uint32_t*>(w + n * bytes_per_row + k0 / 2);
  const int groups = K / G;
  const int g = k0 / G;
  const float s = Fmt<BF>::to_f(scales[n * groups + g]);
  const int z = zero_of(zeros, zmode, 0, static_cast<int>(n), groups, g);
  std::uint16_t vals[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int q = (wv >> (4 * j)) & 0xF;
    vals[j] = Fmt<BF>::from_f(static_cast<float>(q - z) * s);
  }
  *reinterpret_cast<uint4*>(out + n * K + k0) = *reinterpret_cast<const uint4*>(vals);
}

void check_launch(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: ") + what + ": " + hipGetErrorString(e));
}

template <bool BF, int MT>
void launch_gemv(const W4Gemv& a, hipStream_t s) {
  const dim3 grid((a.N + kRowsPerBlock - 1) / kRowsPerBlock, (a.M + MT - 1) / MT);
  hipLaunchKernelGGL((w4_gemv_kernel<BF, MT>), grid, dim3(kThreads), 0, s, a.x, a.x_stride, a.w, a.scales, a.zeros,
                     a.zmode, a.bias, a.out, a.out_stride, a.M, a.N, a.K, a.G);
}

void validate(int K, int G) {
  if (K % kKPerLane != 0 || G % kKPerLane != 0 || K % G != 0)
    throw std::invalid_argument("strix_kernels: w4 needs K and group size multiples of 32 and K % G == 0");
}

}  // namespace

void w4_gemv(const W4Gemv& a, hipStream_t s) {
  validate(a.K, a.G);
  if (a.M <= 0) return;
  // Tokens per weight pass: one pass for up to 16 tokens; larger M runs several passes.
  const int mt = a.M <= 1 ? 1 : a.M <= 2 ? 2 : a.M <= 4 ? 4 : a.M <= 8 ? 8 : 16;
#define STRIX_GEMV(MT)                              \
  if (a.bf16) launch_gemv<true, MT>(a, s);         \
  else launch_gemv<false, MT>(a, s);
  switch (mt) {
    case 1: STRIX_GEMV(1) break;
    case 2: STRIX_GEMV(2) break;
    case 4: STRIX_GEMV(4) break;
    case 8: STRIX_GEMV(8) break;
    default: STRIX_GEMV(16) break;
  }
#undef STRIX_GEMV
  check_launch("w4_gemv");
}

void moe_w4(const MoeW4& a, hipStream_t s) {
  validate(a.H, a.G);
  validate(a.I, a.G);
  if (a.T <= 0) return;
  const int pairs = a.T * a.top_k;
  const dim3 g1((a.I + kRowsPerBlock - 1) / kRowsPerBlock, pairs);
  const dim3 g2((a.H + kRowsPerBlock - 1) / kRowsPerBlock, a.T);
  if (a.bf16) {
    hipLaunchKernelGGL(moe_w4_gate_up_kernel<true>, g1, dim3(kThreads), 0, s, a.x, a.x_stride, a.topk_ids, a.expert_map,
                       a.top_k, a.w13, a.s13, a.z13, a.zmode, a.inter, a.I, a.H, a.G, a.act);
    hipLaunchKernelGGL(moe_w4_down_kernel<true>, g2, dim3(kThreads), 0, s, a.inter, a.topk_ids, a.topk_w, a.expert_map,
                       a.top_k, a.w2, a.s2, a.z2, a.zmode, a.out, a.out_stride, a.I, a.H, a.G);
  } else {
    hipLaunchKernelGGL(moe_w4_gate_up_kernel<false>, g1, dim3(kThreads), 0, s, a.x, a.x_stride, a.topk_ids,
                       a.expert_map, a.top_k, a.w13, a.s13, a.z13, a.zmode, a.inter, a.I, a.H, a.G, a.act);
    hipLaunchKernelGGL(moe_w4_down_kernel<false>, g2, dim3(kThreads), 0, s, a.inter, a.topk_ids, a.topk_w,
                       a.expert_map, a.top_k, a.w2, a.s2, a.z2, a.zmode, a.out, a.out_stride, a.I, a.H, a.G);
  }
  check_launch("moe_w4");
}

void w4_dequant(const std::uint8_t* w, const std::uint16_t* scales, const std::uint8_t* zeros, int zmode,
                std::uint16_t* out, int N, int K, int G, bool bf16, hipStream_t s) {
  validate(K, G);
  const std::int64_t words = static_cast<std::int64_t>(N) * (K / 8);
  const dim3 grid(static_cast<unsigned>((words + kThreads - 1) / kThreads));
  if (bf16)
    hipLaunchKernelGGL(w4_dequant_kernel<true>, grid, dim3(kThreads), 0, s, w, scales, zeros, zmode, out, N, K, G);
  else
    hipLaunchKernelGGL(w4_dequant_kernel<false>, grid, dim3(kThreads), 0, s, w, scales, zeros, zmode, out, N, K, G);
  check_launch("w4_dequant");
}

}  // namespace strix_kernels
