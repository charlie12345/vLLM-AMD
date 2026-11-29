// SPDX-License-Identifier: Apache-2.0
// 8-bit weight decode GEMV for gfx1151: FP8 e4m3fn and INT8 weights, f16/bf16 activations.
//
// gfx1151 has neither FP8 WMMA nor FP8 conversion instructions, so weights are widened in
// registers with exact bit tricks and fed to v_dot2_f32_{f16,bf16}:
//   e4m3 -> f16 : sign<<15 | (exp,mant)<<7   = value * 2^-8    (subnormals included)
//   e4m3 -> bf16: sign<<15 | (exp,mant)<<4 with the exponent rebiased by +112 = value * 2^-8
//   int8 -> f16 : 0x6400 | (q ^ 0x80)        = 1152 + q, minus 1152 exactly
// The power-of-two factor is folded into the f32 scale. INT8 with bf16 activations goes through
// f32 (bf16 cannot hold 1152+q exactly). Activations stay 16-bit: W8A8 checkpoints are served as
// W8A16 here, which is more precise than per-token activation quantisation and just as fast at
// decode, where the weight stream is the whole cost.
//
// Layout: weight [N][K] row-major (the checkpoint layout). Scales f32: per-tensor [1],
// per-channel [N], or block [ceil(N/bn)][ceil(K/bk)] (bk a multiple of 16).
// Tuned like the W4 kernels: lanes per row chosen from K, 4 x 16-byte non-temporal loads per lane
// in flight, deterministic lane reduction.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef __bf16 b2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

constexpr int kThreads = 256;
constexpr int kKPerLane = 16;   // 16 bytes = 16 weights
constexpr int kInflight = 4;

__device__ inline uint4 load_nt(const std::uint8_t* p) {
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return uint4{v.x, v.y, v.z, v.w};
}

__device__ inline float dot_h(std::uint32_t a, std::uint32_t b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
}
__device__ inline float dot_b(std::uint32_t a, std::uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(b2, a), __builtin_bit_cast(b2, b), c, false);
}

// Two packed 16-bit floats from bytes (b0,b1) and (b2,b3) of w.
__device__ inline void fp8_to_f16x2(std::uint32_t w, std::uint32_t& p01, std::uint32_t& p23) {
  p01 = ((w & 0x80u) << 8) | ((w & 0x7Fu) << 7) | ((w & 0x8000u) << 16) | ((w & 0x7F00u) << 15);
  p23 = ((w >> 8) & 0x8000u) | ((w >> 9) & 0x3F80u) | (w & 0x80000000u) | ((w & 0x7F000000u) >> 1);
}
__device__ inline void fp8_to_bf16x2(std::uint32_t w, std::uint32_t& p01, std::uint32_t& p23) {
  // Exponent rebias instead of a pure shift: a shift leaves bf16 values 2^-120 low, and their
  // products with small activations are f32 denormals that v_dot2 flushes to zero. Here the
  // e4m3 (exp, mant) bits sit at bf16 bits 4..10 and 112 is added to the exponent field of every
  // nonzero magnitude, giving exactly value * 2^-8 for all normal e4m3 values (the same fold as
  // the f16 path) and exact zeros. e4m3 subnormals (|w| < 2^-6) come out within 2^-7 of a
  // weight unit, far below bf16 resolution of the result.
  const std::uint32_t t01 = ((w & 0x7Fu) << 4) | ((w & 0x7F00u) << 12);
  const std::uint32_t t23 = ((w >> 12) & 0x07F0u) | ((w & 0x7F000000u) >> 4);
  const std::uint32_t f01 = (t01 + 0x07F007F0u) & 0x08000800u;
  const std::uint32_t f23 = (t23 + 0x07F007F0u) & 0x08000800u;
  p01 = t01 | f01 | (f01 << 1) | (f01 << 2) | ((w & 0x80u) << 8) | ((w & 0x8000u) << 16);
  p23 = t23 | f23 | (f23 << 1) | (f23 << 2) | ((w >> 8) & 0x8000u) | (w & 0x80000000u);
}
__device__ inline void i8_to_f16x2(std::uint32_t w, std::uint32_t& p01, std::uint32_t& p23) {
  const std::uint32_t u = w ^ 0x80808080u;  // q + 128 as unsigned bytes
  const std::uint32_t z = 0x64806480u;      // 1152 in both halves
  const std::uint32_t a = (u & 0xFFu) | ((u & 0xFF00u) << 8) | 0x64006400u;
  const std::uint32_t b = ((u >> 16) & 0xFFu) | ((u >> 8) & 0x00FF0000u) | 0x64006400u;
  p01 = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(h2, a) - __builtin_bit_cast(h2, z));
  p23 = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(h2, b) - __builtin_bit_cast(h2, z));
}

// Pack two bf16 activations (low/high 16 bits of u) to packed f16x2 via a single RDNA3 instruction.
// Normal bf16 values in [2^-14, 65504] have 7-bit mantissas and fit in f16 (10-bit mantissa) exactly.
__device__ inline std::uint32_t bf16x2_to_f16x2(std::uint32_t u) {
  const float f0 = __uint_as_float(u << 16);
  const float f1 = __uint_as_float(u & 0xFFFF0000u);
  std::uint32_t pk;
  asm("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(pk) : "v"(f0), "v"(f1));
  return pk;
}

// Decode 16 weights (one uint4) once into 8 packed 16-bit pairs (bf16x2 for FP8+BF, f16x2 otherwise).
template <int FMT, bool BF>
__device__ inline void decode16(const uint4 wv, std::uint32_t wp[8]) {
  const std::uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if constexpr (FMT == 0) {
      if constexpr (BF) fp8_to_bf16x2(ws[i], wp[i * 2], wp[i * 2 + 1]);
      else fp8_to_f16x2(ws[i], wp[i * 2], wp[i * 2 + 1]);
    } else {
      i8_to_f16x2(ws[i], wp[i * 2], wp[i * 2 + 1]);
    }
  }
}

// Partial dot of 16 pre-decoded weights with 16 activations at x (16-bit, 32 bytes).
// FMT: 0 = fp8, 1 = int8. BF: activations are bf16.
template <int FMT, bool BF>
__device__ inline float dot16_decoded(const std::uint32_t wp[8], const std::uint16_t* x) {
  const uint4 xa = reinterpret_cast<const uint4*>(x)[0];
  const uint4 xb = reinterpret_cast<const uint4*>(x)[1];
  const std::uint32_t xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if constexpr (FMT == 0 && BF) {
      acc = dot_b(wp[i], xs[i], acc);
    } else if constexpr (FMT == 1 && BF) {
      acc = dot_h(wp[i], bf16x2_to_f16x2(xs[i]), acc);
    } else {
      acc = dot_h(wp[i], xs[i], acc);
    }
  }
  return acc;
}

template <int FMT, bool BF>
__device__ inline float dot16(const uint4 wv, const std::uint16_t* x) {
  std::uint32_t wp[8];
  decode16<FMT, BF>(wv, wp);
  return dot16_decoded<FMT, BF>(wp, x);
}

template <int FMT, bool BF>
constexpr float fold() {
  if constexpr (FMT == 0) return 256.f;  // both widenings are value * 2^-8
  return 1.f;
}

template <bool BF>
__device__ inline std::uint16_t to16(float v) {
  if constexpr (BF) {
    std::uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
  } else {
    return __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(v));
  }
}
template <bool BF>
__device__ inline float from16(std::uint16_t v) {
  if constexpr (BF) return __uint_as_float(static_cast<std::uint32_t>(v) << 16);
  else return static_cast<float>(__builtin_bit_cast(_Float16, v));
}

// smode: 0 per-tensor, 1 per-channel, 2 block (bn x bk).
// blockIdx.z selects group g in [0, groups): x [M][groups][K], w [groups*N][ldw], out [M][groups*N].
template <int FMT, bool BF, int MT, int LPR>
__global__ __launch_bounds__(kThreads) void w8_gemv_kernel(const std::uint16_t* __restrict__ x, std::int64_t x_stride,
                                                          const std::uint8_t* __restrict__ w,
                                                          const float* __restrict__ scale, int smode, int bn, int bk,
                                                          const std::uint16_t* __restrict__ bias,
                                                          std::uint16_t* __restrict__ out, std::int64_t out_stride,
                                                          int M, int N, int K, std::int64_t ldw) {
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  constexpr int kstep = LPR * kKPerLane;
  const int lane = threadIdx.x % LPR;
  const int n = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  const int m0 = blockIdx.y * MT;
  const int g = blockIdx.z;
  const int gn = g * N + n;
  const int mcount = min(MT, M - m0);
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
  if (n < N) {
    const std::uint8_t* wr = w + static_cast<std::int64_t>(gn) * ldw;
    const int kblocks = (K + bk - 1) / bk;
    const float* srow = smode == 2 ? scale + static_cast<std::int64_t>(gn / bn) * kblocks : nullptr;
    const std::int64_t x_goff = static_cast<std::int64_t>(g) * K;
    const std::uint16_t* xrow[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m)
      xrow[m] = x + static_cast<std::int64_t>(m < mcount ? m0 + m : m0) * x_stride + x_goff;
    const bool full_m = (mcount == MT);
    for (int kb = lane * kKPerLane; kb < K; kb += kstep * kInflight) {
      uint4 wv[kInflight];
#pragma unroll
      for (int u = 0; u < kInflight; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < K) wv[u] = load_nt(wr + k0);
      }
#pragma unroll
      for (int u = 0; u < kInflight; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < K) {
          // Decode the 16 weights once and reuse across all MT tokens (avoids MTx redundant VALU).
          std::uint32_t wp[8];
          decode16<FMT, BF>(wv[u], wp);
          // Block scales get the widening fold applied here, so partial sums stay normal floats.
          const float bs = smode == 2 ? srow[k0 / bk] * fold<FMT, BF>() : 1.f;
          if (full_m) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
              const float d = dot16_decoded<FMT, BF>(wp, xrow[m] + k0);
              acc[m] += smode == 2 ? bs * d : d;
            }
          } else {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
              if (m >= mcount) break;
              const float d = dot16_decoded<FMT, BF>(wp, xrow[m] + k0);
              acc[m] += smode == 2 ? bs * d : d;
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int o = 1; o < LPR; o <<= 1) acc[m] += __shfl_xor(acc[m], o, LPR);
  }
  if (n < N && lane == 0) {
    float s = smode == 2 ? 1.f : fold<FMT, BF>();
    if (smode == 0) s *= scale[0];
    else if (smode == 1) s *= scale[gn];
    const float b = bias ? from16<BF>(bias[gn]) : 0.f;
#pragma unroll
    for (int m = 0; m < MT; ++m)
      if (m < mcount) out[static_cast<std::int64_t>(m0 + m) * out_stride + gn] = to16<BF>(acc[m] * s + b);
  }
}

// Vectorised 16-weight-per-thread dequant (2D grid, zero 64-bit divisions, uint4 load -> 2x uint4 store).
template <int FMT, bool BF>
__global__ __launch_bounds__(kThreads) void w8_dequant16_kernel(const std::uint8_t* __restrict__ w,
                                                                const float* __restrict__ scale, int smode, int bn,
                                                                int bk, std::uint16_t* __restrict__ out, int N, int K,
                                                                std::int64_t ldw) {
  const int n = blockIdx.y;
  const int k0 = (blockIdx.x * kThreads + threadIdx.x) * 16;
  if (n >= N || k0 >= K) return;
  const uint4 wv = load_nt(w + static_cast<std::int64_t>(n) * ldw + k0);
  const float s = smode == 0 ? scale[0]
                  : smode == 1 ? scale[n]
                               : scale[static_cast<std::int64_t>(n / bn) * ((K + bk - 1) / bk) + k0 / bk];
  const float sf = (FMT == 0) ? (s * 256.f) : s;
  const std::uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
  std::uint16_t vals[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t word = ws[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const std::uint32_t b = (word >> (8 * j)) & 0xFFu;
      float v;
      if constexpr (FMT == 0) {
        const std::uint32_t h = ((b & 0x80u) << 8) | ((b & 0x7Fu) << 7);
        v = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<std::uint16_t>(h)));
      } else {
        v = static_cast<float>(static_cast<std::int8_t>(b));
      }
      vals[i * 4 + j] = to16<BF>(v * sf);
    }
  }
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(n) * K + k0);
  dst[0] = *reinterpret_cast<const uint4*>(vals);
  dst[1] = *reinterpret_cast<const uint4*>(vals + 8);
}

// Fallback dequant for K % 16 != 0 or bk % 16 != 0.
template <int FMT, bool BF>
__global__ __launch_bounds__(kThreads) void w8_dequant_kernel(const std::uint8_t* __restrict__ w,
                                                             const float* __restrict__ scale, int smode, int bn, int bk,
                                                             std::uint16_t* __restrict__ out, int N, int K,
                                                             std::int64_t ldw) {
  const std::int64_t idx = blockIdx.x * static_cast<std::int64_t>(kThreads) + threadIdx.x;  // 4 weights each
  const std::int64_t per_row = K / 4;
  const std::int64_t n = idx / per_row;
  if (n >= N) return;
  const int k0 = static_cast<int>(idx % per_row) * 4;
  const std::uint32_t wv = *reinterpret_cast<const std::uint32_t*>(w + n * ldw + k0);
  float s = smode == 0 ? scale[0] : smode == 1 ? scale[n] : scale[(n / bn) * ((K + bk - 1) / bk) + k0 / bk];
  std::uint16_t vals[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t b = (wv >> (8 * j)) & 0xFF;
    float v;
    if constexpr (FMT == 0) {
      const std::uint32_t h = ((b & 0x80u) << 8) | ((b & 0x7Fu) << 7);
      v = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<std::uint16_t>(h))) * 256.f;
    } else {
      v = static_cast<float>(static_cast<std::int8_t>(b));
    }
    vals[j] = to16<BF>(v * s);
  }
  *reinterpret_cast<uint2*>(out + n * K + k0) = *reinterpret_cast<const uint2*>(vals);
}

// ---------------------------------------------------------------------------------------------
// FP8 block-scaled MoE decode (DeepSeek/Qwen FP8 layout): w13 [E][2I][H], w2 [E][H][I] e4m3fn,
// block scales f32 s13 [E][ceil(2I/bn)][ceil(H/bk)], s2 [E][ceil(H/bn)][ceil(I/bk)].
// Same structure as the W4 MoE kernels: gate+up (+SiLU) per (token, slot) pair, then the down
// projection fused with the weighted combine over the token's slots in ascending slot order.
template <bool BF, int LPR>
__device__ inline float row_dot8(const std::uint8_t* __restrict__ wr, const float* __restrict__ srow, int bk,
                                 const std::uint16_t* __restrict__ x, int K, int lane) {
  constexpr int kstep = LPR * kKPerLane;
  float acc = 0.f;
  for (int kb = lane * kKPerLane; kb < K; kb += kstep * kInflight) {
    uint4 wv[kInflight];
#pragma unroll
    for (int u = 0; u < kInflight; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < K) wv[u] = load_nt(wr + k0);
    }
#pragma unroll
    for (int u = 0; u < kInflight; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < K) acc += (srow[k0 / bk] * fold<0, BF>()) * dot16<0, BF>(wv[u], x + k0);
    }
  }
  return acc;
}

template <int LPR>
__device__ inline float lane_sum(float v) {
#pragma unroll
  for (int o = 1; o < LPR; o <<= 1) v += __shfl_xor(v, o, LPR);
  return v;
}

template <bool BF, int LPR>
__global__ __launch_bounds__(kThreads) void moe_fp8_gate_up_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int top_k, const std::uint8_t* __restrict__ w13,
    const float* __restrict__ s13, int bn, int bk, std::uint16_t* __restrict__ inter, int I, int H,
    float swiglu_limit) {
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int pair = blockIdx.y;
  int e = topk_ids[pair];
  if (expert_map) e = e < 0 ? -1 : expert_map[e];
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  std::uint16_t* dst = inter + static_cast<std::int64_t>(pair) * I;
  if (e < 0) {
    if (i < I && lane == 0) dst[i] = 0;
    return;
  }
  const std::uint16_t* xr = x + static_cast<std::int64_t>(pair / top_k) * x_stride;
  const std::int64_t rows = 2LL * I;
  const int kb_n = (H + bk - 1) / bk;
  const int nb_n = static_cast<int>((rows + bn - 1) / bn);
  const std::uint8_t* we = w13 + static_cast<std::int64_t>(e) * rows * H;
  const float* se = s13 + static_cast<std::int64_t>(e) * nb_n * kb_n;
  float g = 0.f, u = 0.f;
  if (i < I) {
    g = row_dot8<BF, LPR>(we + static_cast<std::int64_t>(i) * H, se + static_cast<std::int64_t>(i / bn) * kb_n, bk, xr, H, lane);
    u = row_dot8<BF, LPR>(we + static_cast<std::int64_t>(i + I) * H, se + static_cast<std::int64_t>((i + I) / bn) * kb_n, bk,
                          xr, H, lane);
  }
  g = lane_sum<LPR>(g);
  u = lane_sum<LPR>(u);
  if (i < I && lane == 0) {
    float gv = from16<BF>(to16<BF>(g));
    float uv = from16<BF>(to16<BF>(u));
    if (swiglu_limit > 0.f) {
      gv = fminf(gv, swiglu_limit);
      uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
    }
    dst[i] = to16<BF>(gv / (1.f + __expf(-gv)) * uv);
  }
}

template <bool BF, int LPR>
__global__ __launch_bounds__(kThreads) void moe_fp8_down_kernel(
    const std::uint16_t* __restrict__ inter, const std::int32_t* __restrict__ topk_ids, const float* __restrict__ topk_w,
    const std::int32_t* __restrict__ expert_map, int top_k, const std::uint8_t* __restrict__ w2,
    const float* __restrict__ s2, int bn, int bk, std::uint16_t* __restrict__ out, std::int64_t out_stride, int I, int H) {
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int t = blockIdx.y;
  const int lane = threadIdx.x % LPR;
  const int h = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  const int kb_n = (I + bk - 1) / bk;
  const int nb_n = (H + bn - 1) / bn;
  float total = 0.f;
  for (int s = 0; s < top_k; ++s) {
    const int pair = t * top_k + s;
    int e = topk_ids[pair];
    if (expert_map) e = e < 0 ? -1 : expert_map[e];
    if (e < 0) continue;
    if (h < H) {
      const std::uint8_t* wr = w2 + (static_cast<std::int64_t>(e) * H + h) * I;
      const float* sr = s2 + (static_cast<std::int64_t>(e) * nb_n + h / bn) * kb_n;
      total += topk_w[pair] * row_dot8<BF, LPR>(wr, sr, bk, inter + static_cast<std::int64_t>(pair) * I, I, lane);
    }
  }
  total = lane_sum<LPR>(total);
  if (h < H && lane == 0) out[static_cast<std::int64_t>(t) * out_stride + h] = to16<BF>(total);
}

constexpr int kDedupChunk = 6;

// Deduplicated FP8 gate_up for 2 <= T <= 8 (pairs <= 64): streams each unique expert once per kDedupChunk.
template <bool BF, int LPR>
__global__ __launch_bounds__(kThreads) void moe_fp8_gate_up_dedup_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int pairs, int top_k, const std::uint8_t* __restrict__ w13,
    const float* __restrict__ s13, int bn, int bk, std::uint16_t* __restrict__ inter, int I, int H,
    float swiglu_limit) {
  const int pair = blockIdx.y;
  const int lane32 = threadIdx.x & 31;
  int e0 = -2, e1 = -2;
  if (lane32 < pairs) {
    int t = topk_ids[lane32];
    e0 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if (pairs > 32 && lane32 + 32 < pairs) {
    int t = topk_ids[lane32 + 32];
    e1 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  const int e = (pair < 32) ? __shfl(e0, pair, 32) : __shfl(e1, pair - 32, 32);
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  if (e < 0) {
    if (i < I && lane == 0) inter[static_cast<std::int64_t>(pair) * I + i] = 0;
    return;
  }
  std::uint64_t mask = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (pairs > 32) mask |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  if ((mask & ((1ull << pair) - 1ull)) != 0ull || i >= I) return;

  const std::int64_t rows = 2LL * I;
  const int kb_n = (H + bk - 1) / bk;
  const int nb_n = static_cast<int>((rows + bn - 1) / bn);
  const std::uint8_t* we = w13 + static_cast<std::int64_t>(e) * rows * H;
  const float* se = s13 + static_cast<std::int64_t>(e) * nb_n * kb_n;
  const std::uint8_t* wg = we + static_cast<std::int64_t>(i) * H;
  const std::uint8_t* wu = we + static_cast<std::int64_t>(i + I) * H;
  const float* sg = se + static_cast<std::int64_t>(i / bn) * kb_n;
  const float* su = se + static_cast<std::int64_t>((i + I) / bn) * kb_n;
  constexpr int kstep = LPR * kKPerLane;

  while (mask) {
    int occ[kDedupChunk];
    int chunk = 0;
    while (mask && chunk < kDedupChunk) {
      const int p = __ffsll(static_cast<long long>(mask)) - 1;
      occ[chunk++] = p;
      mask &= mask - 1ull;
    }
    const std::uint16_t* xp[kDedupChunk];
    for (int c = 0; c < chunk; ++c) xp[c] = x + static_cast<std::int64_t>(occ[c] / top_k) * x_stride;
    float ag[kDedupChunk] = {0.f};
    float au[kDedupChunk] = {0.f};
    for (int kb = lane * kKPerLane; kb < H; kb += kstep * kInflight) {
      uint4 wvg[kInflight], wvu[kInflight];
#pragma unroll
      for (int u = 0; u < kInflight; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          wvg[u] = load_nt(wg + k0);
          wvu[u] = load_nt(wu + k0);
        }
      }
#pragma unroll
      for (int u = 0; u < kInflight; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          const float fg = sg[k0 / bk] * fold<0, BF>();
          const float fu = su[k0 / bk] * fold<0, BF>();
          for (int c = 0; c < chunk; ++c) {
            ag[c] += fg * dot16<0, BF>(wvg[u], xp[c] + k0);
            au[c] += fu * dot16<0, BF>(wvu[u], xp[c] + k0);
          }
        }
      }
    }
    for (int c = 0; c < chunk; ++c) {
      const float g = lane_sum<LPR>(ag[c]);
      const float u = lane_sum<LPR>(au[c]);
      if (lane == 0) {
        float gv = from16<BF>(to16<BF>(g));
        float uv = from16<BF>(to16<BF>(u));
        if (swiglu_limit > 0.f) {
          gv = fminf(gv, swiglu_limit);
          uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
        }
        inter[static_cast<std::int64_t>(occ[c]) * I + i] = to16<BF>(gv / (1.f + __expf(-gv)) * uv);
      }
    }
  }
}

// Deduplicated FP8 down projection for 2 <= T <= 8 (pairs <= 64).
template <bool BF, int LPR>
__global__ __launch_bounds__(kThreads) void moe_fp8_down_dedup_kernel(
    const std::uint16_t* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const std::int32_t* __restrict__ expert_map, int pairs,
    const std::uint8_t* __restrict__ w2, const float* __restrict__ s2, int bn, int bk,
    float* __restrict__ down_part, int I, int H) {
  const int pair = blockIdx.y;
  const int lane32 = threadIdx.x & 31;
  int e0 = -2, e1 = -2;
  if (lane32 < pairs) {
    int t = topk_ids[lane32];
    e0 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if (pairs > 32 && lane32 + 32 < pairs) {
    int t = topk_ids[lane32 + 32];
    e1 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  const int e = (pair < 32) ? __shfl(e0, pair, 32) : __shfl(e1, pair - 32, 32);
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int h = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  if (e < 0) {
    if (h < H && lane == 0) down_part[static_cast<std::int64_t>(pair) * H + h] = 0.f;
    return;
  }
  std::uint64_t mask = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (pairs > 32) mask |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  if ((mask & ((1ull << pair) - 1ull)) != 0ull || h >= H) return;

  const int kb_n = (I + bk - 1) / bk;
  const int nb_n = (H + bn - 1) / bn;
  const std::uint8_t* wr = w2 + (static_cast<std::int64_t>(e) * H + h) * I;
  const float* sr = s2 + (static_cast<std::int64_t>(e) * nb_n + h / bn) * kb_n;
  constexpr int kstep = LPR * kKPerLane;

  while (mask) {
    int occ[kDedupChunk];
    int chunk = 0;
    while (mask && chunk < kDedupChunk) {
      const int p = __ffsll(static_cast<long long>(mask)) - 1;
      occ[chunk++] = p;
      mask &= mask - 1ull;
    }
    const std::uint16_t* ip[kDedupChunk];
    for (int c = 0; c < chunk; ++c) ip[c] = inter + static_cast<std::int64_t>(occ[c]) * I;
    float acc[kDedupChunk] = {0.f};
    for (int kb = lane * kKPerLane; kb < I; kb += kstep * kInflight) {
      uint4 wv[kInflight];
#pragma unroll
      for (int u = 0; u < kInflight; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) wv[u] = load_nt(wr + k0);
      }
#pragma unroll
      for (int u = 0; u < kInflight; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) {
          const float f = sr[k0 / bk] * fold<0, BF>();
          for (int c = 0; c < chunk; ++c) acc[c] += f * dot16<0, BF>(wv[u], ip[c] + k0);
        }
      }
    }
    for (int c = 0; c < chunk; ++c) {
      const float v = lane_sum<LPR>(acc[c]);
      if (lane == 0) down_part[static_cast<std::int64_t>(occ[c]) * H + h] = topk_w[occ[c]] * v;
    }
  }
}

template <bool BF>
__global__ __launch_bounds__(kThreads) void moe_fp8_reduce_kernel(
    const float* __restrict__ down_part, int top_k, std::uint16_t* __restrict__ out, std::int64_t out_stride, int H) {
  const int t = blockIdx.y;
  const int h = blockIdx.x * kThreads + threadIdx.x;
  if (h >= H) return;
  float total = 0.f;
  for (int s = 0; s < top_k; ++s) total += down_part[static_cast<std::int64_t>(t * top_k + s) * H + h];
  out[static_cast<std::int64_t>(t) * out_stride + h] = to16<BF>(total);
}

void check(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: ") + what + ": " + hipGetErrorString(e));
}

int pick_lpr(int K) {
  if (K >= 32 * kKPerLane * kInflight) return 32;
  if (K >= 16 * kKPerLane * kInflight) return 16;
  return 8;
}

template <int FMT, bool BF, int MT, int LPR>
void launch(const W8Gemv& a, hipStream_t s) {
  constexpr int rpb = (kThreads / 32) * (32 / LPR);
  const dim3 grid((a.N + rpb - 1) / rpb, (a.M + MT - 1) / MT, a.groups > 0 ? a.groups : 1);
  hipLaunchKernelGGL((w8_gemv_kernel<FMT, BF, MT, LPR>), grid, dim3(kThreads), 0, s, a.x, a.x_stride, a.w, a.scale,
                     a.smode, a.bn, a.bk, a.bias, a.out, a.out_stride, a.M, a.N, a.K, a.ldw > 0 ? a.ldw : a.K);
}

template <int FMT, bool BF, int MT>
void launch_lpr(const W8Gemv& a, hipStream_t s) {
  switch (pick_lpr(a.K)) {
    case 32: launch<FMT, BF, MT, 32>(a, s); break;
    case 16: launch<FMT, BF, MT, 16>(a, s); break;
    default: launch<FMT, BF, MT, 8>(a, s); break;
  }
}

template <int FMT, bool BF>
void launch_mt(const W8Gemv& a, hipStream_t s) {
  if (a.M == 1) launch_lpr<FMT, BF, 1>(a, s);
  else if (a.M == 2) launch_lpr<FMT, BF, 2>(a, s);
  else if (a.M <= 4) launch_lpr<FMT, BF, 4>(a, s);
  else if (a.M == 5 || a.M == 10) launch_lpr<FMT, BF, 5>(a, s);
  else launch_lpr<FMT, BF, 8>(a, s);
}

}  // namespace

void w8_gemv(const W8Gemv& a, hipStream_t s) {
  if (a.K % kKPerLane != 0) throw std::invalid_argument("strix_kernels: w8_gemv needs K % 16 == 0");
  if (a.smode == 2 && a.bk % kKPerLane != 0) throw std::invalid_argument("strix_kernels: w8 block k must be % 16");
  if (a.M <= 0) return;
  if (a.fmt == 0) {
    if (a.bf16) launch_mt<0, true>(a, s);
    else launch_mt<0, false>(a, s);
  } else {
    if (a.bf16) launch_mt<1, true>(a, s);
    else launch_mt<1, false>(a, s);
  }
  check("w8_gemv");
}

void w8_dequant(const std::uint8_t* w, int fmt, const float* scale, int smode, int bn, int bk, std::uint16_t* out,
                int N, int K, bool bf16, hipStream_t s, std::int64_t ldw) {
  if (ldw <= 0) ldw = K;
  if (K % 4 != 0) throw std::invalid_argument("strix_kernels: w8_dequant needs K % 4 == 0");
  if (N <= 0 || K <= 0) return;
  if (K % 16 == 0 && (ldw % 16 == 0) && (smode != 2 || bk % 16 == 0)) {
    const dim3 grid((K / 16 + kThreads - 1) / kThreads, N);
#define D16(F, B) hipLaunchKernelGGL((w8_dequant16_kernel<F, B>), grid, dim3(kThreads), 0, s, w, scale, smode, bn, bk, out, N, K, ldw)
    if (fmt == 0) {
      if (bf16) D16(0, true);
      else D16(0, false);
    } else {
      if (bf16) D16(1, true);
      else D16(1, false);
    }
#undef D16
    check("w8_dequant");
    return;
  }
  const std::int64_t work = static_cast<std::int64_t>(N) * (K / 4);
  const dim3 grid(static_cast<unsigned>((work + kThreads - 1) / kThreads));
#define D(F, B) hipLaunchKernelGGL((w8_dequant_kernel<F, B>), grid, dim3(kThreads), 0, s, w, scale, smode, bn, bk, out, N, K, ldw)
  if (fmt == 0) {
    if (bf16) D(0, true);
    else D(0, false);
  } else {
    if (bf16) D(1, true);
    else D(1, false);
  }
#undef D
  check("w8_dequant");
}


void moe_fp8(const MoeW8& a, hipStream_t s) {
  if (a.H % kKPerLane != 0 || a.I % kKPerLane != 0 || a.bk % kKPerLane != 0)
    throw std::invalid_argument("strix_kernels: moe_fp8 needs H, I and block k multiples of 16");
  if (a.T <= 0) return;
  const int pairs = a.T * a.top_k;
  const bool use_dedup = (a.T >= 2 && a.T <= 8 && pairs <= 64 && a.down_part != nullptr);
  auto gate_up = [&](auto lpr_tag, auto bf_tag) {
    constexpr int L = decltype(lpr_tag)::value;
    constexpr bool B = decltype(bf_tag)::value;
    constexpr int rpb = (kThreads / 32) * (32 / L);
    if (use_dedup) {
      hipLaunchKernelGGL((moe_fp8_gate_up_dedup_kernel<B, L>), dim3((a.I + rpb - 1) / rpb, pairs), dim3(kThreads), 0, s,
                         a.x, a.x_stride, a.topk_ids, a.expert_map, pairs, a.top_k, a.w13, a.s13, a.bn, a.bk, a.inter,
                         a.I, a.H, a.swiglu_limit);
    } else {
      hipLaunchKernelGGL((moe_fp8_gate_up_kernel<B, L>), dim3((a.I + rpb - 1) / rpb, pairs), dim3(kThreads), 0, s,
                         a.x, a.x_stride, a.topk_ids, a.expert_map, a.top_k, a.w13, a.s13, a.bn, a.bk, a.inter, a.I,
                         a.H, a.swiglu_limit);
    }
  };
  auto down = [&](auto lpr_tag, auto bf_tag) {
    constexpr int L = decltype(lpr_tag)::value;
    constexpr bool B = decltype(bf_tag)::value;
    constexpr int rpb = (kThreads / 32) * (32 / L);
    if (use_dedup) {
      hipLaunchKernelGGL((moe_fp8_down_dedup_kernel<B, L>), dim3((a.H + rpb - 1) / rpb, pairs), dim3(kThreads), 0, s,
                         a.inter, a.topk_ids, a.topk_w, a.expert_map, pairs, a.w2, a.s2, a.bn, a.bk, a.down_part, a.I,
                         a.H);
      hipLaunchKernelGGL((moe_fp8_reduce_kernel<B>), dim3((a.H + kThreads - 1) / kThreads, a.T), dim3(kThreads), 0, s,
                         a.down_part, a.top_k, a.out, a.out_stride, a.H);
    } else {
      hipLaunchKernelGGL((moe_fp8_down_kernel<B, L>), dim3((a.H + rpb - 1) / rpb, a.T), dim3(kThreads), 0, s, a.inter,
                         a.topk_ids, a.topk_w, a.expert_map, a.top_k, a.w2, a.s2, a.bn, a.bk, a.out, a.out_stride, a.I,
                         a.H);
    }
  };
  using L8 = std::integral_constant<int, 8>;
  using L16 = std::integral_constant<int, 16>;
  using L32 = std::integral_constant<int, 32>;
  using BT = std::true_type;
  using BFa = std::false_type;
  auto dispatch = [&](auto fn, int K) {
    const int l = pick_lpr(K);
    if (a.bf16) {
      if (l == 32) fn(L32{}, BT{});
      else if (l == 16) fn(L16{}, BT{});
      else fn(L8{}, BT{});
    } else {
      if (l == 32) fn(L32{}, BFa{});
      else if (l == 16) fn(L16{}, BFa{});
      else fn(L8{}, BFa{});
    }
  };
  dispatch(gate_up, a.H);
  dispatch(down, a.I);
  check("moe_fp8");
}

}  // namespace strix_kernels
