// SPDX-License-Identifier: Apache-2.0
// 8-bit weight decode GEMV for gfx1151: FP8 e4m3fn and INT8 weights, f16/bf16 activations.
//
// gfx1151 has neither FP8 WMMA nor FP8 conversion instructions, so weights are widened in
// registers with exact bit tricks and fed to v_dot2_f32_{f16,bf16}:
//   e4m3 -> f16 : sign<<15 | (exp,mant)<<7   = value * 2^-8    (subnormals included)
//   e4m3 -> bf16: sign<<15 | (exp,mant)<<4   = value * 2^-120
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
  p01 = ((w & 0x80u) << 8) | ((w & 0x7Fu) << 4) | ((w & 0x8000u) << 16) | ((w & 0x7F00u) << 12);
  p23 = ((w >> 8) & 0x8000u) | ((w >> 12) & 0x07F0u) | (w & 0x80000000u) | ((w & 0x7F000000u) >> 4);
}
__device__ inline void i8_to_f16x2(std::uint32_t w, std::uint32_t& p01, std::uint32_t& p23) {
  const std::uint32_t u = w ^ 0x80808080u;  // q + 128 as unsigned bytes
  const std::uint32_t z = 0x64806480u;      // 1152 in both halves
  const std::uint32_t a = (u & 0xFFu) | ((u & 0xFF00u) << 8) | 0x64006400u;
  const std::uint32_t b = ((u >> 16) & 0xFFu) | ((u >> 8) & 0x00FF0000u) | 0x64006400u;
  p01 = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(h2, a) - __builtin_bit_cast(h2, z));
  p23 = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(h2, b) - __builtin_bit_cast(h2, z));
}

// Partial dot of 16 weights (one uint4) with the 16 activations at x (16-bit, 32 bytes).
// FMT: 0 = fp8, 1 = int8. BF: activations are bf16.
template <int FMT, bool BF>
__device__ inline float dot16(const uint4 wv, const std::uint16_t* x) {
  const uint4 xa = reinterpret_cast<const uint4*>(x)[0];
  const uint4 xb = reinterpret_cast<const uint4*>(x)[1];
  const std::uint32_t xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
  const std::uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
  float acc = 0.f;
  if constexpr (FMT == 1 && BF) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float q = static_cast<float>(static_cast<std::int8_t>((ws[i] >> (8 * j)) & 0xFF));
        const std::uint32_t xw = xs[i * 2 + (j >> 1)];
        const float xv = __uint_as_float((j & 1) ? (xw & 0xFFFF0000u) : (xw << 16));
        acc += q * xv;
      }
    }
    return acc;
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      std::uint32_t p01, p23;
      if constexpr (FMT == 0) {
        if constexpr (BF) fp8_to_bf16x2(ws[i], p01, p23);
        else fp8_to_f16x2(ws[i], p01, p23);
      } else {
        i8_to_f16x2(ws[i], p01, p23);
      }
      if constexpr (BF) {
        acc = dot_b(p01, xs[i * 2], acc);
        acc = dot_b(p23, xs[i * 2 + 1], acc);
      } else {
        acc = dot_h(p01, xs[i * 2], acc);
        acc = dot_h(p23, xs[i * 2 + 1], acc);
      }
    }
    return acc;
  }
}

template <int FMT, bool BF>
constexpr float fold() {
  if constexpr (FMT == 0) return BF ? 1.329228e36f /* 2^120 */ : 256.f;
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

// smode: 0 per-tensor, 1 per-channel, 2 block (bn x bk)
template <int FMT, bool BF, int MT, int LPR>
__global__ __launch_bounds__(kThreads) void w8_gemv_kernel(const std::uint16_t* __restrict__ x, std::int64_t x_stride,
                                                          const std::uint8_t* __restrict__ w,
                                                          const float* __restrict__ scale, int smode, int bn, int bk,
                                                          const std::uint16_t* __restrict__ bias,
                                                          std::uint16_t* __restrict__ out, std::int64_t out_stride,
                                                          int M, int N, int K) {
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  constexpr int kstep = LPR * kKPerLane;
  const int lane = threadIdx.x % LPR;
  const int n = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  const int m0 = blockIdx.y * MT;
  const int mcount = min(MT, M - m0);
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
  if (n < N) {
    const std::uint8_t* wr = w + static_cast<std::int64_t>(n) * K;
    const int kblocks = (K + bk - 1) / bk;
    const float* srow = smode == 2 ? scale + static_cast<std::int64_t>(n / bn) * kblocks : nullptr;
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
          const float bs = smode == 2 ? srow[k0 / bk] : 1.f;
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            if (m >= mcount) break;
            acc[m] += bs * dot16<FMT, BF>(wv[u], x + static_cast<std::int64_t>(m0 + m) * x_stride + k0);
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
    float s = fold<FMT, BF>();
    if (smode == 0) s *= scale[0];
    else if (smode == 1) s *= scale[n];
    const float b = bias ? from16<BF>(bias[n]) : 0.f;
#pragma unroll
    for (int m = 0; m < MT; ++m)
      if (m < mcount) out[static_cast<std::int64_t>(m0 + m) * out_stride + n] = to16<BF>(acc[m] * s + b);
  }
}

// Dequantise [N][K] 8-bit weights to 16-bit (prefill path, then hipBLASLt).
template <int FMT, bool BF>
__global__ __launch_bounds__(kThreads) void w8_dequant_kernel(const std::uint8_t* __restrict__ w,
                                                             const float* __restrict__ scale, int smode, int bn, int bk,
                                                             std::uint16_t* __restrict__ out, int N, int K) {
  const std::int64_t idx = blockIdx.x * static_cast<std::int64_t>(kThreads) + threadIdx.x;  // 4 weights each
  const std::int64_t per_row = K / 4;
  const std::int64_t n = idx / per_row;
  if (n >= N) return;
  const int k0 = static_cast<int>(idx % per_row) * 4;
  const std::uint32_t wv = *reinterpret_cast<const std::uint32_t*>(w + n * K + k0);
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
  const dim3 grid((a.N + rpb - 1) / rpb, (a.M + MT - 1) / MT);
  hipLaunchKernelGGL((w8_gemv_kernel<FMT, BF, MT, LPR>), grid, dim3(kThreads), 0, s, a.x, a.x_stride, a.w, a.scale,
                     a.smode, a.bn, a.bk, a.bias, a.out, a.out_stride, a.M, a.N, a.K);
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
                int N, int K, bool bf16, hipStream_t s) {
  if (K % 4 != 0) throw std::invalid_argument("strix_kernels: w8_dequant needs K % 4 == 0");
  const std::int64_t work = static_cast<std::int64_t>(N) * (K / 4);
  const dim3 grid(static_cast<unsigned>((work + kThreads - 1) / kThreads));
#define D(F, B) hipLaunchKernelGGL((w8_dequant_kernel<F, B>), grid, dim3(kThreads), 0, s, w, scale, smode, bn, bk, out, N, K)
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

}  // namespace strix_kernels
