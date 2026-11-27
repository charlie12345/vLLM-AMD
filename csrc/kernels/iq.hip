// SPDX-License-Identifier: Apache-2.0
// llama.cpp i-quant weights (IQ1_M, IQ2_XXS, IQ2_XS; 256 values per block) for gfx1151: dequantisation to bf16.
// Block layouts and decoding follow ggml's reference (ggml-quants.c / gguf-py quants.py, MIT, The ggml authors;
// i-quants by Iwan Kawrakow); the codebooks are in iq_grids.h. Used for ISTA-DASLab GSQ-RCO mixed-precision
// DeepSeek-V4.1 experts (prefill: dequantise + GEMM; also the reference for the decode GEMV kernels).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "iq_grids.h"
#include "kernels.hpp"

namespace strix_kernels {
namespace {

using namespace strix_iq;

__device__ inline float h2f(const std::uint8_t* p) {
  const std::uint16_t h = static_cast<std::uint16_t>(p[0] | (p[1] << 8));
  return static_cast<float>(__builtin_bit_cast(_Float16, h));
}
__device__ inline std::uint16_t f2bf(float v) {
  std::uint32_t u = __float_as_uint(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

// Decode the 8 values of 8-group `sub` (0..31) of one 256-value block into v[8].
template <int TYPE>
__device__ inline void decode8g(const std::uint8_t* b, int sub, float (&v)[8], const std::uint8_t* g2, const std::int8_t* g1,
                                const std::uint8_t* ksg) {
  if constexpr (TYPE == kIqIQ2XXS) {  // 66 B: d f16 | 8 x (u32 grid bytes, u32 4x7-bit signs + 4-bit scale)
    const float d = h2f(b);
    const std::uint32_t* qs = reinterpret_cast<const std::uint32_t*>(b + 2);
    const int grp = sub >> 2, j = sub & 3;
    const std::uint32_t q0 = qs[2 * grp], q1 = qs[2 * grp + 1];
    const float db = d * (0.5f + static_cast<float>(q1 >> 28)) * 0.25f;
    const int idx = (q0 >> (8 * j)) & 0xFF;
    const int sg = ksg[(q1 >> (7 * j)) & 127];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = db * static_cast<float>(g2[idx * 8 + e]) * (((sg >> e) & 1) ? -1.f : 1.f);
  } else if constexpr (TYPE == kIqIQ2XS) {  // 74 B: d f16 | 32 x u16 (9-bit grid, 7-bit signs) | 8 B 4-bit scales
    const float d = h2f(b);
    const std::uint16_t q = reinterpret_cast<const std::uint16_t*>(b + 2)[sub];
    const std::uint8_t* sc = b + 2 + 64;
    const int s = (sc[sub >> 2] >> (4 * ((sub >> 1) & 1))) & 15;
    const float db = d * (0.5f + static_cast<float>(s)) * 0.25f;
    const int idx = q & 511;
    const int sg = ksg[q >> 9];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = db * static_cast<float>(g2[idx * 8 + e]) * (((sg >> e) & 1) ? -1.f : 1.f);
  } else {  // IQ1_M, 56 B: qs[32] | qh[16] (two 4-bit fields: 3 high index bits + delta sign) | 4 x u16 scales
    const std::uint8_t* qs = b;
    const std::uint8_t* qh = b + 32;
    const std::uint16_t* sc = reinterpret_cast<const std::uint16_t*>(b + 48);
    const std::uint16_t dbits = static_cast<std::uint16_t>(((sc[0] & 0xF000u) >> 12) | ((sc[1] & 0xF000u) >> 8) |
                                                           ((sc[2] & 0xF000u) >> 4) | (sc[3] & 0xF000u));
    const float d = static_cast<float>(__builtin_bit_cast(_Float16, dbits));
    const int k = sub >> 1;  // 16 scales, one per 16 values
    const int s = (sc[k >> 2] >> (3 * (k & 3))) & 7;
    const float dl = d * static_cast<float>(2 * s + 1);
    const int hn = (qh[sub >> 1] >> (4 * (sub & 1))) & 0xF;
    const int idx = qs[sub] | ((hn & 7) << 8);
    const float delta = (hn & 8) ? -kIQ1Delta : kIQ1Delta;
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = dl * (static_cast<float>(g1[idx * 8 + e]) + delta);
  }
}

template <int TYPE>
__device__ inline void decode8(const std::uint8_t* b, int sub, float (&v)[8]) {
  decode8g<TYPE>(b, sub, v, TYPE == kIqIQ2XXS ? kIQ2XXSGrid : kIQ2XSGrid, kIQ1Grid, kKSigns);
}

template <int TYPE>
__global__ __launch_bounds__(256) void iq_dequant_kernel(const std::uint8_t* __restrict__ src, std::int64_t row_bytes,
                                                         int rows, int K, std::uint16_t* __restrict__ out) {
  constexpr int kBlockBytes = TYPE == kIqIQ2XXS ? 66 : (TYPE == kIqIQ2XS ? 74 : 56);
  const std::int64_t groups_per_row = K / 8;
  const std::int64_t gid = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (gid >= static_cast<std::int64_t>(rows) * groups_per_row) return;
  const std::int64_t row = gid / groups_per_row;
  const int g = static_cast<int>(gid % groups_per_row);
  const std::uint8_t* b = src + row * row_bytes + static_cast<std::int64_t>(g >> 5) * kBlockBytes;
  float v[8];
  decode8<TYPE>(b, g & 31, v);
  std::uint16_t o[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) o[e] = f2bf(v[e]);
  *reinterpret_cast<uint4*>(out + row * K + static_cast<std::int64_t>(g) * 8) = *reinterpret_cast<const uint4*>(o);
}

// Decode GEMV y[m][n] = sum_k x[m][k] * W[n][k] for M <= 8 rows: one lane per 256-value block (a wave keeps
// 32 blocks in flight), rows split across the 8 waves of a block.
template <int TYPE, int MT>
__global__ __launch_bounds__(256) void iq_gemv_kernel(const std::uint16_t* __restrict__ x, std::int64_t x_stride,
                                                      const std::uint8_t* __restrict__ w, std::int64_t row_bytes,
                                                      std::uint16_t* __restrict__ out, std::int64_t out_stride, int M,
                                                      int N, int K) {
  constexpr int kBlockBytes = TYPE == kIqIQ2XXS ? 66 : (TYPE == kIqIQ2XS ? 74 : 56);
  // codebooks in LDS: per-lane divergent lookups serialise in the constant cache
  constexpr int kGridBytes = TYPE == kIqIQ2XXS ? 256 * 8 : (TYPE == kIqIQ2XS ? 512 * 8 : 2048 * 8);
  __shared__ __align__(16) std::uint8_t sgrid[kGridBytes];
  __shared__ std::uint8_t sks[128];
  {
    const std::uint8_t* src = TYPE == kIqIQ2XXS ? kIQ2XXSGrid
                              : TYPE == kIqIQ2XS ? kIQ2XSGrid
                                                 : reinterpret_cast<const std::uint8_t*>(kIQ1Grid);
    for (int i = threadIdx.x; i < kGridBytes / 4; i += 256)
      reinterpret_cast<std::uint32_t*>(sgrid)[i] = reinterpret_cast<const std::uint32_t*>(src)[i];
    if (threadIdx.x < 128) sks[threadIdx.x] = kKSigns[threadIdx.x];
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int n = blockIdx.x * 8 + wave;
  if (n >= N) return;
  const std::uint8_t* wr = w + static_cast<std::int64_t>(n) * row_bytes;
  const int nblocks = K / 256;
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
  for (int blk = lane; blk < nblocks; blk += 32) {
    const std::uint8_t* b = wr + static_cast<std::int64_t>(blk) * kBlockBytes;
    for (int sub = 0; sub < 32; ++sub) {
      float v[8];
      decode8g<TYPE>(b, sub, v, sgrid, reinterpret_cast<const std::int8_t*>(sgrid), sks);
      const int k0 = blk * 256 + sub * 8;
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (m >= M) break;
        // activations straight from global memory (a few KB per row: L1/L2 resident)
        const uint4 xv = *reinterpret_cast<const uint4*>(x + m * x_stride + k0);
        const std::uint16_t* xe = reinterpret_cast<const std::uint16_t*>(&xv);
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) a += v[e] * __uint_as_float(static_cast<std::uint32_t>(xe[e]) << 16);
        acc[m] += a;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    float a = acc[m];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o, 32);
    if (lane == 0 && m < M) out[m * out_stride + n] = f2bf(a);
  }
}

// ---- int8-dot decode GEMV (llama.cpp mmvq approach): activations quantised to int8 per 32 values, i-quant grid
// rows turned into 8 signed int8 weights, two v_dot4 per 8 values. ----
__global__ __launch_bounds__(256) void iq_quant_x_kernel(const std::uint16_t* __restrict__ x, std::int64_t x_stride,
                                                         int K, std::int8_t* __restrict__ xq, float* __restrict__ xd,
                                                         std::int32_t* __restrict__ xsum8) {
  // one thread per 32 activations of row blockIdx.y
  const int m = blockIdx.y;
  const int g = blockIdx.x * 256 + threadIdx.x;
  if (g >= K / 32) return;
  const std::uint16_t* xr = x + m * x_stride + g * 32;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    v[i] = __uint_as_float(static_cast<std::uint32_t>(xr[i]) << 16);
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float d = amax / 127.f, id = d > 0.f ? 1.f / d : 0.f;
  std::int8_t* q = xq + static_cast<std::int64_t>(m) * K + g * 32;
  int s8[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int qi = static_cast<int>(rintf(v[i] * id));
    q[i] = static_cast<std::int8_t>(qi);
    s8[i >> 3] += qi;
  }
  xd[static_cast<std::int64_t>(m) * (K / 32) + g] = d;
#pragma unroll
  for (int j = 0; j < 4; ++j) xsum8[static_cast<std::int64_t>(m) * (K / 8) + g * 4 + j] = s8[j];  // per-8 sums (IQ1 delta)
}

__device__ inline int sdot4(std::uint32_t a, std::uint32_t b, int c) {  // gfx11 v_dot4_i32_iu8, both operands signed
  return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true, static_cast<int>(b), c, false);
}

template <int TYPE, int MT>
__global__ __launch_bounds__(256) void iq_gemv_q8_kernel(const std::int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                         const std::int32_t* __restrict__ xsum8,
                                                         const std::uint8_t* __restrict__ w, std::int64_t row_bytes,
                                                         std::uint16_t* __restrict__ out, std::int64_t out_stride, int M,
                                                         int N, int K) {
  constexpr int kBlockBytes = TYPE == kIqIQ2XXS ? 66 : (TYPE == kIqIQ2XS ? 74 : 56);
  constexpr int kGridBytes = TYPE == kIqIQ2XXS ? 256 * 8 : (TYPE == kIqIQ2XS ? 512 * 8 : 2048 * 8);
  __shared__ __align__(16) std::uint8_t sgrid[kGridBytes];
  __shared__ __align__(16) std::uint64_t smask[128];  // 7-bit sign index -> 8 byte masks (0xFF = negative)
  {
    const std::uint8_t* src = TYPE == kIqIQ2XXS ? kIQ2XXSGrid
                              : TYPE == kIqIQ2XS ? kIQ2XSGrid
                                                 : reinterpret_cast<const std::uint8_t*>(kIQ1Grid);
    for (int i = threadIdx.x; i < kGridBytes / 4; i += 256)
      reinterpret_cast<std::uint32_t*>(sgrid)[i] = reinterpret_cast<const std::uint32_t*>(src)[i];
    if (threadIdx.x < 128) {
      const int sg = kKSigns[threadIdx.x];
      std::uint64_t mk = 0;
      for (int e = 0; e < 8; ++e)
        if ((sg >> e) & 1) mk |= 0xFFull << (8 * e);
      smask[threadIdx.x] = mk;
    }
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int n = blockIdx.x * 8 + wave;
  if (n >= N) return;
  const std::uint8_t* wr = w + static_cast<std::int64_t>(n) * row_bytes;
  const int nblocks = K / 256;
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
  // work item = a quarter block (8 groups, 64 values): K=5120 has 20 blocks = 80 items, so all 32 lanes stay busy
  for (int item = lane; item < nblocks * 4; item += 32) {
    const int blk = item >> 2, qtr = item & 3;
    const std::uint8_t* b = wr + static_cast<std::int64_t>(blk) * kBlockBytes;
    float d;
    std::uint16_t sc16[4];
    if constexpr (TYPE == kIqIQ1M) {
      const std::uint16_t* sc = reinterpret_cast<const std::uint16_t*>(b + 48);
#pragma unroll
      for (int i = 0; i < 4; ++i) sc16[i] = sc[i];
      const std::uint16_t dbits = static_cast<std::uint16_t>(((sc16[0] & 0xF000u) >> 12) | ((sc16[1] & 0xF000u) >> 8) |
                                                             ((sc16[2] & 0xF000u) >> 4) | (sc16[3] & 0xF000u));
      d = static_cast<float>(__builtin_bit_cast(_Float16, dbits));
    } else {
      d = h2f(b);
    }
    // the weight scale is constant over kSPS consecutive 8-groups (IQ2_XXS 4, IQ2_XS 2, IQ1_M 2): integer dot
    // products accumulate over a scale group, then one float multiply-add per row
    constexpr int kSPS = TYPE == kIqIQ2XXS ? 4 : 2;
    int isum[MT];  // IQ1_M: 8 * dot +- per-8 activation sum (delta = +-1/8 exactly), so it stays integer
    // full unroll for 1-2 rows; with more rows the hoisted activation loads of 8 groups x MT rows cost occupancy
    constexpr int kUnroll = MT <= 2 ? 8 : kSPS;
#pragma unroll kUnroll
    for (int si = 0; si < 8; ++si) {
      const int sub = qtr * 8 + si;
      std::uint64_t wv8;  // 8 signed int8 weights (grid units)
      float wscale, wdelta = 0.f;
      if constexpr (TYPE == kIqIQ2XXS) {
        const std::uint32_t* qs = reinterpret_cast<const std::uint32_t*>(b + 2);
        const int grp = sub >> 2, j = sub & 3;
        const std::uint32_t q0 = qs[2 * grp], q1 = qs[2 * grp + 1];
        wscale = d * (0.5f + static_cast<float>(q1 >> 28)) * 0.25f;
        const std::uint64_t g = reinterpret_cast<const std::uint64_t*>(sgrid)[(q0 >> (8 * j)) & 0xFF];
        const std::uint64_t mk = smask[(q1 >> (7 * j)) & 127];
        wv8 = (g ^ mk) + (mk & 0x0101010101010101ull);  // negate masked bytes (grid values 8..43: no borrow)
      } else if constexpr (TYPE == kIqIQ2XS) {
        const std::uint16_t q = reinterpret_cast<const std::uint16_t*>(b + 2)[sub];
        const std::uint8_t* sc = b + 2 + 64;
        const int s = (sc[sub >> 2] >> (4 * ((sub >> 1) & 1))) & 15;
        wscale = d * (0.5f + static_cast<float>(s)) * 0.25f;
        const std::uint64_t g = reinterpret_cast<const std::uint64_t*>(sgrid)[q & 511];
        const std::uint64_t mk = smask[q >> 9];
        wv8 = (g ^ mk) + (mk & 0x0101010101010101ull);
      } else {
        const int k = sub >> 1;
        const int s = (sc16[k >> 2] >> (3 * (k & 3))) & 7;
        wscale = d * static_cast<float>(2 * s + 1);
        const int hn = (b[32 + (sub >> 1)] >> (4 * (sub & 1))) & 0xF;
        const int idx = b[sub] | ((hn & 7) << 8);
        wv8 = reinterpret_cast<const std::uint64_t*>(sgrid)[idx];
        wdelta = (hn & 8) ? -1.f : 1.f;  // sign of the +-1/8 delta
      }
      const int k0 = blk * 256 + sub * 8;
      if (si % kSPS == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m) isum[m] = 0;
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (m >= M) break;
        const std::uint64_t xv = *reinterpret_cast<const std::uint64_t*>(xq + static_cast<std::int64_t>(m) * K + k0);
        if constexpr (TYPE == kIqIQ1M) {
          int dt = sdot4(static_cast<std::uint32_t>(wv8), static_cast<std::uint32_t>(xv), 0);
          dt = sdot4(static_cast<std::uint32_t>(wv8 >> 32), static_cast<std::uint32_t>(xv >> 32), dt);
          const int xs8 = xsum8[static_cast<std::int64_t>(m) * (K / 8) + (k0 >> 3)];
          isum[m] += 8 * dt + (wdelta < 0.f ? -xs8 : xs8);
        } else {
          isum[m] = sdot4(static_cast<std::uint32_t>(wv8), static_cast<std::uint32_t>(xv), isum[m]);
          isum[m] = sdot4(static_cast<std::uint32_t>(wv8 >> 32), static_cast<std::uint32_t>(xv >> 32), isum[m]);
        }
      }
      if (si % kSPS == kSPS - 1) {  // close the scale group (all its values share one 32-value activation scale)
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (m >= M) break;
          const float xs = xd[static_cast<std::int64_t>(m) * (K / 32) + (k0 >> 5)];
          acc[m] += wscale * xs * static_cast<float>(isum[m]) * (TYPE == kIqIQ1M ? 0.125f : 1.f);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    float a = acc[m];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o, 32);
    if (lane == 0 && m < M) out[m * out_stride + n] = f2bf(a);
  }
}

}  // namespace

void iq_dequant(int type, const std::uint8_t* src, std::int64_t row_bytes, int rows, int K, std::uint16_t* out,
                hipStream_t s) {
  if (K % 256 != 0) throw std::invalid_argument("strix_kernels: iq_dequant needs K % 256 == 0");
  const std::int64_t n = static_cast<std::int64_t>(rows) * (K / 8);
  const dim3 grid(static_cast<unsigned>((n + 255) / 256));
  if (type == kIqIQ2XXS) hipLaunchKernelGGL(iq_dequant_kernel<kIqIQ2XXS>, grid, dim3(256), 0, s, src, row_bytes, rows, K, out);
  else if (type == kIqIQ2XS) hipLaunchKernelGGL(iq_dequant_kernel<kIqIQ2XS>, grid, dim3(256), 0, s, src, row_bytes, rows, K, out);
  else if (type == kIqIQ1M) hipLaunchKernelGGL(iq_dequant_kernel<kIqIQ1M>, grid, dim3(256), 0, s, src, row_bytes, rows, K, out);
  else throw std::invalid_argument("strix_kernels: iq_dequant type must be IQ1_M, IQ2_XXS or IQ2_XS");
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("iq_dequant: ") + hipGetErrorString(e));
}

void iq_gemv(int type, const std::uint16_t* x, std::int64_t x_stride, const std::uint8_t* w, std::int64_t row_bytes,
             std::uint16_t* out, std::int64_t out_stride, int M, int N, int K, hipStream_t s) {
  if (K % 256 != 0 || M < 1 || M > 8) throw std::invalid_argument("strix_kernels: iq_gemv needs K % 256 == 0, 1 <= M <= 8");
  const dim3 grid((N + 7) / 8);
#define G(T, MT) hipLaunchKernelGGL((iq_gemv_kernel<T, MT>), grid, dim3(256), 0, s, x, x_stride, w, row_bytes, out, out_stride, M, N, K)
#define BY_M(T) do { if (M == 1) G(T, 1); else if (M <= 2) G(T, 2); else if (M <= 4) G(T, 4); else G(T, 8); } while (0)
  if (type == kIqIQ2XXS) BY_M(kIqIQ2XXS);
  else if (type == kIqIQ2XS) BY_M(kIqIQ2XS);
  else if (type == kIqIQ1M) BY_M(kIqIQ1M);
  else throw std::invalid_argument("strix_kernels: iq_gemv type");
#undef BY_M
#undef G
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("iq_gemv: ") + hipGetErrorString(e));
}

void iq_gemv_q8(int type, const std::uint16_t* x, std::int64_t x_stride, const std::uint8_t* w, std::int64_t row_bytes,
                std::uint16_t* out, std::int64_t out_stride, int M, int N, int K, void* ws, hipStream_t s) {
  // ws: M*K int8 + M*K/32 f32 + M*K/8 int32 (caller-provided workspace)
  if (K % 256 != 0 || M < 1 || M > 8) throw std::invalid_argument("strix_kernels: iq_gemv_q8 needs K % 256 == 0, 1 <= M <= 8");
  auto* xq = static_cast<std::int8_t*>(ws);
  auto* xd = reinterpret_cast<float*>(xq + static_cast<std::int64_t>(M) * K);
  auto* xs8 = reinterpret_cast<std::int32_t*>(xd + static_cast<std::int64_t>(M) * (K / 32));
  hipLaunchKernelGGL(iq_quant_x_kernel, dim3((K / 32 + 255) / 256, M), dim3(256), 0, s, x, x_stride, K, xq, xd, xs8);
  const dim3 grid((N + 7) / 8);
#define G(T, MT) hipLaunchKernelGGL((iq_gemv_q8_kernel<T, MT>), grid, dim3(256), 0, s, xq, xd, xs8, w, row_bytes, out, out_stride, M, N, K)
#define BY_M(T) do { if (M == 1) G(T, 1); else if (M <= 2) G(T, 2); else if (M <= 4) G(T, 4); else G(T, 8); } while (0)
  if (type == kIqIQ2XXS) BY_M(kIqIQ2XXS);
  else if (type == kIqIQ2XS) BY_M(kIqIQ2XS);
  else if (type == kIqIQ1M) BY_M(kIqIQ1M);
  else throw std::invalid_argument("strix_kernels: iq_gemv_q8 type");
#undef BY_M
#undef G
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("iq_gemv_q8: ") + hipGetErrorString(e));
}

}  // namespace strix_kernels
