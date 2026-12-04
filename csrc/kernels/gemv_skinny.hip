// SPDX-License-Identifier: Apache-2.0
// Skinny GEMV for gfx1151: out[m][n] = sum_k x[m][k] * w[n][k] for M <= 8 rows, fp32 accumulation and
// fp32 (or bf16) output. For the small, wide projections that hipBLASLt handles badly at decode on
// RDNA 3.5 (DeepSeek-V4.1: the mHC hc_fn projection, 24 x 20480 fp32, ~222 us there; the MoE router,
// 384 x 5120, ~196 us). K is split across blocks so even N = 24 fills the GPU; a second kernel adds
// the per-split partials in a fixed order (deterministic, no atomics).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxM = 8;

typedef __bf16 b2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

__device__ inline float ld(const float* p, std::int64_t i) { return p[i]; }
__device__ inline float ld(const std::uint16_t* p, std::int64_t i) {
  return __uint_as_float(static_cast<std::uint32_t>(p[i]) << 16);  // bf16
}
__device__ inline std::uint16_t to_bf16(float v) {
  std::uint32_t u = __float_as_uint(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}
__device__ inline float dot_bf2(std::uint32_t a, std::uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(b2, a), __builtin_bit_cast(b2, b), c, false);
}

// grid (N, S): block (n, s) reduces w[n][k0:k1] against the M rows of x.
// When S == 1 (direct_out != nullptr), writes straight to out and skips the reduce kernel.
template <typename XT, typename WT>
__global__ __launch_bounds__(kThreads) void gemv_partial_kernel(const XT* __restrict__ x, std::int64_t x_stride,
                                                                const WT* __restrict__ w, std::int64_t ldw, int M,
                                                                int N, int K, int kchunk, float* __restrict__ partial,
                                                                void* __restrict__ direct_out, std::int64_t out_stride,
                                                                bool out_bf16) {
  const int n = blockIdx.x, s = blockIdx.y;
  const int k0 = s * kchunk, k1 = min(K, k0 + kchunk);
  float acc[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) acc[m] = 0.f;
  const WT* wr = w + static_cast<std::int64_t>(n) * ldw;

  if constexpr (sizeof(XT) == 2 && sizeof(WT) == 2) {
    // Vectorized bf16 x bf16: 16-byte (8 bf16) loads + v_dot2_f32_bf16.
    const bool vec_ok = (((k0 | k1 | static_cast<int>(x_stride) | K | static_cast<int>(ldw)) & 7) == 0) &&
                        (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(wr)) & 15u) == 0);
    if (vec_ok) {
      const std::uint16_t* xr[kMaxM];
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) xr[m] = x + static_cast<std::int64_t>(m < M ? m : 0) * x_stride;
      for (int k = k0 + threadIdx.x * 8; k < k1; k += kThreads * 8) {
        const u32x4 wv = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(wr + k));
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          if (m >= M) break;
          const uint4 xv = *reinterpret_cast<const uint4*>(xr[m] + k);
          float a = acc[m];
          a = dot_bf2(wv.x, xv.x, a);
          a = dot_bf2(wv.y, xv.y, a);
          a = dot_bf2(wv.z, xv.z, a);
          a = dot_bf2(wv.w, xv.w, a);
          acc[m] = a;
        }
      }
    } else {
      for (int k = k0 + threadIdx.x; k < k1; k += kThreads) {
        const float wv = ld(wr, k);
#pragma unroll
        for (int m = 0; m < kMaxM; ++m)
          if (m < M) acc[m] += wv * ld(x, static_cast<std::int64_t>(m) * x_stride + k);
      }
    }
  } else if constexpr (sizeof(XT) == 4 && sizeof(WT) == 4) {
    // Vectorized f32 x f32: 16-byte (4 f32) loads.
    const bool vec_ok = (((k0 | k1 | static_cast<int>(x_stride) | K) & 3) == 0) &&
                        (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(wr)) & 15u) == 0);
    if (vec_ok) {
      const float* xr[kMaxM];
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) xr[m] = x + static_cast<std::int64_t>(m < M ? m : 0) * x_stride;
      for (int k = k0 + threadIdx.x * 4; k < k1; k += kThreads * 4) {
        const float4 wv = *reinterpret_cast<const float4*>(wr + k);
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          if (m >= M) break;
          const float4 xv = *reinterpret_cast<const float4*>(xr[m] + k);
          acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
      }
    } else {
      for (int k = k0 + threadIdx.x; k < k1; k += kThreads) {
        const float wv = ld(wr, k);
#pragma unroll
        for (int m = 0; m < kMaxM; ++m)
          if (m < M) acc[m] += wv * ld(x, static_cast<std::int64_t>(m) * x_stride + k);
      }
    }
  } else {
    for (int k = k0 + threadIdx.x; k < k1; k += kThreads) {
      const float wv = ld(wr, k);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m)
        if (m < M) acc[m] += wv * ld(x, static_cast<std::int64_t>(m) * x_stride + k);
    }
  }

  __shared__ float red[kMaxM][kThreads / 32];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (m >= M) break;
    float v = acc[m];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    if (lane == 0) red[m][wave] = v;
  }
  __syncthreads();
  if (threadIdx.x < M) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) v += red[threadIdx.x][i];
    if (direct_out) {
      const std::int64_t o = static_cast<std::int64_t>(threadIdx.x) * out_stride + n;
      if (out_bf16) static_cast<std::uint16_t*>(direct_out)[o] = to_bf16(v);
      else static_cast<float*>(direct_out)[o] = v;
    } else {
      partial[(static_cast<std::int64_t>(s) * M + threadIdx.x) * N + n] = v;
    }
  }
}

__global__ __launch_bounds__(kThreads) void gemv_reduce_kernel(const float* __restrict__ partial, int S, int M, int N,
                                                               void* __restrict__ out, std::int64_t out_stride,
                                                               bool out_bf16) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= M * N) return;
  const int m = i / N, n = i % N;
  float v = 0.f;
  for (int s = 0; s < S; ++s) v += partial[(static_cast<std::int64_t>(s) * M + m) * N + n];
  const std::int64_t o = static_cast<std::int64_t>(m) * out_stride + n;
  if (out_bf16) static_cast<std::uint16_t*>(out)[o] = to_bf16(v);
  else static_cast<float*>(out)[o] = v;
}

}  // namespace

void gemv_skinny(const void* x, std::int64_t x_stride, bool x_bf16, const void* w, bool w_bf16, int M, int N, int K,
                 int splits, float* partial, void* out, std::int64_t out_stride, bool out_bf16, hipStream_t s,
                 std::int64_t ldw) {
  if (M < 1 || M > kMaxM) throw std::runtime_error("gemv_skinny: M must be 1..8");
  const std::int64_t w_stride = (ldw > 0) ? ldw : static_cast<std::int64_t>(K);
  const int kchunk = ((K + splits - 1) / splits + 63) & ~63;
  const int S = (K + kchunk - 1) / kchunk;
  const dim3 grid(N, S);
  void* direct_out = (S == 1) ? out : nullptr;
  if (x_bf16 && w_bf16)
    hipLaunchKernelGGL((gemv_partial_kernel<std::uint16_t, std::uint16_t>), grid, dim3(kThreads), 0, s,
                       static_cast<const std::uint16_t*>(x), x_stride, static_cast<const std::uint16_t*>(w), w_stride,
                       M, N, K, kchunk, partial, direct_out, out_stride, out_bf16);
  else if (x_bf16)
    hipLaunchKernelGGL((gemv_partial_kernel<std::uint16_t, float>), grid, dim3(kThreads), 0, s,
                       static_cast<const std::uint16_t*>(x), x_stride, static_cast<const float*>(w), w_stride, M, N, K,
                       kchunk, partial, direct_out, out_stride, out_bf16);
  else if (w_bf16)
    hipLaunchKernelGGL((gemv_partial_kernel<float, std::uint16_t>), grid, dim3(kThreads), 0, s,
                       static_cast<const float*>(x), x_stride, static_cast<const std::uint16_t*>(w), w_stride, M, N, K,
                       kchunk, partial, direct_out, out_stride, out_bf16);
  else
    hipLaunchKernelGGL((gemv_partial_kernel<float, float>), grid, dim3(kThreads), 0, s, static_cast<const float*>(x),
                       x_stride, static_cast<const float*>(w), w_stride, M, N, K, kchunk, partial, direct_out,
                       out_stride, out_bf16);
  if (S > 1) {
    hipLaunchKernelGGL(gemv_reduce_kernel, dim3((M * N + kThreads - 1) / kThreads), dim3(kThreads), 0, s, partial, S, M,
                       N, out, out_stride, out_bf16);
  }
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("gemv_skinny: ") + hipGetErrorString(e));
}

}  // namespace strix_kernels
