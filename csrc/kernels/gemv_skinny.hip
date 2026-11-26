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

__device__ inline float ld(const float* p, std::int64_t i) { return p[i]; }
__device__ inline float ld(const std::uint16_t* p, std::int64_t i) {
  return __uint_as_float(static_cast<std::uint32_t>(p[i]) << 16);  // bf16
}

// grid (N, S): block (n, s) reduces w[n][k0:k1] against the M rows of x; partial[s][m][n].
template <typename XT, typename WT>
__global__ __launch_bounds__(kThreads) void gemv_partial_kernel(const XT* __restrict__ x, std::int64_t x_stride,
                                                                const WT* __restrict__ w, int M, int N, int K,
                                                                int kchunk, float* __restrict__ partial) {
  const int n = blockIdx.x, s = blockIdx.y;
  const int k0 = s * kchunk, k1 = min(K, k0 + kchunk);
  float acc[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) acc[m] = 0.f;
  const WT* wr = w + static_cast<std::int64_t>(n) * K;
  for (int k = k0 + threadIdx.x; k < k1; k += kThreads) {
    const float wv = ld(wr, k);
#pragma unroll
    for (int m = 0; m < kMaxM; ++m)
      if (m < M) acc[m] += wv * ld(x, static_cast<std::int64_t>(m) * x_stride + k);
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
    partial[(static_cast<std::int64_t>(s) * M + threadIdx.x) * N + n] = v;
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
  if (out_bf16) {
    std::uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    static_cast<std::uint16_t*>(out)[o] = static_cast<std::uint16_t>(u >> 16);
  } else {
    static_cast<float*>(out)[o] = v;
  }
}

}  // namespace

void gemv_skinny(const void* x, std::int64_t x_stride, bool x_bf16, const void* w, bool w_bf16, int M, int N, int K,
                 int splits, float* partial, void* out, std::int64_t out_stride, bool out_bf16, hipStream_t s) {
  if (M < 1 || M > kMaxM) throw std::runtime_error("gemv_skinny: M must be 1..8");
  const int kchunk = ((K + splits - 1) / splits + 63) & ~63;
  const int S = (K + kchunk - 1) / kchunk;
  const dim3 grid(N, S);
  if (x_bf16 && w_bf16)
    hipLaunchKernelGGL((gemv_partial_kernel<std::uint16_t, std::uint16_t>), grid, dim3(kThreads), 0, s,
                       static_cast<const std::uint16_t*>(x), x_stride, static_cast<const std::uint16_t*>(w), M, N, K,
                       kchunk, partial);
  else if (x_bf16)
    hipLaunchKernelGGL((gemv_partial_kernel<std::uint16_t, float>), grid, dim3(kThreads), 0, s,
                       static_cast<const std::uint16_t*>(x), x_stride, static_cast<const float*>(w), M, N, K, kchunk,
                       partial);
  else if (w_bf16)
    hipLaunchKernelGGL((gemv_partial_kernel<float, std::uint16_t>), grid, dim3(kThreads), 0, s,
                       static_cast<const float*>(x), x_stride, static_cast<const std::uint16_t*>(w), M, N, K, kchunk,
                       partial);
  else
    hipLaunchKernelGGL((gemv_partial_kernel<float, float>), grid, dim3(kThreads), 0, s, static_cast<const float*>(x),
                       x_stride, static_cast<const float*>(w), M, N, K, kchunk, partial);
  hipLaunchKernelGGL(gemv_reduce_kernel, dim3((M * N + kThreads - 1) / kThreads), dim3(kThreads), 0, s, partial, S, M,
                     N, out, out_stride, out_bf16);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("gemv_skinny: ") + hipGetErrorString(e));
}

}  // namespace strix_kernels
