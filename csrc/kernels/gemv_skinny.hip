// SPDX-License-Identifier: Apache-2.0
// Skinny GEMV for gfx1151: out[m][n] = sum_k x[m][k] * w[n][k] for M <= 8 rows, fp32 accumulation and
// fp32 (or bf16) output. For the small, wide projections that hipBLASLt handles badly at decode on
// RDNA 3.5 (DeepSeek-V4.1: the mHC hc_fn projection, 24 x 20480 fp32, ~222 us there; the MoE router,
// 384 x 5120, ~196 us). K is split across blocks so even N = 24 fills the GPU; a second kernel adds
// the per-split partials in a fixed order (deterministic, no atomics).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxM = 8;

int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::atoi(v) : fallback;
}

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

// Fast wave-per-row BF16 x BF16 -> FP32/BF16 GEMV for N >= 64, K >= 512 (S == 1, 0 LDS, 0 barriers).
// 4 waves (128 threads) = 4 output rows per block, 4x software-prefetched nontemporal 16 B weight loads.
constexpr int kWprRowsPerBlock = 4;
constexpr int kWprThreads = kWprRowsPerBlock * 32;  // 128

template <int M_EXACT>
__global__ __launch_bounds__(kWprThreads) void gemv_bf16_wpr_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::uint16_t* __restrict__ w, std::int64_t ldw,
    int N, int K, void* __restrict__ out, std::int64_t out_stride, bool out_bf16) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = static_cast<int>(blockIdx.x) * kWprRowsPerBlock + wave;
  if (n >= N) return;

  const std::uint16_t* wr = w + static_cast<std::int64_t>(n) * ldw;
  const std::uint16_t* xr[M_EXACT];
  float acc[M_EXACT];
#pragma unroll
  for (int m = 0; m < M_EXACT; ++m) {
    xr[m] = x + static_cast<std::int64_t>(m) * x_stride;
    acc[m] = 0.f;
  }

  constexpr int kINF = 4;
  constexpr int kStep = 32 * 8;  // 256 bf16 (512 B) per wave per iter
  for (int kb = lane * 8; kb < K; kb += kStep * kINF) {
    u32x4 wv[kINF];
#pragma unroll
    for (int u = 0; u < kINF; ++u) {
      const int k = kb + u * kStep;
      if (k < K) wv[u] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(wr + k));
    }
#pragma unroll
    for (int u = 0; u < kINF; ++u) {
      const int k = kb + u * kStep;
      if (k < K) {
#pragma unroll
        for (int m = 0; m < M_EXACT; ++m) {
          const uint4 xv = *reinterpret_cast<const uint4*>(xr[m] + k);
          float a = acc[m];
          a = dot_bf2(wv[u].x, xv.x, a);
          a = dot_bf2(wv[u].y, xv.y, a);
          a = dot_bf2(wv[u].z, xv.z, a);
          a = dot_bf2(wv[u].w, xv.w, a);
          acc[m] = a;
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M_EXACT; ++m) {
    float v = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    if (lane == 0) {
      const std::int64_t oi = static_cast<std::int64_t>(m) * out_stride + n;
      if (out_bf16) static_cast<std::uint16_t*>(out)[oi] = to_bf16(v);
      else static_cast<float*>(out)[oi] = v;
    }
  }
}

template <int M_EXACT>
void launch_bf16_wpr(const std::uint16_t* x, std::int64_t x_stride, const std::uint16_t* w, std::int64_t ldw, int N,
                     int K, void* out, std::int64_t out_stride, bool out_bf16, hipStream_t s) {
  const dim3 grid((N + kWprRowsPerBlock - 1) / kWprRowsPerBlock);
  hipLaunchKernelGGL((gemv_bf16_wpr_kernel<M_EXACT>), grid, dim3(kWprThreads), 0, s, x, x_stride, w, ldw, N, K, out,
                     out_stride, out_bf16);
}

// Fast 4-wave (128-thread, 4 items/lane) zero-spill sigmoid + bias + top-k + renorm + scale.
// Sorts each thread's 4 items descending once via a 5-compare register network, then runs top_k
// single-barrier iterations (double-buffered 96 B LDS) with zero inner-loop rescans and native
// v_exp_f32 (exp2f). Deterministic smaller-index tie breaking matches PyTorch topk.
__global__ __launch_bounds__(128) void sigmoid_bias_topk_4w_kernel(
    const void* __restrict__ logits, std::int64_t logits_stride, bool logits_bf16, const void* __restrict__ bias,
    bool bias_bf16, const std::uint8_t* __restrict__ is_padding, float* __restrict__ out_w,
    std::int32_t* __restrict__ out_ids, int T, int E, int top_k, bool renormalize, float scale) {
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= T) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  if (is_padding != nullptr && is_padding[tok] != 0) {
    if (tid < top_k) {
      out_w[static_cast<std::int64_t>(tok) * top_k + tid] = 0.f;
      out_ids[static_cast<std::int64_t>(tok) * top_k + tid] = -1;
    }
    return;
  }

  constexpr float kLog2E = 1.4426950408889634f;
  const std::int64_t row_off = static_cast<std::int64_t>(tok) * logits_stride;

  auto load_item = [&](int j, float& sc, float& sg, int& id) __attribute__((always_inline)) {
    const int e = tid + j * 128;
    if (e < E) {
      const float l = logits_bf16 ? ld(static_cast<const std::uint16_t*>(logits), row_off + e)
                                  : static_cast<const float*>(logits)[row_off + e];
      const float s = 1.f / (1.f + exp2f(-l * kLog2E));
      const float b = (bias == nullptr) ? 0.f
                                        : (bias_bf16 ? ld(static_cast<const std::uint16_t*>(bias), e)
                                                     : static_cast<const float*>(bias)[e]);
      sg = s;
      sc = s + b;
      id = e;
    } else {
      sg = 0.f;
      sc = -INFINITY;
      id = 0x7fffffff;
    }
  };

  float sc0, sg0, sc1, sg1, sc2, sg2, sc3, sg3;
  int id0, id1, id2, id3;
  load_item(0, sc0, sg0, id0);
  load_item(1, sc1, sg1, id1);
  load_item(2, sc2, sg2, id2);
  load_item(3, sc3, sg3, id3);

  auto cswap = [](float& a, float& sa, int& ia, float& b, float& sb, int& ib) __attribute__((always_inline)) {
    if (b > a || (b == a && ib < ia)) {
      const float t = a; a = b; b = t;
      const float ts = sa; sa = sb; sb = ts;
      const int ti = ia; ia = ib; ib = ti;
    }
  };
  // 5-compare sorting network -> sc0 >= sc1 >= sc2 >= sc3 (smaller id wins ties).
  cswap(sc0, sg0, id0, sc1, sg1, id1);
  cswap(sc2, sg2, id2, sc3, sg3, id3);
  cswap(sc0, sg0, id0, sc2, sg2, id2);
  cswap(sc1, sg1, id1, sc3, sg3, id3);
  cswap(sc1, sg1, id1, sc2, sg2, id2);

  __shared__ float s_v[2][4];
  __shared__ float s_s[2][4];
  __shared__ int s_i[2][4];

  int my_out_id = -1;
  float my_out_sig = 0.f;

  for (int k = 0; k < top_k; ++k) {
    float mv = sc0;
    int me = id0;
    float ms = sg0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(mv, off, 32);
      const int oe = __shfl_xor(me, off, 32);
      const float os = __shfl_xor(ms, off, 32);
      if (ov > mv || (ov == mv && oe < me)) {
        mv = ov;
        me = oe;
        ms = os;
      }
    }
    const int buf = k & 1;
    if (lane == 0) {
      s_v[buf][wave] = mv;
      s_i[buf][wave] = me;
      s_s[buf][wave] = ms;
    }
    __syncthreads();

    float gv = s_v[buf][0];
    int ge = s_i[buf][0];
    float gs = s_s[buf][0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      const float ov = s_v[buf][w];
      const int oe = s_i[buf][w];
      const float os = s_s[buf][w];
      if (ov > gv || (ov == gv && oe < ge)) {
        gv = ov;
        ge = oe;
        gs = os;
      }
    }
    if (tid == k) {
      my_out_id = ge;
      my_out_sig = gs;
    }
    if (id0 == ge) {
      sc0 = sc1; sg0 = sg1; id0 = id1;
      sc1 = sc2; sg1 = sg2; id1 = id2;
      sc2 = sc3; sg2 = sg3; id2 = id3;
      sc3 = -INFINITY; sg3 = 0.f; id3 = 0x7fffffff;
    }
  }

  if (wave == 0) {
    float wsum = (lane < top_k) ? my_out_sig : 0.f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) wsum += __shfl_xor(wsum, off, 32);
    if (lane < top_k) {
      const float mult = renormalize ? (wsum > 0.f ? (scale / wsum) : 0.f) : scale;
      out_ids[static_cast<std::int64_t>(tok) * top_k + lane] = my_out_id;
      out_w[static_cast<std::int64_t>(tok) * top_k + lane] = my_out_sig * mult;
    }
  }
}

// Fast 1-wave (32-thread) zero-spill sigmoid + bias + top-k for small E <= 256.
template <int ITEMS>
__global__ __launch_bounds__(32) void sigmoid_bias_topk_kernel(
    const void* __restrict__ logits, std::int64_t logits_stride, bool logits_bf16, const void* __restrict__ bias,
    bool bias_bf16, const std::uint8_t* __restrict__ is_padding, float* __restrict__ out_w,
    std::int32_t* __restrict__ out_ids, int T, int E, int top_k, bool renormalize, float scale) {
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= T) return;
  const int lane = static_cast<int>(threadIdx.x);
  if (is_padding != nullptr && is_padding[tok] != 0) {
    if (lane < top_k) {
      out_w[static_cast<std::int64_t>(tok) * top_k + lane] = 0.f;
      out_ids[static_cast<std::int64_t>(tok) * top_k + lane] = -1;
    }
    return;
  }

  constexpr float kLog2E = 1.4426950408889634f;
  float sig[ITEMS];
  float score[ITEMS];
  const std::int64_t row_off = static_cast<std::int64_t>(tok) * logits_stride;
#pragma unroll
  for (int j = 0; j < ITEMS; ++j) {
    const int e = lane + j * 32;
    if (e < E) {
      const float l = logits_bf16 ? ld(static_cast<const std::uint16_t*>(logits), row_off + e)
                                  : static_cast<const float*>(logits)[row_off + e];
      const float s = 1.f / (1.f + exp2f(-l * kLog2E));
      const float b = (bias == nullptr) ? 0.f
                                        : (bias_bf16 ? ld(static_cast<const std::uint16_t*>(bias), e)
                                                     : static_cast<const float*>(bias)[e]);
      sig[j] = s;
      score[j] = s + b;
    } else {
      sig[j] = 0.f;
      score[j] = -INFINITY;
    }
  }

  int my_out_id = -1;
  float my_out_sig = 0.f;
  for (int k = 0; k < top_k; ++k) {
    float lv = -INFINITY;
    float ls = 0.f;
    int lj = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
      if (score[j] > lv) {
        lv = score[j];
        lj = j;
        ls = sig[j];
      }
    }
    const int le = lane + lj * 32;
    float mv = lv;
    int me = le;
    float ms = ls;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(mv, off, 32);
      const int oe = __shfl_xor(me, off, 32);
      const float os = __shfl_xor(ms, off, 32);
      if (ov > mv || (ov == mv && oe < me)) {
        mv = ov;
        me = oe;
        ms = os;
      }
    }
    if (lane == k) {
      my_out_id = me;
      my_out_sig = ms;
    }
    if (le == me) {
#pragma unroll
      for (int j = 0; j < ITEMS; ++j) {
        if (j == lj) score[j] = -INFINITY;
      }
    }
  }

  float wsum = (lane < top_k) ? my_out_sig : 0.f;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) wsum += __shfl_xor(wsum, off, 32);
  if (lane < top_k) {
    const float mult = renormalize ? (wsum > 0.f ? (scale / wsum) : 0.f) : scale;
    out_ids[static_cast<std::int64_t>(tok) * top_k + lane] = my_out_id;
    out_w[static_cast<std::int64_t>(tok) * top_k + lane] = my_out_sig * mult;
  }
}

}  // namespace

void gemv_skinny(const void* x, std::int64_t x_stride, bool x_bf16, const void* w, bool w_bf16, int M, int N, int K,
                 int splits, float* partial, void* out, std::int64_t out_stride, bool out_bf16, hipStream_t s,
                 std::int64_t ldw) {
  if (M < 1 || M > kMaxM) throw std::runtime_error("gemv_skinny: M must be 1..8");
  const std::int64_t w_stride = (ldw > 0) ? ldw : static_cast<std::int64_t>(K);
  const int kchunk = ((K + splits - 1) / splits + 63) & ~63;
  const int S = (K + kchunk - 1) / kchunk;
  static const int use_wpr = env_int("VLLM_STRIX_SKINNY_WPR", 1);
  if (use_wpr && S == 1 && x_bf16 && w_bf16 && N >= 64 && K >= 512 &&
      (((static_cast<int>(x_stride) | K | static_cast<int>(w_stride)) & 7) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w)) & 15u) == 0)) {
    const auto* xb = static_cast<const std::uint16_t*>(x);
    const auto* wb = static_cast<const std::uint16_t*>(w);
    switch (M) {
      case 1: launch_bf16_wpr<1>(xb, x_stride, wb, w_stride, N, K, out, out_stride, out_bf16, s); break;
      case 2: launch_bf16_wpr<2>(xb, x_stride, wb, w_stride, N, K, out, out_stride, out_bf16, s); break;
      case 3: launch_bf16_wpr<3>(xb, x_stride, wb, w_stride, N, K, out, out_stride, out_bf16, s); break;
      case 4: launch_bf16_wpr<4>(xb, x_stride, wb, w_stride, N, K, out, out_stride, out_bf16, s); break;
      case 5: launch_bf16_wpr<5>(xb, x_stride, wb, w_stride, N, K, out, out_stride, out_bf16, s); break;
      case 6: launch_bf16_wpr<6>(xb, x_stride, wb, w_stride, N, K, out, out_stride, out_bf16, s); break;
      case 7: launch_bf16_wpr<7>(xb, x_stride, wb, w_stride, N, K, out, out_stride, out_bf16, s); break;
      case 8: launch_bf16_wpr<8>(xb, x_stride, wb, w_stride, N, K, out, out_stride, out_bf16, s); break;
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(std::string("gemv_bf16_wpr: ") + hipGetErrorString(e));
    return;
  }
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

void sigmoid_bias_topk(const void* logits, std::int64_t logits_stride, bool logits_bf16, const void* bias,
                       bool bias_bf16, const std::uint8_t* is_padding, float* topk_weights, std::int32_t* topk_ids,
                       int T, int E, int top_k, bool renormalize, float scale, hipStream_t s) {
  if (T <= 0) return;
  if (E <= 0 || E > 512 || top_k <= 0 || top_k > 16 || top_k > E) {
    throw std::invalid_argument("sigmoid_bias_topk: requires 1 <= top_k <= min(16, E) and E <= 512");
  }
  if (E <= 256) {
    hipLaunchKernelGGL((sigmoid_bias_topk_kernel<8>), dim3(T), dim3(32), 0, s, logits, logits_stride, logits_bf16, bias,
                       bias_bf16, is_padding, topk_weights, topk_ids, T, E, top_k, renormalize, scale);
  } else if (T <= 64) {
    hipLaunchKernelGGL(sigmoid_bias_topk_4w_kernel, dim3(T), dim3(128), 0, s, logits, logits_stride, logits_bf16, bias,
                       bias_bf16, is_padding, topk_weights, topk_ids, T, E, top_k, renormalize, scale);
  } else {
    hipLaunchKernelGGL((sigmoid_bias_topk_kernel<16>), dim3(T), dim3(32), 0, s, logits, logits_stride, logits_bf16, bias,
                       bias_bf16, is_padding, topk_weights, topk_ids, T, E, top_k, renormalize, scale);
  }
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("sigmoid_bias_topk: ") + hipGetErrorString(e));
}

}  // namespace strix_kernels
