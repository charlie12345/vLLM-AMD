// SPDX-License-Identifier: Apache-2.0
// Native lossless BF16 Fused MoE decode & speculative-verify (64/128-pair dedup) kernels for gfx1151
// (RDNA 3.5, wave32): uses hardware v_dot2_f32_bf16 with FP32 accumulation, nontemporal 16-byte
// weight streaming loads, and optional row-stride padding (ldw) to eliminate 4 KiB DRAM/MALL aliasing.
//
// Weight layout (standard vLLM UnquantizedFusedMoEMethod, optional padded last-dim stride):
//   w13 bf16 [E][2I][H] with row stride w13_ld (>= H, multiple of 8), expert stride 2*I*w13_ld
//   w2  bf16 [E][H][I]  with row stride w2_ld  (>= I, multiple of 8), expert stride H*w2_ld
// Deterministic: fixed lane-reduction order and ascending top_k slot sum, zero atomics.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

typedef __bf16 b2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

constexpr int kThreads = 256;
constexpr int kKPerLane = 8;    // 16 bytes = 8 bf16 values = 4x v_dot2_f32_bf16
constexpr int kDedupChunk = 8;  // covers DFlash2 (T=8) in a single pass per unique expert

__device__ __forceinline__ uint4 load_stream16(const std::uint16_t* p) {
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return uint4{v.x, v.y, v.z, v.w};
}

__device__ __forceinline__ float dot8_bf16(uint4 wv, const std::uint16_t* x, float acc) {
  const uint4 xv = *reinterpret_cast<const uint4*>(x);
  acc = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(b2, wv.x), __builtin_bit_cast(b2, xv.x), acc, false);
  acc = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(b2, wv.y), __builtin_bit_cast(b2, xv.y), acc, false);
  acc = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(b2, wv.z), __builtin_bit_cast(b2, xv.z), acc, false);
  acc = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(b2, wv.w), __builtin_bit_cast(b2, xv.w), acc, false);
  return acc;
}

template <int LPR>
__device__ __forceinline__ float reduce_lanes(float v) {
#pragma unroll
  for (int o = 1; o < LPR; o <<= 1) v += __shfl_xor(v, o, LPR);
  return v;
}

__device__ __forceinline__ std::uint16_t f_to_bf16(float v) {
  std::uint32_t u = __float_as_uint(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float activate_swiglu(float g, float u, float swiglu_limit) {
  if (swiglu_limit > 0.f) {
    g = fminf(g, swiglu_limit);
    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
  }
  return (g / (1.f + __expf(-g))) * u;
}

// Single-token / general gate_up + SwiGLU kernel (T=1 or pairs > 128).
template <int LPR, int INF>
__global__ __launch_bounds__(kThreads) void moe_bf16_gate_up_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int top_k, const std::uint16_t* __restrict__ w13, std::int64_t w13_ld,
    std::uint16_t* __restrict__ inter, int I, int H, float swiglu_limit) {
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int pair = blockIdx.y;
  int e = topk_ids[pair];
  if (expert_map) e = e < 0 ? -1 : expert_map[e];
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  if (e < 0) {
    if (i < I && lane == 0) inter[static_cast<std::int64_t>(pair) * I + i] = 0u;
    return;
  }
  if (i >= I) return;

  const std::uint16_t* xp = x + static_cast<std::int64_t>(pair / top_k) * x_stride;
  const std::uint16_t* we = w13 + static_cast<std::int64_t>(e) * (2 * I) * w13_ld;
  const std::uint16_t* wg = we + static_cast<std::int64_t>(i) * w13_ld;
  const std::uint16_t* wu = we + static_cast<std::int64_t>(i + I) * w13_ld;
  constexpr int kstep = LPR * kKPerLane;

  float ag = 0.f, au = 0.f;
  for (int kb = lane * kKPerLane; kb < H; kb += kstep * INF) {
    uint4 wvg[INF], wvu[INF];
#pragma unroll
    for (int u = 0; u < INF; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < H) {
        wvg[u] = load_stream16(wg + k0);
        wvu[u] = load_stream16(wu + k0);
      }
    }
#pragma unroll
    for (int u = 0; u < INF; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < H) {
        ag = dot8_bf16(wvg[u], xp + k0, ag);
        au = dot8_bf16(wvu[u], xp + k0, au);
      }
    }
  }
  const float g0 = reduce_lanes<LPR>(ag);
  const float u0 = reduce_lanes<LPR>(au);
  if (lane == 0) {
    inter[static_cast<std::int64_t>(pair) * I + i] = f_to_bf16(activate_swiglu(g0, u0, swiglu_limit));
  }
}

// Deduplicated gate_up + SwiGLU for 2 <= T <= 16 (pairs <= 128).
// W64=1 handles pairs <= 64 (e.g. DFlash2 T=8, top_k=8) with minimal registers;
// W64=2 handles 65..128 pairs (e.g. BS=2 DFlash2 T=16, top_k=8).
template <int LPR, int INF, int W64 = 1>
__global__ __launch_bounds__(kThreads) void moe_bf16_gate_up_dedup_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int pairs, int top_k, const std::uint16_t* __restrict__ w13,
    std::int64_t w13_ld, std::uint16_t* __restrict__ inter, int I, int H, float swiglu_limit) {
  const int pair = blockIdx.y;
  const int lane32 = threadIdx.x & 31;
  int e0 = -2, e1 = -2, e2 = -2, e3 = -2;
  if (lane32 < pairs) {
    int t = topk_ids[lane32];
    e0 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if (pairs > 32 && lane32 + 32 < pairs) {
    int t = topk_ids[lane32 + 32];
    e1 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if constexpr (W64 == 2) {
    if (pairs > 64 && lane32 + 64 < pairs) {
      int t = topk_ids[lane32 + 64];
      e2 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
    if (pairs > 96 && lane32 + 96 < pairs) {
      int t = topk_ids[lane32 + 96];
      e3 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
  }
  int e;
  if constexpr (W64 == 2) {
    e = (pair < 32)   ? __shfl(e0, pair, 32)
        : (pair < 64) ? __shfl(e1, pair - 32, 32)
        : (pair < 96) ? __shfl(e2, pair - 64, 32)
                      : __shfl(e3, pair - 96, 32);
  } else {
    e = (pair < 32) ? __shfl(e0, pair, 32) : __shfl(e1, pair - 32, 32);
  }
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  if (e < 0) {
    if (i < I && lane == 0) inter[static_cast<std::int64_t>(pair) * I + i] = 0u;
    return;
  }
  std::uint64_t mask = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (pairs > 32) mask |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  std::uint64_t mask1 = 0ull;
  if constexpr (W64 == 2) {
    if (pairs > 64) mask1 = static_cast<std::uint64_t>(__ballot(e2 == e)) & 0xFFFFFFFFull;
    if (pairs > 96) mask1 |= (static_cast<std::uint64_t>(__ballot(e3 == e)) & 0xFFFFFFFFull) << 32;
    const bool earlier = (pair < 64) ? ((mask & ((1ull << pair) - 1ull)) != 0ull)
                                     : (mask != 0ull || (mask1 & ((1ull << (pair - 64)) - 1ull)) != 0ull);
    if (earlier || i >= I) return;
  } else {
    if ((mask & ((1ull << pair) - 1ull)) != 0ull || i >= I) return;
  }

  const std::uint16_t* we = w13 + static_cast<std::int64_t>(e) * (2 * I) * w13_ld;
  const std::uint16_t* wg = we + static_cast<std::int64_t>(i) * w13_ld;
  const std::uint16_t* wu = we + static_cast<std::int64_t>(i + I) * w13_ld;
  constexpr int kstep = LPR * kKPerLane;

  while (mask || (W64 == 2 && mask1)) {
    int occ[kDedupChunk];
    int chunk = 0;
    while (mask && chunk < kDedupChunk) {
      const int p = __ffsll(static_cast<long long>(mask)) - 1;
      occ[chunk++] = p;
      mask &= mask - 1ull;
    }
    if constexpr (W64 == 2) {
      while (mask1 && chunk < kDedupChunk) {
        const int p = 64 + (__ffsll(static_cast<long long>(mask1)) - 1);
        occ[chunk++] = p;
        mask1 &= mask1 - 1ull;
      }
    }
    int xoff[kDedupChunk];
    for (int c = 0; c < chunk; ++c) xoff[c] = (occ[c] / top_k) * static_cast<int>(x_stride);
    float ag[kDedupChunk] = {0.f};
    float au[kDedupChunk] = {0.f};
    for (int kb = lane * kKPerLane; kb < H; kb += kstep * INF) {
      uint4 wvg[INF], wvu[INF];
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          wvg[u] = load_stream16(wg + k0);
          wvu[u] = load_stream16(wu + k0);
        }
      }
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          for (int c = 0; c < chunk; ++c) {
            const std::uint16_t* xp = x + xoff[c] + k0;
            ag[c] = dot8_bf16(wvg[u], xp, ag[c]);
            au[c] = dot8_bf16(wvu[u], xp, au[c]);
          }
        }
      }
    }
    for (int c = 0; c < chunk; ++c) {
      const float g0 = reduce_lanes<LPR>(ag[c]);
      const float u0 = reduce_lanes<LPR>(au[c]);
      if (lane == 0) {
        inter[static_cast<std::int64_t>(occ[c]) * I + i] = f_to_bf16(activate_swiglu(g0, u0, swiglu_limit));
      }
    }
  }
}

// Slot-parallel down + combine for T=1 (or >128 pairs): wave w handles slots w, w+8, ...
// Gives 512 blocks at H=2048, LPR=8 for high CU occupancy on single-token decode.
template <int LPR, int INF>
__global__ __launch_bounds__(kThreads) void moe_bf16_down_kernel(
    const std::uint16_t* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const std::int32_t* __restrict__ expert_map, int top_k,
    const std::uint16_t* __restrict__ w2, std::int64_t w2_ld, std::uint16_t* __restrict__ out, std::int64_t out_stride,
    int I, int H) {
  constexpr int rpw = 32 / LPR;
  constexpr int kW = kThreads / 32;
  __shared__ float part[kW][rpw];
  const int t = blockIdx.y;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x % LPR;
  const int r = (threadIdx.x & 31) / LPR;
  const int h = blockIdx.x * rpw + r;
  constexpr int kstep = LPR * kKPerLane;

  float total = 0.f;
  for (int s = wave; s < top_k; s += kW) {
    const int pair = t * top_k + s;
    int e = topk_ids[pair];
    if (expert_map) e = e < 0 ? -1 : expert_map[e];
    if (e < 0) continue;
    float acc = 0.f;
    if (h < H) {
      const std::uint16_t* ip = inter + static_cast<std::int64_t>(pair) * I;
      const std::uint16_t* wr = w2 + (static_cast<std::int64_t>(e) * H + h) * w2_ld;
      for (int kb = lane * kKPerLane; kb < I; kb += kstep * INF) {
        uint4 wv[INF];
#pragma unroll
        for (int u = 0; u < INF; ++u) {
          const int k0 = kb + u * kstep;
          if (k0 < I) wv[u] = load_stream16(wr + k0);
        }
#pragma unroll
        for (int u = 0; u < INF; ++u) {
          const int k0 = kb + u * kstep;
          if (k0 < I) acc = dot8_bf16(wv[u], ip + k0, acc);
        }
      }
    }
    const float v = reduce_lanes<LPR>(acc);
    if (h < H && lane == 0) total += v * (topk_w ? topk_w[pair] : 1.f);
  }
  if (lane == 0) part[wave][r] = total;
  __syncthreads();
  if (threadIdx.x < rpw) {
    const int hr = blockIdx.x * rpw + threadIdx.x;
    if (hr < H) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < kW; ++w) v += part[w][threadIdx.x];
      out[static_cast<std::int64_t>(t) * out_stride + hr] = f_to_bf16(v);
    }
  }
}

// Deduplicated down projection for 2 <= T <= 16 (pairs <= 128).
template <int LPR, int INF, int W64 = 1>
__global__ __launch_bounds__(kThreads) void moe_bf16_down_dedup_kernel(
    const std::uint16_t* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const std::int32_t* __restrict__ expert_map, int pairs,
    const std::uint16_t* __restrict__ w2, std::int64_t w2_ld, float* __restrict__ down_part, int I, int H) {
  const int pair = blockIdx.y;
  const int lane32 = threadIdx.x & 31;
  int e0 = -2, e1 = -2, e2 = -2, e3 = -2;
  if (lane32 < pairs) {
    int t = topk_ids[lane32];
    e0 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if (pairs > 32 && lane32 + 32 < pairs) {
    int t = topk_ids[lane32 + 32];
    e1 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if constexpr (W64 == 2) {
    if (pairs > 64 && lane32 + 64 < pairs) {
      int t = topk_ids[lane32 + 64];
      e2 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
    if (pairs > 96 && lane32 + 96 < pairs) {
      int t = topk_ids[lane32 + 96];
      e3 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
  }
  int e;
  if constexpr (W64 == 2) {
    e = (pair < 32)   ? __shfl(e0, pair, 32)
        : (pair < 64) ? __shfl(e1, pair - 32, 32)
        : (pair < 96) ? __shfl(e2, pair - 64, 32)
                      : __shfl(e3, pair - 96, 32);
  } else {
    e = (pair < 32) ? __shfl(e0, pair, 32) : __shfl(e1, pair - 32, 32);
  }
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int h = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  if (e < 0) {
    if (h < H && lane == 0) down_part[static_cast<std::int64_t>(pair) * H + h] = 0.f;
    return;
  }
  std::uint64_t mask = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (pairs > 32) mask |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  std::uint64_t mask1 = 0ull;
  if constexpr (W64 == 2) {
    if (pairs > 64) mask1 = static_cast<std::uint64_t>(__ballot(e2 == e)) & 0xFFFFFFFFull;
    if (pairs > 96) mask1 |= (static_cast<std::uint64_t>(__ballot(e3 == e)) & 0xFFFFFFFFull) << 32;
    const bool earlier = (pair < 64) ? ((mask & ((1ull << pair) - 1ull)) != 0ull)
                                     : (mask != 0ull || (mask1 & ((1ull << (pair - 64)) - 1ull)) != 0ull);
    if (earlier || h >= H) return;
  } else {
    if ((mask & ((1ull << pair) - 1ull)) != 0ull || h >= H) return;
  }

  const std::uint16_t* wr = w2 + (static_cast<std::int64_t>(e) * H + h) * w2_ld;
  constexpr int kstep = LPR * kKPerLane;

  while (mask || (W64 == 2 && mask1)) {
    int occ[kDedupChunk];
    int chunk = 0;
    while (mask && chunk < kDedupChunk) {
      const int p = __ffsll(static_cast<long long>(mask)) - 1;
      occ[chunk++] = p;
      mask &= mask - 1ull;
    }
    if constexpr (W64 == 2) {
      while (mask1 && chunk < kDedupChunk) {
        const int p = 64 + (__ffsll(static_cast<long long>(mask1)) - 1);
        occ[chunk++] = p;
        mask1 &= mask1 - 1ull;
      }
    }
    int ioff[kDedupChunk];
    for (int c = 0; c < chunk; ++c) ioff[c] = occ[c] * I;
    float acc[kDedupChunk] = {0.f};
    for (int kb = lane * kKPerLane; kb < I; kb += kstep * INF) {
      uint4 wv[INF];
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) wv[u] = load_stream16(wr + k0);
      }
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) {
          for (int c = 0; c < chunk; ++c) acc[c] = dot8_bf16(wv[u], inter + ioff[c] + k0, acc[c]);
        }
      }
    }
    for (int c = 0; c < chunk; ++c) {
      const float v = reduce_lanes<LPR>(acc[c]);
      if (lane == 0) {
        const int p = occ[c];
        down_part[static_cast<std::int64_t>(p) * H + h] = v * (topk_w ? topk_w[p] : 1.f);
      }
    }
  }
}

__global__ __launch_bounds__(kThreads) void moe_bf16_combine_kernel(
    const float* __restrict__ down_part, int top_k, std::uint16_t* __restrict__ out, std::int64_t out_stride, int H) {
  const int h = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  const int t = static_cast<int>(blockIdx.y);
  if (h >= H) return;
  float v = 0.f;
  const float* base = down_part + static_cast<std::int64_t>(t) * top_k * H + h;
  for (int s = 0; s < top_k; ++s) v += base[static_cast<std::int64_t>(s) * H];
  out[static_cast<std::int64_t>(t) * out_stride + h] = f_to_bf16(v);
}

void check(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: ") + what + ": " + hipGetErrorString(e));
}

template <int LPR, int INF, int W64>
void launch_gu_dedup(const MoeBf16& a, int pairs, std::int64_t w13_ld, hipStream_t s) {
  constexpr int rpb = (kThreads / 32) * (32 / LPR);
  hipLaunchKernelGGL((moe_bf16_gate_up_dedup_kernel<LPR, INF, W64>), dim3((a.I + rpb - 1) / rpb, pairs),
                     dim3(kThreads), 0, s, a.x, a.x_stride, a.topk_ids, a.expert_map, pairs, a.top_k, a.w13, w13_ld,
                     a.inter, a.I, a.H, a.swiglu_limit);
}

template <int LPR, int INF, int W64>
void launch_dn_dedup(const MoeBf16& a, int pairs, std::int64_t w2_ld, hipStream_t s) {
  constexpr int rpb = (kThreads / 32) * (32 / LPR);
  hipLaunchKernelGGL((moe_bf16_down_dedup_kernel<LPR, INF, W64>), dim3((a.H + rpb - 1) / rpb, pairs),
                     dim3(kThreads), 0, s, a.inter, a.topk_ids, a.topk_w, a.expert_map, pairs, a.w2, w2_ld,
                     a.down_part, a.I, a.H);
}

}  // namespace

void moe_bf16(const MoeBf16& a, hipStream_t s) {
  if (a.H % 32 != 0 || a.I % 32 != 0)
    throw std::invalid_argument("strix_kernels: moe_bf16 needs H and I multiples of 32");
  if (a.T <= 0 || a.top_k <= 0) return;

  const std::int64_t w13_ld = a.w13_ld > 0 ? a.w13_ld : static_cast<std::int64_t>(a.H);
  const std::int64_t w2_ld = a.w2_ld > 0 ? a.w2_ld : static_cast<std::int64_t>(a.I);
  if ((w13_ld & 7) != 0 || (w2_ld & 7) != 0)
    throw std::invalid_argument("strix_kernels: moe_bf16 needs w13_ld and w2_ld multiples of 8");

  const int pairs = a.T * a.top_k;
  const bool dedup = (a.T >= 2 && pairs <= 128 && a.down_part != nullptr);
  const int gu_lpr = a.gu_lpr > 0 ? a.gu_lpr : 8;
  const int dn_lpr = a.dn_lpr > 0 ? a.dn_lpr : ((w2_ld >= a.I + 64 && a.I <= 256) ? 8 : 16);

  if (dedup) {
    if (pairs <= 64) {
      if (gu_lpr == 8) launch_gu_dedup<8, 2, 1>(a, pairs, w13_ld, s);
      else if (gu_lpr == 32) launch_gu_dedup<32, 2, 1>(a, pairs, w13_ld, s);
      else launch_gu_dedup<16, 2, 1>(a, pairs, w13_ld, s);
    } else {
      if (gu_lpr == 8) launch_gu_dedup<8, 2, 2>(a, pairs, w13_ld, s);
      else if (gu_lpr == 32) launch_gu_dedup<32, 2, 2>(a, pairs, w13_ld, s);
      else launch_gu_dedup<16, 2, 2>(a, pairs, w13_ld, s);
    }
    check("moe_bf16_gate_up_dedup");
    if (pairs <= 64) {
      if (dn_lpr == 8) launch_dn_dedup<8, 2, 1>(a, pairs, w2_ld, s);
      else if (dn_lpr == 32) launch_dn_dedup<32, 2, 1>(a, pairs, w2_ld, s);
      else launch_dn_dedup<16, 2, 1>(a, pairs, w2_ld, s);
    } else {
      if (dn_lpr == 8) launch_dn_dedup<8, 2, 2>(a, pairs, w2_ld, s);
      else if (dn_lpr == 32) launch_dn_dedup<32, 2, 2>(a, pairs, w2_ld, s);
      else launch_dn_dedup<16, 2, 2>(a, pairs, w2_ld, s);
    }
    check("moe_bf16_down_dedup");
    hipLaunchKernelGGL(moe_bf16_combine_kernel, dim3((a.H + kThreads - 1) / kThreads, a.T), dim3(kThreads), 0, s,
                       a.down_part, a.top_k, a.out, a.out_stride, a.H);
    check("moe_bf16_combine");
  } else {
    constexpr int LPR_G = 16, INF_G = 2;
    constexpr int rpb_g = (kThreads / 32) * (32 / LPR_G);
    hipLaunchKernelGGL((moe_bf16_gate_up_kernel<LPR_G, INF_G>), dim3((a.I + rpb_g - 1) / rpb_g, pairs), dim3(kThreads),
                       0, s, a.x, a.x_stride, a.topk_ids, a.expert_map, a.top_k, a.w13, w13_ld, a.inter, a.I, a.H,
                       a.swiglu_limit);
    check("moe_bf16_gate_up");
    if (dn_lpr == 8) {
      constexpr int rpw = 32 / 8;
      hipLaunchKernelGGL((moe_bf16_down_kernel<8, 2>), dim3((a.H + rpw - 1) / rpw, a.T), dim3(kThreads), 0, s, a.inter,
                         a.topk_ids, a.topk_w, a.expert_map, a.top_k, a.w2, w2_ld, a.out, a.out_stride, a.I, a.H);
    } else {
      constexpr int rpw = 32 / 16;
      hipLaunchKernelGGL((moe_bf16_down_kernel<16, 2>), dim3((a.H + rpw - 1) / rpw, a.T), dim3(kThreads), 0, s, a.inter,
                         a.topk_ids, a.topk_w, a.expert_map, a.top_k, a.w2, w2_ld, a.out, a.out_stride, a.I, a.H);
    }
    check("moe_bf16_down");
  }
}

}  // namespace strix_kernels
