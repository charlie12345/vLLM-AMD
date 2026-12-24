// SPDX-License-Identifier: Apache-2.0
// 3-bit weight-only (W3A16) decode kernels for gfx1151: dense GEMV and the MoE decode pair
// (gate_up + SiLU, down + weighted combine), same structure as w4.hip.
//
// NK3 layout, per row of K weights (K a multiple of 64):
//   lo: K/4 bytes, the low 2 bits. 32-bit word c covers weights 16c..16c+15; weight 16c+2p sits at
//       bits 2p..2p+1 and weight 16c+2p+1 at bits 16+2p..16+2p+1 (p = 0..7).
//   hi: K/8 bytes, the third bit. 32-bit word d covers weights 32d..32d+31; weight 32d+2p sits at
//       bit p and weight 32d+2p+1 at bit 16+p (p = 0..15).
// So ((lo >> 2p) & 0x00030003) | (((hi >> (8i + p)) & 0x00010001) << 2) is a natural (k, k+1)
// pair of 3-bit codes in the two 16-bit halves, widened exactly with the f16 / bf16 magic.
// Per group of G (multiple of 64) along K: a 16-bit scale and a u8 zero point (0..7).
// w = (code - zero) * scale.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

using h2 = _Float16 __attribute__((ext_vector_type(2)));
using b2 = __bf16 __attribute__((ext_vector_type(2)));
using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));

constexpr int kThreads = 256;
constexpr int kKPerLane = 64;  // weights per lane per step: 16 B of lo + 8 B of hi

template <bool BF>
struct F3;
template <>
struct F3<false> {
  static constexpr std::uint32_t magic = 0x64006400u;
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
struct F3<true> {
  static constexpr std::uint32_t magic = 0x43004300u;
  static constexpr std::uint32_t base = 0x4300u;
  __device__ static inline float dot(std::uint32_t a, std::uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(b2, a), __builtin_bit_cast(b2, b), c, false);
  }
  __device__ static inline std::uint32_t sub(std::uint32_t a, std::uint32_t zz) {
    const float a0 = __uint_as_float(a << 16), a1 = __uint_as_float(a & 0xFFFF0000u);
    const float z0 = __uint_as_float(zz << 16);
    return (__float_as_uint(a0 - z0) >> 16) | (__float_as_uint(a1 - z0) & 0xFFFF0000u);
  }
  __device__ static inline float to_f(std::uint16_t v) { return __uint_as_float(static_cast<std::uint32_t>(v) << 16); }
  __device__ static inline std::uint16_t from_f(float v) {
    std::uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
  }
};

__device__ inline uint4 nt16(const std::uint8_t* p) {
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return uint4{v.x, v.y, v.z, v.w};
}
__device__ inline uint2 nt8(const std::uint8_t* p) {
  const u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
  return uint2{v.x, v.y};
}

// 64 weights (lo: 4 words, hi: 2 words) against 64 activations at x (16-byte aligned).
template <bool BF>
__device__ inline float dot64(const uint4 lo, const uint2 hi, std::uint32_t zz, const std::uint16_t* x, float acc) {
  const std::uint32_t lw[4] = {lo.x, lo.y, lo.z, lo.w};
  const std::uint32_t hw[2] = {hi.x, hi.y};
  const uint4* xp = reinterpret_cast<const uint4*>(x);
#pragma unroll
  for (int c = 0; c < 4; ++c) {  // 16-weight chunk c: lo word c, hi word c/2, hi shift 8*(c&1)
    const uint4 xa = xp[2 * c], xb = xp[2 * c + 1];
    const std::uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    const std::uint32_t l = lw[c], h = hw[c >> 1] >> (8 * (c & 1));
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const std::uint32_t q = ((l >> (2 * p)) & 0x00030003u) | (((h >> p) & 0x00010001u) << 2);
      acc = F3<BF>::dot(F3<BF>::sub(q | F3<BF>::magic, zz), xw[p], acc);
    }
  }
  return acc;
}

template <int LPR>
__device__ inline float reduce_lanes(float v) {
#pragma unroll
  for (int o = 1; o < LPR; o <<= 1) v += __shfl_xor(v, o, LPR);
  return v;
}

// Sum of 64 activations (exact pairs against 1.0).
template <bool BF>
__device__ inline float sum64(const std::uint16_t* x) {
  constexpr std::uint32_t one2 = BF ? 0x3F803F80u : 0x3C003C00u;
  const uint4* xp = reinterpret_cast<const uint4*>(x);
  float acc = 0.f;
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const uint4 xv = xp[v];
    acc = F3<BF>::dot(one2, xv.x, acc);
    acc = F3<BF>::dot(one2, xv.y, acc);
    acc = F3<BF>::dot(one2, xv.z, acc);
    acc = F3<BF>::dot(one2, xv.w, acc);
  }
  return acc;
}

// NR rows; XPER: each row has its own activation row (MoE down), else they share x[0].
// BIAS: float per-group bias (MLX affine, w = s*q + b) in b_row instead of the u8 zero point:
// acc += s * sum(q*x) + b * sum(x) over each group.
template <bool BF, int NR, int LPR, int INF, bool XPER, bool BIAS = false>
__device__ inline void rows_dot3(const std::uint8_t* const* lo_row, const std::uint8_t* const* hi_row,
                                 const std::uint16_t* const* s_row, const std::uint8_t* const* z_row, int K, int G,
                                 const std::uint16_t* const* x, int lane, float* acc,
                                 const std::uint16_t* const* b_row = nullptr) {
  constexpr int kstep = LPR * kKPerLane;
  for (int kb = lane * kKPerLane; kb < K; kb += kstep * INF) {
    uint4 lo[NR][INF];
    uint2 hi[NR][INF];
#pragma unroll
    for (int u = 0; u < INF; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < K) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          lo[r][u] = nt16(lo_row[r] + (k0 >> 2));
          hi[r][u] = nt8(hi_row[r] + (k0 >> 3));
        }
      }
    }
#pragma unroll
    for (int u = 0; u < INF; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < K) {
        const int g = k0 / G;
        if constexpr (BIAS) {
          float sx_shared = 0.f;
          if constexpr (!XPER) sx_shared = sum64<BF>(x[0] + k0);
#pragma unroll
          for (int r = 0; r < NR; ++r) {
            const float sc = F3<BF>::to_f(s_row[r][g]);
            const float bi = F3<BF>::to_f(b_row[r][g]);
            const float sx = XPER ? sum64<BF>(x[r] + k0) : sx_shared;
            const float part = dot64<BF>(lo[r][u], hi[r][u], F3<BF>::base | (F3<BF>::base << 16), x[XPER ? r : 0] + k0, 0.f);
            acc[r] += part * sc + sx * bi;
          }
        } else {
#pragma unroll
          for (int r = 0; r < NR; ++r) {
            const float sc = F3<BF>::to_f(s_row[r][g]);
            const std::uint32_t zb = F3<BF>::base + z_row[r][g];
            const float part = dot64<BF>(lo[r][u], hi[r][u], zb | (zb << 16), x[XPER ? r : 0] + k0, 0.f);
            acc[r] += part * sc;
          }
        }
      }
    }
  }
}

template <int LPR>
constexpr int groups_per_block() { return (kThreads / 32) * (32 / LPR); }

// ---------------------------------------------------------------------------------------------
// Dense single-token GEMV (tests / benchmarks; the model keeps its dense layers in W4).
template <bool BF, int LPR, int INF>
__global__ __launch_bounds__(kThreads) void w3_gemv_kernel(const std::uint16_t* __restrict__ x,
                                                           const std::uint8_t* __restrict__ lo,
                                                           const std::uint8_t* __restrict__ hi,
                                                           const std::uint16_t* __restrict__ s,
                                                           const std::uint8_t* __restrict__ z,
                                                           std::uint16_t* __restrict__ out, int N, int K, int G) {
  const int lane = threadIdx.x % LPR;
  const int n = blockIdx.x * groups_per_block<LPR>() + threadIdx.x / LPR;
  const int nn = n < N ? n : N - 1;
  const std::uint8_t* lr[1] = {lo + static_cast<std::int64_t>(nn) * (K / 4)};
  const std::uint8_t* hr[1] = {hi + static_cast<std::int64_t>(nn) * (K / 8)};
  const std::uint16_t* sr[1] = {s + static_cast<std::int64_t>(nn) * (K / G)};
  const std::uint8_t* zr[1] = {z + static_cast<std::int64_t>(nn) * (K / G)};
  const std::uint16_t* xr[1] = {x};
  float acc[1] = {0.f};
  rows_dot3<BF, 1, LPR, INF, false>(lr, hr, sr, zr, K, G, xr, lane, acc);
  const float v = reduce_lanes<LPR>(acc[0]);
  if (n < N && lane == 0) out[n] = F3<BF>::from_f(v);
}

// MoE gate_up + SiLU: gate row i and up row i+I of the slot's expert together.
template <bool BF, int LPR, int INF, bool BIAS = false>
__global__ __launch_bounds__(kThreads) void moe_w3_gate_up_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int top_k, const std::uint8_t* __restrict__ lo,
    const std::uint8_t* __restrict__ hi, const std::uint16_t* __restrict__ s, const std::uint8_t* __restrict__ z,
    std::uint16_t* __restrict__ inter, int I, int H, int G, const std::uint16_t* __restrict__ bias) {
  const int pair = blockIdx.y;
  int e = topk_ids[pair];
  if (expert_map) e = e < 0 ? -1 : expert_map[e];
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * groups_per_block<LPR>() + threadIdx.x / LPR;
  std::uint16_t* dst = inter + static_cast<std::int64_t>(pair) * I;
  if (e < 0) {
    if (i < I && lane == 0) dst[i] = 0;
    return;
  }
  const std::int64_t rows = 2LL * I, groups = H / G;
  const int ii = i < I ? i : I - 1;
  const std::int64_t r0 = static_cast<std::int64_t>(e) * rows + ii, r1 = r0 + I;
  const std::uint8_t* lr[2] = {lo + r0 * (H / 4), lo + r1 * (H / 4)};
  const std::uint8_t* hr[2] = {hi + r0 * (H / 8), hi + r1 * (H / 8)};
  const std::uint16_t* sr[2] = {s + r0 * groups, s + r1 * groups};
  const std::uint8_t* zr[2] = {BIAS ? nullptr : z + r0 * groups, BIAS ? nullptr : z + r1 * groups};
  const std::uint16_t* br[2] = {BIAS ? bias + r0 * groups : nullptr, BIAS ? bias + r1 * groups : nullptr};
  const std::uint16_t* xr[1] = {x + static_cast<std::int64_t>(pair / top_k) * x_stride};
  float acc[2] = {0.f, 0.f};
  rows_dot3<BF, 2, LPR, INF, false, BIAS>(lr, hr, sr, zr, H, G, xr, lane, acc, br);
  const float gs = reduce_lanes<LPR>(acc[0]);
  const float us = reduce_lanes<LPR>(acc[1]);
  if (i < I && lane == 0) {
    const float gv = F3<BF>::to_f(F3<BF>::from_f(gs));
    const float uv = F3<BF>::to_f(F3<BF>::from_f(us));
    dst[i] = F3<BF>::from_f(gv / (1.f + __expf(-gv)) * uv);
  }
}

// MoE down + weighted combine over the token's slots (ascending slot order).
template <bool BF, int LPR, int INF, bool BIAS = false>
__global__ __launch_bounds__(kThreads) void moe_w3_down_kernel(
    const std::uint16_t* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const std::int32_t* __restrict__ expert_map, int top_k,
    const std::uint8_t* __restrict__ lo, const std::uint8_t* __restrict__ hi, const std::uint16_t* __restrict__ s,
    const std::uint8_t* __restrict__ z, std::uint16_t* __restrict__ out, std::int64_t out_stride, int I, int H, int G,
    const std::uint16_t* __restrict__ bias) {
  const int t = blockIdx.y;
  const int lane = threadIdx.x % LPR;
  const int h = blockIdx.x * groups_per_block<LPR>() + threadIdx.x / LPR;
  const int hh = h < H ? h : H - 1;
  const std::int64_t groups = I / G;
  float total = 0.f;
  for (int sl = 0; sl < top_k; ++sl) {
    const int pair = t * top_k + sl;
    int e = topk_ids[pair];
    if (expert_map) e = e < 0 ? -1 : expert_map[e];
    if (e < 0) continue;
    const std::int64_t row = static_cast<std::int64_t>(e) * H + hh;
    const std::uint8_t* lr[1] = {lo + row * (I / 4)};
    const std::uint8_t* hr[1] = {hi + row * (I / 8)};
    const std::uint16_t* sr[1] = {s + row * groups};
    const std::uint8_t* zr[1] = {BIAS ? nullptr : z + row * groups};
    const std::uint16_t* br[1] = {BIAS ? bias + row * groups : nullptr};
    const std::uint16_t* xr[1] = {inter + static_cast<std::int64_t>(pair) * I};
    float acc[1] = {0.f};
    rows_dot3<BF, 1, LPR, INF, true, BIAS>(lr, hr, sr, zr, I, G, xr, lane, acc, br);
    total += acc[0] * topk_w[pair];
  }
  total = reduce_lanes<LPR>(total);
  if (h < H && lane == 0) out[static_cast<std::int64_t>(t) * out_stride + h] = F3<BF>::from_f(total);
}

// ---------------------------------------------------------------------------------------------
// Precompute per-group activation sums gsum[row][grp] = sum_{k in group} x[row, k] (1 warp/group).
template <bool BF>
__global__ __launch_bounds__(kThreads) void w3_group_sum_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, float* __restrict__ gsum,
    int rows, int K, int G) {
  const int ng = K / G;
  const int wid = static_cast<int>(blockIdx.x) * (kThreads / 32) + (threadIdx.x >> 5);
  if (wid >= rows * ng) return;
  const int r = wid / ng;
  const int grp = wid % ng;
  const int lane = threadIdx.x & 31;
  const std::uint16_t* xr = x + static_cast<std::int64_t>(r) * x_stride + static_cast<std::int64_t>(grp) * G;
  float sum = 0.f;
  for (int k = lane; k < G; k += 32) sum += F3<BF>::to_f(xr[k]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
  if (lane == 0) gsum[wid] = sum;
}

// ---------------------------------------------------------------------------------------------
// Deduplicated 3-bit MoE decode for 2 <= T <= 12 (DFlash2 / spec verification, pairs <= 96):
// each unique expert's NK3 planes are loaded ONCE and reused across all matching token-slots.
template <bool BF>
__device__ inline void decode16_w3(std::uint32_t l, std::uint32_t h, std::uint32_t zz, std::uint32_t (&wq)[8]) {
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const std::uint32_t q = ((l >> (2 * p)) & 0x00030003u) | (((h >> p) & 0x00010001u) << 2);
    wq[p] = F3<BF>::sub(q | F3<BF>::magic, zz);
  }
}

// Fast BF16 affine decode: produces exact bf16 (128.0 + q) via single OR (no FP32 sub);
// the 128*s offset is folded once per group into (bias - 128*s) * x_gsum in the epilogue.
__device__ inline void decode16_w3_plus128(std::uint32_t l, std::uint32_t h, std::uint32_t (&wq)[8]) {
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    wq[p] = ((l >> (2 * p)) & 0x00030003u) | (((h >> p) & 0x00010001u) << 2) | 0x43004300u;
  }
}

template <bool BF>
__device__ inline float dot16_w3(const std::uint32_t (&wq)[8], const std::uint16_t* x, float acc) {
  const uint4* xp = reinterpret_cast<const uint4*>(x);
  const uint4 xa = xp[0], xb = xp[1];
  acc = F3<BF>::dot(wq[0], xa.x, acc);
  acc = F3<BF>::dot(wq[1], xa.y, acc);
  acc = F3<BF>::dot(wq[2], xa.z, acc);
  acc = F3<BF>::dot(wq[3], xa.w, acc);
  acc = F3<BF>::dot(wq[4], xb.x, acc);
  acc = F3<BF>::dot(wq[5], xb.y, acc);
  acc = F3<BF>::dot(wq[6], xb.z, acc);
  acc = F3<BF>::dot(wq[7], xb.w, acc);
  return acc;
}

template <bool BF, int LPR, bool BIAS, bool HI = false, bool USE_GSUM = false>
__global__ __launch_bounds__(kThreads) void moe_w3_gate_up_dedup_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int top_k, int pairs, const std::uint8_t* __restrict__ lo,
    const std::uint8_t* __restrict__ hi, const std::uint16_t* __restrict__ s, const std::uint8_t* __restrict__ z,
    std::uint16_t* __restrict__ inter, int I, int H, int G, const std::uint16_t* __restrict__ bias,
    const float* __restrict__ x_gsum) {
  const int pair = blockIdx.y;
  const int lane32 = threadIdx.x & 31;
  int e0 = -2, e1 = -2, e2 = -2;
  if (lane32 < pairs) {
    const int t = topk_ids[lane32];
    e0 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if (pairs > 32 && lane32 + 32 < pairs) {
    const int t = topk_ids[lane32 + 32];
    e1 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if constexpr (HI) {
    if (pairs > 64 && lane32 + 64 < pairs) {
      const int t = topk_ids[lane32 + 64];
      e2 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
  }
  int e;
  if constexpr (HI) {
    e = (pair < 32) ? __shfl(e0, pair, 32) : ((pair < 64) ? __shfl(e1, pair - 32, 32) : __shfl(e2, pair - 64, 32));
  } else {
    e = (pair < 32) ? __shfl(e0, pair, 32) : __shfl(e1, pair - 32, 32);
  }
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * groups_per_block<LPR>() + threadIdx.x / LPR;
  if (e < 0) {
    if (i < I && lane == 0) inter[static_cast<std::int64_t>(pair) * I + i] = 0;
    return;
  }
  std::uint64_t mask = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (pairs > 32) mask |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  std::uint32_t mask2 = 0u;
  if constexpr (HI) {
    if (pairs > 64) mask2 = static_cast<std::uint32_t>(__ballot(e2 == e));
    const bool earlier =
        (pair < 64) ? ((mask & ((1ull << pair) - 1ull)) != 0ull)
                    : (mask != 0ull || (mask2 & ((1u << (pair - 64)) - 1u)) != 0u);
    if (earlier || i >= I) return;
  } else {
    if ((mask & ((1ull << pair) - 1ull)) != 0ull || i >= I) return;
  }

  const std::int64_t rows = 2LL * I, groups = H / G;
  const std::int64_t r0 = static_cast<std::int64_t>(e) * rows + i, r1 = r0 + I;
  const std::uint8_t* lg = lo + r0 * (H / 4);
  const std::uint8_t* lu = lo + r1 * (H / 4);
  const std::uint8_t* hg = hi + r0 * (H / 8);
  const std::uint8_t* hu = hi + r1 * (H / 8);
  const std::uint16_t* sg = s + r0 * groups;
  const std::uint16_t* su = s + r1 * groups;
  const std::uint8_t* zg = BIAS ? nullptr : z + r0 * groups;
  const std::uint8_t* zu = BIAS ? nullptr : z + r1 * groups;
  const std::uint16_t* bg = BIAS ? bias + r0 * groups : nullptr;
  const std::uint16_t* bu = BIAS ? bias + r1 * groups : nullptr;
  constexpr int kstep = LPR * kKPerLane;
  constexpr int kINF = (LPR <= 16) ? 4 : 2;
  constexpr int kDedupChunk = 6;
  constexpr bool kPlus128 = (BF && BIAS && USE_GSUM);

  auto emit_inter = [&](int occ_p, float ag_v, float au_v) {
    const float gs = reduce_lanes<LPR>(ag_v);
    const float us = reduce_lanes<LPR>(au_v);
    if (lane == 0) {
      const float gv = F3<BF>::to_f(F3<BF>::from_f(gs));
      const float uv = F3<BF>::to_f(F3<BF>::from_f(us));
      inter[static_cast<std::int64_t>(occ_p) * I + i] = F3<BF>::from_f(gv / (1.f + __expf(-gv)) * uv);
    }
  };

  while (mask || (HI && mask2)) {
    int occ[kDedupChunk];
    int chunk = 0;
    while (mask && chunk < kDedupChunk) {
      const int p = __ffsll(static_cast<long long>(mask)) - 1;
      occ[chunk++] = p;
      mask &= mask - 1ull;
    }
    if constexpr (HI) {
      while (mask2 && chunk < kDedupChunk) {
        const int p = 64 + (__ffs(static_cast<int>(mask2)) - 1);
        occ[chunk++] = p;
        mask2 &= mask2 - 1u;
      }
    }

    // Specialized scalar fast paths for chunk==1 (~80% of experts) and chunk==2 (~17% of experts)
    // to eliminate dynamic array indexing & VGPR scratch spills.
    if constexpr (USE_GSUM) {
      if (chunk == 1) {
        const int tok0 = occ[0] / top_k;
        const std::uint16_t* xp0 = x + static_cast<std::int64_t>(tok0) * x_stride;
        float ag0 = 0.f, au0 = 0.f;
        for (int kb = lane * kKPerLane; kb < H; kb += kstep * kINF) {
          uint4 lvg[kINF], lvu[kINF];
          uint2 hvg[kINF], hvu[kINF];
#pragma unroll
          for (int u = 0; u < kINF; ++u) {
            const int k0 = kb + u * kstep;
            if (k0 < H) {
              lvg[u] = nt16(lg + (k0 >> 2));
              hvg[u] = nt8(hg + (k0 >> 3));
              lvu[u] = nt16(lu + (k0 >> 2));
              hvu[u] = nt8(hu + (k0 >> 3));
            }
          }
#pragma unroll
          for (int u = 0; u < kINF; ++u) {
            const int k0 = kb + u * kstep;
            if (k0 < H) {
              const int g = k0 / G;
              const float scg = F3<BF>::to_f(sg[g]);
              const float scu = F3<BF>::to_f(su[g]);
              const std::uint32_t zz = F3<BF>::base | (F3<BF>::base << 16);
              {
                const std::uint32_t lw[4] = {lvg[u].x, lvg[u].y, lvg[u].z, lvg[u].w};
                const std::uint32_t hw[2] = {hvg[u].x, hvg[u].y};
                float pg = 0.f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  std::uint32_t wq[8];
                  if constexpr (kPlus128) decode16_w3_plus128(lw[q], hw[q >> 1] >> (8 * (q & 1)), wq);
                  else decode16_w3<BF>(lw[q], hw[q >> 1] >> (8 * (q & 1)), zz, wq);
                  pg = dot16_w3<BF>(wq, xp0 + k0 + q * 16, pg);
                }
                ag0 = fmaf(pg, scg, ag0);
              }
              {
                const std::uint32_t lw[4] = {lvu[u].x, lvu[u].y, lvu[u].z, lvu[u].w};
                const std::uint32_t hw[2] = {hvu[u].x, hvu[u].y};
                float pu = 0.f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  std::uint32_t wq[8];
                  if constexpr (kPlus128) decode16_w3_plus128(lw[q], hw[q >> 1] >> (8 * (q & 1)), wq);
                  else decode16_w3<BF>(lw[q], hw[q >> 1] >> (8 * (q & 1)), zz, wq);
                  pu = dot16_w3<BF>(wq, xp0 + k0 + q * 16, pu);
                }
                au0 = fmaf(pu, scu, au0);
              }
            }
          }
        }
        const float* gs0 = x_gsum + static_cast<std::int64_t>(tok0) * groups;
        for (int grp = lane; grp < groups; grp += LPR) {
          const float gsv = gs0[grp];
          const float cbg = kPlus128 ? (F3<BF>::to_f(bg[grp]) - 128.f * F3<BF>::to_f(sg[grp])) : F3<BF>::to_f(bg[grp]);
          const float cbu = kPlus128 ? (F3<BF>::to_f(bu[grp]) - 128.f * F3<BF>::to_f(su[grp])) : F3<BF>::to_f(bu[grp]);
          ag0 = fmaf(cbg, gsv, ag0);
          au0 = fmaf(cbu, gsv, au0);
        }
        emit_inter(occ[0], ag0, au0);
        continue;
      }
      if (chunk == 2) {
        const int tok0 = occ[0] / top_k, tok1 = occ[1] / top_k;
        const std::uint16_t* xp0 = x + static_cast<std::int64_t>(tok0) * x_stride;
        const std::uint16_t* xp1 = x + static_cast<std::int64_t>(tok1) * x_stride;
        float ag0 = 0.f, ag1 = 0.f, au0 = 0.f, au1 = 0.f;
        for (int kb = lane * kKPerLane; kb < H; kb += kstep * kINF) {
          uint4 lvg[kINF], lvu[kINF];
          uint2 hvg[kINF], hvu[kINF];
#pragma unroll
          for (int u = 0; u < kINF; ++u) {
            const int k0 = kb + u * kstep;
            if (k0 < H) {
              lvg[u] = nt16(lg + (k0 >> 2));
              hvg[u] = nt8(hg + (k0 >> 3));
              lvu[u] = nt16(lu + (k0 >> 2));
              hvu[u] = nt8(hu + (k0 >> 3));
            }
          }
#pragma unroll
          for (int u = 0; u < kINF; ++u) {
            const int k0 = kb + u * kstep;
            if (k0 < H) {
              const int g = k0 / G;
              const float scg = F3<BF>::to_f(sg[g]);
              const float scu = F3<BF>::to_f(su[g]);
              const std::uint32_t zz = F3<BF>::base | (F3<BF>::base << 16);
              {
                const std::uint32_t lw[4] = {lvg[u].x, lvg[u].y, lvg[u].z, lvg[u].w};
                const std::uint32_t hw[2] = {hvg[u].x, hvg[u].y};
                float pg0 = 0.f, pg1 = 0.f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  std::uint32_t wq[8];
                  if constexpr (kPlus128) decode16_w3_plus128(lw[q], hw[q >> 1] >> (8 * (q & 1)), wq);
                  else decode16_w3<BF>(lw[q], hw[q >> 1] >> (8 * (q & 1)), zz, wq);
                  pg0 = dot16_w3<BF>(wq, xp0 + k0 + q * 16, pg0);
                  pg1 = dot16_w3<BF>(wq, xp1 + k0 + q * 16, pg1);
                }
                ag0 = fmaf(pg0, scg, ag0);
                ag1 = fmaf(pg1, scg, ag1);
              }
              {
                const std::uint32_t lw[4] = {lvu[u].x, lvu[u].y, lvu[u].z, lvu[u].w};
                const std::uint32_t hw[2] = {hvu[u].x, hvu[u].y};
                float pu0 = 0.f, pu1 = 0.f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  std::uint32_t wq[8];
                  if constexpr (kPlus128) decode16_w3_plus128(lw[q], hw[q >> 1] >> (8 * (q & 1)), wq);
                  else decode16_w3<BF>(lw[q], hw[q >> 1] >> (8 * (q & 1)), zz, wq);
                  pu0 = dot16_w3<BF>(wq, xp0 + k0 + q * 16, pu0);
                  pu1 = dot16_w3<BF>(wq, xp1 + k0 + q * 16, pu1);
                }
                au0 = fmaf(pu0, scu, au0);
                au1 = fmaf(pu1, scu, au1);
              }
            }
          }
        }
        const float* gs0 = x_gsum + static_cast<std::int64_t>(tok0) * groups;
        const float* gs1 = x_gsum + static_cast<std::int64_t>(tok1) * groups;
        for (int grp = lane; grp < groups; grp += LPR) {
          const float cbg = kPlus128 ? (F3<BF>::to_f(bg[grp]) - 128.f * F3<BF>::to_f(sg[grp])) : F3<BF>::to_f(bg[grp]);
          const float cbu = kPlus128 ? (F3<BF>::to_f(bu[grp]) - 128.f * F3<BF>::to_f(su[grp])) : F3<BF>::to_f(bu[grp]);
          const float v0 = gs0[grp], v1 = gs1[grp];
          ag0 = fmaf(cbg, v0, ag0);
          ag1 = fmaf(cbg, v1, ag1);
          au0 = fmaf(cbu, v0, au0);
          au1 = fmaf(cbu, v1, au1);
        }
        emit_inter(occ[0], ag0, au0);
        emit_inter(occ[1], ag1, au1);
        continue;
      }
    }

    const std::uint16_t* xp[kDedupChunk];
    for (int c = 0; c < chunk; ++c) xp[c] = x + static_cast<std::int64_t>(occ[c] / top_k) * x_stride;
    float ag[kDedupChunk] = {0.f};
    float au[kDedupChunk] = {0.f};

    for (int kb = lane * kKPerLane; kb < H; kb += kstep * kINF) {
      uint4 lvg[kINF], lvu[kINF];
      uint2 hvg[kINF], hvu[kINF];
#pragma unroll
      for (int u = 0; u < kINF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          lvg[u] = nt16(lg + (k0 >> 2));
          hvg[u] = nt8(hg + (k0 >> 3));
          lvu[u] = nt16(lu + (k0 >> 2));
          hvu[u] = nt8(hu + (k0 >> 3));
        }
      }
#pragma unroll
      for (int u = 0; u < kINF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          const int g = k0 / G;
          const float scg = F3<BF>::to_f(sg[g]);
          const float scu = F3<BF>::to_f(su[g]);
          const float big = (BIAS && !USE_GSUM) ? F3<BF>::to_f(bg[g]) : 0.f;
          const float biu = (BIAS && !USE_GSUM) ? F3<BF>::to_f(bu[g]) : 0.f;
          const std::uint32_t zzg = BIAS ? (F3<BF>::base | (F3<BF>::base << 16))
                                         : ((F3<BF>::base + zg[g]) | ((F3<BF>::base + zg[g]) << 16));
          const std::uint32_t zzu = BIAS ? (F3<BF>::base | (F3<BF>::base << 16))
                                         : ((F3<BF>::base + zu[g]) | ((F3<BF>::base + zu[g]) << 16));
          float xs[kDedupChunk];
          if constexpr (BIAS && !USE_GSUM) {
            for (int c = 0; c < chunk; ++c) xs[c] = sum64<BF>(xp[c] + k0);
          }
          {
            const std::uint32_t lw[4] = {lvg[u].x, lvg[u].y, lvg[u].z, lvg[u].w};
            const std::uint32_t hw[2] = {hvg[u].x, hvg[u].y};
            float pg[kDedupChunk] = {0.f};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              std::uint32_t wq[8];
              if constexpr (kPlus128) decode16_w3_plus128(lw[q], hw[q >> 1] >> (8 * (q & 1)), wq);
              else decode16_w3<BF>(lw[q], hw[q >> 1] >> (8 * (q & 1)), zzg, wq);
              for (int c = 0; c < chunk; ++c) pg[c] = dot16_w3<BF>(wq, xp[c] + k0 + q * 16, pg[c]);
            }
            for (int c = 0; c < chunk; ++c) {
              ag[c] = fmaf(pg[c], scg, ag[c]);
              if constexpr (BIAS && !USE_GSUM) ag[c] = fmaf(xs[c], big, ag[c]);
            }
          }
          {
            const std::uint32_t lw[4] = {lvu[u].x, lvu[u].y, lvu[u].z, lvu[u].w};
            const std::uint32_t hw[2] = {hvu[u].x, hvu[u].y};
            float pu[kDedupChunk] = {0.f};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              std::uint32_t wq[8];
              if constexpr (kPlus128) decode16_w3_plus128(lw[q], hw[q >> 1] >> (8 * (q & 1)), wq);
              else decode16_w3<BF>(lw[q], hw[q >> 1] >> (8 * (q & 1)), zzu, wq);
              for (int c = 0; c < chunk; ++c) pu[c] = dot16_w3<BF>(wq, xp[c] + k0 + q * 16, pu[c]);
            }
            for (int c = 0; c < chunk; ++c) {
              au[c] = fmaf(pu[c], scu, au[c]);
              if constexpr (BIAS && !USE_GSUM) au[c] = fmaf(xs[c], biu, au[c]);
            }
          }
        }
      }
    }
    if constexpr (USE_GSUM) {
      for (int grp = lane; grp < groups; grp += LPR) {
        const float cbg = kPlus128 ? (F3<BF>::to_f(bg[grp]) - 128.f * F3<BF>::to_f(sg[grp])) : F3<BF>::to_f(bg[grp]);
        const float cbu = kPlus128 ? (F3<BF>::to_f(bu[grp]) - 128.f * F3<BF>::to_f(su[grp])) : F3<BF>::to_f(bu[grp]);
        for (int c = 0; c < chunk; ++c) {
          const float gsv = x_gsum[static_cast<std::int64_t>(occ[c] / top_k) * groups + grp];
          ag[c] = fmaf(cbg, gsv, ag[c]);
          au[c] = fmaf(cbu, gsv, au[c]);
        }
      }
    }
    for (int c = 0; c < chunk; ++c) emit_inter(occ[c], ag[c], au[c]);
  }
}

template <bool BF, int LPR, bool BIAS, bool HI = false, bool USE_GSUM = false>
__global__ __launch_bounds__(kThreads) void moe_w3_down_dedup_kernel(
    const std::uint16_t* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int pairs, const std::uint8_t* __restrict__ lo,
    const std::uint8_t* __restrict__ hi, const std::uint16_t* __restrict__ s, const std::uint8_t* __restrict__ z,
    float* __restrict__ down_part, int I, int H, int G, const std::uint16_t* __restrict__ bias,
    const float* __restrict__ inter_gsum) {
  const int pair = blockIdx.y;
  const int lane32 = threadIdx.x & 31;
  int e0 = -2, e1 = -2, e2 = -2;
  if (lane32 < pairs) {
    const int t = topk_ids[lane32];
    e0 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if (pairs > 32 && lane32 + 32 < pairs) {
    const int t = topk_ids[lane32 + 32];
    e1 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if constexpr (HI) {
    if (pairs > 64 && lane32 + 64 < pairs) {
      const int t = topk_ids[lane32 + 64];
      e2 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
  }
  int e;
  if constexpr (HI) {
    e = (pair < 32) ? __shfl(e0, pair, 32) : ((pair < 64) ? __shfl(e1, pair - 32, 32) : __shfl(e2, pair - 64, 32));
  } else {
    e = (pair < 32) ? __shfl(e0, pair, 32) : __shfl(e1, pair - 32, 32);
  }
  const int lane = threadIdx.x % LPR;
  const int h = blockIdx.x * groups_per_block<LPR>() + threadIdx.x / LPR;
  if (e < 0) {
    if (h < H && lane == 0) down_part[static_cast<std::int64_t>(pair) * H + h] = 0.f;
    return;
  }
  std::uint64_t mask = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (pairs > 32) mask |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  std::uint32_t mask2 = 0u;
  if constexpr (HI) {
    if (pairs > 64) mask2 = static_cast<std::uint32_t>(__ballot(e2 == e));
    const bool earlier =
        (pair < 64) ? ((mask & ((1ull << pair) - 1ull)) != 0ull)
                    : (mask != 0ull || (mask2 & ((1u << (pair - 64)) - 1u)) != 0u);
    if (earlier || h >= H) return;
  } else {
    if ((mask & ((1ull << pair) - 1ull)) != 0ull || h >= H) return;
  }

  const std::int64_t groups = I / G;
  const std::int64_t row = static_cast<std::int64_t>(e) * H + h;
  const std::uint8_t* lr = lo + row * (I / 4);
  const std::uint8_t* hr = hi + row * (I / 8);
  const std::uint16_t* sr = s + row * groups;
  const std::uint8_t* zr = BIAS ? nullptr : z + row * groups;
  const std::uint16_t* br = BIAS ? bias + row * groups : nullptr;
  constexpr int kstep = LPR * kKPerLane;
  constexpr int kINF = 2;
  constexpr int kDedupChunk = 6;
  constexpr bool kPlus128 = (BF && BIAS && USE_GSUM);

  while (mask || (HI && mask2)) {
    int occ[kDedupChunk];
    int chunk = 0;
    while (mask && chunk < kDedupChunk) {
      const int p = __ffsll(static_cast<long long>(mask)) - 1;
      occ[chunk++] = p;
      mask &= mask - 1ull;
    }
    if constexpr (HI) {
      while (mask2 && chunk < kDedupChunk) {
        const int p = 64 + (__ffs(static_cast<int>(mask2)) - 1);
        occ[chunk++] = p;
        mask2 &= mask2 - 1u;
      }
    }

    if constexpr (USE_GSUM) {
      if (chunk == 1) {
        const std::uint16_t* xp0 = inter + static_cast<std::int64_t>(occ[0]) * I;
        float acc0 = 0.f;
        for (int kb = lane * kKPerLane; kb < I; kb += kstep * kINF) {
          uint4 lv[kINF];
          uint2 hv[kINF];
#pragma unroll
          for (int u = 0; u < kINF; ++u) {
            const int k0 = kb + u * kstep;
            if (k0 < I) {
              lv[u] = nt16(lr + (k0 >> 2));
              hv[u] = nt8(hr + (k0 >> 3));
            }
          }
#pragma unroll
          for (int u = 0; u < kINF; ++u) {
            const int k0 = kb + u * kstep;
            if (k0 < I) {
              const int g = k0 / G;
              const float sc = F3<BF>::to_f(sr[g]);
              const std::uint32_t zz = F3<BF>::base | (F3<BF>::base << 16);
              const std::uint32_t lw[4] = {lv[u].x, lv[u].y, lv[u].z, lv[u].w};
              const std::uint32_t hw[2] = {hv[u].x, hv[u].y};
              float part = 0.f;
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                std::uint32_t wq[8];
                if constexpr (kPlus128) decode16_w3_plus128(lw[q], hw[q >> 1] >> (8 * (q & 1)), wq);
                else decode16_w3<BF>(lw[q], hw[q >> 1] >> (8 * (q & 1)), zz, wq);
                part = dot16_w3<BF>(wq, xp0 + k0 + q * 16, part);
              }
              acc0 = fmaf(part, sc, acc0);
            }
          }
        }
        const float* gs0 = inter_gsum + static_cast<std::int64_t>(occ[0]) * groups;
        for (int grp = lane; grp < groups; grp += LPR) {
          const float cb = kPlus128 ? (F3<BF>::to_f(br[grp]) - 128.f * F3<BF>::to_f(sr[grp])) : F3<BF>::to_f(br[grp]);
          acc0 = fmaf(cb, gs0[grp], acc0);
        }
        const float v0 = reduce_lanes<LPR>(acc0);
        if (lane == 0) down_part[static_cast<std::int64_t>(occ[0]) * H + h] = v0;
        continue;
      }
      if (chunk == 2) {
        const std::uint16_t* xp0 = inter + static_cast<std::int64_t>(occ[0]) * I;
        const std::uint16_t* xp1 = inter + static_cast<std::int64_t>(occ[1]) * I;
        float acc0 = 0.f, acc1 = 0.f;
        for (int kb = lane * kKPerLane; kb < I; kb += kstep * kINF) {
          uint4 lv[kINF];
          uint2 hv[kINF];
#pragma unroll
          for (int u = 0; u < kINF; ++u) {
            const int k0 = kb + u * kstep;
            if (k0 < I) {
              lv[u] = nt16(lr + (k0 >> 2));
              hv[u] = nt8(hr + (k0 >> 3));
            }
          }
#pragma unroll
          for (int u = 0; u < kINF; ++u) {
            const int k0 = kb + u * kstep;
            if (k0 < I) {
              const int g = k0 / G;
              const float sc = F3<BF>::to_f(sr[g]);
              const std::uint32_t zz = F3<BF>::base | (F3<BF>::base << 16);
              const std::uint32_t lw[4] = {lv[u].x, lv[u].y, lv[u].z, lv[u].w};
              const std::uint32_t hw[2] = {hv[u].x, hv[u].y};
              float p0 = 0.f, p1 = 0.f;
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                std::uint32_t wq[8];
                if constexpr (kPlus128) decode16_w3_plus128(lw[q], hw[q >> 1] >> (8 * (q & 1)), wq);
                else decode16_w3<BF>(lw[q], hw[q >> 1] >> (8 * (q & 1)), zz, wq);
                p0 = dot16_w3<BF>(wq, xp0 + k0 + q * 16, p0);
                p1 = dot16_w3<BF>(wq, xp1 + k0 + q * 16, p1);
              }
              acc0 = fmaf(p0, sc, acc0);
              acc1 = fmaf(p1, sc, acc1);
            }
          }
        }
        const float* gs0 = inter_gsum + static_cast<std::int64_t>(occ[0]) * groups;
        const float* gs1 = inter_gsum + static_cast<std::int64_t>(occ[1]) * groups;
        for (int grp = lane; grp < groups; grp += LPR) {
          const float cb = kPlus128 ? (F3<BF>::to_f(br[grp]) - 128.f * F3<BF>::to_f(sr[grp])) : F3<BF>::to_f(br[grp]);
          acc0 = fmaf(cb, gs0[grp], acc0);
          acc1 = fmaf(cb, gs1[grp], acc1);
        }
        const float v0 = reduce_lanes<LPR>(acc0);
        const float v1 = reduce_lanes<LPR>(acc1);
        if (lane == 0) {
          down_part[static_cast<std::int64_t>(occ[0]) * H + h] = v0;
          down_part[static_cast<std::int64_t>(occ[1]) * H + h] = v1;
        }
        continue;
      }
    }

    const std::uint16_t* xp[kDedupChunk];
    for (int c = 0; c < chunk; ++c) xp[c] = inter + static_cast<std::int64_t>(occ[c]) * I;
    float acc[kDedupChunk] = {0.f};

    for (int kb = lane * kKPerLane; kb < I; kb += kstep * kINF) {
      uint4 lv[kINF];
      uint2 hv[kINF];
#pragma unroll
      for (int u = 0; u < kINF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) {
          lv[u] = nt16(lr + (k0 >> 2));
          hv[u] = nt8(hr + (k0 >> 3));
        }
      }
#pragma unroll
      for (int u = 0; u < kINF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) {
          const int g = k0 / G;
          const float sc = F3<BF>::to_f(sr[g]);
          const float bi = (BIAS && !USE_GSUM) ? F3<BF>::to_f(br[g]) : 0.f;
          const std::uint32_t zz = BIAS ? (F3<BF>::base | (F3<BF>::base << 16))
                                        : ((F3<BF>::base + zr[g]) | ((F3<BF>::base + zr[g]) << 16));
          const std::uint32_t lw[4] = {lv[u].x, lv[u].y, lv[u].z, lv[u].w};
          const std::uint32_t hw[2] = {hv[u].x, hv[u].y};
          float part[kDedupChunk] = {0.f};
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            std::uint32_t wq[8];
            if constexpr (kPlus128) decode16_w3_plus128(lw[q], hw[q >> 1] >> (8 * (q & 1)), wq);
            else decode16_w3<BF>(lw[q], hw[q >> 1] >> (8 * (q & 1)), zz, wq);
            for (int c = 0; c < chunk; ++c) part[c] = dot16_w3<BF>(wq, xp[c] + k0 + q * 16, part[c]);
          }
          for (int c = 0; c < chunk; ++c) {
            acc[c] = fmaf(part[c], sc, acc[c]);
            if constexpr (BIAS && !USE_GSUM) acc[c] = fmaf(sum64<BF>(xp[c] + k0), bi, acc[c]);
          }
        }
      }
    }
    if constexpr (USE_GSUM) {
      for (int grp = lane; grp < groups; grp += LPR) {
        const float cb = kPlus128 ? (F3<BF>::to_f(br[grp]) - 128.f * F3<BF>::to_f(sr[grp])) : F3<BF>::to_f(br[grp]);
        for (int c = 0; c < chunk; ++c) {
          acc[c] = fmaf(cb, inter_gsum[static_cast<std::int64_t>(occ[c]) * groups + grp], acc[c]);
        }
      }
    }
    for (int c = 0; c < chunk; ++c) {
      const float v = reduce_lanes<LPR>(acc[c]);
      if (lane == 0) down_part[static_cast<std::int64_t>(occ[c]) * H + h] = v;
    }
  }
}

template <bool BF>
__global__ __launch_bounds__(kThreads) void moe_w3_down_combine_kernel(
    const float* __restrict__ down_part, const float* __restrict__ topk_w, int top_k,
    std::uint16_t* __restrict__ out, std::int64_t out_stride, int H) {
  const int t = blockIdx.y;
  const int h = blockIdx.x * kThreads + threadIdx.x;
  if (h >= H) return;
  float total = 0.f;
  for (int sl = 0; sl < top_k; ++sl) {
    const int pair = t * top_k + sl;
    total += down_part[static_cast<std::int64_t>(pair) * H + h] * topk_w[pair];
  }
  out[static_cast<std::int64_t>(t) * out_stride + h] = F3<BF>::from_f(total);
}

int env_int3(const char* name, int dflt) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::atoi(v) : dflt;
}

// lanes per row so each lane gets >= 2 steps when possible (K = 4096: 32 lanes x 64 x 2)
int pick_lpr3(int K) {
  // measured (MoE decode, Qwen3-235B TP=2): gate_up K=4096 best at 32, down K=768 best at 16
  return K >= 32 * kKPerLane * 2 ? 32 : 16;
}

template <bool BF, int LPR>
void launch_gemv3(const W3Gemv& a, hipStream_t st) {
  const dim3 g((a.N + groups_per_block<LPR>() - 1) / groups_per_block<LPR>());
  hipLaunchKernelGGL((w3_gemv_kernel<BF, LPR, 2>), g, dim3(kThreads), 0, st, a.x, a.lo, a.hi, a.s, a.z, a.out, a.N,
                     a.K, a.G);
}

template <bool BF, int LPR>
void launch_gate_up3(const MoeW3& a, hipStream_t st) {
  const dim3 g((a.I + groups_per_block<LPR>() - 1) / groups_per_block<LPR>(), a.T * a.top_k);
  if (a.b13)
    hipLaunchKernelGGL((moe_w3_gate_up_kernel<BF, LPR, 2, true>), g, dim3(kThreads), 0, st, a.x, a.x_stride, a.topk_ids,
                       a.expert_map, a.top_k, a.lo13, a.hi13, a.s13, a.z13, a.inter, a.I, a.H, a.G, a.b13);
  else
    hipLaunchKernelGGL((moe_w3_gate_up_kernel<BF, LPR, 2>), g, dim3(kThreads), 0, st, a.x, a.x_stride, a.topk_ids,
                       a.expert_map, a.top_k, a.lo13, a.hi13, a.s13, a.z13, a.inter, a.I, a.H, a.G, nullptr);
}

template <bool BF, int LPR>
void launch_down3(const MoeW3& a, hipStream_t st) {
  const dim3 g((a.H + groups_per_block<LPR>() - 1) / groups_per_block<LPR>(), a.T);
  if (a.b2)
    hipLaunchKernelGGL((moe_w3_down_kernel<BF, LPR, 2, true>), g, dim3(kThreads), 0, st, a.inter, a.topk_ids, a.topk_w,
                       a.expert_map, a.top_k, a.lo2, a.hi2, a.s2, a.z2, a.out, a.out_stride, a.I, a.H, a.G, a.b2);
  else
    hipLaunchKernelGGL((moe_w3_down_kernel<BF, LPR, 2>), g, dim3(kThreads), 0, st, a.inter, a.topk_ids, a.topk_w,
                       a.expert_map, a.top_k, a.lo2, a.hi2, a.s2, a.z2, a.out, a.out_stride, a.I, a.H, a.G, nullptr);
}

template <bool BF, int LPR>
void launch_gate_up3_dedup(const MoeW3& a, int pairs, hipStream_t st) {
  const dim3 g((a.I + groups_per_block<LPR>() - 1) / groups_per_block<LPR>(), pairs);
  const bool use_gsum = (a.b13 != nullptr && a.x_gsum != nullptr);
  if (use_gsum) {
    const int ng = a.H / a.G;
    const int total = a.T * ng;
    const int wpb = kThreads / 32;
    hipLaunchKernelGGL((w3_group_sum_kernel<BF>), dim3((total + wpb - 1) / wpb), dim3(kThreads), 0, st,
                       a.x, a.x_stride, a.x_gsum, a.T, a.H, a.G);
  }
  if (pairs <= 64) {
    if (use_gsum)
      hipLaunchKernelGGL((moe_w3_gate_up_dedup_kernel<BF, LPR, true, false, true>), g, dim3(kThreads), 0, st, a.x,
                         a.x_stride, a.topk_ids, a.expert_map, a.top_k, pairs, a.lo13, a.hi13, a.s13, a.z13, a.inter,
                         a.I, a.H, a.G, a.b13, a.x_gsum);
    else if (a.b13)
      hipLaunchKernelGGL((moe_w3_gate_up_dedup_kernel<BF, LPR, true, false, false>), g, dim3(kThreads), 0, st, a.x,
                         a.x_stride, a.topk_ids, a.expert_map, a.top_k, pairs, a.lo13, a.hi13, a.s13, a.z13, a.inter,
                         a.I, a.H, a.G, a.b13, nullptr);
    else
      hipLaunchKernelGGL((moe_w3_gate_up_dedup_kernel<BF, LPR, false, false, false>), g, dim3(kThreads), 0, st, a.x,
                         a.x_stride, a.topk_ids, a.expert_map, a.top_k, pairs, a.lo13, a.hi13, a.s13, a.z13, a.inter,
                         a.I, a.H, a.G, nullptr, nullptr);
  } else {
    if (use_gsum)
      hipLaunchKernelGGL((moe_w3_gate_up_dedup_kernel<BF, LPR, true, true, true>), g, dim3(kThreads), 0, st, a.x,
                         a.x_stride, a.topk_ids, a.expert_map, a.top_k, pairs, a.lo13, a.hi13, a.s13, a.z13, a.inter,
                         a.I, a.H, a.G, a.b13, a.x_gsum);
    else if (a.b13)
      hipLaunchKernelGGL((moe_w3_gate_up_dedup_kernel<BF, LPR, true, true, false>), g, dim3(kThreads), 0, st, a.x,
                         a.x_stride, a.topk_ids, a.expert_map, a.top_k, pairs, a.lo13, a.hi13, a.s13, a.z13, a.inter,
                         a.I, a.H, a.G, a.b13, nullptr);
    else
      hipLaunchKernelGGL((moe_w3_gate_up_dedup_kernel<BF, LPR, false, true, false>), g, dim3(kThreads), 0, st, a.x,
                         a.x_stride, a.topk_ids, a.expert_map, a.top_k, pairs, a.lo13, a.hi13, a.s13, a.z13, a.inter,
                         a.I, a.H, a.G, nullptr, nullptr);
  }
}

template <bool BF, int LPR>
void launch_down3_dedup(const MoeW3& a, int pairs, hipStream_t st) {
  const dim3 g((a.H + groups_per_block<LPR>() - 1) / groups_per_block<LPR>(), pairs);
  const bool use_gsum = (a.b2 != nullptr && a.inter_gsum != nullptr);
  if (use_gsum) {
    const int ng = a.I / a.G;
    const int total = pairs * ng;
    const int wpb = kThreads / 32;
    hipLaunchKernelGGL((w3_group_sum_kernel<BF>), dim3((total + wpb - 1) / wpb), dim3(kThreads), 0, st,
                       a.inter, a.I, a.inter_gsum, pairs, a.I, a.G);
  }
  if (pairs <= 64) {
    if (use_gsum)
      hipLaunchKernelGGL((moe_w3_down_dedup_kernel<BF, LPR, true, false, true>), g, dim3(kThreads), 0, st, a.inter,
                         a.topk_ids, a.expert_map, pairs, a.lo2, a.hi2, a.s2, a.z2, a.down_part, a.I, a.H, a.G, a.b2,
                         a.inter_gsum);
    else if (a.b2)
      hipLaunchKernelGGL((moe_w3_down_dedup_kernel<BF, LPR, true, false, false>), g, dim3(kThreads), 0, st, a.inter,
                         a.topk_ids, a.expert_map, pairs, a.lo2, a.hi2, a.s2, a.z2, a.down_part, a.I, a.H, a.G, a.b2,
                         nullptr);
    else
      hipLaunchKernelGGL((moe_w3_down_dedup_kernel<BF, LPR, false, false, false>), g, dim3(kThreads), 0, st, a.inter,
                         a.topk_ids, a.expert_map, pairs, a.lo2, a.hi2, a.s2, a.z2, a.down_part, a.I, a.H, a.G,
                         nullptr, nullptr);
  } else {
    if (use_gsum)
      hipLaunchKernelGGL((moe_w3_down_dedup_kernel<BF, LPR, true, true, true>), g, dim3(kThreads), 0, st, a.inter,
                         a.topk_ids, a.expert_map, pairs, a.lo2, a.hi2, a.s2, a.z2, a.down_part, a.I, a.H, a.G, a.b2,
                         a.inter_gsum);
    else if (a.b2)
      hipLaunchKernelGGL((moe_w3_down_dedup_kernel<BF, LPR, true, true, false>), g, dim3(kThreads), 0, st, a.inter,
                         a.topk_ids, a.expert_map, pairs, a.lo2, a.hi2, a.s2, a.z2, a.down_part, a.I, a.H, a.G, a.b2,
                         nullptr);
    else
      hipLaunchKernelGGL((moe_w3_down_dedup_kernel<BF, LPR, false, true, false>), g, dim3(kThreads), 0, st, a.inter,
                         a.topk_ids, a.expert_map, pairs, a.lo2, a.hi2, a.s2, a.z2, a.down_part, a.I, a.H, a.G,
                         nullptr, nullptr);
  }
}

#define STRIX_LPR_SWITCH(lpr, F, ...) \
  switch (lpr) {                      \
    case 32: F<BF, 32>(__VA_ARGS__); break; \
    case 16: F<BF, 16>(__VA_ARGS__); break; \
    case 8: F<BF, 8>(__VA_ARGS__); break;   \
    default: F<BF, 4>(__VA_ARGS__); break;  \
  }

template <bool BF>
void w3_gemv_t(const W3Gemv& a, hipStream_t st) {
  const int lpr = env_int3("VLLM_STRIX_W3_LPR", 0) ? env_int3("VLLM_STRIX_W3_LPR", 0) : pick_lpr3(a.K);
  STRIX_LPR_SWITCH(lpr, launch_gemv3, a, st)
}

template <bool BF>
void moe_w3_t(const MoeW3& a, hipStream_t st) {
  const int pairs = a.T * a.top_k;
  const bool use_dedup = a.down_part != nullptr && a.T >= 2 && a.T <= 12 && pairs <= 96 &&
                         env_int3("VLLM_STRIX_W3_DEDUP", 1) != 0;
  const int lg = env_int3("VLLM_STRIX_W3_GU_LPR", 0) ? env_int3("VLLM_STRIX_W3_GU_LPR", 0)
                                                     : (use_dedup ? 16 : pick_lpr3(a.H));
  const int ld = env_int3("VLLM_STRIX_W3_DN_LPR", 0) ? env_int3("VLLM_STRIX_W3_DN_LPR", 0)
                                                     : (use_dedup ? (a.I <= 1024 ? 8 : 16) : pick_lpr3(a.I));
  if (use_dedup) {
    STRIX_LPR_SWITCH(lg, launch_gate_up3_dedup, a, pairs, st)
    STRIX_LPR_SWITCH(ld, launch_down3_dedup, a, pairs, st)
    const dim3 gc((a.H + kThreads - 1) / kThreads, a.T);
    hipLaunchKernelGGL((moe_w3_down_combine_kernel<BF>), gc, dim3(kThreads), 0, st, a.down_part, a.topk_w, a.top_k,
                       a.out, a.out_stride, a.H);
    return;
  }
  STRIX_LPR_SWITCH(lg, launch_gate_up3, a, st)
  STRIX_LPR_SWITCH(ld, launch_down3, a, st)
}

void check3(int K, int G) {
  if (K % 64 != 0 || G % 64 != 0 || K % G != 0)
    throw std::invalid_argument("strix_kernels: w3 needs K and group size multiples of 64 and K % G == 0");
}

}  // namespace

void w3_gemv(const W3Gemv& a, hipStream_t s) {
  check3(a.K, a.G);
  if (a.bf16) w3_gemv_t<true>(a, s);
  else w3_gemv_t<false>(a, s);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: w3_gemv: ") + hipGetErrorString(e));
}

void moe_w3(const MoeW3& a, hipStream_t s) {
  check3(a.H, a.G);
  check3(a.I, a.G);
  if (a.T <= 0) return;
  if (a.bf16) moe_w3_t<true>(a, s);
  else moe_w3_t<false>(a, s);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: moe_w3: ") + hipGetErrorString(e));
}

}  // namespace strix_kernels
