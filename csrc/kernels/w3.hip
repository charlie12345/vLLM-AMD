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
  const int lg = env_int3("VLLM_STRIX_W3_GU_LPR", 0) ? env_int3("VLLM_STRIX_W3_GU_LPR", 0) : pick_lpr3(a.H);
  STRIX_LPR_SWITCH(lg, launch_gate_up3, a, st)
  const int ld = env_int3("VLLM_STRIX_W3_DN_LPR", 0) ? env_int3("VLLM_STRIX_W3_DN_LPR", 0) : pick_lpr3(a.I);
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
