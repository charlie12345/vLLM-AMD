// SPDX-License-Identifier: Apache-2.0
// NVFP4 (E2M1 4-bit nibbles + per-16 FP8-E4M3FN block scales + per-expert f32 global scale)
// MoE decode & dequant kernels for gfx1151 (RDNA 3.5, wave32): supports Inkling 2 (interleaved
// gate/up + tanh softcapped SiTU) and MiniMax-M3.1 (stacked gate|up + standard SwiGLU) natively.
//
// Weight layout:
//   w13 uint8  [E][2I][H/2]   low nibble = even k, high nibble = odd k (E2M1)
//   s13 uint8  [E][2I][H/16]  FP8-E4M3FN scale per 16 consecutive k
//   gs13 f32   [E]            optional per-expert outer scale (amax / denom); null = 1.0
//   w2  uint8  [E][H][I/2], s2 uint8 [E][H][I/16], gs2 f32 [E]
//
// Branchless exact decode (zero LUTs):
//   - E2M1 -> f16 via 4x v_perm_b32 gives exact value * 2^-14 (requires gfx11 FP16 denorms, default).
//   - FP8-E4M3FN -> f16 via shift ((b & 0x80) << 8) | ((b & 0x7F) << 7) gives exact scale * 2^-8.
//   - Product factor 2^22 (4194304.f) is folded once into the per-expert global scale at row epilogue.
// Deterministic: fixed lane-reduction order, no atomics, kDedupChunk = 6 for speculative verify.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

constexpr int kThreads = 256;
constexpr int kKPerLane = 32;   // 16 bytes = 32 E2M1 nibbles = 2 FP8 scale blocks of 16
constexpr int kDedupChunk = 8;  // covers DSpark (T=5), DFly2 (T=6), and DFlash2 (T=8) in one pass

__device__ __forceinline__ uint4 load_stream(const std::uint8_t* p) {
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return uint4{v.x, v.y, v.z, v.w};
}

__device__ __forceinline__ void e2m1x8(std::uint32_t w, std::uint32_t out[4]) {
  const std::uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
  const std::uint32_t xl = ((lo & 0x07070707u) << 1) | ((lo & 0x08080808u) << 4);
  const std::uint32_t xh = ((hi & 0x07070707u) << 1) | ((hi & 0x08080808u) << 4);
  out[0] = __builtin_amdgcn_perm(xh, xl, 0x040C000Cu);
  out[1] = __builtin_amdgcn_perm(xh, xl, 0x050C010Cu);
  out[2] = __builtin_amdgcn_perm(xh, xl, 0x060C020Cu);
  out[3] = __builtin_amdgcn_perm(xh, xl, 0x070C030Cu);
}

__device__ __forceinline__ void decode32(uint4 wv, std::uint32_t p[16]) {
  e2m1x8(wv.x, p);
  e2m1x8(wv.y, p + 4);
  e2m1x8(wv.z, p + 8);
  e2m1x8(wv.w, p + 12);
}

// FP8-E4M3FN byte -> float = exact value * 2^-8 (normals and subnormals alike).
__device__ __forceinline__ float fp8_e4m3_scaled(std::uint32_t b) {
  const std::uint16_t h = static_cast<std::uint16_t>(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
  return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

__device__ __forceinline__ float dot16_decoded(const std::uint32_t p[8], const std::uint32_t* x16) {
  float part = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    part = __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, p[i]), __builtin_bit_cast(h2, x16[i]), part, false);
  return part;
}

__device__ __forceinline__ float dot32_nvfp4(const std::uint32_t p[16], const std::uint32_t* x32,
                                             float sc0, float sc1) {
  return dot16_decoded(p, x32) * sc0 + dot16_decoded(p + 8, x32 + 8) * sc1;
}

template <int LPR>
__device__ __forceinline__ float reduce_lanes(float v) {
#pragma unroll
  for (int o = 1; o < LPR; o <<= 1) v += __shfl_xor(v, o, LPR);
  return v;
}

__device__ __forceinline__ float bf16_to_f(std::uint16_t v) { return __uint_as_float(static_cast<std::uint32_t>(v) << 16); }
__device__ __forceinline__ std::uint16_t f_to_bf16(float v) {
  std::uint32_t u = __float_as_uint(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}
__device__ __forceinline__ float round_model(float v, bool bf) {
  return bf ? bf16_to_f(f_to_bf16(v)) : static_cast<float>(static_cast<_Float16>(v));
}

__device__ __forceinline__ float activate_situ(float g, float u, float gate_cap, float up_cap, float swiglu_limit,
                                               float gamma) {
  if (swiglu_limit > 0.f) {
    g = fminf(g, swiglu_limit);
    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    return ((g / (1.f + __expf(-g))) * u) * gamma;
  }
  const float sig = 1.f / (1.f + __expf(-g));
  if (gate_cap > 0.f) g = gate_cap * tanhf(g / gate_cap);
  if (up_cap > 0.f) u = up_cap * tanhf(u / up_cap);
  return ((g * sig) * u) * gamma;
}

__global__ __launch_bounds__(kThreads) void cast_bf16_to_f16_kernel(
    const std::uint16_t* __restrict__ src, std::int64_t src_stride, _Float16* __restrict__ dst, int T, int H) {
  const int h = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  const int t = static_cast<int>(blockIdx.y);
  if (h >= H) return;
  dst[static_cast<std::int64_t>(t) * H + h] = static_cast<_Float16>(bf16_to_f(src[static_cast<std::int64_t>(t) * src_stride + h]));
}

// Single-token / general gate_up kernel (T=1 or >64 pairs).
template <int LPR, int INF>
__global__ __launch_bounds__(kThreads) void moe_nvfp4_gate_up_kernel(
    const _Float16* __restrict__ xf16, const std::int32_t* __restrict__ topk_ids, const float* __restrict__ topk_w,
    const std::int32_t* __restrict__ expert_map, int top_k, const std::uint8_t* __restrict__ w13,
    const std::uint8_t* __restrict__ s13, const float* __restrict__ gs13, _Float16* __restrict__ inter,
    int I, int H, float gate_cap, float up_cap, float swiglu_limit, int interleaved_gu, int model_bf16) {
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int pair = blockIdx.y;
  int e = topk_ids[pair];
  if (expert_map) e = e < 0 ? -1 : expert_map[e];
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  if (e < 0) {
    if (i < I && lane == 0) inter[static_cast<std::int64_t>(pair) * I + i] = static_cast<_Float16>(0.f);
    return;
  }
  const _Float16* xp = xf16 + static_cast<std::int64_t>(pair / top_k) * H;
  const std::int64_t rb = H / 2, sb = H / 16;
  const std::uint8_t* we = w13 + static_cast<std::int64_t>(e) * 2 * I * rb;
  const std::uint8_t* se = s13 + static_cast<std::int64_t>(e) * 2 * I * sb;
  const int row_g = interleaved_gu ? (2 * i) : i;
  const int row_u = interleaved_gu ? (2 * i + 1) : (i + I);
  const std::uint8_t* wg = we + static_cast<std::int64_t>(row_g) * rb;
  const std::uint8_t* wu = we + static_cast<std::int64_t>(row_u) * rb;
  const std::uint8_t* sg = se + static_cast<std::int64_t>(row_g) * sb;
  const std::uint8_t* su = se + static_cast<std::int64_t>(row_u) * sb;
  constexpr int kstep = LPR * kKPerLane;

  float ag = 0.f, au = 0.f;
  if (i < I) {
    for (int kb = lane * kKPerLane; kb < H; kb += kstep * INF) {
      uint4 wvg[INF], wvu[INF];
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          wvg[u] = load_stream(wg + (k0 >> 1));
          wvu[u] = load_stream(wu + (k0 >> 1));
        }
      }
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          const int s_off = k0 >> 4;
          const std::uint16_t sgp = *reinterpret_cast<const std::uint16_t*>(sg + s_off);
          const std::uint16_t sup = *reinterpret_cast<const std::uint16_t*>(su + s_off);
          const std::uint32_t* x32 = reinterpret_cast<const std::uint32_t*>(xp + k0);
          std::uint32_t pw[16];
          decode32(wvg[u], pw);
          ag += dot32_nvfp4(pw, x32, fp8_e4m3_scaled(sgp & 0xFFu), fp8_e4m3_scaled(sgp >> 8));
          decode32(wvu[u], pw);
          au += dot32_nvfp4(pw, x32, fp8_e4m3_scaled(sup & 0xFFu), fp8_e4m3_scaled(sup >> 8));
        }
      }
    }
  }
  const float g0 = reduce_lanes<LPR>(ag);
  const float u0 = reduce_lanes<LPR>(au);
  if (i < I && lane == 0) {
    const float gs = (gs13 ? gs13[e] : 1.f) * 4194304.f;
    const float g = round_model(g0 * gs, model_bf16 != 0);
    const float u = round_model(u0 * gs, model_bf16 != 0);
    const float a = activate_situ(g, u, gate_cap, up_cap, swiglu_limit, topk_w ? topk_w[pair] : 1.f);
    inter[static_cast<std::int64_t>(pair) * I + i] = static_cast<_Float16>(round_model(a, model_bf16 != 0));
  }
}

// Deduplicated gate_up for 2 <= T <= 8 (pairs <= 64): streams each unique expert once per kDedupChunk.
template <int LPR, int INF>
__global__ __launch_bounds__(kThreads) void moe_nvfp4_gate_up_dedup_kernel(
    const _Float16* __restrict__ xf16, const std::int32_t* __restrict__ topk_ids, const float* __restrict__ topk_w,
    const std::int32_t* __restrict__ expert_map, int pairs, int top_k, const std::uint8_t* __restrict__ w13,
    const std::uint8_t* __restrict__ s13, const float* __restrict__ gs13, _Float16* __restrict__ inter,
    int I, int H, float gate_cap, float up_cap, float swiglu_limit, int interleaved_gu, int model_bf16) {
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
    if (i < I && lane == 0) inter[static_cast<std::int64_t>(pair) * I + i] = static_cast<_Float16>(0.f);
    return;
  }
  std::uint64_t mask = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (pairs > 32) mask |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  if ((mask & ((1ull << pair) - 1ull)) != 0ull || i >= I) return;

  const std::int64_t rb = H / 2, sb = H / 16;
  const std::uint8_t* we = w13 + static_cast<std::int64_t>(e) * 2 * I * rb;
  const std::uint8_t* se = s13 + static_cast<std::int64_t>(e) * 2 * I * sb;
  const int row_g = interleaved_gu ? (2 * i) : i;
  const int row_u = interleaved_gu ? (2 * i + 1) : (i + I);
  const std::uint8_t* wg = we + static_cast<std::int64_t>(row_g) * rb;
  const std::uint8_t* wu = we + static_cast<std::int64_t>(row_u) * rb;
  const std::uint8_t* sg = se + static_cast<std::int64_t>(row_g) * sb;
  const std::uint8_t* su = se + static_cast<std::int64_t>(row_u) * sb;
  const float gs = (gs13 ? gs13[e] : 1.f) * 4194304.f;
  constexpr int kstep = LPR * kKPerLane;

  while (mask) {
    int occ[kDedupChunk];
    int chunk = 0;
    while (mask && chunk < kDedupChunk) {
      const int p = __ffsll(static_cast<long long>(mask)) - 1;
      occ[chunk++] = p;
      mask &= mask - 1ull;
    }
    const _Float16* xp[kDedupChunk];
    for (int c = 0; c < chunk; ++c) xp[c] = xf16 + static_cast<std::int64_t>(occ[c] / top_k) * H;
    float ag[kDedupChunk] = {0.f};
    float au[kDedupChunk] = {0.f};
    for (int kb = lane * kKPerLane; kb < H; kb += kstep * INF) {
      uint4 wvg[INF], wvu[INF];
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          wvg[u] = load_stream(wg + (k0 >> 1));
          wvu[u] = load_stream(wu + (k0 >> 1));
        }
      }
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          const int s_off = k0 >> 4;
          const std::uint16_t sgp = *reinterpret_cast<const std::uint16_t*>(sg + s_off);
          const std::uint16_t sup = *reinterpret_cast<const std::uint16_t*>(su + s_off);
          const float sg0 = fp8_e4m3_scaled(sgp & 0xFFu), sg1 = fp8_e4m3_scaled(sgp >> 8);
          const float su0 = fp8_e4m3_scaled(sup & 0xFFu), su1 = fp8_e4m3_scaled(sup >> 8);
          std::uint32_t pw[16];
          decode32(wvg[u], pw);
          for (int c = 0; c < chunk; ++c)
            ag[c] += dot32_nvfp4(pw, reinterpret_cast<const std::uint32_t*>(xp[c] + k0), sg0, sg1);
          decode32(wvu[u], pw);
          for (int c = 0; c < chunk; ++c)
            au[c] += dot32_nvfp4(pw, reinterpret_cast<const std::uint32_t*>(xp[c] + k0), su0, su1);
        }
      }
    }
    for (int c = 0; c < chunk; ++c) {
      const float g0 = reduce_lanes<LPR>(ag[c]);
      const float u0 = reduce_lanes<LPR>(au[c]);
      if (lane == 0) {
        const int p = occ[c];
        const float g = round_model(g0 * gs, model_bf16 != 0);
        const float u = round_model(u0 * gs, model_bf16 != 0);
        const float a = activate_situ(g, u, gate_cap, up_cap, swiglu_limit, topk_w ? topk_w[p] : 1.f);
        inter[static_cast<std::int64_t>(p) * I + i] = static_cast<_Float16>(round_model(a, model_bf16 != 0));
      }
    }
  }
}

// Down projection (T=1 or >64 pairs): sums across top_k slots in ascending slot order.
template <int LPR, int INF>
__global__ __launch_bounds__(kThreads) void moe_nvfp4_down_kernel(
    const _Float16* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int top_k, const std::uint8_t* __restrict__ w2,
    const std::uint8_t* __restrict__ s2, const float* __restrict__ gs2, void* __restrict__ out,
    std::int64_t out_stride, int out_fmt, int I, int H) {
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int t = blockIdx.y;
  const int lane = threadIdx.x % LPR;
  const int h = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  const std::int64_t rb = I / 2, sb = I / 16;
  constexpr int kstep = LPR * kKPerLane;

  float total = 0.f;
  for (int slot = 0; slot < top_k; ++slot) {
    const int pair = t * top_k + slot;
    int e = topk_ids[pair];
    if (expert_map) e = e < 0 ? -1 : expert_map[e];
    if (e < 0) continue;
    float acc = 0.f;
    if (h < H) {
      const _Float16* ip = inter + static_cast<std::int64_t>(pair) * I;
      const std::uint8_t* wr = w2 + (static_cast<std::int64_t>(e) * H + h) * rb;
      const std::uint8_t* sr = s2 + (static_cast<std::int64_t>(e) * H + h) * sb;
      for (int kb = lane * kKPerLane; kb < I; kb += kstep * INF) {
        uint4 wv[INF];
#pragma unroll
        for (int u = 0; u < INF; ++u) {
          const int k0 = kb + u * kstep;
          if (k0 < I) wv[u] = load_stream(wr + (k0 >> 1));
        }
#pragma unroll
        for (int u = 0; u < INF; ++u) {
          const int k0 = kb + u * kstep;
          if (k0 < I) {
            const std::uint16_t sp = *reinterpret_cast<const std::uint16_t*>(sr + (k0 >> 4));
            std::uint32_t pw[16];
            decode32(wv[u], pw);
            acc += dot32_nvfp4(pw, reinterpret_cast<const std::uint32_t*>(ip + k0),
                               fp8_e4m3_scaled(sp & 0xFFu), fp8_e4m3_scaled(sp >> 8));
          }
        }
      }
    }
    const float v = reduce_lanes<LPR>(acc);
    if (h < H && lane == 0) total += v * ((gs2 ? gs2[e] : 1.f) * 4194304.f);
  }
  if (h < H && lane == 0) {
    const std::int64_t o = static_cast<std::int64_t>(t) * out_stride + h;
    if (out_fmt == 2) static_cast<float*>(out)[o] = total;
    else if (out_fmt == 1) static_cast<std::uint16_t*>(out)[o] = f_to_bf16(total);
    else static_cast<_Float16*>(out)[o] = static_cast<_Float16>(total);
  }
}

// Deduplicated down projection for 2 <= T <= 8 (pairs <= 64).
template <int LPR, int INF>
__global__ __launch_bounds__(kThreads) void moe_nvfp4_down_dedup_kernel(
    const _Float16* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int pairs, const std::uint8_t* __restrict__ w2,
    const std::uint8_t* __restrict__ s2, const float* __restrict__ gs2, float* __restrict__ down_part, int I, int H) {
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

  const std::int64_t rb = I / 2, sb = I / 16;
  const std::uint8_t* wr = w2 + (static_cast<std::int64_t>(e) * H + h) * rb;
  const std::uint8_t* sr = s2 + (static_cast<std::int64_t>(e) * H + h) * sb;
  const float gs = (gs2 ? gs2[e] : 1.f) * 4194304.f;
  constexpr int kstep = LPR * kKPerLane;

  while (mask) {
    int occ[kDedupChunk];
    int chunk = 0;
    while (mask && chunk < kDedupChunk) {
      const int p = __ffsll(static_cast<long long>(mask)) - 1;
      occ[chunk++] = p;
      mask &= mask - 1ull;
    }
    const _Float16* ip[kDedupChunk];
    for (int c = 0; c < chunk; ++c) ip[c] = inter + static_cast<std::int64_t>(occ[c]) * I;
    float acc[kDedupChunk] = {0.f};
    for (int kb = lane * kKPerLane; kb < I; kb += kstep * INF) {
      uint4 wv[INF];
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) wv[u] = load_stream(wr + (k0 >> 1));
      }
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) {
          const std::uint16_t sp = *reinterpret_cast<const std::uint16_t*>(sr + (k0 >> 4));
          const float s0 = fp8_e4m3_scaled(sp & 0xFFu), s1 = fp8_e4m3_scaled(sp >> 8);
          std::uint32_t pw[16];
          decode32(wv[u], pw);
          for (int c = 0; c < chunk; ++c)
            acc[c] += dot32_nvfp4(pw, reinterpret_cast<const std::uint32_t*>(ip[c] + k0), s0, s1);
        }
      }
    }
    for (int c = 0; c < chunk; ++c) {
      const float v = reduce_lanes<LPR>(acc[c]);
      if (lane == 0) down_part[static_cast<std::int64_t>(occ[c]) * H + h] = v * gs;
    }
  }
}

__global__ __launch_bounds__(kThreads) void moe_nvfp4_combine_kernel(
    const float* __restrict__ down_part, int top_k, void* __restrict__ out, std::int64_t out_stride, int out_fmt,
    int H) {
  const int h = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  const int t = static_cast<int>(blockIdx.y);
  if (h >= H) return;
  float v = 0.f;
  const float* base = down_part + static_cast<std::int64_t>(t) * top_k * H + h;
  for (int s = 0; s < top_k; ++s) v += base[static_cast<std::int64_t>(s) * H];
  const std::int64_t o = static_cast<std::int64_t>(t) * out_stride + h;
  if (out_fmt == 2) static_cast<float*>(out)[o] = v;
  else if (out_fmt == 1) static_cast<std::uint16_t*>(out)[o] = f_to_bf16(v);
  else static_cast<_Float16*>(out)[o] = static_cast<_Float16>(v);
}

// Vectorized 32-weight-per-thread NVFP4 dequant (2D grid, zero 64-bit divisions).
template <bool BF>
__global__ __launch_bounds__(kThreads) void nvfp4_dequant32_kernel(
    const std::uint8_t* __restrict__ w, const std::uint8_t* __restrict__ s, const float* __restrict__ gs,
    int rows_per_expert, int N, int K, std::uint16_t* __restrict__ out) {
  const int n = blockIdx.y;
  const int k0 = (blockIdx.x * kThreads + threadIdx.x) * 32;
  if (n >= N || k0 >= K) return;
  const uint4 wv = load_stream(w + static_cast<std::int64_t>(n) * (K / 2) + (k0 >> 1));
  const std::uint16_t sp = *reinterpret_cast<const std::uint16_t*>(s + static_cast<std::int64_t>(n) * (K / 16) + (k0 >> 4));
  const float gscale = (gs ? gs[rows_per_expert > 0 ? (n / rows_per_expert) : 0] : 1.f) * 4194304.f;
  const float s0 = fp8_e4m3_scaled(sp & 0xFFu) * gscale;
  const float s1 = fp8_e4m3_scaled(sp >> 8) * gscale;
  std::uint32_t pw[16];
  decode32(wv, pw);
  std::uint16_t vals[32];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const float sc = (j < 8) ? s0 : s1;
    const h2 v = __builtin_bit_cast(h2, pw[j]);
    const float a = static_cast<float>(v.x) * sc, b = static_cast<float>(v.y) * sc;
    if constexpr (BF) {
      vals[2 * j] = f_to_bf16(a);
      vals[2 * j + 1] = f_to_bf16(b);
    } else {
      vals[2 * j] = __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(a));
      vals[2 * j + 1] = __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(b));
    }
  }
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(n) * K + k0);
#pragma unroll
  for (int q = 0; q < 4; ++q) dst[q] = *reinterpret_cast<const uint4*>(vals + q * 8);
}

void check(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: ") + what + ": " + hipGetErrorString(e));
}

}  // namespace

void moe_nvfp4(const MoeNvfp4& a, hipStream_t s) {
  if (a.H % 32 != 0 || a.I % 32 != 0)
    throw std::invalid_argument("strix_kernels: moe_nvfp4 needs H and I multiples of 32");
  if (a.T <= 0 || a.top_k <= 0) return;

  const _Float16* xf16 = reinterpret_cast<const _Float16*>(a.x);
  if (a.x_bf16) {
    if (!a.xf16_buf) throw std::invalid_argument("strix_kernels: moe_nvfp4 needs xf16_buf for bf16 input");
    hipLaunchKernelGGL(cast_bf16_to_f16_kernel, dim3((a.H + kThreads - 1) / kThreads, a.T), dim3(kThreads), 0, s,
                       a.x, a.x_stride, reinterpret_cast<_Float16*>(a.xf16_buf), a.T, a.H);
    check("moe_nvfp4_cast");
    xf16 = reinterpret_cast<const _Float16*>(a.xf16_buf);
  }

  constexpr int LPR = 16, INF = 4;
  constexpr int rpb = (kThreads / 32) * (32 / LPR);
  const int pairs = a.T * a.top_k;
  const bool dedup = (a.T >= 2 && pairs <= 64 && a.down_part != nullptr);

  if (dedup) {
    hipLaunchKernelGGL((moe_nvfp4_gate_up_dedup_kernel<LPR, INF>), dim3((a.I + rpb - 1) / rpb, pairs),
                       dim3(kThreads), 0, s, xf16, a.topk_ids, a.topk_w, a.expert_map, pairs, a.top_k, a.w13, a.s13,
                       a.gs13, reinterpret_cast<_Float16*>(a.inter), a.I, a.H, a.gate_cap, a.up_cap, a.swiglu_limit,
                       a.interleaved_gu ? 1 : 0, a.model_bf16 ? 1 : 0);
    check("moe_nvfp4_gate_up_dedup");
    if (a.I <= 256) {
      constexpr int LPR_D = 8, INF_D = 1;
      constexpr int rpb_d = (kThreads / 32) * (32 / LPR_D);
      hipLaunchKernelGGL((moe_nvfp4_down_dedup_kernel<LPR_D, INF_D>), dim3((a.H + rpb_d - 1) / rpb_d, pairs),
                         dim3(kThreads), 0, s, reinterpret_cast<const _Float16*>(a.inter), a.topk_ids, a.expert_map,
                         pairs, a.w2, a.s2, a.gs2, a.down_part, a.I, a.H);
    } else {
      hipLaunchKernelGGL((moe_nvfp4_down_dedup_kernel<LPR, INF>), dim3((a.H + rpb - 1) / rpb, pairs),
                         dim3(kThreads), 0, s, reinterpret_cast<const _Float16*>(a.inter), a.topk_ids, a.expert_map,
                         pairs, a.w2, a.s2, a.gs2, a.down_part, a.I, a.H);
    }
    check("moe_nvfp4_down_dedup");
    hipLaunchKernelGGL(moe_nvfp4_combine_kernel, dim3((a.H + kThreads - 1) / kThreads, a.T), dim3(kThreads), 0, s,
                       a.down_part, a.top_k, a.out, a.out_stride, a.out_fmt, a.H);
    check("moe_nvfp4_combine");
  } else {
    hipLaunchKernelGGL((moe_nvfp4_gate_up_kernel<LPR, INF>), dim3((a.I + rpb - 1) / rpb, pairs), dim3(kThreads), 0, s,
                       xf16, a.topk_ids, a.topk_w, a.expert_map, a.top_k, a.w13, a.s13, a.gs13,
                       reinterpret_cast<_Float16*>(a.inter), a.I, a.H, a.gate_cap, a.up_cap, a.swiglu_limit,
                       a.interleaved_gu ? 1 : 0, a.model_bf16 ? 1 : 0);
    check("moe_nvfp4_gate_up");
    if (a.I <= 256) {
      constexpr int LPR_D = 8, INF_D = 1;
      constexpr int rpb_d = (kThreads / 32) * (32 / LPR_D);
      hipLaunchKernelGGL((moe_nvfp4_down_kernel<LPR_D, INF_D>), dim3((a.H + rpb_d - 1) / rpb_d, a.T), dim3(kThreads),
                         0, s, reinterpret_cast<const _Float16*>(a.inter), a.topk_ids, a.expert_map, a.top_k, a.w2,
                         a.s2, a.gs2, a.out, a.out_stride, a.out_fmt, a.I, a.H);
    } else {
      hipLaunchKernelGGL((moe_nvfp4_down_kernel<LPR, INF>), dim3((a.H + rpb - 1) / rpb, a.T), dim3(kThreads), 0, s,
                         reinterpret_cast<const _Float16*>(a.inter), a.topk_ids, a.expert_map, a.top_k, a.w2, a.s2,
                         a.gs2, a.out, a.out_stride, a.out_fmt, a.I, a.H);
    }
    check("moe_nvfp4_down");
  }
}

void nvfp4_dequant(const std::uint8_t* w, const std::uint8_t* s, const float* gs, int rows_per_expert, int N, int K,
                   std::uint16_t* out, bool bf16, hipStream_t stream) {
  if (K % 32 != 0) throw std::invalid_argument("strix_kernels: nvfp4_dequant needs K % 32 == 0");
  if (N <= 0 || K <= 0) return;
  const dim3 grid((K / 32 + kThreads - 1) / kThreads, N);
  if (bf16)
    hipLaunchKernelGGL((nvfp4_dequant32_kernel<true>), grid, dim3(kThreads), 0, stream, w, s, gs, rows_per_expert, N,
                       K, out);
  else
    hipLaunchKernelGGL((nvfp4_dequant32_kernel<false>), grid, dim3(kThreads), 0, stream, w, s, gs, rows_per_expert, N,
                       K, out);
  check("nvfp4_dequant");
}

}  // namespace strix_kernels
