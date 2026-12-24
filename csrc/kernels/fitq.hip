// SPDX-License-Identifier: Apache-2.0
// Native RDNA 3.5 (gfx1151, wave32) FITQ (Fewest-Instruction Trellis Quantization) kernels (Rev 3).
//
// Optimized for gfx1151 hardware:
//   - All 7 FITQ codes (t2, t2p5, t3 SyAv + t3p5, t4, t5, t6 split-trellis), bit-exact to FORMAT.md v1.0.
//   - Branchless single-cycle v_alignbit_b32 tile-row decoders (zero 64-bit shifts, zero EXEC splits).
//   - Register-first Sylvester FWHT (7 stages in wave registers via __shfl_xor, only >=128 stages in LDS)
//     + vectorized BF16 load / INT8 store in fitq_rot_quant_a8.
//   - M=1 dense GEMV: non-temporal 4-K-tile burst uint4 loads + wave-local zero-barrier sudot4.
//   - M=2..16 dense WMMA: 2-way split-K (WN=4 x WK=2) non-temporal BK=64 iu8 WMMA + fused R_out^-1.
//   - M>16 dense & grouped MoE WMMA (BM=32/64/128, BK=64): kWavesN=8 x kWavesM=1 (zero redundant tile
//     decoding, 100% coalesced 64B INT8 activation loads, bank-conflict-free LDS, per-wave frag_mask,
//     fused in-register R_out^-1 epilogue, homogeneous & mixed-precision per-expert).
//   - MoE decode (T=1..12): wave __ballot dedup, scalar fast paths for nmatch==1 and nmatch==2,
//     non-temporal 4-K-tile burst uint4 loads, code dispatched once outside the K-loop.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
using U4 = std::uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ U4 load_nt_u4(const void* p) {
  return __builtin_nontemporal_load(reinterpret_cast<const U4*>(p));
}

// ---------------------------------------------------------------------------
// Normative constants & bit-exact branchless RDNA 3.5 decoders (FORMAT.md §6)
// ---------------------------------------------------------------------------

__device__ __host__ __forceinline__ int fitq_tile_words(int code_id) {
  switch (code_id) {
    case FITQ_T2:   return 16;
    case FITQ_T2P5: return 20;
    case FITQ_T3:   return 24;
    case FITQ_T3P5: return 28;
    case FITQ_T4:   return 32;
    case FITQ_T5:   return 40;
    case FITQ_T6:   return 48;
    default:        return 0;
  }
}

__device__ __host__ __forceinline__ float fitq_centre(int code_id) {
  switch (code_id) {
    case FITQ_T2:
    case FITQ_T2P5:
    case FITQ_T3:     return 32347.0f / 256.0f;
    case FITQ_T3P5:   return 5376.0f / 256.0f;
    case FITQ_T4:     return 7296.0f / 256.0f;
    case FITQ_T5:     return 29312.0f / 256.0f;
    case FITQ_T6:     return 28800.0f / 256.0f;
    case FITQ_PLAIN8: return 128.0f;
    default:          return 0.0f;
  }
}

__device__ __forceinline__ float bf16_to_f32(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16U);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16(float v) {
  std::uint32_t u = __float_as_uint(v);
  if ((u & 0x7F800000u) == 0x7F800000u)
    return static_cast<std::uint16_t>((u >> 16U) | ((u & 0xFFFFu) ? 0x40u : 0u));
  u += 0x7FFFu + ((u >> 16U) & 1u);
  return static_cast<std::uint16_t>(u >> 16U);
}

__device__ __forceinline__ float f16_to_f32(std::uint16_t h) {
  return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

// §6.2 unified SyAv decoder (t2, t2p5, t3) with RDNA shift-add lowering (§9.3).
__device__ __forceinline__ std::uint32_t fitq_word_syav(std::uint32_t x, int phase) {
  constexpr std::uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
  const std::uint32_t r1 = x * K[phase & 3];
  const std::uint32_t y = r1 & 0x87878787u;
  return (y + (y << 4U)) + r1;
}

__device__ __forceinline__ std::uint32_t fitq_coarse_q2(std::uint32_t x, int phase) {
  constexpr std::uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  const std::uint32_t A = x * K0[phase & 3];
  return (A & 0x0F0F0F0Fu) + ((A >> 4U) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ std::uint32_t fitq_coarse_q3(std::uint32_t x, int phase) {
  constexpr std::uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  constexpr std::uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  const std::uint32_t A = x * K0[phase & 3];
  const std::uint32_t B = x * K1[phase & 3];
  return (A & 0x0F0F0F0Fu) + ((A >> 4U) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

// Fast branchless RDNA 3.5 16-element row decoder (v_alignbit_b32, zero divergent SyAv calls!).
template <int CODE>
__device__ __forceinline__ I4 decode_tile_row16(const std::uint32_t* __restrict__ w, int r) {
  std::uint32_t out[4];
  if constexpr (CODE == FITQ_T2) {
    const std::uint32_t wp = w[(r - 1) & 15];
    const std::uint32_t wc = w[r];
    out[0] = fitq_word_syav(__builtin_amdgcn_alignbit(wp, wc, 24), 0);
    out[1] = fitq_word_syav(__builtin_amdgcn_alignbit(wp, wc, 16), 1);
    out[2] = fitq_word_syav(__builtin_amdgcn_alignbit(wp, wc, 8), 2);
    out[3] = fitq_word_syav(wc, 3);
  } else if constexpr (CODE == FITQ_T2P5) {
    // 4 steps (40 + 22 = 62 bits) fit in 3 consecutive u32 words; off0 in {2,10,18,26}.
    int b0 = 40 * r + 618;
    if (b0 >= 640) b0 -= 640;
    const int j0 = b0 >> 5;
    const int off0 = b0 & 31;
    const int j1 = (j0 + 1 >= 20) ? (j0 - 19) : (j0 + 1);
    const int j2 = (j0 + 2 >= 20) ? (j0 - 18) : (j0 + 2);
    const std::uint32_t u0 = w[j0], u1 = w[j1], u2 = w[j2];
    // s=0: off=off0 in {2,10,18,26} < 32, never 0
    out[0] = fitq_word_syav(__builtin_amdgcn_alignbit(u0, u1, 32 - off0), 0);
    // s=1: off=off0+10 in {12,20,28,36}, (off&31) never 0
    const int o1 = off0 + 10;
    out[1] = fitq_word_syav(__builtin_amdgcn_alignbit(o1 < 32 ? u0 : u1, o1 < 32 ? u1 : u2, 32 - (o1 & 31)), 1);
    // s=2: off=off0+20 in {22,30,38,46}, (off&31) never 0
    const int o2 = off0 + 20;
    out[2] = fitq_word_syav(__builtin_amdgcn_alignbit(o2 < 32 ? u0 : u1, o2 < 32 ? u1 : u2, 32 - (o2 & 31)), 2);
    // s=3: off=off0+30 in {32,40,48,56} >= 32 always
    const int o3 = (off0 + 30) & 31;
    const std::uint32_t x3 = (o3 == 0) ? u1 : __builtin_amdgcn_alignbit(u1, u2, 32 - o3);
    out[3] = fitq_word_syav(x3, 3);
  } else if constexpr (CODE == FITQ_T3) {
    // 100% branchless! Single set of 4 fitq_word_syav calls across all 32 lanes (2x less VALU!).
    const int p = r >> 1;
    const bool odd = (r & 1) != 0;
    const int base = 3 * p - 1 + (odd ? 1 : 0);
    const int j0 = (base < 0) ? 23 : base;
    const int j1 = base + 1;
    const int j2 = base + 2;
    const std::uint32_t u0 = w[j0], u1 = w[j1], u2 = w[j2];
    const std::uint32_t x0 = __builtin_amdgcn_alignbit(u0, u1, odd ? 4 : 20);
    const std::uint32_t x1 = __builtin_amdgcn_alignbit(odd ? u1 : u0, odd ? u2 : u1, odd ? 24 : 8);
    const std::uint32_t x2 = __builtin_amdgcn_alignbit(u1, u2, odd ? 12 : 28);
    const std::uint32_t x3 = odd ? u2 : __builtin_amdgcn_alignbit(u1, u2, 16);
    out[0] = fitq_word_syav(x0, 0);
    out[1] = fitq_word_syav(x1, 1);
    out[2] = fitq_word_syav(x2, 2);
    out[3] = fitq_word_syav(x3, 3);
  } else if constexpr (CODE == FITQ_T3P5) {
    int b0 = 24 * r + 366;
    if (b0 >= 384) b0 -= 384;
    const int j0 = b0 >> 5;
    const int off0 = b0 & 31;
    const int j1 = (j0 + 1 >= 12) ? (j0 - 11) : (j0 + 1);
    const int j2 = (j0 + 2 >= 12) ? (j0 - 10) : (j0 + 2);
    const std::uint32_t u0 = w[j0], u1 = w[j1], u2 = w[j2];
    const std::uint32_t wf = w[12 + r];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int off = off0 + 6 * s;
      const std::uint32_t hi = (off < 32) ? u0 : u1;
      const std::uint32_t lo = (off < 32) ? u1 : u2;
      const int o = off & 31;
      const std::uint32_t w32 = (o == 0) ? hi : __builtin_amdgcn_alignbit(hi, lo, 32 - o);
      const std::uint32_t cv = fitq_coarse_q2(w32 >> 8U, s);
      const std::uint32_t fv = (wf >> (2 * s)) & 0x03030303u;
      out[s] = cv + (fv << 2U);
    }
  } else if constexpr (CODE == FITQ_T4) {
    const std::uint32_t wp = w[(r - 1) & 15];
    const std::uint32_t wc = w[r];
    const std::uint32_t xs[4] = {__builtin_amdgcn_alignbit(wp, wc, 24), __builtin_amdgcn_alignbit(wp, wc, 16),
                                 __builtin_amdgcn_alignbit(wp, wc, 8), wc};
    const std::uint32_t wf = w[16 + r];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      out[s] = fitq_coarse_q3(xs[s], s) + (((wf >> (2 * s)) & 0x03030303u) << 2U);
    }
  } else if constexpr (CODE == FITQ_T5) {
    const std::uint32_t wp = w[(r - 1) & 15];
    const std::uint32_t wc = w[r];
    const std::uint32_t xs[4] = {__builtin_amdgcn_alignbit(wp, wc, 24), __builtin_amdgcn_alignbit(wp, wc, 16),
                                 __builtin_amdgcn_alignbit(wp, wc, 8), wc};
    const int g = r >> 1;
    const bool odd = (r & 1) != 0;
    const std::uint32_t u0 = w[16 + 3 * g + 0];
    const std::uint32_t u1 = w[16 + 3 * g + 1];
    const std::uint32_t u2 = w[16 + 3 * g + 2];
    const std::uint32_t fv0 = (odd ? u2 : u0) & 0x07070707u;
    const std::uint32_t fv1 = ((odd ? u2 : u0) >> 3U) & 0x07070707u;
    const std::uint32_t fv2 = odd ? (((u0 >> 6U) & 0x03030303u) | ((u1 >> 4U) & 0x04040404u)) : (u1 & 0x07070707u);
    const std::uint32_t fv3 = odd ? (((u1 >> 7U) & 0x01010101u) | ((u2 >> 5U) & 0x06060606u)) : ((u1 >> 3U) & 0x07070707u);
    out[0] = (fitq_coarse_q3(xs[0], 0) << 2U) + 7u * fv0;
    out[1] = (fitq_coarse_q3(xs[1], 1) << 2U) + 7u * fv1;
    out[2] = (fitq_coarse_q3(xs[2], 2) << 2U) + 7u * fv2;
    out[3] = (fitq_coarse_q3(xs[3], 3) << 2U) + 7u * fv3;
  } else if constexpr (CODE == FITQ_T6) {
    const std::uint32_t wp = w[(r - 1) & 15];
    const std::uint32_t wc = w[r];
    const std::uint32_t xs[4] = {__builtin_amdgcn_alignbit(wp, wc, 24), __builtin_amdgcn_alignbit(wp, wc, 16),
                                 __builtin_amdgcn_alignbit(wp, wc, 8), wc};
    const std::uint32_t u0 = w[16 + 2 * r + 0];
    const std::uint32_t u1 = w[16 + 2 * r + 1];
    const std::uint32_t fv[4] = {u0 & 0x0F0F0F0Fu, (u0 >> 4U) & 0x0F0F0F0Fu,
                                 u1 & 0x0F0F0F0Fu, (u1 >> 4U) & 0x0F0F0F0Fu};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      out[s] = (fitq_coarse_q3(xs[s], s) << 2U) + 3u * fv[s];
    }
  }
  return I4{static_cast<int>(out[0]), static_cast<int>(out[1]),
            static_cast<int>(out[2]), static_cast<int>(out[3])};
}

// ---------------------------------------------------------------------------
// 1. General ring decoder & tile decoder (conformance + packedrow tables)
// ---------------------------------------------------------------------------

__device__ __forceinline__ std::uint32_t ring_window_general(const std::uint32_t* w, int B, int e, int L) {
  std::uint32_t s = 0;
  for (int i = 0; i < L; ++i) {
    int x = e - L + i;
    while (x < 0) x += B;
    while (x >= B) x -= B;
    const std::uint32_t bit = (w[x >> 5] >> (31 - (x & 31))) & 1u;
    s = (s << 1U) | bit;
  }
  return s;
}

__global__ void fitq_decode_rings_kernel(
    const std::uint32_t* __restrict__ streams, int n_rings, int nvals, int nw, int code_id,
    std::uint8_t* __restrict__ out) {
  const int ring = blockIdx.x;
  const int t = threadIdx.x;
  const int n_steps = nvals >> 2;
  if (ring >= n_rings || t >= n_steps) return;
  const std::uint32_t* w = streams + static_cast<std::size_t>(ring) * nw;
  std::uint32_t r = 0;
  if (code_id <= FITQ_T3) {
    const int kS = (code_id == FITQ_T2) ? 8 : (code_id == FITQ_T2P5 ? 10 : 12);
    const int B = n_steps * kS;
    r = fitq_word_syav(ring_window_general(w, B, (t + 1) * kS, 32), t);
  } else {
    const bool is_q2 = (code_id == FITQ_T3P5);
    const int kS_c = is_q2 ? 6 : 8;
    const int L = is_q2 ? 24 : 32;
    const int f_bits = (code_id <= FITQ_T4) ? 2 : (code_id == FITQ_T5 ? 3 : 4);
    const std::uint32_t sc = (code_id <= FITQ_T4) ? 1u : 4u;
    const std::uint32_t delta = (code_id <= FITQ_T4) ? 4u : (code_id == FITQ_T5 ? 7u : 3u);
    const int B_c = n_steps * kS_c;
    const int W_c = (B_c + 31) >> 5;
    const std::uint32_t* wf = w + W_c;
    const std::uint32_t x = ring_window_general(w, B_c, (t + 1) * kS_c, L);
    const std::uint32_t cv = is_q2 ? fitq_coarse_q2(x, t) : fitq_coarse_q3(x, t);
    std::uint32_t fv = 0;
    if (f_bits == 2) {
      fv = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    } else if (f_bits == 4) {
      const std::uint32_t u = wf[t >> 1];
      fv = (t & 1) ? ((u >> 4U) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    } else {
      const int g = t >> 3, s = t & 7;
      if (s == 0) fv = wf[3 * g + 0] & 0x07070707u;
      else if (s == 1) fv = (wf[3 * g + 0] >> 3U) & 0x07070707u;
      else if (s == 2) fv = wf[3 * g + 1] & 0x07070707u;
      else if (s == 3) fv = (wf[3 * g + 1] >> 3U) & 0x07070707u;
      else if (s == 4) fv = wf[3 * g + 2] & 0x07070707u;
      else if (s == 5) fv = (wf[3 * g + 2] >> 3U) & 0x07070707u;
      else if (s == 6) fv = ((wf[3 * g + 0] >> 6U) & 0x03030303u) | ((wf[3 * g + 1] >> 4U) & 0x04040404u);
      else fv = ((wf[3 * g + 1] >> 7U) & 0x01010101u) | ((wf[3 * g + 2] >> 5U) & 0x06060606u);
    }
    r = sc * cv + delta * fv;
  }
  *reinterpret_cast<std::uint32_t*>(out + static_cast<std::size_t>(ring) * nvals + 4 * t) = r;
}

template <int CODE>
__global__ void fitq_decode_tiles_kernel(
    const std::uint32_t* __restrict__ streams, int n_tiles, std::uint8_t* __restrict__ out) {
  const int tile = blockIdx.x * 2 + (threadIdx.x >> 4);
  const int r = threadIdx.x & 15;
  if (tile >= n_tiles) return;
  constexpr int W = (CODE == FITQ_T2) ? 16 : (CODE == FITQ_T2P5) ? 20 : (CODE == FITQ_T3) ? 24
                  : (CODE == FITQ_T3P5) ? 28 : (CODE == FITQ_T4) ? 32 : (CODE == FITQ_T5) ? 40 : 48;
  const I4 row = decode_tile_row16<CODE>(streams + static_cast<std::size_t>(tile) * W, r);
  *reinterpret_cast<I4*>(out + static_cast<std::size_t>(tile) * 256 + r * 16) = row;
}

// ---------------------------------------------------------------------------
// 2. Register-first Sylvester FWHT + Fused A8 Quantizer (rot_in 1..4096)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void fwht128_wave_unscaled(float (&v)[4], int lane, int b) {
  if (b <= 1) return;
  if (b >= 2) {
    float a0 = v[0] + v[1], d0 = v[0] - v[1];
    float a1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = a0; v[1] = d0; v[2] = a1; v[3] = d1;
  }
  if (b >= 4) {
    float a0 = v[0] + v[2], d0 = v[0] - v[2];
    float a1 = v[1] + v[3], d1 = v[1] - v[3];
    v[0] = a0; v[2] = d0; v[1] = a1; v[3] = d1;
  }
#pragma unroll
  for (int d = 1; d <= 16; d <<= 1) {
    if (b >= (d << 3)) {
      const bool hi = (lane & d) != 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float o = __shfl_xor(v[k], d, 32);
        v[k] = hi ? (o - v[k]) : (v[k] + o);
      }
    }
  }
}

__device__ __forceinline__ void fwht128_wave(float (&v)[4], int lane, int b) {
  if (b <= 1) return;
  fwht128_wave_unscaled(v, lane, b);
  const float inv = rsqrtf(static_cast<float>(b));
#pragma unroll
  for (int k = 0; k < 4; ++k) v[k] *= inv;
}

__device__ __forceinline__ void fwht_lds_high_256(float* s, int b, int h_start, int tid) {
  for (int h = h_start; h < b; h <<= 1) {
    const int half = b >> 1;
    for (int p = tid; p < half; p += 256) {
      const int block = p / h;
      const int off = p & (h - 1);
      const int i0 = (block * 2) * h + off;
      const int i1 = i0 + h;
      const float a = s[i0], c = s[i1];
      s[i0] = a + c;
      s[i1] = a - c;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ std::uint32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  return (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8U) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24U);
}

__global__ __launch_bounds__(256) void fitq_rot_quant_a8_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride,
    const std::uint32_t* __restrict__ sign_in, std::int64_t sign_stride,
    const std::int32_t* __restrict__ row_expert_ids, int row_div,
    std::int8_t* __restrict__ a_out, float* __restrict__ a_scale, std::int32_t* __restrict__ a_sum,
    int M, int K, int rot_in) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const std::uint32_t* sig = nullptr;
  if (sign_in != nullptr && rot_in > 1) {
    int e = 0;
    if (row_expert_ids != nullptr) {
      e = row_expert_ids[m / row_div];
      if (e < 0) {
        if (tid == 0) { a_scale[m] = 0.0f; a_sum[m] = 0; }
        for (int k = tid * 4; k < K; k += 1024)
          *reinterpret_cast<std::uint32_t*>(a_out + static_cast<std::size_t>(m) * K + k) = 0u;
        return;
      }
    }
    sig = sign_in + static_cast<std::size_t>(e) * sign_stride;
  }

  const std::uint16_t* xr = x + static_cast<std::size_t>(m) * x_stride;
  std::int8_t* ar = a_out + static_cast<std::size_t>(m) * K;
  extern __shared__ float s_buf[];
  __shared__ float s_amax[8];
  __shared__ int s_isum[8];

  auto load4_signed = [&](int k0, float (&v)[4]) __attribute__((always_inline)) {
    const uint2 raw = *reinterpret_cast<const uint2*>(xr + k0);
    v[0] = bf16_to_f32(static_cast<std::uint16_t>(raw.x & 0xFFFFu));
    v[1] = bf16_to_f32(static_cast<std::uint16_t>(raw.x >> 16U));
    v[2] = bf16_to_f32(static_cast<std::uint16_t>(raw.y & 0xFFFFu));
    v[3] = bf16_to_f32(static_cast<std::uint16_t>(raw.y >> 16U));
    if (sig != nullptr) {
      const std::uint32_t sw = sig[k0 >> 5];
      const int b = k0 & 31;
      if ((sw >> (b + 0)) & 1u) v[0] = -v[0];
      if ((sw >> (b + 1)) & 1u) v[1] = -v[1];
      if ((sw >> (b + 2)) & 1u) v[2] = -v[2];
      if ((sw >> (b + 3)) & 1u) v[3] = -v[3];
    }
  };

  const float inv_sqrt_b = (rot_in > 1) ? rsqrtf(static_cast<float>(rot_in)) : 1.0f;

  if (K <= 8192) {
    const int n128 = K >> 7;
    float local_amax = 0.0f;

    if (rot_in <= 128) {
      for (int blk = wave; blk < n128; blk += 8) {
        float v[4];
        const int base = blk * 128 + lane * 4;
        load4_signed(base, v);
        fwht128_wave(v, lane, rot_in);
        *reinterpret_cast<float4*>(s_buf + base) = make_float4(v[0], v[1], v[2], v[3]);
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
      }
      const int rem = n128 * 128;
      if (rem < K) {
        for (int k = rem + tid * 4; k < K; k += 1024) {
          float v[4];
          load4_signed(k, v);
          *reinterpret_cast<float4*>(s_buf + k) = make_float4(v[0], v[1], v[2], v[3]);
        }
        __syncthreads();
        if (rot_in > 1) {
          for (int b0 = rem; b0 < K; b0 += rot_in) {
            fwht_lds_high_256(s_buf + b0, rot_in, 1, tid);
            for (int i = tid; i < rot_in; i += 256) s_buf[b0 + i] *= inv_sqrt_b;
          }
          __syncthreads();
        }
        for (int k = rem + tid; k < K; k += 256) local_amax = fmaxf(local_amax, fabsf(s_buf[k]));
      }
    } else {
      for (int blk = wave; blk < n128; blk += 8) {
        float v[4];
        const int base = blk * 128 + lane * 4;
        load4_signed(base, v);
        fwht128_wave_unscaled(v, lane, 128);
        *reinterpret_cast<float4*>(s_buf + base) = make_float4(v[0], v[1], v[2], v[3]);
      }
      __syncthreads();
      for (int b0 = 0; b0 < K; b0 += rot_in) {
        fwht_lds_high_256(s_buf + b0, rot_in, 128, tid);
      }
      for (int k = tid * 4; k < K; k += 1024) {
        float4 f = *reinterpret_cast<float4*>(s_buf + k);
        f.x *= inv_sqrt_b; f.y *= inv_sqrt_b; f.z *= inv_sqrt_b; f.w *= inv_sqrt_b;
        *reinterpret_cast<float4*>(s_buf + k) = f;
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
      }
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
    if (lane == 0) s_amax[wave] = local_amax;
    __syncthreads();

    float amax = 1e-8f;
    for (int w = 0; w < 8; ++w) amax = fmaxf(amax, s_amax[w]);
    const float inv_s = 127.0f / amax;
    int local_sum = 0;
    for (int k = tid * 4; k < K; k += 1024) {
      const float4 f = *reinterpret_cast<const float4*>(s_buf + k);
      auto qf = [&](float x_) __attribute__((always_inline)) -> int {
        int q = static_cast<int>(rintf(x_ * inv_s));
        return q > 127 ? 127 : (q < -127 ? -127 : q);
      };
      const int q0 = qf(f.x), q1 = qf(f.y), q2 = qf(f.z), q3 = qf(f.w);
      *reinterpret_cast<std::uint32_t*>(ar + k) = pack_s8x4(q0, q1, q2, q3);
      local_sum += q0 + q1 + q2 + q3;
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) local_sum += __shfl_xor(local_sum, d, 32);
    if (lane == 0) s_isum[wave] = local_sum;
    __syncthreads();
    if (tid == 0) {
      int tot = 0;
      for (int w = 0; w < 8; ++w) tot += s_isum[w];
      a_scale[m] = amax / 127.0f;
      a_sum[m] = tot;
    }
  } else {
    const int bstep = (rot_in >= 128) ? rot_in : 1024;
    float local_amax = 0.0f;
    for (int b0 = 0; b0 < K; b0 += bstep) {
      const int blen = (b0 + bstep <= K) ? bstep : (K - b0);
      const int sub128 = blen >> 7;
      for (int blk = wave; blk < sub128; blk += 8) {
        float v[4];
        const int off = blk * 128 + lane * 4;
        load4_signed(b0 + off, v);
        if (rot_in > 1) fwht128_wave_unscaled(v, lane, rot_in < 128 ? rot_in : 128);
        *reinterpret_cast<float4*>(s_buf + off) = make_float4(v[0], v[1], v[2], v[3]);
      }
      __syncthreads();
      if (rot_in > 128) fwht_lds_high_256(s_buf, rot_in, 128, tid);
      for (int i = tid * 4; i < blen; i += 1024) {
        const float4 f = *reinterpret_cast<const float4*>(s_buf + i);
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))) * inv_sqrt_b);
      }
      __syncthreads();
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
    if (lane == 0) s_amax[wave] = local_amax;
    __syncthreads();
    float amax = 1e-8f;
    for (int w = 0; w < 8; ++w) amax = fmaxf(amax, s_amax[w]);
    const float inv_s = (127.0f / amax) * inv_sqrt_b;

    int local_sum = 0;
    for (int b0 = 0; b0 < K; b0 += bstep) {
      const int blen = (b0 + bstep <= K) ? bstep : (K - b0);
      const int sub128 = blen >> 7;
      for (int blk = wave; blk < sub128; blk += 8) {
        float v[4];
        const int off = blk * 128 + lane * 4;
        load4_signed(b0 + off, v);
        if (rot_in > 1) fwht128_wave_unscaled(v, lane, rot_in < 128 ? rot_in : 128);
        *reinterpret_cast<float4*>(s_buf + off) = make_float4(v[0], v[1], v[2], v[3]);
      }
      __syncthreads();
      if (rot_in > 128) fwht_lds_high_256(s_buf, rot_in, 128, tid);
      for (int i = tid * 4; i < blen; i += 1024) {
        const float4 f = *reinterpret_cast<const float4*>(s_buf + i);
        auto qf = [&](float x_) __attribute__((always_inline)) -> int {
          int q = static_cast<int>(rintf(x_ * inv_s));
          return q > 127 ? 127 : (q < -127 ? -127 : q);
        };
        const int q0 = qf(f.x), q1 = qf(f.y), q2 = qf(f.z), q3 = qf(f.w);
        *reinterpret_cast<std::uint32_t*>(ar + b0 + i) = pack_s8x4(q0, q1, q2, q3);
        local_sum += q0 + q1 + q2 + q3;
      }
      __syncthreads();
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) local_sum += __shfl_xor(local_sum, d, 32);
    if (lane == 0) s_isum[wave] = local_sum;
    __syncthreads();
    if (tid == 0) {
      int tot = 0;
      for (int w = 0; w < 8; ++w) tot += s_isum[w];
      a_scale[m] = amax / 127.0f;
      a_sum[m] = tot;
    }
  }
}

__global__ __launch_bounds__(256) void fitq_unrot_out_bf16_kernel(
    std::uint16_t* __restrict__ y, std::int64_t y_stride,
    const std::uint32_t* __restrict__ out_signs, const std::uint16_t* __restrict__ bias,
    int M, int N, int rot_out) {
  const int m = blockIdx.y;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * 8 + wave) * 128;
  if (m >= M || n0 >= N) return;

  std::uint16_t* yr = y + static_cast<std::size_t>(m) * y_stride + n0;
  float v[4];
  const int base = lane * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = (n0 + base + i < N) ? bf16_to_f32(yr[base + i]) : 0.0f;
  fwht128_wave(v, lane, rot_out);
  const std::uint32_t sw = (out_signs && rot_out > 1 && (n0 + base) < N) ? out_signs[(n0 + base) >> 5] : 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = n0 + base + i;
    if (col < N) {
      float val = v[i];
      if (out_signs && rot_out > 1 && ((sw >> ((base + i) & 31)) & 1u)) val = -val;
      if (bias) val += bf16_to_f32(bias[col]);
      yr[base + i] = f32_to_bf16(val);
    }
  }
}

// ---------------------------------------------------------------------------
// 3. M=1 High-bandwidth Non-Temporal Burst GEMV (BN=64, WN=4 x WK=2 -> 96 CTAs on N=6144!)
// ---------------------------------------------------------------------------

template <int CODE>
__global__ __launch_bounds__(256) void fitq_gemv1_a8_kernel(
    const std::int8_t* __restrict__ a, const float* __restrict__ a_scale, const std::int32_t* __restrict__ a_sum,
    const std::uint32_t* __restrict__ streams, const std::uint16_t* __restrict__ s_row,
    const std::uint32_t* __restrict__ out_signs, const std::uint16_t* __restrict__ bias,
    float unit, int rot_out, std::uint16_t* __restrict__ out, std::int64_t out_stride,
    int N, int K) {
  constexpr int W = (CODE == FITQ_T2) ? 16 : (CODE == FITQ_T2P5) ? 20 : (CODE == FITQ_T3) ? 24
                  : (CODE == FITQ_T3P5) ? 28 : (CODE == FITQ_T4) ? 32 : (CODE == FITQ_T5) ? 40 : 48;
  constexpr int W4 = W / 4;
  constexpr int KT = (W4 <= 8) ? 4 : 2;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int r = lane & 15;
  const int kh = lane >> 4;
  const int wn = wave & 3;   // 0..3 -> 4 N-tiles = 64 cols (eliminates 48-on-40 CU tail wave!)
  const int wk = wave >> 2;  // 0 or 1 -> 2-way split-K

  const int n_blk = blockIdx.x * 64;
  const int tile_row = blockIdx.x * 4 + wn;
  const int g_row = tile_row * 16 + r;
  const int k_tiles = K >> 4;

  __shared__ __attribute__((aligned(16))) std::uint32_t s_w[8][2][KT * W];
  __shared__ int s_red[64];
  __shared__ float s_out[64];

  int acc = 0;
  const int num_steps = (k_tiles + 2 * KT - 1) / (2 * KT);

  if (g_row < N && num_steps > 0) {
    const U4* row_u4 = reinterpret_cast<const U4*>(streams + static_cast<std::size_t>(tile_row) * k_tiles * W);

    auto prefetch_u4 = [&](int step, U4& reg) __attribute__((always_inline)) {
      const int kt0 = (step * 2 + wk) * KT;
      const int k_cnt = (kt0 < k_tiles) ? ((kt0 + KT <= k_tiles) ? KT : (k_tiles - kt0)) : 0;
      if (lane < k_cnt * W4) reg = load_nt_u4(row_u4 + static_cast<std::size_t>(kt0) * W4 + lane);
    };
    auto store_lds = [&](int bidx, int step, const U4& reg) __attribute__((always_inline)) {
      const int kt0 = (step * 2 + wk) * KT;
      const int k_cnt = (kt0 < k_tiles) ? ((kt0 + KT <= k_tiles) ? KT : (k_tiles - kt0)) : 0;
      if (lane < k_cnt * W4) reinterpret_cast<U4*>(s_w[wave][bidx])[lane] = reg;
    };

    U4 stg;
    prefetch_u4(0, stg);
    store_lds(0, 0, stg);
    __builtin_amdgcn_wave_barrier();

    for (int step = 0; step < num_steps; ++step) {
      const int cur = step & 1;
      const int nxt = cur ^ 1;
      const int kt0 = (step * 2 + wk) * KT;
      const int k_cnt = (kt0 < k_tiles) ? ((kt0 + KT <= k_tiles) ? KT : (k_tiles - kt0)) : 0;
      const bool has_nxt = (step + 1 < num_steps);
      if (has_nxt) prefetch_u4(step + 1, stg);

      if (k_cnt > 0) {
#pragma unroll
        for (int s = 0; s < KT; s += 2) {
          const int ki = kt0 + s + kh;
          if (ki < k_tiles && (s + kh) < k_cnt) {
            const I4 q = decode_tile_row16<CODE>(s_w[wave][cur] + (s + kh) * W, r);
            const I4 xv = *reinterpret_cast<const I4*>(a + ki * 16);
            acc = __builtin_amdgcn_sudot4(false, q[0], true, xv[0], acc, false);
            acc = __builtin_amdgcn_sudot4(false, q[1], true, xv[1], acc, false);
            acc = __builtin_amdgcn_sudot4(false, q[2], true, xv[2], acc, false);
            acc = __builtin_amdgcn_sudot4(false, q[3], true, xv[3], acc, false);
          }
        }
      }
      if (has_nxt) {
        store_lds(nxt, step + 1, stg);
        __builtin_amdgcn_wave_barrier();
      }
    }
  }

  const int other = __shfl_xor(acc, 16, 32);
  const int sum_wk = acc + other;
  if (wk == 0 && kh == 0) s_red[wn * 16 + r] = sum_wk;
  __syncthreads();

  if (wk == 1 && kh == 0 && g_row < N) {
    const float centre = fitq_centre(CODE);
    const float sr = f16_to_f32(s_row[g_row]) * unit;
    const int tot = s_red[wn * 16 + r] + sum_wk;
    const float val = (static_cast<float>(tot) - centre * static_cast<float>(a_sum[0])) * (sr * a_scale[0]);
    if (rot_out <= 1) {
      out[g_row] = f32_to_bf16(bias ? (val + bf16_to_f32(bias[g_row])) : val);
    } else if (rot_out > 64) {
      out[g_row] = f32_to_bf16(val);  // fitq_unrot_out_bf16 finishes R_out^-1 + signs + bias
    } else {
      s_out[wn * 16 + r] = val;
    }
  }
  if (rot_out > 1 && rot_out <= 64) {
    __syncthreads();
    if (wave == 0 && lane < 16) {
      float v[4];
      const int base = lane * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = (n_blk + base + i < N) ? s_out[base + i] : 0.0f;
      fwht128_wave(v, lane, rot_out);
      const std::uint32_t sw = (out_signs && (n_blk + base) < N) ? out_signs[(n_blk + base) >> 5] : 0u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = n_blk + base + i;
        if (col < N) {
          float val = v[i];
          if (out_signs && ((sw >> ((base + i) & 31)) & 1u)) val = -val;
          if (bias) val += bf16_to_f32(bias[col]);
          out[col] = f32_to_bf16(val);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Small-M (M = 2..16) 2-way Split-K Non-Temporal iu8 WMMA (BN=64, WN=4 x WK=2 -> 96 CTAs!)
//    Matches w4_g128_wmma_bf16's 96-CTA grid (ZERO 48-on-40 CU tail imbalance!)
// ---------------------------------------------------------------------------

template <int CODE>
__global__ __launch_bounds__(256) void fitq_wmma_smallm_a8_kernel(
    const std::int8_t* __restrict__ a, const float* __restrict__ a_scale, const std::int32_t* __restrict__ a_sum,
    const std::uint32_t* __restrict__ streams, const std::uint16_t* __restrict__ s_row,
    const std::uint32_t* __restrict__ out_signs, const std::uint16_t* __restrict__ bias,
    float unit, int rot_out, std::uint16_t* __restrict__ out, std::int64_t out_stride,
    int M, int N, int K) {
  constexpr int W = (CODE == FITQ_T2) ? 16 : (CODE == FITQ_T2P5) ? 20 : (CODE == FITQ_T3) ? 24
                  : (CODE == FITQ_T3P5) ? 28 : (CODE == FITQ_T4) ? 32 : (CODE == FITQ_T5) ? 40 : 48;
  constexpr int W4 = W / 4;
  constexpr int KT = (W4 <= 8) ? 4 : 2;  // 4 K-tiles (BK=64) for t2..t4, 2 (BK=32) for t5..t6

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int hi = lane >> 4;
  const int wn = wave & 3;   // 0..3 -> 1 N-tile (16 cols) per wave -> 64 cols total
  const int wk = wave >> 2;  // 0 or 1 -> 2-way split-K

  const int n_blk = blockIdx.x * 64;
  const int nt = blockIdx.x * 4 + wn;
  const int n_tiles_total = N >> 4;
  const int k_tiles = K >> 4;

  const bool nt_valid = (nt < n_tiles_total);
  const U4* w_u4 = nt_valid ? reinterpret_cast<const U4*>(streams + static_cast<std::size_t>(nt) * k_tiles * W) : nullptr;

  __shared__ __attribute__((aligned(16))) union {
    struct {
      std::uint32_t w[8][KT * W];     // wave-private (only <= 4 KiB total!)
      I4 x[2][2][16][KT + 1];         // [buf][wk][m][ks], padded stride avoids bank conflicts
    } loop;
    struct {
      int i32[16][68];
    } red;
    struct {
      float f32[16][68];
    } ep;
  } lds;

  __shared__ float s_ascale[16];
  __shared__ float s_asum[16];
  if (tid < 16) {
    s_ascale[tid] = (tid < M) ? a_scale[tid] : 0.0f;
    s_asum[tid] = (tid < M) ? static_cast<float>(a_sum[tid]) : 0.0f;
  }

  const int tid_wk = wn * 32 + lane;
  const int x_m = tid_wk / KT;
  const int x_ks = tid_wk % KT;
  const bool x_act = (tid_wk < 16 * KT) && (x_m < M);
  const std::int8_t* x_ptr = x_act ? (a + static_cast<std::size_t>(x_m) * K) : nullptr;

  U4 ws;
  I4 xs;
  const int num_steps = (k_tiles + 2 * KT - 1) / (2 * KT);

  auto fetch = [&](int step) __attribute__((always_inline)) {
    const int kt0 = (step * 2 + wk) * KT;
    const int k_cnt = (kt0 < k_tiles) ? ((kt0 + KT <= k_tiles) ? KT : (k_tiles - kt0)) : 0;
    if (nt_valid && lane < k_cnt * W4) {
      ws = load_nt_u4(w_u4 + static_cast<std::size_t>(kt0) * W4 + lane);
    }
    if (x_act && x_ks < k_cnt) {
      xs = *reinterpret_cast<const I4*>(x_ptr + (kt0 + x_ks) * 16);
    }
  };

  auto put_x = [&](int buf_idx, int step) __attribute__((always_inline)) {
    const int kt0 = (step * 2 + wk) * KT;
    const int k_cnt = (kt0 < k_tiles) ? ((kt0 + KT <= k_tiles) ? KT : (k_tiles - kt0)) : 0;
    if (tid_wk < 16 * KT) {
      lds.loop.x[buf_idx][wk][x_m][x_ks] = (x_act && x_ks < k_cnt) ? xs : I4{0, 0, 0, 0};
    }
  };

  auto put_w = [&](int step) __attribute__((always_inline)) {
    const int kt0 = (step * 2 + wk) * KT;
    const int k_cnt = (kt0 < k_tiles) ? ((kt0 + KT <= k_tiles) ? KT : (k_tiles - kt0)) : 0;
    if (nt_valid && lane < k_cnt * W4) {
      reinterpret_cast<U4*>(lds.loop.w[wave])[lane] = ws;
    }
  };

  I8 acc{0, 0, 0, 0, 0, 0, 0, 0};

  if (num_steps > 0) {
    fetch(0);
    put_x(0, 0);
    put_w(0);
    __syncthreads();
  }

  for (int step = 0; step < num_steps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const int kt0 = (step * 2 + wk) * KT;
    const int k_cnt = (kt0 < k_tiles) ? ((kt0 + KT <= k_tiles) ? KT : (k_tiles - kt0)) : 0;
    const bool has_nxt = (step + 1 < num_steps);

    if (has_nxt) fetch(step + 1);

    if (nt_valid && k_cnt > 0) {
#pragma nounroll
      for (int ks = 0; ks < KT; ++ks) {
        if (ks >= k_cnt) break;
        const I4 wf = decode_tile_row16<CODE>(lds.loop.w[wave] + ks * W, l16);
        const I4 xf = lds.loop.x[cur][wk][l16][ks];
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, wf, true, xf, acc, false);
      }
    }

    if (has_nxt) {
      put_x(nxt, step + 1);
      put_w(step + 1);
      __syncthreads();
    }
  }
  __syncthreads();

  const int col0 = wn * 16;
  if (wk == 0) {
#pragma unroll
    for (int ei = 0; ei < 8; ++ei) {
      lds.red.i32[l16][col0 + 2 * ei + hi] = acc[ei];
    }
  }
  __syncthreads();

  if (wk == 1 && l16 < M) {
    const float centre = fitq_centre(CODE);
    const float sc = s_ascale[l16];
    const float cs = centre * s_asum[l16];
    std::uint16_t* dst_row = out + static_cast<std::size_t>(l16) * out_stride;
#pragma unroll
    for (int ei = 0; ei < 8; ++ei) {
      const int c0 = col0 + 2 * ei + hi;
      const int g_col = n_blk + c0;
      if (g_col < N) {
        const float sr0 = f16_to_f32(s_row[g_col]) * unit;
        const int s0 = lds.red.i32[l16][c0] + acc[ei];
        const float val = (static_cast<float>(s0) - cs) * (sr0 * sc);
        if (rot_out <= 1) {
          dst_row[g_col] = f32_to_bf16(bias ? (val + bf16_to_f32(bias[g_col])) : val);
        } else if (rot_out > 64) {
          dst_row[g_col] = f32_to_bf16(val);  // fitq_unrot_out_bf16 finishes R_out^-1 + signs + bias
        } else {
          lds.ep.f32[l16][c0] = val;
        }
      }
    }
  }
  if (rot_out > 1 && rot_out <= 64) {
    __syncthreads();
    if (lane < 16) {
      const int base = lane * 4;
      const std::uint32_t sw = (out_signs && (n_blk + base) < N) ? out_signs[(n_blk + base) >> 5] : 0u;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int m = wave * 2 + rr;
        if (m >= M) continue;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = (n_blk + base + k < N) ? lds.ep.f32[m][base + k] : 0.0f;
        fwht128_wave(v, lane, rot_out);
        std::uint16_t* dst = out + static_cast<std::size_t>(m) * out_stride + n_blk + base;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int g_col = n_blk + base + k;
          if (g_col < N) {
            float val = v[k];
            if (out_signs && ((sw >> ((base + k) & 31)) & 1u)) val = -val;
            if (bias) val += bf16_to_f32(bias[g_col]);
            dst[k] = f32_to_bf16(val);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 5. High-throughput RDNA 3.5 INT8 WMMA FITQ GEMM & Grouped MoE WMMA (Rev 3)
//    kWavesN=8 x kWavesM=1 (ZERO redundant tile decodes!), BK=64 coalesced 64B x loads,
//    bank-conflict-free LDS, per-wave frag_mask for MoE, fused R_out^-1 epilogue!
// ---------------------------------------------------------------------------

template <int CODE, int BM, bool IS_MOE>
__device__ __forceinline__ void wmma_kloop_specialized(
    const std::uint32_t* __restrict__ streams, int nt, bool nt_valid, int k_tiles,
    const std::int8_t* __restrict__ a, const std::int32_t* s_arow, int K,
    std::uint32_t (&s_w_wave)[4 * 48], I4 (&s_x)[2][BM][5],
    std::uint32_t frag_mask, int tid, int lane, int l16, I8 (&acc)[BM / 16]) {
  constexpr int kTm = BM / 16;
  constexpr int W = (CODE == FITQ_T2) ? 16 : (CODE == FITQ_T2P5) ? 20 : (CODE == FITQ_T3) ? 24
                  : (CODE == FITQ_T3P5) ? 28 : (CODE == FITQ_T4) ? 32 : (CODE == FITQ_T5) ? 40 : 48;
  constexpr int W4 = W / 4;
  constexpr int KT = 4;  // BK = 64 -> 4 consecutive lanes load 64 contiguous bytes of INT8 a!
  constexpr int kXLoads = (BM * 4) / 256;  // BM=128 -> 2, BM=64 -> 1, BM=32 -> 0 (handled via if)

  const U4* w_u4_base = nt_valid ? reinterpret_cast<const U4*>(streams + static_cast<std::size_t>(nt) * k_tiles * W) : nullptr;

  // Precompute coalesced x row pointers (4 consecutive lanes share one row -> 64B cache line!)
  constexpr int kXN = (kXLoads > 0) ? kXLoads : 1;
  int x_row[kXN];
  const std::int8_t* x_ptr[kXN];
  const int x_c4 = tid & 3;
#pragma unroll
  for (int c = 0; c < kXN; ++c) {
    const int idx = tid + c * 256;
    const int r = idx >> 2;
    x_row[c] = r;
    x_ptr[c] = (r < BM) ? (a + static_cast<std::size_t>(s_arow[r]) * K) : nullptr;
  }

  U4 w_stg0, w_stg1;
  I4 x_stg[kXN];

  auto fetch = [&](int kt0) __attribute__((always_inline)) {
    const int k_cnt = (kt0 + KT <= k_tiles) ? KT : (k_tiles - kt0);
    const int lim = k_cnt * W4;
    if (nt_valid) {
      if (lane < lim) w_stg0 = w_u4_base[static_cast<std::size_t>(kt0) * W4 + lane];
      if constexpr (KT * W4 > 32) {
        if (lane + 32 < lim) w_stg1 = w_u4_base[static_cast<std::size_t>(kt0) * W4 + lane + 32];
      }
    }
#pragma unroll
    for (int c = 0; c < kXN; ++c) {
      if (x_row[c] < BM && x_c4 < k_cnt) {
        x_stg[c] = *reinterpret_cast<const I4*>(x_ptr[c] + (kt0 + x_c4) * 16);
      }
    }
  };

  auto put_x = [&](int buf_idx, int kt0) __attribute__((always_inline)) {
    const int k_cnt = (kt0 + KT <= k_tiles) ? KT : (k_tiles - kt0);
#pragma unroll
    for (int c = 0; c < kXN; ++c) {
      if (x_row[c] < BM && x_c4 < k_cnt) {
        s_x[buf_idx][x_row[c]][x_c4] = x_stg[c];
      }
    }
  };

  auto put_w = [&](int kt0) __attribute__((always_inline)) {
    const int k_cnt = (kt0 + KT <= k_tiles) ? KT : (k_tiles - kt0);
    const int lim = k_cnt * W4;
    if (nt_valid) {
      if (lane < lim) reinterpret_cast<U4*>(s_w_wave)[lane] = w_stg0;
      if constexpr (KT * W4 > 32) {
        if (lane + 32 < lim) reinterpret_cast<U4*>(s_w_wave)[lane + 32] = w_stg1;
      }
    }
  };

  if (k_tiles > 0) {
    fetch(0);
    put_x(0, 0);
    put_w(0);
    __syncthreads();
  }

  for (int kt = 0; kt < k_tiles; kt += KT) {
    const int cur = (kt >> 2) & 1;
    const int nxt = cur ^ 1;
    const int k_cnt = (kt + KT <= k_tiles) ? KT : (k_tiles - kt);
    const bool has_nxt = (kt + KT < k_tiles);

    // Issue next BK=64 tile's global loads into VGPRs BEFORE running up to 32 WMMAs!
    if (has_nxt) fetch(kt + KT);

    if (nt_valid) {
#pragma nounroll
      for (int ks = 0; ks < KT; ++ks) {
        if (ks >= k_cnt) break;
        const I4 wf = decode_tile_row16<CODE>(s_w_wave + ks * W, l16);
#pragma unroll
        for (int j = 0; j < kTm; ++j) {
          if constexpr (IS_MOE) {
            if (!(frag_mask & (1u << j))) continue;
          }
          const I4 xf = s_x[cur][j * 16 + l16][ks];
          acc[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, wf, true, xf, acc[j], false);
        }
      }
    }

    if (has_nxt) {
      put_x(nxt, kt + KT);
      put_w(kt + KT);
      __syncthreads();
    }
  }
}

template <int CODE, int BM, bool IS_MOE>
__global__ __launch_bounds__(256, 2) void fitq_wmma_a8_v3_kernel(
    const std::int8_t* __restrict__ a, const float* __restrict__ a_scale, const std::int32_t* __restrict__ a_sum,
    const std::uint32_t* __restrict__ streams_base,
    const std::int64_t* __restrict__ expert_stream_off,
    const std::uint16_t* __restrict__ s_row_base,
    const std::uint32_t* __restrict__ out_signs_base,
    const float* __restrict__ expert_units,
    float unit_scalar,
    const std::uint16_t* __restrict__ bias,
    const std::int32_t* __restrict__ sorted_ids,
    const std::int32_t* __restrict__ expert_ids,
    const std::int32_t* __restrict__ ntp,
    int num_valid, int a_div,
    const float* __restrict__ topk_w,
    int rot_out,
    std::uint16_t* __restrict__ out, std::int64_t out_stride,
    int M, int N, int K) {
  constexpr int kTm = BM / 16;
  const int m_blk = blockIdx.y;
  int e = 0;
  if constexpr (IS_MOE) {
    if (m_blk * BM >= *ntp) return;
    e = expert_ids[m_blk];
    if (e < 0) return;
  }

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int hi = lane >> 4;

  const int n_blk = blockIdx.x * 128;
  const int nt = blockIdx.x * 8 + wave;
  const int n_tiles_total = N >> 4;
  const bool nt_valid = (nt < n_tiles_total);
  const int k_tiles = K >> 4;

  const std::uint32_t* streams = streams_base;
  const std::uint16_t* s_row = s_row_base;
  const std::uint32_t* out_signs = out_signs_base;
  float unit = unit_scalar;
  if constexpr (IS_MOE) {
    streams = streams_base + expert_stream_off[e];
    s_row = s_row_base + static_cast<std::size_t>(e) * N;
    if (out_signs_base) out_signs = out_signs_base + static_cast<std::size_t>(e) * ((N + 31) >> 5);
    if (expert_units) unit = expert_units[e];
  }

  // Compact bank-conflict-free LDS: 2*BM*80 B (x) + 8*4*W*4 B (wave-private w) <= 27 KiB for t3 BM=128!
  constexpr int W = (CODE == FITQ_T2) ? 16 : (CODE == FITQ_T2P5) ? 20 : (CODE == FITQ_T3) ? 24
                  : (CODE == FITQ_T3P5) ? 28 : (CODE == FITQ_T4) ? 32 : (CODE == FITQ_T5) ? 40 : 48;
  __shared__ __attribute__((aligned(16))) union {
    struct {
      std::uint32_t w[8][4 * 48];  // wave-private (only 6 KiB total when specialized, 6 KiB max)
      I4 x[2][BM][5];              // 20 KiB for BM=128, 10 KiB for BM=64, 5 KiB for BM=32
    } loop;
    float ep[16][132];             // 8.4 KiB padded against bank conflicts
  } lds;
  (void)W;

  __shared__ std::int32_t s_id[BM];
  __shared__ std::int32_t s_arow[BM];
  __shared__ float s_ascale[BM];
  __shared__ float s_asum[BM];
  __shared__ float s_tw[BM];

  if (tid < BM) {
    if constexpr (IS_MOE) {
      const std::int32_t id = sorted_ids[m_blk * BM + tid];
      s_id[tid] = id;
      const int ar = (id < num_valid) ? (id / a_div) : 0;
      s_arow[tid] = ar;
      s_ascale[tid] = (id < num_valid) ? a_scale[ar] : 0.0f;
      s_asum[tid] = (id < num_valid) ? static_cast<float>(a_sum[ar]) : 0.0f;
      s_tw[tid] = (topk_w && id < num_valid) ? topk_w[id] : 1.0f;
    } else {
      const int r_m = m_blk * BM + tid;
      s_id[tid] = r_m;
      const int ar = (r_m < M) ? r_m : 0;
      s_arow[tid] = ar;
      s_ascale[tid] = (r_m < M) ? a_scale[ar] : 0.0f;
      s_asum[tid] = (r_m < M) ? static_cast<float>(a_sum[ar]) : 0.0f;
      s_tw[tid] = 1.0f;
    }
  }
  __syncthreads();

  std::uint32_t frag_mask = 0xFFFFFFFFu;
  if constexpr (IS_MOE) {
    frag_mask = 0u;
#pragma unroll
    for (int j = 0; j < kTm; ++j) {
      if (__ballot(s_id[j * 16 + l16] < num_valid) != 0ull) frag_mask |= (1u << j);
    }
    if (frag_mask == 0u) return;
  }

  I8 acc[kTm];
#pragma unroll
  for (int j = 0; j < kTm; ++j) acc[j] = I8{0, 0, 0, 0, 0, 0, 0, 0};

  wmma_kloop_specialized<CODE, BM, IS_MOE>(
      streams, nt, nt_valid, k_tiles, a, s_arow, K,
      lds.loop.w[wave], lds.loop.x, frag_mask, tid, lane, l16, acc);
  __syncthreads();

  const float centre = fitq_centre(CODE);
  float sr[8];
#pragma unroll
  for (int ei = 0; ei < 8; ++ei) {
    const int g_col = n_blk + wave * 16 + (2 * ei + hi);
    sr[ei] = (g_col < N) ? (f16_to_f32(s_row[g_col]) * unit) : 0.0f;
  }

  const int base = lane * 4;
  const std::uint32_t sw = (out_signs && rot_out > 1 && (n_blk + base) < N) ? out_signs[(n_blk + base) >> 5] : 0u;
#pragma unroll
  for (int j = 0; j < kTm; ++j) {
    if constexpr (IS_MOE) {
      if (!(frag_mask & (1u << j))) continue;
    }
    const int m_local = j * 16 + l16;
    const float sc = s_ascale[m_local];
    const float cs = centre * s_asum[m_local];
    const int col_base = wave * 16;
#pragma unroll
    for (int ei = 0; ei < 8; ++ei) {
      lds.ep[l16][col_base + 2 * ei + hi] = (static_cast<float>(acc[j][ei]) - cs) * (sr[ei] * sc);
    }
    __syncthreads();

#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int erow = wave * 2 + rr;
      const int bm_row = j * 16 + erow;
      const std::int32_t id = s_id[bm_row];
      if (!(IS_MOE ? (id < num_valid) : (id < M))) continue;
      float v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = lds.ep[erow][base + k];
      if (rot_out > 1) fwht128_wave(v, lane, rot_out);
      const float tw = s_tw[bm_row];
      std::uint16_t* dst = out + static_cast<std::size_t>(id) * out_stride + n_blk + base;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int g_col = n_blk + base + k;
        if (g_col < N) {
          float val = v[k];
          if (out_signs && rot_out > 1 && ((sw >> ((base + k) & 31)) & 1u)) val = -val;
          if (bias) val += bf16_to_f32(bias[g_col]);
          if constexpr (IS_MOE) val *= tw;
          dst[k] = f32_to_bf16(val);
        }
      }
    }
    if (j + 1 < kTm) __syncthreads();
  }
}

// Mixed-precision per-expert MoE WMMA (code dispatched ONCE outside the K-loop -> full speed!)
template <int BM>
__global__ __launch_bounds__(256, 2) void fitq_moe_wmma_mixed_v3_kernel(
    const std::int8_t* __restrict__ a, const float* __restrict__ a_scale, const std::int32_t* __restrict__ a_sum,
    const std::uint32_t* __restrict__ streams_base,
    const std::int64_t* __restrict__ expert_stream_off,
    const std::int32_t* __restrict__ expert_codes,
    const std::uint16_t* __restrict__ s_row_base,
    const std::uint32_t* __restrict__ out_signs_base,
    const float* __restrict__ expert_units,
    const std::int32_t* __restrict__ sorted_ids,
    const std::int32_t* __restrict__ expert_ids,
    const std::int32_t* __restrict__ ntp,
    int num_valid, int a_div,
    const float* __restrict__ topk_w,
    int rot_out,
    std::uint16_t* __restrict__ out, std::int64_t out_stride,
    int N, int K) {
  constexpr int kTm = BM / 16;
  const int m_blk = blockIdx.y;
  if (m_blk * BM >= *ntp) return;
  const int e = expert_ids[m_blk];
  if (e < 0) return;

  const int code_id = expert_codes[e];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int hi = lane >> 4;

  const int n_blk = blockIdx.x * 128;
  const int nt = blockIdx.x * 8 + wave;
  const int n_tiles_total = N >> 4;
  const bool nt_valid = (nt < n_tiles_total);
  const int k_tiles = K >> 4;

  const std::uint32_t* streams = streams_base + expert_stream_off[e];
  const std::uint16_t* s_row = s_row_base + static_cast<std::size_t>(e) * N;
  const std::uint32_t* out_signs = out_signs_base ? (out_signs_base + static_cast<std::size_t>(e) * ((N + 31) >> 5)) : nullptr;
  const float unit = expert_units[e];

  __shared__ __attribute__((aligned(16))) union {
    struct {
      std::uint32_t w[8][4 * 48];
      I4 x[2][BM][5];
    } loop;
    float ep[16][132];
  } lds;

  __shared__ std::int32_t s_id[BM];
  __shared__ std::int32_t s_arow[BM];
  __shared__ float s_ascale[BM];
  __shared__ float s_asum[BM];
  __shared__ float s_tw[BM];

  if (tid < BM) {
    const std::int32_t id = sorted_ids[m_blk * BM + tid];
    s_id[tid] = id;
    const int ar = (id < num_valid) ? (id / a_div) : 0;
    s_arow[tid] = ar;
    s_ascale[tid] = (id < num_valid) ? a_scale[ar] : 0.0f;
    s_asum[tid] = (id < num_valid) ? static_cast<float>(a_sum[ar]) : 0.0f;
    s_tw[tid] = (topk_w && id < num_valid) ? topk_w[id] : 1.0f;
  }
  __syncthreads();

  std::uint32_t frag_mask = 0u;
#pragma unroll
  for (int j = 0; j < kTm; ++j) {
    if (__ballot(s_id[j * 16 + l16] < num_valid) != 0ull) frag_mask |= (1u << j);
  }
  if (frag_mask == 0u) return;

  I8 acc[kTm];
#pragma unroll
  for (int j = 0; j < kTm; ++j) acc[j] = I8{0, 0, 0, 0, 0, 0, 0, 0};

  switch (code_id) {
    case FITQ_T2:   wmma_kloop_specialized<FITQ_T2, BM, true>(streams, nt, nt_valid, k_tiles, a, s_arow, K, lds.loop.w[wave], lds.loop.x, frag_mask, tid, lane, l16, acc); break;
    case FITQ_T2P5: wmma_kloop_specialized<FITQ_T2P5, BM, true>(streams, nt, nt_valid, k_tiles, a, s_arow, K, lds.loop.w[wave], lds.loop.x, frag_mask, tid, lane, l16, acc); break;
    case FITQ_T3:   wmma_kloop_specialized<FITQ_T3, BM, true>(streams, nt, nt_valid, k_tiles, a, s_arow, K, lds.loop.w[wave], lds.loop.x, frag_mask, tid, lane, l16, acc); break;
    case FITQ_T3P5: wmma_kloop_specialized<FITQ_T3P5, BM, true>(streams, nt, nt_valid, k_tiles, a, s_arow, K, lds.loop.w[wave], lds.loop.x, frag_mask, tid, lane, l16, acc); break;
    case FITQ_T4:   wmma_kloop_specialized<FITQ_T4, BM, true>(streams, nt, nt_valid, k_tiles, a, s_arow, K, lds.loop.w[wave], lds.loop.x, frag_mask, tid, lane, l16, acc); break;
    case FITQ_T5:   wmma_kloop_specialized<FITQ_T5, BM, true>(streams, nt, nt_valid, k_tiles, a, s_arow, K, lds.loop.w[wave], lds.loop.x, frag_mask, tid, lane, l16, acc); break;
    case FITQ_T6:   wmma_kloop_specialized<FITQ_T6, BM, true>(streams, nt, nt_valid, k_tiles, a, s_arow, K, lds.loop.w[wave], lds.loop.x, frag_mask, tid, lane, l16, acc); break;
    default: break;
  }
  __syncthreads();

  const float centre = fitq_centre(code_id);
  float sr[8];
#pragma unroll
  for (int ei = 0; ei < 8; ++ei) {
    const int g_col = n_blk + wave * 16 + (2 * ei + hi);
    sr[ei] = (g_col < N) ? (f16_to_f32(s_row[g_col]) * unit) : 0.0f;
  }

  const int base = lane * 4;
  const std::uint32_t sw = (out_signs && rot_out > 1 && (n_blk + base) < N) ? out_signs[(n_blk + base) >> 5] : 0u;
#pragma unroll
  for (int j = 0; j < kTm; ++j) {
    if (!(frag_mask & (1u << j))) continue;
    const int m_local = j * 16 + l16;
    const float sc = s_ascale[m_local];
    const float cs = centre * s_asum[m_local];
    const int col_base = wave * 16;
#pragma unroll
    for (int ei = 0; ei < 8; ++ei) {
      lds.ep[l16][col_base + 2 * ei + hi] = (static_cast<float>(acc[j][ei]) - cs) * (sr[ei] * sc);
    }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int erow = wave * 2 + rr;
      const int bm_row = j * 16 + erow;
      const std::int32_t id = s_id[bm_row];
      if (id >= num_valid) continue;
      float v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = lds.ep[erow][base + k];
      if (rot_out > 1) fwht128_wave(v, lane, rot_out);
      const float tw = s_tw[bm_row];
      std::uint16_t* dst = out + static_cast<std::size_t>(id) * out_stride + n_blk + base;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int g_col = n_blk + base + k;
        if (g_col < N) {
          float val = v[k];
          if (out_signs && rot_out > 1 && ((sw >> ((base + k) & 31)) & 1u)) val = -val;
          dst[k] = f32_to_bf16(val * tw);
        }
      }
    }
    if (j + 1 < kTm) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 6. High-bandwidth Non-Temporal Burst MoE Decode Kernel (T = 1..12, <= 96 pairs)
//    Wave __ballot dedup + scalar fast paths for chunk==1 and chunk==2 + 4-K-tile NT bursts!
// ---------------------------------------------------------------------------

template <int CODE, int CHUNK_SPEC>
__device__ __forceinline__ void moe_decode_burst_kloop(
    const std::uint32_t* __restrict__ row_streams, int k_tiles,
    const std::int8_t* __restrict__ a, const int* ar_list, int nchunk, int K,
    std::uint32_t (&sw_buf)[2][128], int lane, int r, int kh, int* acc) {
  constexpr int W = (CODE == FITQ_T2) ? 16 : (CODE == FITQ_T2P5) ? 20 : (CODE == FITQ_T3) ? 24
                  : (CODE == FITQ_T3P5) ? 28 : (CODE == FITQ_T4) ? 32 : (CODE == FITQ_T5) ? 40 : 48;
  constexpr int W4 = W / 4;
  constexpr int KT = (W4 <= 8) ? 4 : 2;  // 4 K-tiles for t2..t4 (<=32 uint4s = 128 u32s!), 2 for t5..t6 (<=96 u32s!)
  const U4* row_u4 = reinterpret_cast<const U4*>(row_streams);

  auto prefetch_u4 = [&](int kt, U4& reg) __attribute__((always_inline)) {
    const int k_cnt = (kt + KT <= k_tiles) ? KT : (k_tiles - kt);
    if (lane < k_cnt * W4) reg = load_nt_u4(row_u4 + static_cast<std::size_t>(kt) * W4 + lane);
  };
  auto store_lds = [&](int bidx, int kt, const U4& reg) __attribute__((always_inline)) {
    const int k_cnt = (kt + KT <= k_tiles) ? KT : (k_tiles - kt);
    if (lane < k_cnt * W4) reinterpret_cast<U4*>(sw_buf[bidx])[lane] = reg;
  };

  U4 stg;
  prefetch_u4(0, stg);
  store_lds(0, 0, stg);
  __builtin_amdgcn_wave_barrier();

  if constexpr (CHUNK_SPEC == 1) {
    const std::int8_t* a0 = a + static_cast<std::size_t>(ar_list[0]) * K;
    int a_acc0 = 0;
    for (int kt = 0; kt < k_tiles; kt += KT) {
      const int cur = (kt / KT) & 1;
      const int nxt = cur ^ 1;
      const bool has_nxt = (kt + KT < k_tiles);
      if (has_nxt) prefetch_u4(kt + KT, stg);
#pragma unroll
      for (int s = 0; s < KT; s += 2) {
        const int ki = kt + s + kh;
        if (ki < k_tiles) {
          const I4 q = decode_tile_row16<CODE>(sw_buf[cur] + (s + kh) * W, r);
          const I4 xv = *reinterpret_cast<const I4*>(a0 + ki * 16);
          a_acc0 = __builtin_amdgcn_sudot4(false, q[0], true, xv[0], a_acc0, false);
          a_acc0 = __builtin_amdgcn_sudot4(false, q[1], true, xv[1], a_acc0, false);
          a_acc0 = __builtin_amdgcn_sudot4(false, q[2], true, xv[2], a_acc0, false);
          a_acc0 = __builtin_amdgcn_sudot4(false, q[3], true, xv[3], a_acc0, false);
        }
      }
      if (has_nxt) { store_lds(nxt, kt + KT, stg); __builtin_amdgcn_wave_barrier(); }
    }
    acc[0] = a_acc0;
  } else if constexpr (CHUNK_SPEC == 2) {
    const std::int8_t* a0 = a + static_cast<std::size_t>(ar_list[0]) * K;
    const std::int8_t* a1 = a + static_cast<std::size_t>(ar_list[1]) * K;
    int a_acc0 = 0, a_acc1 = 0;
    for (int kt = 0; kt < k_tiles; kt += KT) {
      const int cur = (kt / KT) & 1;
      const int nxt = cur ^ 1;
      const bool has_nxt = (kt + KT < k_tiles);
      if (has_nxt) prefetch_u4(kt + KT, stg);
#pragma unroll
      for (int s = 0; s < KT; s += 2) {
        const int ki = kt + s + kh;
        if (ki < k_tiles) {
          const I4 q = decode_tile_row16<CODE>(sw_buf[cur] + (s + kh) * W, r);
          const I4 xv0 = *reinterpret_cast<const I4*>(a0 + ki * 16);
          a_acc0 = __builtin_amdgcn_sudot4(false, q[0], true, xv0[0], a_acc0, false);
          a_acc0 = __builtin_amdgcn_sudot4(false, q[1], true, xv0[1], a_acc0, false);
          a_acc0 = __builtin_amdgcn_sudot4(false, q[2], true, xv0[2], a_acc0, false);
          a_acc0 = __builtin_amdgcn_sudot4(false, q[3], true, xv0[3], a_acc0, false);
          const I4 xv1 = *reinterpret_cast<const I4*>(a1 + ki * 16);
          a_acc1 = __builtin_amdgcn_sudot4(false, q[0], true, xv1[0], a_acc1, false);
          a_acc1 = __builtin_amdgcn_sudot4(false, q[1], true, xv1[1], a_acc1, false);
          a_acc1 = __builtin_amdgcn_sudot4(false, q[2], true, xv1[2], a_acc1, false);
          a_acc1 = __builtin_amdgcn_sudot4(false, q[3], true, xv1[3], a_acc1, false);
        }
      }
      if (has_nxt) { store_lds(nxt, kt + KT, stg); __builtin_amdgcn_wave_barrier(); }
    }
    acc[0] = a_acc0;
    acc[1] = a_acc1;
  } else {
    int a_acc[4] = {0, 0, 0, 0};
    for (int kt = 0; kt < k_tiles; kt += KT) {
      const int cur = (kt / KT) & 1;
      const int nxt = cur ^ 1;
      const bool has_nxt = (kt + KT < k_tiles);
      if (has_nxt) prefetch_u4(kt + KT, stg);
#pragma unroll
      for (int s = 0; s < KT; s += 2) {
        const int ki = kt + s + kh;
        if (ki < k_tiles) {
          const I4 q = decode_tile_row16<CODE>(sw_buf[cur] + (s + kh) * W, r);
          for (int m = 0; m < nchunk; ++m) {
            const I4 xv = *reinterpret_cast<const I4*>(a + static_cast<std::size_t>(ar_list[m]) * K + ki * 16);
            a_acc[m] = __builtin_amdgcn_sudot4(false, q[0], true, xv[0], a_acc[m], false);
            a_acc[m] = __builtin_amdgcn_sudot4(false, q[1], true, xv[1], a_acc[m], false);
            a_acc[m] = __builtin_amdgcn_sudot4(false, q[2], true, xv[2], a_acc[m], false);
            a_acc[m] = __builtin_amdgcn_sudot4(false, q[3], true, xv[3], a_acc[m], false);
          }
        }
      }
      if (has_nxt) { store_lds(nxt, kt + KT, stg); __builtin_amdgcn_wave_barrier(); }
    }
    for (int m = 0; m < nchunk; ++m) acc[m] = a_acc[m];
  }
}

template <int CHUNK_SPEC>
__device__ __forceinline__ void dispatch_moe_decode_code(
    int code_id, const std::uint32_t* __restrict__ row_streams, int k_tiles,
    const std::int8_t* __restrict__ a, const int* ar_list, int nchunk, int K,
    std::uint32_t (&sw_buf)[2][128], int lane, int r, int kh, int* acc) {
  switch (code_id) {
    case FITQ_T2:   moe_decode_burst_kloop<FITQ_T2, CHUNK_SPEC>(row_streams, k_tiles, a, ar_list, nchunk, K, sw_buf, lane, r, kh, acc); break;
    case FITQ_T2P5: moe_decode_burst_kloop<FITQ_T2P5, CHUNK_SPEC>(row_streams, k_tiles, a, ar_list, nchunk, K, sw_buf, lane, r, kh, acc); break;
    case FITQ_T3:   moe_decode_burst_kloop<FITQ_T3, CHUNK_SPEC>(row_streams, k_tiles, a, ar_list, nchunk, K, sw_buf, lane, r, kh, acc); break;
    case FITQ_T3P5: moe_decode_burst_kloop<FITQ_T3P5, CHUNK_SPEC>(row_streams, k_tiles, a, ar_list, nchunk, K, sw_buf, lane, r, kh, acc); break;
    case FITQ_T4:   moe_decode_burst_kloop<FITQ_T4, CHUNK_SPEC>(row_streams, k_tiles, a, ar_list, nchunk, K, sw_buf, lane, r, kh, acc); break;
    case FITQ_T5:   moe_decode_burst_kloop<FITQ_T5, CHUNK_SPEC>(row_streams, k_tiles, a, ar_list, nchunk, K, sw_buf, lane, r, kh, acc); break;
    case FITQ_T6:   moe_decode_burst_kloop<FITQ_T6, CHUNK_SPEC>(row_streams, k_tiles, a, ar_list, nchunk, K, sw_buf, lane, r, kh, acc); break;
    default: break;
  }
}

__global__ __launch_bounds__(256) void fitq_moe_decode_dedup_v3_kernel(
    const std::int8_t* __restrict__ a, const float* __restrict__ a_scale, const std::int32_t* __restrict__ a_sum,
    const std::int32_t* __restrict__ topk_ids, int num_pairs, int a_div,
    const std::uint32_t* __restrict__ streams_base,
    const std::int64_t* __restrict__ expert_stream_off,
    const std::int32_t* __restrict__ expert_codes,
    const std::uint16_t* __restrict__ s_row_base,
    const std::uint32_t* __restrict__ out_signs_base,
    const float* __restrict__ expert_units,
    const float* __restrict__ topk_w,
    int rot_out,
    std::uint16_t* __restrict__ out, std::int64_t out_stride,
    int N, int K) {
  const int p0 = blockIdx.y;
  if (p0 >= num_pairs) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  // Ultra-fast wave __ballot deduplication (supports up to 96 pairs with ZERO global scans!)
  int e0 = (lane < num_pairs) ? topk_ids[lane] : -2;
  int e1 = (num_pairs > 32 && lane + 32 < num_pairs) ? topk_ids[lane + 32] : -2;
  int e2 = (num_pairs > 64 && lane + 64 < num_pairs) ? topk_ids[lane + 64] : -2;
  const int e = (p0 < 32) ? __shfl(e0, p0, 32) : ((p0 < 64) ? __shfl(e1, p0 - 32, 32) : __shfl(e2, p0 - 64, 32));
  if (e < 0) return;

  std::uint64_t mask01 = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (num_pairs > 32) mask01 |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  std::uint32_t mask2 = (num_pairs > 64) ? static_cast<std::uint32_t>(__ballot(e2 == e)) : 0u;

  const bool earlier = (p0 < 64) ? ((mask01 & ((1ull << p0) - 1ull)) != 0ull)
                                 : (mask01 != 0ull || (mask2 & ((1u << (p0 - 64)) - 1u)) != 0u);
  if (earlier) return;

  const int code_id = expert_codes[e];
  const int W = fitq_tile_words(code_id);
  const int r = lane & 15;
  const int kh = lane >> 4;
  const int n_blk = blockIdx.x * 128;
  const int tile_row = blockIdx.x * 8 + wave;
  const int g_row = tile_row * 16 + r;
  const int k_tiles = K >> 4;

  const std::uint32_t* streams = streams_base + expert_stream_off[e];
  const std::uint16_t* s_row = s_row_base + static_cast<std::size_t>(e) * N;
  const std::uint32_t* out_signs = out_signs_base ? (out_signs_base + static_cast<std::size_t>(e) * ((N + 31) >> 5)) : nullptr;
  const float unit = expert_units[e];
  const float centre = fitq_centre(code_id);
  const float sr = (g_row < N) ? (f16_to_f32(s_row[g_row]) * unit) : 0.0f;

  // Compact LDS: 8 waves x 2 bufs x 128 u32 = 8 KiB + 4x128 float = 2 KiB -> 10 KiB total!
  __shared__ __attribute__((aligned(16))) std::uint32_t s_w[8][2][128];
  __shared__ float s_out[4][128];

  const std::uint32_t* row_streams = (g_row < N) ? (streams + static_cast<std::size_t>(tile_row) * k_tiles * W) : nullptr;
  const int base = lane * 4;
  const std::uint32_t sw = (out_signs && rot_out > 1 && (n_blk + base) < N) ? out_signs[(n_blk + base) >> 5] : 0u;

  while (mask01 || mask2) {
    int p_list[4];
    int ar_list[4];
    int nchunk = 0;
    while (mask01 && nchunk < 4) {
      const int p = __ffsll(static_cast<long long>(mask01)) - 1;
      p_list[nchunk] = p;
      ar_list[nchunk] = p / a_div;
      ++nchunk;
      mask01 &= mask01 - 1ull;
    }
    while (mask2 && nchunk < 4) {
      const int p = 64 + (__ffs(static_cast<int>(mask2)) - 1);
      p_list[nchunk] = p;
      ar_list[nchunk] = p / a_div;
      ++nchunk;
      mask2 &= mask2 - 1u;
    }

    int acc[4] = {0, 0, 0, 0};
    if (g_row < N && k_tiles > 0) {
      if (nchunk == 1) {
        dispatch_moe_decode_code<1>(code_id, row_streams, k_tiles, a, ar_list, 1, K, s_w[wave], lane, r, kh, acc);
      } else if (nchunk == 2) {
        dispatch_moe_decode_code<2>(code_id, row_streams, k_tiles, a, ar_list, 2, K, s_w[wave], lane, r, kh, acc);
      } else {
        dispatch_moe_decode_code<4>(code_id, row_streams, k_tiles, a, ar_list, nchunk, K, s_w[wave], lane, r, kh, acc);
      }
    }

    for (int m = 0; m < nchunk; ++m) {
      const int other = __shfl_xor(acc[m], 16, 32);
      if (kh == 0) {
        const int ar = ar_list[m];
        const float val = (static_cast<float>(acc[m] + other) - centre * static_cast<float>(a_sum[ar])) * (sr * a_scale[ar]);
        s_out[m][wave * 16 + r] = (g_row < N) ? val : 0.0f;
      }
    }
    __syncthreads();

    if (wave < nchunk) {
      const int m = wave;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = s_out[m][base + i];
      if (rot_out > 1) fwht128_wave(v, lane, rot_out);
      const int p = p_list[m];
      const float tw = topk_w ? topk_w[p] : 1.0f;
      std::uint16_t* dst = out + static_cast<std::size_t>(p) * out_stride + n_blk + base;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = n_blk + base + i;
        if (col < N) {
          float val = v[i];
          if (out_signs && rot_out > 1 && ((sw >> ((base + i) & 31)) & 1u)) val = -val;
          dst[i] = f32_to_bf16(val * tw);
        }
      }
    }
    if (mask01 || mask2) __syncthreads();
  }
}

void check_hip(const char* name) {
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("strix_kernels::") + name + ": " + hipGetErrorString(err));
  }
}

template <int CODE>
void launch_dense_a8(const FitqLinear& p, hipStream_t s) {
  const int M = p.M, N = p.N, K = p.K;
  const int n_blks64 = (N + 63) / 64;
  const int n_blks128 = (N + 127) / 128;
  if (M == 1) {
    hipLaunchKernelGGL((fitq_gemv1_a8_kernel<CODE>), dim3(n_blks64), dim3(256), 0, s,
                       p.a, p.a_scale, p.a_sum, p.streams, p.s_row, p.out_signs, p.bias,
                       p.unit, p.rot_out, p.out, p.out_stride, N, K);
    if (p.rot_out > 64) {
      hipLaunchKernelGGL(fitq_unrot_out_bf16_kernel, dim3((N + 1023) / 1024, 1), dim3(256), 0, s,
                         p.out, p.out_stride, p.out_signs, p.bias, 1, N, p.rot_out);
    }
  } else if (M <= 16) {
    hipLaunchKernelGGL((fitq_wmma_smallm_a8_kernel<CODE>), dim3(n_blks64), dim3(256), 0, s,
                       p.a, p.a_scale, p.a_sum, p.streams, p.s_row, p.out_signs, p.bias,
                       p.unit, p.rot_out, p.out, p.out_stride, M, N, K);
    if (p.rot_out > 64) {
      hipLaunchKernelGGL(fitq_unrot_out_bf16_kernel, dim3((N + 1023) / 1024, M), dim3(256), 0, s,
                         p.out, p.out_stride, p.out_signs, p.bias, M, N, p.rot_out);
    }
  } else if (M <= 32) {
    hipLaunchKernelGGL((fitq_wmma_a8_v3_kernel<CODE, 32, false>),
                       dim3(n_blks128, (M + 31) / 32), dim3(256), 0, s,
                       p.a, p.a_scale, p.a_sum, p.streams, nullptr, p.s_row, p.out_signs,
                       nullptr, p.unit, p.bias, nullptr, nullptr, nullptr, 0, 1, nullptr,
                       p.rot_out, p.out, p.out_stride, M, N, K);
  } else if (M <= 64) {
    hipLaunchKernelGGL((fitq_wmma_a8_v3_kernel<CODE, 64, false>),
                       dim3(n_blks128, (M + 63) / 64), dim3(256), 0, s,
                       p.a, p.a_scale, p.a_sum, p.streams, nullptr, p.s_row, p.out_signs,
                       nullptr, p.unit, p.bias, nullptr, nullptr, nullptr, 0, 1, nullptr,
                       p.rot_out, p.out, p.out_stride, M, N, K);
  } else {
    hipLaunchKernelGGL((fitq_wmma_a8_v3_kernel<CODE, 128, false>),
                       dim3(n_blks128, (M + 127) / 128), dim3(256), 0, s,
                       p.a, p.a_scale, p.a_sum, p.streams, nullptr, p.s_row, p.out_signs,
                       nullptr, p.unit, p.bias, nullptr, nullptr, nullptr, 0, 1, nullptr,
                       p.rot_out, p.out, p.out_stride, M, N, K);
  }
}

template <int CODE>
void launch_moe_wmma_homog(const FitqMoeWmma& p, hipStream_t s) {
  const int n_blks = (p.N + 127) / 128;
  if (p.bm == 128) {
    hipLaunchKernelGGL((fitq_wmma_a8_v3_kernel<CODE, 128, true>),
                       dim3(n_blks, p.em_blocks), dim3(256), 0, s,
                       p.a, p.a_scale, p.a_sum, p.streams_base, p.expert_stream_off,
                       p.s_row_base, p.out_signs_base, p.expert_units, 0.0f, nullptr,
                       p.sorted_ids, p.expert_ids, p.ntp, p.num_valid, p.a_div, p.topk_w,
                       p.rot_out, p.out, p.out_stride, 0, p.N, p.K);
  } else if (p.bm == 32) {
    hipLaunchKernelGGL((fitq_wmma_a8_v3_kernel<CODE, 32, true>),
                       dim3(n_blks, p.em_blocks), dim3(256), 0, s,
                       p.a, p.a_scale, p.a_sum, p.streams_base, p.expert_stream_off,
                       p.s_row_base, p.out_signs_base, p.expert_units, 0.0f, nullptr,
                       p.sorted_ids, p.expert_ids, p.ntp, p.num_valid, p.a_div, p.topk_w,
                       p.rot_out, p.out, p.out_stride, 0, p.N, p.K);
  } else {
    hipLaunchKernelGGL((fitq_wmma_a8_v3_kernel<CODE, 64, true>),
                       dim3(n_blks, p.em_blocks), dim3(256), 0, s,
                       p.a, p.a_scale, p.a_sum, p.streams_base, p.expert_stream_off,
                       p.s_row_base, p.out_signs_base, p.expert_units, 0.0f, nullptr,
                       p.sorted_ids, p.expert_ids, p.ntp, p.num_valid, p.a_div, p.topk_w,
                       p.rot_out, p.out, p.out_stride, 0, p.N, p.K);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host entry points
// ---------------------------------------------------------------------------

void fitq_decode_rings(const std::uint32_t* streams, int n_rings, int nvals, int nw, int code_id,
                       std::uint8_t* out, hipStream_t s) {
  if (n_rings <= 0 || nvals <= 0) return;
  if (nvals % 32 != 0 || nvals > 1024)
    throw std::invalid_argument("strix_kernels::fitq_decode_rings: nvals must be a multiple of 32 in 32..1024");
  if (code_id < FITQ_T2 || code_id > FITQ_T6)
    throw std::invalid_argument("strix_kernels::fitq_decode_rings: invalid code_id");
  hipLaunchKernelGGL(fitq_decode_rings_kernel, dim3(n_rings), dim3(nvals >> 2), 0, s,
                     streams, n_rings, nvals, nw, code_id, out);
  check_hip("fitq_decode_rings");
}

void fitq_decode_tiles(const std::uint32_t* streams, int n_tiles, int code_id,
                       std::uint8_t* out, hipStream_t s) {
  if (n_tiles <= 0) return;
  const int blocks = (n_tiles + 1) / 2;
  switch (code_id) {
    case FITQ_T2:   hipLaunchKernelGGL((fitq_decode_tiles_kernel<FITQ_T2>), dim3(blocks), dim3(32), 0, s, streams, n_tiles, out); break;
    case FITQ_T2P5: hipLaunchKernelGGL((fitq_decode_tiles_kernel<FITQ_T2P5>), dim3(blocks), dim3(32), 0, s, streams, n_tiles, out); break;
    case FITQ_T3:   hipLaunchKernelGGL((fitq_decode_tiles_kernel<FITQ_T3>), dim3(blocks), dim3(32), 0, s, streams, n_tiles, out); break;
    case FITQ_T3P5: hipLaunchKernelGGL((fitq_decode_tiles_kernel<FITQ_T3P5>), dim3(blocks), dim3(32), 0, s, streams, n_tiles, out); break;
    case FITQ_T4:   hipLaunchKernelGGL((fitq_decode_tiles_kernel<FITQ_T4>), dim3(blocks), dim3(32), 0, s, streams, n_tiles, out); break;
    case FITQ_T5:   hipLaunchKernelGGL((fitq_decode_tiles_kernel<FITQ_T5>), dim3(blocks), dim3(32), 0, s, streams, n_tiles, out); break;
    case FITQ_T6:   hipLaunchKernelGGL((fitq_decode_tiles_kernel<FITQ_T6>), dim3(blocks), dim3(32), 0, s, streams, n_tiles, out); break;
    default: throw std::invalid_argument("strix_kernels::fitq_decode_tiles: invalid code_id");
  }
  check_hip("fitq_decode_tiles");
}

void fitq_rot_quant_a8(const std::uint16_t* x, std::int64_t x_stride,
                       const std::uint32_t* sign_in, std::int64_t sign_stride,
                       const std::int32_t* row_expert_ids, int row_div,
                       std::int8_t* a_out, float* a_scale, std::int32_t* a_sum,
                       int M, int K, int rot_in, hipStream_t s) {
  if (M <= 0 || K <= 0) return;
  if (rot_in < 1 || rot_in > 4096 || (rot_in & (rot_in - 1)) != 0 || K % rot_in != 0)
    throw std::invalid_argument("strix_kernels::fitq_rot_quant_a8: rot_in must be pow2 in 1..4096 dividing K");
  const std::size_t shmem = static_cast<std::size_t>(K <= 8192 ? K : (rot_in >= 128 ? rot_in : 1024)) * sizeof(float);
  hipLaunchKernelGGL(fitq_rot_quant_a8_kernel, dim3(M), dim3(256), shmem, s,
                     x, x_stride, sign_in, sign_stride, row_expert_ids, row_div,
                     a_out, a_scale, a_sum, M, K, rot_in);
  check_hip("fitq_rot_quant_a8");
}

void fitq_unrot_out_bf16(std::uint16_t* y, std::int64_t y_stride,
                         const std::uint32_t* out_signs, const std::uint16_t* bias,
                         int M, int N, int rot_out, hipStream_t s) {
  if (M <= 0 || N <= 0) return;
  if (rot_out < 1 || rot_out > 128 || (rot_out & (rot_out - 1)) != 0 || N % rot_out != 0)
    throw std::invalid_argument("strix_kernels::fitq_unrot_out_bf16: rot_out must be pow2 in 1..128 dividing N");
  hipLaunchKernelGGL(fitq_unrot_out_bf16_kernel, dim3((N + 1023) / 1024, M), dim3(256), 0, s,
                     y, y_stride, out_signs, bias, M, N, rot_out);
  check_hip("fitq_unrot_out_bf16");
}

void fitq_linear_a8(const FitqLinear& p, hipStream_t s) {
  if (p.M <= 0 || p.N <= 0 || p.K <= 0) return;
  if (p.N % 16 != 0 || p.K % 16 != 0)
    throw std::invalid_argument("strix_kernels::fitq_linear_a8: N and K must be multiples of 16");
  if (p.rot_out < 1 || p.rot_out > 128 || (p.rot_out & (p.rot_out - 1)) != 0)
    throw std::invalid_argument("strix_kernels::fitq_linear_a8: rot_out must be pow2 in 1..128");
  switch (p.code_id) {
    case FITQ_T2:   launch_dense_a8<FITQ_T2>(p, s); break;
    case FITQ_T2P5: launch_dense_a8<FITQ_T2P5>(p, s); break;
    case FITQ_T3:   launch_dense_a8<FITQ_T3>(p, s); break;
    case FITQ_T3P5: launch_dense_a8<FITQ_T3P5>(p, s); break;
    case FITQ_T4:   launch_dense_a8<FITQ_T4>(p, s); break;
    case FITQ_T5:   launch_dense_a8<FITQ_T5>(p, s); break;
    case FITQ_T6:   launch_dense_a8<FITQ_T6>(p, s); break;
    default: throw std::invalid_argument("strix_kernels::fitq_linear_a8: invalid code_id");
  }
  check_hip("fitq_linear_a8");
}

void fitq_moe_wmma_a8(const FitqMoeWmma& p, hipStream_t s) {
  if (p.em_blocks <= 0 || p.num_valid <= 0 || p.N <= 0 || p.K <= 0) return;
  if (p.N % 16 != 0 || p.K % 16 != 0)
    throw std::invalid_argument("strix_kernels::fitq_moe_wmma_a8: N and K must be multiples of 16");
  if (p.homog_code >= FITQ_T2 && p.homog_code <= FITQ_T6) {
    switch (p.homog_code) {
      case FITQ_T2:   launch_moe_wmma_homog<FITQ_T2>(p, s); break;
      case FITQ_T2P5: launch_moe_wmma_homog<FITQ_T2P5>(p, s); break;
      case FITQ_T3:   launch_moe_wmma_homog<FITQ_T3>(p, s); break;
      case FITQ_T3P5: launch_moe_wmma_homog<FITQ_T3P5>(p, s); break;
      case FITQ_T4:   launch_moe_wmma_homog<FITQ_T4>(p, s); break;
      case FITQ_T5:   launch_moe_wmma_homog<FITQ_T5>(p, s); break;
      case FITQ_T6:   launch_moe_wmma_homog<FITQ_T6>(p, s); break;
      default: break;
    }
  } else {
    const int n_blks = (p.N + 127) / 128;
    if (p.bm == 128) {
      hipLaunchKernelGGL((fitq_moe_wmma_mixed_v3_kernel<128>),
                         dim3(n_blks, p.em_blocks), dim3(256), 0, s,
                         p.a, p.a_scale, p.a_sum, p.streams_base, p.expert_stream_off,
                         p.expert_codes, p.s_row_base, p.out_signs_base, p.expert_units,
                         p.sorted_ids, p.expert_ids, p.ntp, p.num_valid, p.a_div, p.topk_w,
                         p.rot_out, p.out, p.out_stride, p.N, p.K);
    } else if (p.bm == 32) {
      hipLaunchKernelGGL((fitq_moe_wmma_mixed_v3_kernel<32>),
                         dim3(n_blks, p.em_blocks), dim3(256), 0, s,
                         p.a, p.a_scale, p.a_sum, p.streams_base, p.expert_stream_off,
                         p.expert_codes, p.s_row_base, p.out_signs_base, p.expert_units,
                         p.sorted_ids, p.expert_ids, p.ntp, p.num_valid, p.a_div, p.topk_w,
                         p.rot_out, p.out, p.out_stride, p.N, p.K);
    } else {
      hipLaunchKernelGGL((fitq_moe_wmma_mixed_v3_kernel<64>),
                         dim3(n_blks, p.em_blocks), dim3(256), 0, s,
                         p.a, p.a_scale, p.a_sum, p.streams_base, p.expert_stream_off,
                         p.expert_codes, p.s_row_base, p.out_signs_base, p.expert_units,
                         p.sorted_ids, p.expert_ids, p.ntp, p.num_valid, p.a_div, p.topk_w,
                         p.rot_out, p.out, p.out_stride, p.N, p.K);
    }
  }
  check_hip("fitq_moe_wmma_a8");
}

void fitq_moe_decode_a8(const FitqMoeDecode& p, hipStream_t s) {
  if (p.num_pairs <= 0 || p.N <= 0 || p.K <= 0) return;
  if (p.N % 16 != 0 || p.K % 16 != 0)
    throw std::invalid_argument("strix_kernels::fitq_moe_decode_a8: N and K must be multiples of 16");
  if (p.num_pairs > 96)
    throw std::invalid_argument("strix_kernels::fitq_moe_decode_a8: num_pairs > 96 should use fitq_moe_wmma_a8");
  const int n_blks = (p.N + 127) / 128;
  hipLaunchKernelGGL(fitq_moe_decode_dedup_v3_kernel,
                     dim3(n_blks, p.num_pairs), dim3(256), 0, s,
                     p.a, p.a_scale, p.a_sum, p.topk_ids, p.num_pairs, p.a_div,
                     p.streams_base, p.expert_stream_off, p.expert_codes,
                     p.s_row_base, p.out_signs_base, p.expert_units, p.topk_w,
                     p.rot_out, p.out, p.out_stride, p.N, p.K);
  check_hip("fitq_moe_decode_a8");
}

}  // namespace strix_kernels
