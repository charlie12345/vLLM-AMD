// SPDX-License-Identifier: Apache-2.0
// Grouped MoE GEMM for prefill on gfx1151: WMMA (v_wmma_f32_16x16x16_{f16,bf16}) with the expert
// weights dequantised in registers on their way into LDS. 16-bit activations throughout.
//
// Weight formats (BFMT), all in the layouts vLLM already keeps for its Triton fused-MoE, so the
// same tensors serve decode (strix GEMV kernels), this kernel, and any fallback:
//   0  int4 "NK4": uint8 [E][N][K/2] (low nibble = even k), scales 16-bit [E][N][K/G], zero points
//      zmode 0 (none, 8) / 1 (uint8 [E][N/2][K/G] nibble-packed along N)       AWQ / GPTQ
//   1  fp8 e4m3fn [E][N][K], f32 block scales [E][ceil(N/bn)][ceil(K/bk)]        DeepSeek/Qwen FP8
//   2  int8 [E][N][K], f32 per-channel scales [E][N]
//   5  MXFP4: uint8 [E][N][K/2] E2M1 codes (low nibble = even k), uint8 E8M0 scales [E][N][K/32] (G = 32)
//      DeepSeek-V4.1 routed experts; E2M1 widens exactly to bf16/f16, the scale joins the group fold
//
// Token routing comes from vLLM's moe_align_block_size with BLOCK_SIZE_M = 64: sorted_ids holds
// (token * top_k + slot) per row, padded per expert to a multiple of 64 with ids >= num_valid,
// and expert_ids[m-block] says which expert the block belongs to (-1: not on this rank).
//   gate_up: A = hidden states [T][K], A row = id / top_k, C row = id     (C = [T*top_k][N])
//   down:    A = activations  [T*top_k][K], A row = id,  C row = id, times topk_w[id]
//
// The WMMA fragment layout (lane -> row/col/k) is radiance's measured gfx1151 layout, imported in
// third_party/radiance/halo_wmma.h.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "kernels.hpp"
#include "third_party/radiance/halo_wmma.h"

namespace strix_kernels {
namespace {

// Tile configurations (all 256 threads = 8 waves, WM x WN waves, each wave FM x FN fragments).
template <int BM_, int BN_, int BK_, int WM_, int PD_ = 4>
struct Tile {
  static constexpr int BM = BM_, BN = BN_, BK = BK_, WM = WM_, WN = 8 / WM_, PD = PD_;
  static constexpr int FM = BM / WM / 16, FN = BN / WN / 16;
  static constexpr int LDS = BK + 8;  // 16-bit elements per LDS row, padded against bank conflicts
  static_assert(FM >= 1 && FN >= 1 && BK % 32 == 0, "bad tile");
};
using T0 = Tile<64, 128, 32, 2>;
using T1 = Tile<64, 128, 64, 2>;
using T2 = Tile<128, 128, 32, 4>;
using T3 = Tile<128, 128, 32, 2>;  // 64x32 wave tiles (128x128x64 needs 74 KB of LDS: over the 64 KB limit)
using T4 = Tile<128, 64, 64, 4>;
using T5 = Tile<32, 128, 64, 1>;  // small batches: few tokens per expert, less padding work
using T6 = Tile<128, 128, 32, 2, 2>;  // prefetch-depth experiments
using T7 = Tile<128, 128, 32, 2, 6>;
using T8 = Tile<128, 256, 32, 4, 4>;  // wider N tile: each A tile reused by 256 columns
constexpr int kThreads = 256;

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

typedef _Float16 h2 __attribute__((ext_vector_type(2)));

struct Args {
  const std::uint16_t* A;
  std::int64_t a_stride;
  const std::int32_t* sorted_ids;
  const std::int32_t* expert_ids;
  const std::int32_t* ntp;
  int num_valid, a_div;
  const std::uint8_t* W;
  const void* scales;
  const std::uint8_t* zeros;
  int zmode, G, bn, bk;
  const float* topk_w;
  std::uint16_t* C;
  std::int64_t c_stride;
  int N, K;
  const std::uint8_t* W_hi;  // bfmt 3/4 (NK3): high bit plane; W is the low 2-bit plane
  const void* bias;          // bfmt 4: per-group float bias [E][N][K/G] (w = s*q + b)
  std::int64_t w_stride;     // bfmt 8 (raw 16-bit bf16/f16): row stride in elements (0 = K)
};

// E2M1 code (sign + 3 magnitude bits) -> exact 16-bit float bits.
template <bool BF>
__device__ inline std::uint32_t e2m1_16(std::uint32_t c) {
  const std::uint32_t m = c & 7u;
  if constexpr (BF) {
    const std::uint32_t b = m >= 2u ? ((((m >> 1) + 126u) << 7) | ((m & 1u) << 6)) : (m ? 0x3F00u : 0u);
    return b | ((c & 8u) << 12);
  } else {
    const std::uint32_t b = m >= 2u ? ((((m >> 1) + 14u) << 10) | ((m & 1u) << 9)) : (m ? 0x3800u : 0u);
    return b | ((c & 8u) << 12);
  }
}

// Widen one 16-byte chunk of weights into exact 16-bit values (see the format notes at the top):
// int4 -> 16 dwords (32 values), 8-bit -> 8 dwords (16 values).
template <int BFMT, bool BF>
__device__ inline void widen(const uint4 rb, int z, std::uint32_t* v) {
  const std::uint32_t w[4] = {rb.x, rb.y, rb.z, rb.w};
  if constexpr (BFMT == 6) {
    // NVFP4: 32 E2M1 nibbles = two 16-weight halves (w[0..1] scaled by FP8 s0 = z&0xFF, w[2..3] by s1 = z>>8).
    // Build bf16 magnitude LUTs via float multiply + round-to-bf16, then unpack with 4x v_perm_b32 like MXFP4.
    constexpr float kE2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const std::uint16_t h0 = static_cast<std::uint16_t>(((z & 0x80u) << 8) | ((z & 0x7Fu) << 7));
    const std::uint16_t h1 = static_cast<std::uint16_t>((((z >> 8) & 0x80u) << 8) | (((z >> 8) & 0x7Fu) << 7));
    const float sc[2] = {
        static_cast<float>(__builtin_bit_cast(_Float16, h0)) * 256.f,
        static_cast<float>(__builtin_bit_cast(_Float16, h1)) * 256.f,
    };
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      std::uint32_t lut_l0 = 0, lut_l1 = 0, lut_h0 = 0, lut_h1 = 0;
#pragma unroll
      for (int m = 1; m < 8; ++m) {
        const std::uint32_t sv = to16<true>(kE2M1[m] * sc[half]);
        if (m < 4) {
          lut_l0 |= (sv & 0xFFu) << (8 * m);
          lut_h0 |= (sv >> 8) << (8 * m);
        } else {
          lut_l1 |= (sv & 0xFFu) << (8 * (m - 4));
          lut_h1 |= (sv >> 8) << (8 * (m - 4));
        }
      }
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int i = half * 2 + q;
        const std::uint32_t x = w[i];
        const std::uint32_t se = x & 0x07070707u, so = (x >> 4) & 0x07070707u;
        const std::uint32_t le = __builtin_amdgcn_perm(lut_l1, lut_l0, se);
        const std::uint32_t he = __builtin_amdgcn_perm(lut_h1, lut_h0, se) ^ ((x & 0x08080808u) << 4);
        const std::uint32_t lo = __builtin_amdgcn_perm(lut_l1, lut_l0, so);
        const std::uint32_t ho = __builtin_amdgcn_perm(lut_h1, lut_h0, so) ^ (x & 0x80808080u);
        const std::uint32_t e01 = __builtin_amdgcn_perm(he, le, 0x05010400u), e23 = __builtin_amdgcn_perm(he, le, 0x07030602u);
        const std::uint32_t o01 = __builtin_amdgcn_perm(ho, lo, 0x05010400u), o23 = __builtin_amdgcn_perm(ho, lo, 0x07030602u);
        v[i * 4 + 0] = __builtin_amdgcn_perm(o01, e01, 0x05040100u);
        v[i * 4 + 1] = __builtin_amdgcn_perm(o01, e01, 0x07060302u);
        v[i * 4 + 2] = __builtin_amdgcn_perm(o23, e23, 0x05040100u);
        v[i * 4 + 3] = __builtin_amdgcn_perm(o23, e23, 0x07060302u);
      }
    }
  } else if constexpr (BFMT == 5) {
    // z = this 32-value chunk's E8M0 exponent. Scaled bf16 magnitudes |E2M1| * 2^(z-127) (an exponent add,
    // exact) go into an 8-entry byte table (low bytes, high bytes); v_perm_b32 then looks up four codes at
    // once, signs are ORed into the high bytes, and the bytes are interleaved into bf16 pairs.
    const std::uint32_t adj = static_cast<std::uint32_t>(z - 127) << 7;
    constexpr std::uint32_t kMag[8] = {0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u};
    std::uint32_t lut_l0 = 0, lut_l1 = 0, lut_h0 = 0, lut_h1 = 0;
#pragma unroll
    for (int m = 1; m < 8; ++m) {
      const std::uint32_t sv = (kMag[m] + adj) & 0xFFFFu;
      if (m < 4) {
        lut_l0 |= (sv & 0xFFu) << (8 * m);
        lut_h0 |= (sv >> 8) << (8 * m);
      } else {
        lut_l1 |= (sv & 0xFFu) << (8 * (m - 4));
        lut_h1 |= (sv >> 8) << (8 * (m - 4));
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t x = w[i];
      const std::uint32_t se = x & 0x07070707u, so = (x >> 4) & 0x07070707u;
      const std::uint32_t le = __builtin_amdgcn_perm(lut_l1, lut_l0, se);
      const std::uint32_t he = __builtin_amdgcn_perm(lut_h1, lut_h0, se) | ((x & 0x08080808u) << 4);
      const std::uint32_t lo = __builtin_amdgcn_perm(lut_l1, lut_l0, so);
      const std::uint32_t ho = __builtin_amdgcn_perm(lut_h1, lut_h0, so) | (x & 0x80808080u);
      const std::uint32_t e01 = __builtin_amdgcn_perm(he, le, 0x05010400u), e23 = __builtin_amdgcn_perm(he, le, 0x07030602u);
      const std::uint32_t o01 = __builtin_amdgcn_perm(ho, lo, 0x05010400u), o23 = __builtin_amdgcn_perm(ho, lo, 0x07030602u);
      v[i * 4 + 0] = __builtin_amdgcn_perm(o01, e01, 0x05040100u);
      v[i * 4 + 1] = __builtin_amdgcn_perm(o01, e01, 0x07060302u);
      v[i * 4 + 2] = __builtin_amdgcn_perm(o23, e23, 0x05040100u);
      v[i * 4 + 3] = __builtin_amdgcn_perm(o23, e23, 0x07060302u);
    }
  } else if constexpr (BFMT == 3) {
    // NK3 32-weight chunk: w[0], w[1] = low 2-bit plane (16 weights each), w[2] = high bit plane
    const std::uint32_t magic = BF ? 0x43004300u : 0x64006400u;
    const std::uint32_t zb = 0x6400u + static_cast<std::uint32_t>(z);
    const std::uint32_t zz = zb | (zb << 16);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const std::uint32_t l = w[c], h = w[2] >> (8 * c);
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const std::uint32_t q = ((l >> (2 * p)) & 0x00030003u) | (((h >> p) & 0x00010001u) << 2);
        if constexpr (BF) {
          const float lo = static_cast<float>(static_cast<int>(q & 0x7u) - z);
          const float hi = static_cast<float>(static_cast<int>((q >> 16) & 0x7u) - z);
          v[c * 8 + p] = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
        } else {
          v[c * 8 + p] = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(h2, q | magic) - __builtin_bit_cast(h2, zz));
        }
      }
    }
  } else if constexpr (BFMT == 0) {
    const std::uint32_t magic = BF ? 0x43004300u : 0x64006400u;
    const std::uint32_t zb = 0x6400u + static_cast<std::uint32_t>(z);
    const std::uint32_t zz = zb | (zb << 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t x = w[i];
      std::uint32_t p[4];
      p[0] = ((x & 0x0000000Fu) | ((x & 0x000000F0u) << 12)) | magic;
      p[1] = (((x >> 8) & 0x0000000Fu) | ((x & 0x0000F000u) << 4)) | magic;
      p[2] = (((x >> 16) & 0x0000000Fu) | ((x >> 4) & 0x000F0000u)) | magic;
      p[3] = (((x >> 24) & 0x0000000Fu) | ((x >> 12) & 0x000F0000u)) | magic;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if constexpr (BF) {
          // exact bf16 of (q - z): small integers, converted through f32 (no row-sum WMMA needed)
          const float lo = static_cast<float>(static_cast<int>(p[j] & 0xFu) - z);
          const float hi = static_cast<float>(static_cast<int>((p[j] >> 16) & 0xFu) - z);
          v[i * 4 + j] = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
        } else {
          v[i * 4 + j] = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(h2, p[j]) - __builtin_bit_cast(h2, zz));
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t x = w[i];
      std::uint32_t p01, p23;
      if constexpr (BFMT == 1) {
        if constexpr (BF) {
          const std::uint32_t t01 = ((x & 0x7Fu) << 4) | ((x & 0x7F00u) << 12);
          const std::uint32_t t23 = ((x >> 12) & 0x07F0u) | ((x & 0x7F000000u) >> 4);
          const std::uint32_t f01 = (t01 + 0x07F007F0u) & 0x08000800u;
          const std::uint32_t f23 = (t23 + 0x07F007F0u) & 0x08000800u;
          p01 = t01 | f01 | (f01 << 1) | (f01 << 2) | ((x & 0x80u) << 8) | ((x & 0x8000u) << 16);
          p23 = t23 | f23 | (f23 << 1) | (f23 << 2) | ((x >> 8) & 0x8000u) | (x & 0x80000000u);
        } else {
          p01 = ((x & 0x80u) << 8) | ((x & 0x7Fu) << 7) | ((x & 0x8000u) << 16) | ((x & 0x7F00u) << 15);
          p23 = ((x >> 8) & 0x8000u) | ((x >> 9) & 0x3F80u) | (x & 0x80000000u) | ((x & 0x7F000000u) >> 1);
        }
      } else {
        if constexpr (BF) {
          auto cv = [](std::uint32_t byte) {
            return __float_as_uint(static_cast<float>(static_cast<std::int8_t>(byte))) >> 16;  // exact, |q| <= 128
          };
          p01 = cv(x & 0xFF) | (cv((x >> 8) & 0xFF) << 16);
          p23 = cv((x >> 16) & 0xFF) | (cv(x >> 24) << 16);
        } else {
          const std::uint32_t u = x ^ 0x80808080u;
          const std::uint32_t lo = (u & 0xFFu) | ((u & 0xFF00u) << 8) | 0x64006400u;
          const std::uint32_t hi = ((u >> 16) & 0xFFu) | ((u >> 8) & 0x00FF0000u) | 0x64006400u;
          const std::uint32_t zq = 0x64806480u;
          p01 = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(h2, lo) - __builtin_bit_cast(h2, zq));
          p23 = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(h2, hi) - __builtin_bit_cast(h2, zq));
        }
      }
      v[i * 2] = p01;
      v[i * 2 + 1] = p23;
    }
  }
}

// NK3 affine (BFMT == 4, BF == true): bake w = q * s + b (q in 0..7) directly into 32 bf16 weights
// via an 8-entry byte LUT + v_perm_b32, eliminating tacc and row-sum WMMAs (kDirectAcc = true).
__device__ inline void widen_nk3_bf16_affine(const uint4 rb, std::uint32_t sb, std::uint32_t* v) {
  const float sc = __uint_as_float((sb & 0xFFFFu) << 16);
  const float bi = __uint_as_float(sb & 0xFFFF0000u);
  std::uint32_t lut_l0 = 0, lut_l1 = 0, lut_h0 = 0, lut_h1 = 0;
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const std::uint32_t sv = to16<true>(fmaf(static_cast<float>(m), sc, bi));
    if (m < 4) {
      lut_l0 |= (sv & 0xFFu) << (8 * m);
      lut_h0 |= (sv >> 8) << (8 * m);
    } else {
      lut_l1 |= (sv & 0xFFu) << (8 * (m - 4));
      lut_h1 |= (sv >> 8) << (8 * (m - 4));
    }
  }
  auto pack4 = [](std::uint32_t lo8, std::uint32_t hi4) -> std::uint32_t {
    const std::uint32_t e = (lo8 & 0x03u) | ((lo8 & 0x0Cu) << 6) | ((lo8 & 0x30u) << 12) | ((lo8 & 0xC0u) << 18);
    return e | (((hi4 * 0x00204081u) & 0x01010101u) << 2);
  };
  const std::uint32_t w[2] = {rb.x, rb.y};
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const std::uint32_t l = w[c], h = rb.z >> (8 * c);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const std::uint32_t se = pack4((l >> (8 * hh)) & 0xFFu, (h >> (4 * hh)) & 0xFu);
      const std::uint32_t so = pack4((l >> (16 + 8 * hh)) & 0xFFu, (h >> (16 + 4 * hh)) & 0xFu);
      const std::uint32_t le = __builtin_amdgcn_perm(lut_l1, lut_l0, se);
      const std::uint32_t he = __builtin_amdgcn_perm(lut_h1, lut_h0, se);
      const std::uint32_t lo = __builtin_amdgcn_perm(lut_l1, lut_l0, so);
      const std::uint32_t ho = __builtin_amdgcn_perm(lut_h1, lut_h0, so);
      const std::uint32_t e01 = __builtin_amdgcn_perm(he, le, 0x05010400u);
      const std::uint32_t e23 = __builtin_amdgcn_perm(he, le, 0x07030602u);
      const std::uint32_t o01 = __builtin_amdgcn_perm(ho, lo, 0x05010400u);
      const std::uint32_t o23 = __builtin_amdgcn_perm(ho, lo, 0x07030602u);
      const int base = (c * 2 + hh) * 4;
      v[base + 0] = __builtin_amdgcn_perm(o01, e01, 0x05040100u);
      v[base + 1] = __builtin_amdgcn_perm(o01, e01, 0x07060302u);
      v[base + 2] = __builtin_amdgcn_perm(o23, e23, 0x05040100u);
      v[base + 3] = __builtin_amdgcn_perm(o23, e23, 0x07060302u);
    }
  }
}

// Symmetric INT4 (BFMT == 9, BF == true, zmode == 0): bake w = (q - 8) * s directly into 32 bf16
// weights via dual 8-entry byte LUTs + v_perm_b32 + bitwise select, enabling kDirectAcc = true
// (halves accumulator VGPRs so BM=128 tiles run with zero register spilling).
__device__ inline void widen_int4_sym_bf16(const uint4 rb, std::uint16_t sr, std::uint32_t* v) {
  const float sc = __uint_as_float(static_cast<std::uint32_t>(sr) << 16);
  std::uint32_t pos[8];
  pos[0] = 0u;
  pos[1] = static_cast<std::uint32_t>(sr);
#pragma unroll
  for (int m = 2; m < 8; ++m) pos[m] = to16<true>(static_cast<float>(m) * sc);
  const std::uint32_t neg0 = to16<true>(-8.f * sc);
  const std::uint32_t pos_l0 = (pos[0] & 0xFFu) | ((pos[1] & 0xFFu) << 8) | ((pos[2] & 0xFFu) << 16) | ((pos[3] & 0xFFu) << 24);
  const std::uint32_t pos_l1 = (pos[4] & 0xFFu) | ((pos[5] & 0xFFu) << 8) | ((pos[6] & 0xFFu) << 16) | ((pos[7] & 0xFFu) << 24);
  const std::uint32_t pos_h0 = (pos[0] >> 8) | ((pos[1] >> 8) << 8) | ((pos[2] >> 8) << 16) | ((pos[3] >> 8) << 24);
  const std::uint32_t pos_h1 = (pos[4] >> 8) | ((pos[5] >> 8) << 8) | ((pos[6] >> 8) << 16) | ((pos[7] >> 8) << 24);
  const std::uint32_t neg_l0 = (neg0 & 0xFFu) | ((pos[7] & 0xFFu) << 8) | ((pos[6] & 0xFFu) << 16) | ((pos[5] & 0xFFu) << 24);
  const std::uint32_t neg_l1 = (pos[4] & 0xFFu) | ((pos[3] & 0xFFu) << 8) | ((pos[2] & 0xFFu) << 16) | ((pos[1] & 0xFFu) << 24);
  const std::uint32_t neg_h0 = (neg0 >> 8) | (((pos[7] >> 8) ^ 0x80u) << 8) | (((pos[6] >> 8) ^ 0x80u) << 16) | (((pos[5] >> 8) ^ 0x80u) << 24);
  const std::uint32_t neg_h1 = ((pos[4] >> 8) ^ 0x80u) | (((pos[3] >> 8) ^ 0x80u) << 8) | (((pos[2] >> 8) ^ 0x80u) << 16) | (((pos[1] >> 8) ^ 0x80u) << 24);

  const std::uint32_t w[4] = {rb.x, rb.y, rb.z, rb.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t x = w[i];
    const std::uint32_t se = x & 0x07070707u, so = (x >> 4) & 0x07070707u;
    const std::uint32_t me = ((x & 0x08080808u) >> 3) * 0xFFu;
    const std::uint32_t mo = ((x & 0x80808080u) >> 7) * 0xFFu;
    const std::uint32_t le = (me & __builtin_amdgcn_perm(pos_l1, pos_l0, se)) | (~me & __builtin_amdgcn_perm(neg_l1, neg_l0, se));
    const std::uint32_t he = (me & __builtin_amdgcn_perm(pos_h1, pos_h0, se)) | (~me & __builtin_amdgcn_perm(neg_h1, neg_h0, se));
    const std::uint32_t lo = (mo & __builtin_amdgcn_perm(pos_l1, pos_l0, so)) | (~mo & __builtin_amdgcn_perm(neg_l1, neg_l0, so));
    const std::uint32_t ho = (mo & __builtin_amdgcn_perm(pos_h1, pos_h0, so)) | (~mo & __builtin_amdgcn_perm(neg_h1, neg_h0, so));
    const std::uint32_t e01 = __builtin_amdgcn_perm(he, le, 0x05010400u), e23 = __builtin_amdgcn_perm(he, le, 0x07030602u);
    const std::uint32_t o01 = __builtin_amdgcn_perm(ho, lo, 0x05010400u), o23 = __builtin_amdgcn_perm(ho, lo, 0x07030602u);
    v[i * 4 + 0] = __builtin_amdgcn_perm(o01, e01, 0x05040100u);
    v[i * 4 + 1] = __builtin_amdgcn_perm(o01, e01, 0x07060302u);
    v[i * 4 + 2] = __builtin_amdgcn_perm(o23, e23, 0x05040100u);
    v[i * 4 + 3] = __builtin_amdgcn_perm(o23, e23, 0x07060302u);
  }
}

template <class TL, int BFMT, bool BF>
__global__ __launch_bounds__(kThreads) void moe_wmma_kernel(Args a) {
  using Frag = std::conditional_t<BF, v16bf, v16hf>;
  constexpr int BM = TL::BM, BN = TL::BN, BK = TL::BK, LDS = TL::LDS, FM = TL::FM, FN = TL::FN;
  constexpr bool NK3 = BFMT == 3 || BFMT == 4;          // 3-bit planes (4: float bias instead of zero)
  constexpr bool NK3_DIRECT = (BFMT == 4 && BF);        // bake q*s+b in widen LUT -> direct acc, no row sums
  constexpr bool INT4_SYM_DIRECT = (BFMT == 9 && BF);   // bake (q-8)*s in widen LUT -> direct acc, no tacc
  constexpr bool MLX4 = BFMT == 7;                      // 4-bit NK4 + float bias (MLX affine)
  constexpr bool FP4 = BFMT == 5 || BFMT == 6;          // 5 = MXFP4 (E8M0/32), 6 = NVFP4 (FP8/16 + global scale)
  constexpr bool RAW16 = BFMT == 8;                     // 8 = unquantized native BF16/FP16 weights
  constexpr int KPC = (BFMT == 0 || MLX4 || FP4 || NK3 || INT4_SYM_DIRECT) ? 32 : (RAW16 ? 8 : 16);  // k per weight chunk (16 B; NK3: 8 + 4 B)
  constexpr bool Q4 = BFMT == 0 || MLX4 || (NK3 && !NK3_DIRECT);  // per-group outer scale formats
  constexpr int AC = BM * BK / 8 / kThreads;           // A chunks per thread (16 B = 8 values)
  constexpr int BTOT = BN * BK / KPC;                   // B chunks per tile
  constexpr int BC = (BTOT + kThreads - 1) / kThreads;  // B chunks per thread
  // bfmt 4 (!BF) and 7 add b * sum(A over the group) per column: row sums of A via WMMA against ones
  constexpr bool kRowSums = (BFMT == 4 && !BF) || BFMT == 7;
  static_assert(AC * kThreads * 8 == BM * BK, "A tile must split evenly");
  __shared__ alignas(16) std::uint16_t sA[2][BM * LDS];
  __shared__ alignas(16) std::uint16_t sB[2][BN * LDS];

  // N-blocks vary fastest: the blocks running together share one token tile (A rows stay in
  // L2) while each expert's weights (a few MB) stay in the MALL. With M fastest, a 64 MB
  // activation matrix was re-read from DRAM once per N-block.
  const int mb = blockIdx.y;
  if (mb * BM >= *a.ntp) return;
  const int e = a.expert_ids[mb];
  const int n0 = blockIdx.x * BN;
  const int t = threadIdx.x;
  const int lane = t & 31, wave = t >> 5;
  const int wm = wave / TL::WN, wn = wave % TL::WN;
  const int K = a.K, N = a.N;
  const std::int64_t row_bytes = RAW16
      ? ((a.w_stride > 0 ? a.w_stride : static_cast<std::int64_t>(K)) * 2)
      : ((BFMT == 0 || MLX4 || FP4 || INT4_SYM_DIRECT) ? K / 2 : (NK3 ? K / 4 : K));

  const std::uint16_t* a_src[AC];
  bool a_ok[AC];
  int a_lds[AC];
#pragma unroll
  for (int c = 0; c < AC; ++c) {
    const int idx = t + c * kThreads;
    const int r = idx / (BK / 8), col = (idx % (BK / 8)) * 8;
    const int id = a.sorted_ids[mb * BM + r];
    a_ok[c] = id < a.num_valid && e >= 0;
    a_src[c] = a.A + static_cast<std::int64_t>(a_ok[c] ? id / a.a_div : 0) * a.a_stride + col;
    a_lds[c] = r * LDS + col;
  }
  const std::uint8_t* b_src[BC];
  const std::uint8_t* b_hi[BC];
  const std::uint8_t* b_sc[BC];
  const std::uint16_t* b_s16[BC];
  const std::uint16_t* b_b16[BC];
  bool b_act[BC], b_ok[BC];
  int b_lds[BC], b_n[BC], b_kc[BC];
#pragma unroll
  for (int c = 0; c < BC; ++c) {
    const int idx = t + c * kThreads;
    b_act[c] = idx < BTOT;
    const int r = b_act[c] ? idx / (BK / KPC) : 0, kc = b_act[c] ? (idx % (BK / KPC)) * KPC : 0;
    b_n[c] = n0 + r;
    b_kc[c] = kc;
    b_ok[c] = b_act[c] && b_n[c] < N && e >= 0;
    const std::int64_t brow = static_cast<std::int64_t>(e < 0 ? 0 : e) * N + (b_ok[c] ? b_n[c] : 0);
    b_src[c] = a.W + brow * row_bytes + (RAW16 ? kc * 2 : ((BFMT == 0 || MLX4 || FP4 || INT4_SYM_DIRECT) ? kc / 2 : (NK3 ? kc / 4 : kc)));
    b_hi[c] = NK3 ? a.W_hi + brow * (K / 8) + kc / 8 : nullptr;
    b_sc[c] = (BFMT == 5) ? static_cast<const std::uint8_t*>(a.scales) + brow * (K / 32) + kc / 32
            : (BFMT == 6) ? static_cast<const std::uint8_t*>(a.scales) + brow * (K / 16) + kc / 16
                          : nullptr;
    b_s16[c] = (NK3_DIRECT || INT4_SYM_DIRECT) ? static_cast<const std::uint16_t*>(a.scales) + brow * (K / a.G) : nullptr;
    b_b16[c] = NK3_DIRECT ? static_cast<const std::uint16_t*>(a.bias) + brow * (K / a.G) : nullptr;
    b_lds[c] = r * LDS + kc;
  }

  // Per-wave active 16-row fragment mask (inspired by Tess-4.5/ciru-ai hip_moe_prefill.hip):
  // skips LDS reads and WMMA instructions on all-padding 16-row fragments with zero extra passes.
  std::uint32_t frag_mask = 0;
  if (e >= 0) {
#pragma unroll
    for (int i = 0; i < FM; ++i) {
      const int r = wm * (FM * 16) + i * 16 + (lane & 15);
      const int id = a.sorted_ids[mb * BM + r];
      if (__ballot(id < a.num_valid) != 0ull) frag_mask |= (1u << i);
    }
  }

  // Register prefetch ring: global loads for step ks+PD are issued while step ks computes, so
  // each load has ~PD-1 steps of WMMA work to land (one step is ~180 ns; DRAM latency ~0.5-1 us).
  constexpr int PD = TL::PD;
  uint4 ra[PD][AC], rb[PD][BC];
  std::uint16_t rsc[PD][BC];
  std::uint32_t rsb[NK3_DIRECT ? PD : 1][NK3_DIRECT ? BC : 1];
  auto g_load = [&](int slot, int k0) {
#pragma unroll
    for (int c = 0; c < AC; ++c) ra[slot][c] = a_ok[c] ? *reinterpret_cast<const uint4*>(a_src[c] + k0) : uint4{0, 0, 0, 0};
#pragma unroll
    for (int c = 0; c < BC; ++c) {
      if constexpr (NK3) {
        if (b_ok[c]) {
          const uint2 l = *reinterpret_cast<const uint2*>(b_src[c] + k0 / 4);
          rb[slot][c] = uint4{l.x, l.y, *reinterpret_cast<const std::uint32_t*>(b_hi[c] + k0 / 8), 0u};
          if constexpr (NK3_DIRECT) {
            const int g = (k0 + b_kc[c]) / a.G;
            rsb[slot][c] = static_cast<std::uint32_t>(b_s16[c][g]) |
                           (static_cast<std::uint32_t>(b_b16[c][g]) << 16);
          }
        } else {
          rb[slot][c] = uint4{0, 0, 0, 0};
          if constexpr (NK3_DIRECT) rsb[slot][c] = 0u;
        }
      } else {
        rb[slot][c] = b_ok[c]
            ? *reinterpret_cast<const uint4*>(b_src[c] + (RAW16 ? k0 * 2 : ((BFMT == 0 || MLX4 || FP4 || INT4_SYM_DIRECT) ? k0 / 2 : k0)))
            : uint4{0, 0, 0, 0};
        if constexpr (INT4_SYM_DIRECT) rsc[slot][c] = b_ok[c] ? b_s16[c][(k0 + b_kc[c]) / a.G] : 0u;
        if constexpr (BFMT == 5) rsc[slot][c] = b_ok[c] ? static_cast<std::uint16_t>(b_sc[c][k0 / 32]) : 127u;
        if constexpr (BFMT == 6) {
          if (b_ok[c]) {
            const std::uint8_t* sp = b_sc[c] + k0 / 16;
            rsc[slot][c] = static_cast<std::uint16_t>(sp[0]) | (static_cast<std::uint16_t>(sp[1]) << 8);
          } else {
            rsc[slot][c] = 0u;
          }
        }
      }
    }
  };
  auto s_store = [&](int buf, int slot, int k0) {
#pragma unroll
    for (int c = 0; c < AC; ++c) *reinterpret_cast<uint4*>(&sA[buf][a_lds[c]]) = ra[slot][c];
#pragma unroll
    for (int c = 0; c < BC; ++c) {
      if (!b_act[c]) continue;
      if constexpr (RAW16) {
        *reinterpret_cast<uint4*>(&sB[buf][b_lds[c]]) = rb[slot][c];
        continue;
      }
      int z = 8;
      if constexpr (BFMT == 3) {
        z = b_ok[c] ? a.zeros[(static_cast<std::int64_t>(e) * N + b_n[c]) * (K / a.G) + (k0 + b_kc[c]) / a.G] : 4;
      }
      if constexpr (BFMT == 4 || BFMT == 7) z = 0;
      if constexpr (FP4) {
        z = static_cast<int>(rsc[slot][c]);
      }
      if constexpr (BFMT == 0) {
        if (a.zmode == 1 && b_ok[c]) {
          const int groups = K / a.G;
          z = (a.zeros[(static_cast<std::int64_t>(e) * (N / 2) + (b_n[c] >> 1)) * groups + (k0 + b_kc[c]) / a.G] >>
               ((b_n[c] & 1) * 4)) & 0xF;
        }
      }
      std::uint32_t v[16];
      if constexpr (NK3_DIRECT) {
        widen_nk3_bf16_affine(rb[slot][c], rsb[slot][c], v);
      } else if constexpr (INT4_SYM_DIRECT) {
        widen_int4_sym_bf16(rb[slot][c], rsc[slot][c], v);
      } else {
        widen<(BFMT == 4 ? 3 : (BFMT == 7 ? 0 : BFMT)), BF>(rb[slot][c], z, v);
      }
      uint4* dst = reinterpret_cast<uint4*>(&sB[buf][b_lds[c]]);
      dst[0] = uint4{v[0], v[1], v[2], v[3]};
      dst[1] = uint4{v[4], v[5], v[6], v[7]};
      if constexpr (KPC == 32) {
        dst[2] = uint4{v[8], v[9], v[10], v[11]};
        dst[3] = uint4{v[12], v[13], v[14], v[15]};
      }
    }
  };

  const int groups_k = Q4 ? K / a.G : (BFMT == 1 ? (K + a.bk - 1) / a.bk : 1);
  const int gsteps = Q4 ? a.G / BK : (BFMT == 1 ? a.bk / BK : K / BK);
  auto col_factor = [&](int j, int g, float& f, float& zb) {
    const int c = n0 + wn * (FN * 16) + j * 16 + halo::d_col(lane);
    f = 0.f;
    zb = 0.f;
    if (e < 0 || c >= N) return;
    if constexpr (NK3 || MLX4) {
      const std::int64_t gi = (static_cast<std::int64_t>(e) * N + c) * groups_k + g;
      const std::uint16_t sr = static_cast<const std::uint16_t*>(a.scales)[gi];
      f = BF ? __uint_as_float(static_cast<std::uint32_t>(sr) << 16) : static_cast<float>(__builtin_bit_cast(_Float16, sr));
      if constexpr (BFMT == 4 || BFMT == 7) {  // zb carries the bias; the epilogue adds zb * rowsum(A)
        const std::uint16_t br = static_cast<const std::uint16_t*>(a.bias)[gi];
        zb = BF ? __uint_as_float(static_cast<std::uint32_t>(br) << 16) : static_cast<float>(__builtin_bit_cast(_Float16, br));
      }
    } else if constexpr (BFMT == 5 || BFMT == 8 || INT4_SYM_DIRECT) {
      f = 1.f;  // scale already in the weights (or raw 16-bit)
    } else if constexpr (BFMT == 6) {
      f = a.bias ? static_cast<const float*>(a.bias)[e] : 1.f;  // per-expert outer scale (NVFP4)
    } else if constexpr (BFMT == 0) {
      const std::uint16_t sr = static_cast<const std::uint16_t*>(a.scales)[(static_cast<std::int64_t>(e) * N + c) * groups_k + g];
      f = BF ? __uint_as_float(static_cast<std::uint32_t>(sr) << 16) : static_cast<float>(__builtin_bit_cast(_Float16, sr));
      if constexpr (BF) {
        int z = 8;
        if (a.zmode == 1) z = (a.zeros[(static_cast<std::int64_t>(e) * (N / 2) + (c >> 1)) * groups_k + g] >> ((c & 1) * 4)) & 0xF;
        zb = 128.f + static_cast<float>(z);
      }
    } else if constexpr (BFMT == 1) {
      const int nb = (N + a.bn - 1) / a.bn;
      f = 256.f * static_cast<const float*>(a.scales)[(static_cast<std::int64_t>(e) * nb + c / a.bn) * groups_k + g];
    } else {
      f = static_cast<const float*>(a.scales)[static_cast<std::int64_t>(e) * N + c];
    }
  };

  // BFMT 5/6 (MXFP4/NVFP4: block scale baked into weights), BFMT 4+BF (NK3 affine LUT baked in),
  // BFMT 2 (per-channel scale applied once in epilogue), and BFMT 8 (unquantized 16-bit weights)
  // accumulate straight into acc[], halving accumulator VGPR usage.
  constexpr bool kDirectAcc = (BFMT == 5 || BFMT == 6 || BFMT == 2 || BFMT == 8 || NK3_DIRECT || INT4_SYM_DIRECT);
  v8f acc[FM][FN];
  v8f tacc[kDirectAcc ? 1 : FM][kDirectAcc ? 1 : FN];
  v8f rs[kRowSums ? FM : 1];
#pragma unroll
  for (int i = 0; i < FM; ++i) {
    if constexpr (kRowSums) rs[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < FN; ++j) {
      acc[i][j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
      if constexpr (!kDirectAcc) tacc[i][j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    }
  }
  Frag ones{};
  if constexpr (kRowSums) {
    union { std::uint32_t u[8]; Frag f; } q;
#pragma unroll
    for (int i = 0; i < 8; ++i) q.u[i] = BF ? 0x3F803F80u : 0x3C003C00u;  // 1.0 pairs
    ones = q.f;
  }

  if (e >= 0) {
    const int nk = K / BK;
#pragma unroll
    for (int u = 0; u < PD; ++u)
      if (u < nk) g_load(u, u * BK);
    s_store(0, 0, 0);
    __syncthreads();
    for (int ks0 = 0; ks0 < nk; ks0 += PD) {
#pragma unroll
      for (int u = 0; u < PD; ++u) {  // unrolled so every ring index is a compile-time constant
        const int ks = ks0 + u;
        if (ks >= nk) break;
        const int cur = ks & 1;
        if (ks + PD < nk) g_load(u, (ks + PD) * BK);  // slot u's step ks is already in LDS
        if (frag_mask != 0) {
#pragma unroll
          for (int kk = 0; kk < BK; kk += 16) {
            Frag fa[FM], fb[FN];
#pragma unroll
            for (int i = 0; i < FM; ++i)
              if (frag_mask & (1u << i))
                fa[i] = halo::mk_ldg<Frag>(&sA[cur][(wm * (FM * 16) + i * 16 + halo::a_row(lane)) * LDS + kk]);
#pragma unroll
            for (int j = 0; j < FN; ++j)
              fb[j] = halo::mk_ldg<Frag>(&sB[cur][(wn * (FN * 16) + j * 16 + halo::b_col(lane)) * LDS + kk]);
#pragma unroll
            for (int i = 0; i < FM; ++i) {
              if (!(frag_mask & (1u << i))) continue;
#pragma unroll
              for (int j = 0; j < FN; ++j) {
                if constexpr (kDirectAcc) acc[i][j] = halo::mma(fa[i], fb[j], acc[i][j]);
                else tacc[i][j] = halo::mma(fa[i], fb[j], tacc[i][j]);
              }
              if constexpr (kRowSums) rs[i] = halo::mma(fa[i], ones, rs[i]);
            }
          }
          if constexpr (!kDirectAcc) {
            if ((ks + 1) % gsteps == 0 || ks + 1 == nk) {  // close the quantisation group (incl. partial trailing K group)
              const int g = ks / gsteps;
#pragma unroll
              for (int j = 0; j < FN; ++j) {
                float f, zb;
                col_factor(j, g, f, zb);
#pragma unroll
                for (int i = 0; i < FM; ++i) {
                  if (!(frag_mask & (1u << i))) continue;
#pragma unroll
                  for (int el = 0; el < 8; ++el) {
                    if constexpr (BFMT == 4 || BFMT == 7) {
                      acc[i][j][el] += f * tacc[i][j][el] + zb * rs[i][el];
                    } else {
                      float v = tacc[i][j][el];
                      if constexpr (kRowSums) v -= zb * rs[i][el];
                      acc[i][j][el] += f * v;
                    }
                  }
                  tacc[i][j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
                }
              }
              if constexpr (kRowSums) {
#pragma unroll
                for (int i = 0; i < FM; ++i) rs[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
              }
            }
          }
        }
        if (ks + 1 < nk) s_store(cur ^ 1, (u + 1) % PD, (ks + 1) * BK);
        __syncthreads();
      }
    }
  }

  // ---- epilogue: D[2e + lane/16][lane%16] of each fragment ----
  const float gscale = (BFMT == 6 && e >= 0 && a.bias) ? static_cast<const float*>(a.bias)[e] : 1.f;
  float cscale[FN];
  if constexpr (BFMT == 2) {
#pragma unroll
    for (int j = 0; j < FN; ++j) {
      float f, zb;
      col_factor(j, 0, f, zb);
      cscale[j] = f;
    }
  }
#pragma unroll
  for (int i = 0; i < FM; ++i) {
    if (e >= 0 && !(frag_mask & (1u << i))) continue;
#pragma unroll
    for (int el = 0; el < 8; ++el) {
      const int r = wm * (FM * 16) + i * 16 + halo::d_row(lane, el);
      const int id = a.sorted_ids[mb * BM + r];
      if (id >= a.num_valid) continue;
      const float tw = (a.topk_w ? a.topk_w[id] : 1.f) * gscale;
#pragma unroll
      for (int j = 0; j < FN; ++j) {
        const int c = n0 + wn * (FN * 16) + j * 16 + halo::d_col(lane);
        if (c < N) {
          float v = e < 0 ? 0.f : acc[i][j][el] * tw;
          if constexpr (BFMT == 2) v *= cscale[j];
          a.C[static_cast<std::int64_t>(id) * a.c_stride + c] = to16<BF>(v);
        }
      }
    }
  }
}

// Split alignment for prefill: each expert's rows become full 128-row tiles (served by the
// 128-row tile config) plus a tail padded to 32 rows (served by the 32-row config), instead of
// padding every expert to a multiple of 128 (at 2K tokens x top-8 over 128 experts about half the
// experts spill a few rows into a mostly empty second 128-row tile). Rows owned by another rank
// (expert_map -1) go to tail tiles of expert -1, which the GEMM fills with zeros.
// Single block; row order inside a tile does not affect any output (rows are independent).
constexpr int kFullRows = 128, kTailRows = 32, kAlignThreads = 1024, kMaxBuckets = 1025;
__global__ __launch_bounds__(kAlignThreads) void align_split_kernel(
    const std::int32_t* __restrict__ ids, int nv, int E, const std::int32_t* __restrict__ expert_map,
    std::int32_t* __restrict__ s_full, std::int32_t* __restrict__ e_full, std::int32_t* __restrict__ ntp_full,
    std::int32_t* __restrict__ s_tail, std::int32_t* __restrict__ e_tail, std::int32_t* __restrict__ ntp_tail,
    int cap_tail_rows, int cap_full_rows) {
  __shared__ int count[kMaxBuckets], full_off[kMaxBuckets], tail_off[kMaxBuckets], cursor[kMaxBuckets],
      count_full[kMaxBuckets];
  const int B = E + 1;  // bucket E: rows of experts that are not on this rank
  for (int e = threadIdx.x; e < B; e += kAlignThreads) count[e] = cursor[e] = 0;
  for (int r = threadIdx.x; r < cap_tail_rows; r += kAlignThreads) s_tail[r] = nv;  // padding sentinel
  for (int r = threadIdx.x; r < cap_full_rows; r += kAlignThreads) s_full[r] = nv;
  __syncthreads();
  auto bucket = [&](int i) {
    int e = ids[i];
    if (expert_map) e = e < 0 ? -1 : expert_map[e];
    return (e < 0 || e >= E) ? E : e;
  };
  for (int i = threadIdx.x; i < nv; i += kAlignThreads) atomicAdd(&count[bucket(i)], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int fo = 0, to = 0;
    for (int e = 0; e < B; ++e) {
      // A remainder of >= 64 rows costs about the same in one padded 128-row tile as in 32-row
      // tiles (measured 18 vs 13 TFLOP/s): give it a full tile; shorter remainders go to tails.
      int full_rows = e == E ? 0 : (count[e] / kFullRows) * kFullRows;
      int tail = count[e] - full_rows;
      int full_tiles = full_rows / kFullRows;
      if (e != E && tail >= 64) { ++full_tiles; full_rows += tail; tail = 0; }
      full_off[e] = fo;
      tail_off[e] = to;
      count_full[e] = full_rows;
      for (int b = 0; b < full_tiles; ++b) e_full[fo / kFullRows + b] = e;
      const int tb = (tail + kTailRows - 1) / kTailRows;
      for (int b = 0; b < tb; ++b) e_tail[to / kTailRows + b] = e == E ? -1 : e;
      fo += full_tiles * kFullRows;
      to += tb * kTailRows;
    }
    *ntp_full = fo;
    *ntp_tail = to;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < nv; i += kAlignThreads) {
    const int e = bucket(i);
    const int full = count_full[e];
    const int pos = atomicAdd(&cursor[e], 1);
    if (pos < full) s_full[full_off[e] + pos] = i;
    else s_tail[tail_off[e] + pos - full] = i;
  }
}

template <class TL>
void launch_cfg(const MoeWmma& m, const Args& a, hipStream_t s) {
  const dim3 grid((m.N + TL::BN - 1) / TL::BN, m.em_blocks);
#define L(F, B) hipLaunchKernelGGL((moe_wmma_kernel<TL, F, B>), grid, dim3(kThreads), 0, s, a)
  switch (m.bfmt * 2 + (m.bf16 ? 1 : 0)) {
    case 0: L(0, false); break;
    case 1:
      if (m.zmode == 0) L(9, true);
      else L(0, true);
      break;
    case 2: L(1, false); break;
    case 3: L(1, true); break;
    case 4: L(2, false); break;
    case 5: L(2, true); break;
    case 6: L(3, false); break;
    case 7: L(3, true); break;
    case 8: L(4, false); break;
    case 9: L(4, true); break;
    case 11: L(5, true); break;
    case 13: L(6, true); break;
    case 14: L(7, false); break;
    case 15: L(7, true); break;
    case 16: L(8, false); break;
    case 17: L(8, true); break;
    default: throw std::invalid_argument("strix_kernels: moe_wmma bad format");
  }
#undef L
}

}  // namespace

// Tile configuration table (the host must align tokens with BLOCK_SIZE_M = moe_wmma_bm(cfg)).
int moe_wmma_bm(int cfg) { return cfg == 5 ? 32 : (cfg >= 2 ? 128 : 64); }  // cfg 6-8: 128
static int cfg_bk(int cfg) { return (cfg == 1 || cfg == 4 || cfg == 5) ? 64 : 32; }

void moe_wmma(const MoeWmma& m, hipStream_t s) {
  const int bk = cfg_bk(m.cfg);
  if (m.K % bk != 0) throw std::invalid_argument("strix_kernels: moe_wmma needs K % BK == 0");
  if (m.bfmt == 4 && (m.G % bk != 0 || !m.W_hi || !m.bias)) throw std::invalid_argument("strix_kernels: moe_wmma int3+bias needs group % BK, W_hi and bias");
  if (m.bfmt == 7 && (m.G % bk != 0 || !m.bias)) throw std::invalid_argument("strix_kernels: moe_wmma int4+bias needs group % BK and bias");
  if (m.bfmt == 3 && (m.G % bk != 0 || !m.W_hi)) throw std::invalid_argument("strix_kernels: moe_wmma int3 needs group % BK and W_hi");
  if (m.bfmt == 0 && (m.G % bk != 0)) throw std::invalid_argument("strix_kernels: moe_wmma int4 group must be % BK");
  if (m.bfmt == 5 && (m.G != 32 || !m.bf16)) throw std::invalid_argument("strix_kernels: moe_wmma mxfp4 needs G 32 and bf16");
  if (m.bfmt == 6 && (m.G != 16 || !m.bf16)) throw std::invalid_argument("strix_kernels: moe_wmma nvfp4 needs G 16 and bf16");
  if (m.bfmt == 1 && (m.bk % bk != 0)) throw std::invalid_argument("strix_kernels: moe_wmma fp8 block k must be % BK");
  if (m.bfmt == 8 && (m.w_stride > 0 && (m.w_stride & 7) != 0))
    throw std::invalid_argument("strix_kernels: moe_wmma raw16 w_stride must be multiple of 8");
  if (m.em_blocks <= 0) return;
  Args a{m.A, m.a_stride, m.sorted_ids, m.expert_ids, m.ntp, m.num_valid, m.a_div, m.W, m.scales, m.zeros,
         m.zmode, m.G, m.bn, m.bk, m.topk_w, m.C, m.c_stride, m.N, m.K, m.W_hi, m.bias, m.w_stride};
  switch (m.cfg) {
    case 0: launch_cfg<T0>(m, a, s); break;
    case 1: launch_cfg<T1>(m, a, s); break;
    case 2: launch_cfg<T2>(m, a, s); break;
    case 3: launch_cfg<T3>(m, a, s); break;
    case 4: launch_cfg<T4>(m, a, s); break;
    case 5: launch_cfg<T5>(m, a, s); break;
    case 6: launch_cfg<T6>(m, a, s); break;
    case 7: launch_cfg<T7>(m, a, s); break;
    case 8: launch_cfg<T8>(m, a, s); break;
    default: throw std::invalid_argument("strix_kernels: moe_wmma bad tile config");
  }
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: moe_wmma: ") + hipGetErrorString(e));
}


void moe_align_split(const std::int32_t* ids, int nv, int E, const std::int32_t* expert_map, std::int32_t* s_full,
                     std::int32_t* e_full, std::int32_t* ntp_full, std::int32_t* s_tail, std::int32_t* e_tail,
                     std::int32_t* ntp_tail, int cap_tail_rows, int cap_full_rows, hipStream_t s) {
  if (E + 1 > kMaxBuckets) throw std::invalid_argument("strix_kernels: moe_align_split supports up to 1024 experts");
  hipLaunchKernelGGL(align_split_kernel, dim3(1), dim3(kAlignThreads), 0, s, ids, nv, E, expert_map, s_full, e_full,
                     ntp_full, s_tail, e_tail, ntp_tail, cap_tail_rows, cap_full_rows);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: moe_align_split: ") + hipGetErrorString(e));
}

}  // namespace strix_kernels
