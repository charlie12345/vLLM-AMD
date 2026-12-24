// SPDX-License-Identifier: Apache-2.0
// 4-bit weight, 16-bit activation (W4A16) decode kernels for gfx1151 (RDNA 3.5, wave32).
//
// Weight layout ("NK4", the same one vLLM's MoeWNA16 Triton path uses, so MoE experts need no
// second copy):
//   qweight  uint8 [E][N][K/2]     byte j of a row holds k=2j (low nibble) and k=2j+1 (high)
//   scales   T     [E][N][K/G]     T = f16 or bf16, G = group size (multiple of 32)
//   zeros    zmode 0: none, zero point 8 (symmetric GPTQ / compressed-tensors)
//            zmode 1: uint8 [E][N/2][K/G], nibble-packed along N (MoeWNA16 / AWQ MoE)
//            zmode 2: uint8 [E][N][K/G], one byte per zero (our dense AWQ/GPTQ repack)
//            zmode 3: T     [E][N][K/G], per-group affine bias (MLX 4-bit: w = q * scale + bias)
//
// Decode is a pure weight stream, so the kernels are built around 16-byte weight loads:
// 8 lanes cover one 256-element (128-byte) stretch of a row, a wave works on 4 rows at once and
// a 256-thread block on 32 rows. A lane's 32 consecutive k always fall into one quantisation
// group, so scale and zero are fetched once per load. Nibbles are turned into 16-bit floats with
// the exponent trick (0x6400|n is 1024+n in f16, 0x4300|n is 128+n in bf16), the zero point is
// subtracted exactly, and v_dot2_f32_{f16,bf16} accumulates in f32. Activations are read
// straight from global memory (L0/L2 resident: a few KiB per token).
//
// Every kernel is deterministic: partial sums are reduced in a fixed lane order and MoE slots
// are accumulated in ascending slot order inside one block (no atomics).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef __bf16 b2 __attribute__((ext_vector_type(2)));

constexpr int kThreads = 256;
constexpr int kLanesPerRow = 8;                        // 8 lanes x 16 B = 128 B of a row per step
constexpr int kRowsPerWave = 32 / kLanesPerRow;        // 4
constexpr int kRowsPerBlock = (kThreads / 32) * kRowsPerWave;  // 32
constexpr int kKPerLane = 32;                          // 16 bytes = 32 nibbles
constexpr int kKPerStep = kKPerLane * kLanesPerRow;    // 256

template <bool BF>
struct Fmt;
template <>
struct Fmt<false> {  // f16
  static constexpr std::uint32_t magic = 0x64006400u;  // 1024 + n
  static constexpr std::uint32_t base = 0x6400u;
  template <bool X_F16 = true>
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
struct Fmt<true> {  // bf16 activations/scales/outputs; weights unpacked as exact f16 (n - z) via v_pk_sub_f16
  static constexpr std::uint32_t magic = 0x64006400u;  // 1024 + n in f16
  static constexpr std::uint32_t base = 0x6400u;
  template <bool X_F16 = false>
  __device__ static inline float dot(std::uint32_t a, std::uint32_t b, float c) {
    if constexpr (X_F16) {
      return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
    } else {
      // Normal bf16 in [2^-14, 65504] has 7-bit mantissa and converts to f16 (10-bit mantissa) exactly.
      const float f0 = __uint_as_float(b << 16);
      const float f1 = __uint_as_float(b & 0xFFFF0000u);
      std::uint32_t bh;
      asm("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(bh) : "v"(f0), "v"(f1));
      return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, bh), c, false);
    }
  }
  __device__ static inline std::uint32_t sub(std::uint32_t a, std::uint32_t zz) {
    return __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(h2, a) - __builtin_bit_cast(h2, zz));
  }
  __device__ static inline float to_f(std::uint16_t v) { return __uint_as_float(static_cast<std::uint32_t>(v) << 16); }
  __device__ static inline std::uint16_t from_f(float v) {
    std::uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);  // round to nearest even (inputs are finite)
    return static_cast<std::uint16_t>(u >> 16);
  }
};

// Unpack one 32-bit word of the NK4 layout (k0..k7, low nibble first per byte) into four
// 16-bit-float pairs (k0,k1) (k2,k3) (k4,k5) (k6,k7), each lane value = base + nibble.
__device__ inline void unpack8(std::uint32_t w, std::uint32_t magic, std::uint32_t out[4]) {
  out[0] = ((w & 0x0000000Fu) | ((w & 0x000000F0u) << 12)) | magic;
  out[1] = (((w >> 8) & 0x0000000Fu) | ((w & 0x0000F000u) << 4)) | magic;
  out[2] = (((w >> 16) & 0x0000000Fu) | ((w >> 4) & 0x000F0000u)) | magic;
  out[3] = (((w >> 24) & 0x0000000Fu) | ((w >> 12) & 0x000F0000u)) | magic;
}

__device__ inline int zero_of(const std::uint8_t* zeros, int zmode, std::int64_t z_e, int n, int groups, int g) {
  if (zmode == 0) return 8;
  if (zmode == 3) return 0;
  if (zmode == 1) return (zeros[z_e + static_cast<std::int64_t>(n >> 1) * groups + g] >> ((n & 1) * 4)) & 0xF;
  return zeros[z_e + static_cast<std::int64_t>(n) * groups + g];
}

template <bool BF>
__device__ inline float bias_of(const std::uint8_t* zeros, std::int64_t z_e, int n, int groups, int g) {
  return Fmt<BF>::to_f(reinterpret_cast<const std::uint16_t*>(zeros)[z_e + static_cast<std::int64_t>(n) * groups + g]);
}

template <bool BF, bool X_F16 = false>
__device__ inline float sum32(const std::uint16_t* x) {
  // Fmt<BF>::dot always takes fp16 in operand `a` (1.0 in f16 = 0x3C00).
  constexpr std::uint32_t one2 = 0x3C003C00u;
  const uint4* xp = reinterpret_cast<const uint4*>(x);
  float s = 0.f;
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const uint4 xv = xp[v];
    s = Fmt<BF>::template dot<X_F16>(one2, xv.x, s);
    s = Fmt<BF>::template dot<X_F16>(one2, xv.y, s);
    s = Fmt<BF>::template dot<X_F16>(one2, xv.z, s);
    s = Fmt<BF>::template dot<X_F16>(one2, xv.w, s);
  }
  return s;
}

// Partial dot of one 32-element stretch of a weight row with MT activation rows.
template <bool BF, int MT, bool X_F16 = false>
__device__ inline void dot32(const uint4 wv, std::uint32_t zz, float scale, const std::uint16_t* const* xrow,
                             int k0, int mcount, float* acc, float gbias = 0.f) {
  std::uint32_t wq[16];
  const std::uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    std::uint32_t p[4];
    unpack8(words[i], Fmt<BF>::magic, p);
#pragma unroll
    for (int j = 0; j < 4; ++j) wq[i * 4 + j] = Fmt<BF>::sub(p[j], zz);
  }
  if (mcount == MT) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const uint4* xp = reinterpret_cast<const uint4*>(xrow[m] + k0);
      float part = 0.f;
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const uint4 xv = xp[v];
        part = Fmt<BF>::template dot<X_F16>(wq[v * 4 + 0], xv.x, part);
        part = Fmt<BF>::template dot<X_F16>(wq[v * 4 + 1], xv.y, part);
        part = Fmt<BF>::template dot<X_F16>(wq[v * 4 + 2], xv.z, part);
        part = Fmt<BF>::template dot<X_F16>(wq[v * 4 + 3], xv.w, part);
      }
      acc[m] += part * scale;
      if (gbias != 0.f) acc[m] += sum32<BF, X_F16>(xrow[m] + k0) * gbias;
    }
  } else {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m >= mcount) break;
      const uint4* xp = reinterpret_cast<const uint4*>(xrow[m] + k0);
      float part = 0.f;
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const uint4 xv = xp[v];
        part = Fmt<BF>::template dot<X_F16>(wq[v * 4 + 0], xv.x, part);
        part = Fmt<BF>::template dot<X_F16>(wq[v * 4 + 1], xv.y, part);
        part = Fmt<BF>::template dot<X_F16>(wq[v * 4 + 2], xv.z, part);
        part = Fmt<BF>::template dot<X_F16>(wq[v * 4 + 3], xv.w, part);
      }
      acc[m] += part * scale;
      if (gbias != 0.f) acc[m] += sum32<BF, X_F16>(xrow[m] + k0) * gbias;
    }
  }
}

template <int LPR>
__device__ inline float reduce_lanes(float v) {
#pragma unroll
  for (int o = 1; o < LPR; o <<= 1) v += __shfl_xor(v, o, LPR);
  return v;
}

// Accumulate row n of expert-offset weights against `mcount` activation rows.
// Loads in flight per lane per row before any arithmetic (wvSplitK-style). Decode is bound by
// how many bytes are in flight, not by ALU: with one load per iteration the GEMV reached only
// ~75-115 GB/s of DRAM; issuing kInflight 16-byte loads back to back keeps the memory system busy.
constexpr int kInflight = 4;  // tuned on gfx1151: 4 x 16 B per lane with a whole wave per row

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
__device__ inline uint4 load_stream(const std::uint8_t* p) {
  // Weights are read exactly once per call: non-temporal, so they do not evict the activations.
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return uint4{v.x, v.y, v.z, v.w};
}

// NR rows (sharing the same activations) against MT tokens; acc[r*MT + m].
template <bool BF, int MT, int NR, int LPR, bool X_F16 = false>
__device__ inline void rows_dot(const std::uint8_t* const* w_row, const std::uint16_t* const* s_row,
                                const std::uint8_t* zeros, int zmode, std::int64_t z_e, const int* n, int K, int G,
                                const std::uint16_t* const* xrow, int mcount, int lane, float* acc) {
  const int groups = K / G;
  constexpr int kstep = LPR * kKPerLane;
  for (int kb = lane * kKPerLane; kb < K; kb += kstep * kInflight) {
    uint4 wv[NR][kInflight];
    float sc[NR][kInflight];
    float bi[NR][kInflight];
    std::uint32_t zz[NR][kInflight];
#pragma unroll
    for (int u = 0; u < kInflight; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < K) {
#pragma unroll
        for (int r = 0; r < NR; ++r) wv[r][u] = load_stream(w_row[r] + (k0 >> 1));
      }
    }
#pragma unroll
    for (int u = 0; u < kInflight; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < K) {
        const int g = k0 / G;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          sc[r][u] = Fmt<BF>::to_f(s_row[r][g]);
          bi[r][u] = (zmode == 3) ? bias_of<BF>(zeros, z_e, n[r], groups, g) : 0.f;
          const std::uint32_t zb = Fmt<BF>::base + static_cast<std::uint32_t>(zero_of(zeros, zmode, z_e, n[r], groups, g));
          zz[r][u] = zb | (zb << 16);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kInflight; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < K) {
#pragma unroll
        for (int r = 0; r < NR; ++r)
          dot32<BF, MT, X_F16>(wv[r][u], zz[r][u], sc[r][u], xrow, k0, mcount, acc + r * MT, bi[r][u]);
      }
    }
  }
}

// NR independent rows, each with its OWN activation row and zero-point base (MoE down: one row per
// routed slot). All rows' loads of a K step are issued before any arithmetic, so the slots' weight
// streams overlap instead of running one after another.
template <bool BF, int NR, int LPR>
__device__ inline void rows_dot_x(const std::uint8_t* const* w_row, const std::uint16_t* const* s_row,
                                  const std::uint8_t* zeros, int zmode, const std::int64_t* z_e, const int* n, int K,
                                  int G, const std::uint16_t* const* x, int lane, float* acc) {
  const int groups = K / G;
  constexpr int kstep = LPR * kKPerLane;
  for (int kb = lane * kKPerLane; kb < K; kb += kstep * kInflight) {
    uint4 wv[NR][kInflight];
#pragma unroll
    for (int u = 0; u < kInflight; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < K) {
#pragma unroll
        for (int r = 0; r < NR; ++r) wv[r][u] = load_stream(w_row[r] + (k0 >> 1));
      }
    }
#pragma unroll
    for (int u = 0; u < kInflight; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < K) {
        const int g = k0 / G;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          const float sc = Fmt<BF>::to_f(s_row[r][g]);
          const float bi = (zmode == 3) ? bias_of<BF>(zeros, z_e[r], n[r], groups, g) : 0.f;
          const std::uint32_t zb = Fmt<BF>::base + static_cast<std::uint32_t>(zero_of(zeros, zmode, z_e[r], n[r], groups, g));
          const std::uint16_t* xr[1] = {x[r]};
          dot32<BF, 1>(wv[r][u], zb | (zb << 16), sc, xr, k0, 1, acc + r, bi);
        }
      }
    }
  }
}

template <bool BF, int MT, int LPR, bool X_F16 = false>
__device__ inline void row_dot(const std::uint8_t* __restrict__ w_row, const std::uint16_t* __restrict__ s_row,
                               const std::uint8_t* zeros, int zmode, std::int64_t z_e, int n, int K, int G,
                               const std::uint16_t* const* xrow, int mcount, int lane, float* acc) {
  const std::uint8_t* w1[1] = {w_row};
  const std::uint16_t* s1[1] = {s_row};
  const int n1[1] = {n};
  rows_dot<BF, MT, 1, LPR, X_F16>(w1, s1, zeros, zmode, z_e, n1, K, G, xrow, mcount, lane, acc);
}

// ---------------------------------------------------------------------------------------------
// Dense GEMV: out[m][n] = sum_k x[m][k] * W[n][k] (+ bias[n]) for M <= MT tokens per launch slice.
// XL: stage the activation row in LDS once per block, so the lanes' activation reads use the LDS
// path instead of competing with the weight stream for vector-memory issue.
template <int N16>
__device__ inline const std::uint16_t* stage_row(const std::uint16_t* src, int n16, uint4* lds) {
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  for (int i = threadIdx.x; i < n16; i += blockDim.x) lds[i] = s4[i];
  __syncthreads();
  return reinterpret_cast<const std::uint16_t*>(lds);
}

template <bool BF, int MT, int LPR, bool XL = false, bool X_F16 = false>
__global__ __launch_bounds__(kThreads) void w4_gemv_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::uint8_t* __restrict__ w,
    const std::uint16_t* __restrict__ scales, const std::uint8_t* __restrict__ zeros, int zmode,
    const std::uint16_t* __restrict__ bias, std::uint16_t* __restrict__ out, std::int64_t out_stride, int M, int N,
    int K, int G, std::int64_t ldw) {
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int n = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  const int m0 = blockIdx.y * MT;
  const int g = blockIdx.z;
  const int gn = g * N + n;
  const int mcount = min(MT, M - m0);
  const std::int64_t x_goff = static_cast<std::int64_t>(g) * K;
  const std::uint16_t* xrow[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) xrow[m] = x + static_cast<std::int64_t>(m0 + min(m, mcount - 1)) * x_stride + x_goff;
  if constexpr (XL && MT == 1) {
    extern __shared__ uint4 xs_dyn[];
    xrow[0] = stage_row<0>(xrow[0], K / 8, xs_dyn);
  }
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
  if (n < N) {
    row_dot<BF, MT, LPR, X_F16>(w + static_cast<std::int64_t>(gn) * ldw, scales + static_cast<std::int64_t>(gn) * (K / G),
                                zeros, zmode, 0, gn, K, G, xrow, mcount, lane, acc);
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = reduce_lanes<LPR>(acc[m]);
  if (n < N && lane == 0) {
    const float b = bias ? Fmt<BF>::to_f(bias[gn]) : 0.f;
#pragma unroll
    for (int m = 0; m < MT; ++m)
      if (m < mcount) out[static_cast<std::int64_t>(m0 + m) * out_stride + gn] = Fmt<BF>::from_f(acc[m] + b);
  }
}

// Single-token GEMV with NR rows per lane group: all NR rows' loads are issued together, so a
// wave keeps NR x as many bytes in flight and the grid has NR x fewer waves (the MoE gate_up
// kernel streams its gate+up row pair this way at 216 GB/s vs ~190 for one row per wave).
template <bool BF, int LPR, int NR>
__global__ __launch_bounds__(kThreads) void w4_gemv_nr_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ w, const std::uint16_t* __restrict__ scales,
    const std::uint8_t* __restrict__ zeros, int zmode, const std::uint16_t* __restrict__ bias,
    std::uint16_t* __restrict__ out, int N, int K, int G, std::int64_t ldw) {
  constexpr int groups_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int n0 = (blockIdx.x * groups_per_block + threadIdx.x / LPR) * NR;
  const std::uint16_t* xrow[1] = {x};
  const std::uint8_t* wr[NR];
  const std::uint16_t* sr[NR];
  int nr[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const int n = min(n0 + r, N - 1);  // clamp: out-of-range rows recompute row N-1, never stored
    wr[r] = w + static_cast<std::int64_t>(n) * ldw;
    sr[r] = scales + static_cast<std::int64_t>(n) * (K / G);
    nr[r] = n;
  }
  float acc[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) acc[r] = 0.f;
  if (n0 < N) rows_dot<BF, 1, NR, LPR>(wr, sr, zeros, zmode, 0, nr, K, G, xrow, 1, lane, acc);
#pragma unroll
  for (int r = 0; r < NR; ++r) acc[r] = reduce_lanes<LPR>(acc[r]);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const int n = n0 + r;
      if (n < N) out[n] = Fmt<BF>::from_f(acc[r] + (bias ? Fmt<BF>::to_f(bias[n]) : 0.f));
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Multi-token GEMV (3..MT tokens per pass). Here a lane owns a 32-element k slice of RR rows, so
// every activation load is reused RR times (the 8-lanes-per-row kernel above reloads the
// activations for each row, which makes it vector-memory-instruction bound beyond ~4 tokens).
// A wave covers 1024 consecutive k per step: 32 lanes x 16 B of each of its RR rows.
constexpr int kRR = 4;                                   // rows per wave
constexpr int kRowsPerBlockRR = (kThreads / 32) * kRR;   // 32
constexpr int kKPerStepRR = 32 * kKPerLane;              // 1024

template <bool BF, int MT, bool X_F16 = false, int RR = kRR>
__global__ __launch_bounds__(kThreads) void w4_gemv_rr_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::uint8_t* __restrict__ w,
    const std::uint16_t* __restrict__ scales, const std::uint8_t* __restrict__ zeros, int zmode,
    const std::uint16_t* __restrict__ bias, std::uint16_t* __restrict__ out, std::int64_t out_stride, int M, int N,
    int K, int G, std::int64_t ldw) {
  constexpr int kRowsPerBlock = (kThreads / 32) * RR;
  const int lane = threadIdx.x % 32;
  const int row0 = blockIdx.x * kRowsPerBlock + (threadIdx.x / 32) * RR;
  const int m0 = blockIdx.y * MT;
  const int grp = blockIdx.z;
  const int mcount = min(MT, M - m0);
  const int groups = K / G;
  const std::int64_t x_goff = static_cast<std::int64_t>(grp) * K;
  float acc[RR][MT];
#pragma unroll
  for (int r = 0; r < RR; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;

  for (int k0 = lane * kKPerLane; k0 < K; k0 += kKPerStepRR) {
    const int g = k0 / G;
    std::uint32_t wq[RR][16];
    float sc[RR];
    float bi[RR];
#pragma unroll
    for (int r = 0; r < RR; ++r) {
      const int n = grp * N + min(row0 + r, N - 1);  // clamp: rows past N compute garbage that is not stored
      const uint4 wv = load_stream(w + static_cast<std::int64_t>(n) * ldw + (k0 >> 1));
      sc[r] = Fmt<BF>::to_f(scales[static_cast<std::int64_t>(n) * groups + g]);
      bi[r] = (zmode == 3) ? bias_of<BF>(zeros, 0, n, groups, g) : 0.f;
      const std::uint32_t zb = Fmt<BF>::base + static_cast<std::uint32_t>(zero_of(zeros, zmode, 0, n, groups, g));
      const std::uint32_t zz = zb | (zb << 16);
      const std::uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        std::uint32_t p[4];
        unpack8(words[i], Fmt<BF>::magic, p);
#pragma unroll
        for (int j = 0; j < 4; ++j) wq[r][i * 4 + j] = Fmt<BF>::sub(p[j], zz);
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m >= mcount) break;
      const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(m0 + m) * x_stride + x_goff + k0);
      const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const std::uint32_t xv[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                    x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
      float sx = 0.f;
      if (zmode == 3) {
        constexpr std::uint32_t one2 = 0x3C003C00u;
#pragma unroll
        for (int j = 0; j < 16; ++j) sx = Fmt<BF>::template dot<X_F16>(one2, xv[j], sx);
      }
#pragma unroll
      for (int r = 0; r < RR; ++r) {
        float part = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) part = Fmt<BF>::template dot<X_F16>(wq[r][j], xv[j], part);
        acc[r][m] += part * sc[r] + sx * bi[r];
      }
    }
  }
  // Reduce each (row, token) over the 32 lanes; lane (r*MT+m) % 32 ends up storing it.
#pragma unroll
  for (int r = 0; r < RR; ++r) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float v = acc[r][m];
      v += __shfl_xor(v, 1);
      v += __shfl_xor(v, 2);
      v += __shfl_xor(v, 4);
      v += __shfl_xor(v, 8);
      v += __shfl_xor(v, 16);
      const int n = row0 + r;
      if (lane == ((r * MT + m) & 31) && m < mcount && n < N) {
        const int gn = grp * N + n;
        const float b = bias ? Fmt<BF>::to_f(bias[gn]) : 0.f;
        out[static_cast<std::int64_t>(m0 + m) * out_stride + gn] = Fmt<BF>::from_f(v + b);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Softmax top-k over one token's router logits, computed by a whole wave (vLLM topk_softmax
// semantics: f32 softmax over all E experts, highest probability first, ties to the lower expert
// index, optional renormalisation over the selected k). Every lane returns the same result.
struct RouteArgs {
  const void* logits;
  int f32, E, renorm;
  std::int32_t* ids_out;
  float* w_out;
};
constexpr int kRouteMaxPerLane = 8;  // E <= 256
constexpr int kRouteMaxK = 8;

template <bool BF>
__device__ inline int route_topk(const RouteArgs& ra, int t, int k, int slot, int* my_idx, float* my_w) {
  // Returns the expert of `slot`; lane r (< k) also gets the r-th selection in my_idx / my_w.
  // Fully unrolled with register-only state (runtime-indexed arrays would spill to scratch).
  const int lane = threadIdx.x & 31;
  float v[kRouteMaxPerLane];
#pragma unroll
  for (int j = 0; j < kRouteMaxPerLane; ++j) {
    const int e = lane + 32 * j;
    float x = -INFINITY;
    if (e < ra.E) {
      const std::int64_t off = static_cast<std::int64_t>(t) * ra.E + e;
      x = ra.f32 ? static_cast<const float*>(ra.logits)[off]
                 : Fmt<BF>::to_f(static_cast<const std::uint16_t*>(ra.logits)[off]);
    }
    v[j] = x;
  }
  float m = -INFINITY;
#pragma unroll
  for (int j = 0; j < kRouteMaxPerLane; ++j) m = fmaxf(m, v[j]);
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < kRouteMaxPerLane; ++j) {
    const bool in = lane + 32 * j < ra.E;
    v[j] = in ? expf(v[j] - m) : -1.f;  // -1: never selected
    sum += in ? v[j] : 0.f;
  }
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
  const float inv = 1.f / sum;
  float selsum = 0.f;
  int e_slot = 0, mi = 0;
  float mw = 0.f;
#pragma unroll
  for (int r = 0; r < kRouteMaxK; ++r) {
    if (r < k) {
      float bv = -2.f;
      int bi = 0x7fffffff;
#pragma unroll
      for (int j = 0; j < kRouteMaxPerLane; ++j)
        if (v[j] > bv) { bv = v[j]; bi = lane + 32 * j; }  // ascending index: the lowest wins ties
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int oi = __shfl_xor(bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      const float p = bv * inv;
      selsum += p;
      if (r == slot) e_slot = bi;
      if (r == lane) { mi = bi; mw = p; }
#pragma unroll
      for (int j = 0; j < kRouteMaxPerLane; ++j)
        if (lane + 32 * j == bi) v[j] = -2.f;
    }
  }
  if (ra.renorm) mw /= selsum;
  *my_idx = mi;
  *my_w = mw;
  return e_slot;
}

// MoE gate_up + activation. One block = 32 intermediate rows of one (token, slot) pair.
// w13 rows [0, I) are the gate projection, [I, 2I) the up projection.
// inter[p][i] = act(gate_i) * up_i, act = silu (0) or gelu_tanh (1).
template <bool BF, int LPR, bool XL = false, bool ROUTE = false>
__global__ __launch_bounds__(kThreads) void moe_w4_gate_up_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int top_k, const std::uint8_t* __restrict__ w13,
    const std::uint16_t* __restrict__ s13, const std::uint8_t* __restrict__ z13, int zmode,
    std::uint16_t* __restrict__ inter, int I, int H, int G, int act, float swiglu_limit, RouteArgs ra) {
  const int pair = blockIdx.y;
  int e;
  if constexpr (ROUTE) {
    // wave 0 routes, the block shares its slot's expert through LDS
    __shared__ int s_e;
    const int t = pair / top_k, slot = pair % top_k;
    if (threadIdx.x < 32) {
      int my_idx;
      float my_w;
      const int es = route_topk<BF>(ra, t, top_k, slot, &my_idx, &my_w);
      if (threadIdx.x == 0) s_e = es;
      if (blockIdx.x == 0 && slot == 0 && threadIdx.x < top_k) {  // one block per token publishes it
        ra.ids_out[t * top_k + threadIdx.x] = my_idx;
        ra.w_out[t * top_k + threadIdx.x] = my_w;
      }
    }
    __syncthreads();
    e = s_e;
  } else {
    e = topk_ids[pair];
  }
  if (expert_map) e = e < 0 ? -1 : expert_map[e];
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  std::uint16_t* dst = inter + static_cast<std::int64_t>(pair) * I;
  if (e < 0) {  // expert owned by another rank: contributes nothing
    if (i < I && lane == 0) dst[i] = 0;
    return;
  }
  const std::uint16_t* xr[1] = {x + static_cast<std::int64_t>(pair / top_k) * x_stride};
  if constexpr (XL) {
    extern __shared__ uint4 xs_dyn[];
    xr[0] = stage_row<0>(xr[0], H / 8, xs_dyn);
  }
  const std::int64_t rows = 2LL * I;
  const std::int64_t groups = H / G;
  const std::uint8_t* we = w13 + static_cast<std::int64_t>(e) * rows * (H / 2);
  const std::uint16_t* se = s13 + static_cast<std::int64_t>(e) * rows * groups;
  const std::int64_t ze = zmode == 1 ? static_cast<std::int64_t>(e) * (rows / 2) * groups
                                     : static_cast<std::int64_t>(e) * rows * groups;
  float gu_acc[2] = {0.f, 0.f};
  if (i < I) {
    // Gate row i and up row i+I together: twice the loads in flight per lane.
    const std::uint8_t* wr[2] = {we + static_cast<std::int64_t>(i) * (H / 2), we + static_cast<std::int64_t>(i + I) * (H / 2)};
    const std::uint16_t* sr[2] = {se + i * groups, se + (i + I) * groups};
    const int nr[2] = {i, i + I};
    rows_dot<BF, 1, 2, LPR>(wr, sr, z13, zmode, ze, nr, H, G, xr, 1, lane, gu_acc);
  }
  const float gs = reduce_lanes<LPR>(gu_acc[0]);
  const float us = reduce_lanes<LPR>(gu_acc[1]);
  if (i < I && lane == 0) {
    // Round the projections to the activation dtype first, as the unfused path does.
    float gv = Fmt<BF>::to_f(Fmt<BF>::from_f(gs));
    float uv = Fmt<BF>::to_f(Fmt<BF>::from_f(us));
    if (swiglu_limit > 0.f) {
      gv = fminf(gv, swiglu_limit);
      uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
    }
    float a;
    if (act == 0) {
      a = gv / (1.f + __expf(-gv));
    } else {
      const float c = 0.7978845608028654f;
      a = 0.5f * gv * (1.f + tanhf(c * (gv + 0.044715f * gv * gv * gv)));
    }
    dst[i] = Fmt<BF>::from_f(a * uv);
  }
}

// MoE down projection + weighted combine over the token's slots (ascending slot order).
// out[t][h] = sum_s topk_w[t][s] * sum_i W2[e_s][h][i] * inter[t*top_k+s][i]
template <bool BF, int LPR>
__global__ __launch_bounds__(kThreads) void moe_w4_down_kernel(
    const std::uint16_t* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const std::int32_t* __restrict__ expert_map, int top_k,
    const std::uint8_t* __restrict__ w2, const std::uint16_t* __restrict__ s2, const std::uint8_t* __restrict__ z2,
    int zmode, std::uint16_t* __restrict__ out, std::int64_t out_stride, int I, int H, int G) {
  const int t = blockIdx.y;
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int h = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  const std::int64_t groups = I / G;
  float total = 0.f;
  constexpr int SG = 1;  // slots in flight together: 2 and 4 measured slower (190 vs 201 vs 211 us at T=1: occupancy)
  for (int s0 = 0; s0 < top_k; s0 += SG) {
    const std::uint8_t* wr[SG];
    const std::uint16_t* sr[SG];
    const std::uint16_t* xr[SG];
    std::int64_t ze[SG];
    int nn[SG];
    float tw[SG];
#pragma unroll
    for (int j = 0; j < SG; ++j) {
      const int s = s0 + j;
      const int pair = t * top_k + (s < top_k ? s : s0);
      int e = topk_ids[pair];
      if (expert_map) e = e < 0 ? -1 : expert_map[e];
      tw[j] = (s < top_k && e >= 0) ? topk_w[pair] : 0.f;  // padded / foreign slots contribute 0
      if (e < 0) e = 0;
      const int hh = h < H ? h : 0;
      wr[j] = w2 + static_cast<std::int64_t>(e) * H * (I / 2) + static_cast<std::int64_t>(hh) * (I / 2);
      sr[j] = s2 + static_cast<std::int64_t>(e) * H * groups + hh * groups;
      ze[j] = zmode == 1 ? static_cast<std::int64_t>(e) * (H / 2) * groups : static_cast<std::int64_t>(e) * H * groups;
      nn[j] = hh;
      xr[j] = inter + static_cast<std::int64_t>(pair) * I;
    }
    float acc[SG] = {};
    if (h < H) rows_dot_x<BF, SG, LPR>(wr, sr, z2, zmode, ze, nn, I, G, xr, lane, acc);
    // Each lane scales its own partials (the lane sum is linear) in ascending slot order.
#pragma unroll
    for (int j = 0; j < SG; ++j) total += acc[j] * tw[j];
  }
  total = reduce_lanes<LPR>(total);
  if (h < H && lane == 0) out[static_cast<std::int64_t>(t) * out_stride + h] = Fmt<BF>::from_f(total);
}

// MoE down, slot-parallel: each wave of a block takes slots w, w+8, ... for the SAME rows, so all
// slots' weight streams are in flight at once (one latency round per wave instead of top_k serial
// rounds). Per-wave partials combine through LDS in ascending slot order (deterministic).
template <bool BF, int LPR>
__global__ __launch_bounds__(kThreads) void moe_w4_down_spw_kernel(
    const std::uint16_t* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const std::int32_t* __restrict__ expert_map, int top_k,
    const std::uint8_t* __restrict__ w2, const std::uint16_t* __restrict__ s2, const std::uint8_t* __restrict__ z2,
    int zmode, std::uint16_t* __restrict__ out, std::int64_t out_stride, int I, int H, int G) {
  constexpr int kW = kThreads / 32;
  constexpr int rpw = 32 / LPR;  // rows per wave == rows per block
  __shared__ float part[kW][rpw];
  const int t = blockIdx.y;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x % LPR;
  const int r = (threadIdx.x & 31) / LPR;
  const int h = blockIdx.x * rpw + r;
  const int hh = h < H ? h : 0;
  const std::int64_t groups = I / G;
  float total = 0.f;
  for (int s = wave; s < top_k; s += kW) {
    const int pair = t * top_k + s;
    int e = topk_ids[pair];
    if (expert_map) e = e < 0 ? -1 : expert_map[e];
    if (e < 0) continue;
    const std::uint8_t* wr[1] = {w2 + static_cast<std::int64_t>(e) * H * (I / 2) + static_cast<std::int64_t>(hh) * (I / 2)};
    const std::uint16_t* sr[1] = {s2 + static_cast<std::int64_t>(e) * H * groups + hh * groups};
    const std::uint16_t* xr[1] = {inter + static_cast<std::int64_t>(pair) * I};
    const std::int64_t ze[1] = {zmode == 1 ? static_cast<std::int64_t>(e) * (H / 2) * groups
                                           : static_cast<std::int64_t>(e) * H * groups};
    const int nn[1] = {hh};
    float acc[1] = {0.f};
    rows_dot_x<BF, 1, LPR>(wr, sr, z2, zmode, ze, nn, I, G, xr, lane, acc);
    total += reduce_lanes<LPR>(acc[0]) * topk_w[pair];
  }
  if (lane == 0) part[wave][r] = total;
  __syncthreads();
  if (threadIdx.x < rpw) {
    const int hr = blockIdx.x * rpw + threadIdx.x;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < kW; ++w) v += part[w][threadIdx.x];
    if (hr < H) out[static_cast<std::int64_t>(t) * out_stride + hr] = Fmt<BF>::from_f(v);
  }
}

// ---------------------------------------------------------------------------------------------
// Deduplicated W4A16 MoE kernels for small batches (2 <= T <= 12, T*top_k <= 96, e.g. DSpark verify):
// 0 LDS, 0 block barriers. Wave32 ballot finds duplicate expert assignments across all pairs so
// each unique expert's weights are streamed from DRAM and unpacked ONCE per batch instead of once
// per token slot. Activations are converted once to f16 in down_part (freeing v_dot2_f32_f16 from
// per-element bf16->f16 conversion inside the inner loop).
__device__ inline void decode32_w4(const uint4 wv, std::uint32_t zz, std::uint32_t wq[16]) {
  const std::uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    std::uint32_t p[4];
    unpack8(words[i], Fmt<false>::magic, p);
#pragma unroll
    for (int j = 0; j < 4; ++j) wq[i * 4 + j] = Fmt<false>::sub(p[j], zz);
  }
}

__device__ inline float dot32_w4_f16(const std::uint32_t wq[16], const std::uint16_t* x) {
  const uint4* xp = reinterpret_cast<const uint4*>(x);
  float part = 0.f;
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const uint4 xv = xp[v];
    part = Fmt<false>::dot(wq[v * 4 + 0], xv.x, part);
    part = Fmt<false>::dot(wq[v * 4 + 1], xv.y, part);
    part = Fmt<false>::dot(wq[v * 4 + 2], xv.z, part);
    part = Fmt<false>::dot(wq[v * 4 + 3], xv.w, part);
  }
  return part;
}

__global__ __launch_bounds__(kThreads) void w4_x_to_f16_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, std::uint16_t* __restrict__ dst, int T, int H) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(T) * H) return;
  const int t = static_cast<int>(idx / H);
  const int h = static_cast<int>(idx % H);
  dst[idx] = Fmt<false>::from_f(Fmt<true>::to_f(x[static_cast<std::int64_t>(t) * x_stride + h]));
}

template <bool BF, int LPR, bool HI = false>
__global__ __launch_bounds__(kThreads) void moe_w4_gate_up_dedup_kernel(
    const std::uint16_t* __restrict__ xf16, std::int64_t x_stride, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int top_k, int pairs, const std::uint8_t* __restrict__ w13,
    const std::uint16_t* __restrict__ s13, const std::uint8_t* __restrict__ z13, int zmode,
    std::uint16_t* __restrict__ inter, int I, int H, int G, int act, float swiglu_limit) {
  const int pair = blockIdx.y;
  const int lane32 = threadIdx.x & 31;
  int e0 = -2, e1 = -2, e2 = -2, e3 = -2;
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
    if (pairs > 96 && lane32 + 96 < pairs) {
      const int t = topk_ids[lane32 + 96];
      e3 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
  }
  int e;
  if constexpr (HI) {
    e = (pair < 32) ? __shfl(e0, pair, 32)
                    : ((pair < 64) ? __shfl(e1, pair - 32, 32)
                                   : ((pair < 96) ? __shfl(e2, pair - 64, 32) : __shfl(e3, pair - 96, 32)));
  } else {
    e = (pair < 32) ? __shfl(e0, pair, 32) : __shfl(e1, pair - 32, 32);
  }
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  if (e < 0) {
    if (i < I && lane == 0) inter[static_cast<std::int64_t>(pair) * I + i] = 0;
    return;
  }
  std::uint64_t mask = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (pairs > 32) mask |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  std::uint64_t mask2 = 0ull;
  if constexpr (HI) {
    if (pairs > 64) mask2 = static_cast<std::uint64_t>(__ballot(e2 == e)) & 0xFFFFFFFFull;
    if (pairs > 96) mask2 |= (static_cast<std::uint64_t>(__ballot(e3 == e)) & 0xFFFFFFFFull) << 32;
    const bool earlier =
        (pair < 64) ? ((mask & ((1ull << pair) - 1ull)) != 0ull)
                    : (mask != 0ull || (mask2 & ((1ull << (pair - 64)) - 1ull)) != 0ull);
    if (earlier || i >= I) return;
  } else {
    if ((mask & ((1ull << pair) - 1ull)) != 0ull || i >= I) return;
  }

  const std::int64_t rows = 2LL * I;
  const int groups = H / G;
  const std::uint8_t* we = w13 + static_cast<std::int64_t>(e) * rows * (H / 2);
  const std::uint16_t* se = s13 + static_cast<std::int64_t>(e) * rows * groups;
  const std::int64_t ze = zmode == 1 ? static_cast<std::int64_t>(e) * (rows / 2) * groups
                                     : static_cast<std::int64_t>(e) * rows * groups;
  const std::uint8_t* wg = we + static_cast<std::int64_t>(i) * (H / 2);
  const std::uint8_t* wu = we + static_cast<std::int64_t>(i + I) * (H / 2);
  const std::uint16_t* sg = se + static_cast<std::int64_t>(i) * groups;
  const std::uint16_t* su = se + static_cast<std::int64_t>(i + I) * groups;
  constexpr int kstep = LPR * kKPerLane;

  constexpr int kDedupChunk = 6;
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
        const int p = 64 + (__ffsll(static_cast<long long>(mask2)) - 1);
        occ[chunk++] = p;
        mask2 &= mask2 - 1ull;
      }
    }
    const std::uint16_t* xp[kDedupChunk];
    for (int c = 0; c < chunk; ++c) xp[c] = xf16 + static_cast<std::int64_t>(occ[c] / top_k) * x_stride;
    float ag[kDedupChunk] = {0.f};
    float au[kDedupChunk] = {0.f};
    for (int kb = lane * kKPerLane; kb < H; kb += kstep * kInflight) {
      uint4 wvg[kInflight], wvu[kInflight];
#pragma unroll
      for (int u = 0; u < kInflight; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          wvg[u] = load_stream(wg + (k0 >> 1));
          wvu[u] = load_stream(wu + (k0 >> 1));
        }
      }
#pragma unroll
      for (int u = 0; u < kInflight; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          const int g = k0 / G;
          const float scg = Fmt<BF>::to_f(sg[g]);
          const float scu = Fmt<BF>::to_f(su[g]);
          const float big = (zmode == 3) ? bias_of<BF>(z13, ze, i, groups, g) : 0.f;
          const float biu = (zmode == 3) ? bias_of<BF>(z13, ze, i + I, groups, g) : 0.f;
          const std::uint32_t zbg = Fmt<false>::base + static_cast<std::uint32_t>(zero_of(z13, zmode, ze, i, groups, g));
          const std::uint32_t zbu = Fmt<false>::base + static_cast<std::uint32_t>(zero_of(z13, zmode, ze, i + I, groups, g));
          float xs[kDedupChunk];
          if (zmode == 3) {
            for (int c = 0; c < chunk; ++c) xs[c] = sum32<false, true>(xp[c] + k0);
          }
          std::uint32_t wq[16];
          decode32_w4(wvg[u], zbg | (zbg << 16), wq);
          for (int c = 0; c < chunk; ++c) {
            ag[c] += dot32_w4_f16(wq, xp[c] + k0) * scg;
            if (zmode == 3) ag[c] += xs[c] * big;
          }
          decode32_w4(wvu[u], zbu | (zbu << 16), wq);
          for (int c = 0; c < chunk; ++c) {
            au[c] += dot32_w4_f16(wq, xp[c] + k0) * scu;
            if (zmode == 3) au[c] += xs[c] * biu;
          }
        }
      }
    }
    for (int c = 0; c < chunk; ++c) {
      const float gs = reduce_lanes<LPR>(ag[c]);
      const float us = reduce_lanes<LPR>(au[c]);
      if (lane == 0) {
        float gv = Fmt<BF>::to_f(Fmt<BF>::from_f(gs));
        float uv = Fmt<BF>::to_f(Fmt<BF>::from_f(us));
        if (swiglu_limit > 0.f) {
          gv = fminf(gv, swiglu_limit);
          uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
        }
        float a;
        if (act == 0) {
          a = gv / (1.f + __expf(-gv));
        } else {
          const float k = 0.7978845608028654f;
          a = 0.5f * gv * (1.f + tanhf(k * (gv + 0.044715f * gv * gv * gv)));
        }
        const float av = Fmt<BF>::to_f(Fmt<BF>::from_f(a * uv));
        inter[static_cast<std::int64_t>(occ[c]) * I + i] = Fmt<false>::from_f(av);
      }
    }
  }
}

template <bool BF, int LPR, bool HI = false>
__global__ __launch_bounds__(kThreads) void moe_w4_down_dedup_kernel(
    const std::uint16_t* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int pairs, const std::uint8_t* __restrict__ w2,
    const std::uint16_t* __restrict__ s2, const std::uint8_t* __restrict__ z2, int zmode,
    float* __restrict__ down_part, int I, int H, int G) {
  const int pair = blockIdx.y;
  const int lane32 = threadIdx.x & 31;
  int e0 = -2, e1 = -2, e2 = -2, e3 = -2;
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
    if (pairs > 96 && lane32 + 96 < pairs) {
      const int t = topk_ids[lane32 + 96];
      e3 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
  }
  int e;
  if constexpr (HI) {
    e = (pair < 32) ? __shfl(e0, pair, 32)
                    : ((pair < 64) ? __shfl(e1, pair - 32, 32)
                                   : ((pair < 96) ? __shfl(e2, pair - 64, 32) : __shfl(e3, pair - 96, 32)));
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
  std::uint64_t mask2 = 0ull;
  if constexpr (HI) {
    if (pairs > 64) mask2 = static_cast<std::uint64_t>(__ballot(e2 == e)) & 0xFFFFFFFFull;
    if (pairs > 96) mask2 |= (static_cast<std::uint64_t>(__ballot(e3 == e)) & 0xFFFFFFFFull) << 32;
    const bool earlier =
        (pair < 64) ? ((mask & ((1ull << pair) - 1ull)) != 0ull)
                    : (mask != 0ull || (mask2 & ((1ull << (pair - 64)) - 1ull)) != 0ull);
    if (earlier || h >= H) return;
  } else {
    if ((mask & ((1ull << pair) - 1ull)) != 0ull || h >= H) return;
  }

  const int groups = I / G;
  const std::uint8_t* wr = w2 + static_cast<std::int64_t>(e) * H * (I / 2) + static_cast<std::int64_t>(h) * (I / 2);
  const std::uint16_t* sr = s2 + static_cast<std::int64_t>(e) * H * groups + static_cast<std::int64_t>(h) * groups;
  const std::int64_t ze = zmode == 1 ? static_cast<std::int64_t>(e) * (H / 2) * groups
                                     : static_cast<std::int64_t>(e) * H * groups;
  constexpr int kstep = LPR * kKPerLane;

  constexpr int kDedupChunk = 6;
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
        const int p = 64 + (__ffsll(static_cast<long long>(mask2)) - 1);
        occ[chunk++] = p;
        mask2 &= mask2 - 1ull;
      }
    }
    const std::uint16_t* ip[kDedupChunk];
    for (int c = 0; c < chunk; ++c) ip[c] = inter + static_cast<std::int64_t>(occ[c]) * I;
    float acc[kDedupChunk] = {0.f};
    for (int kb = lane * kKPerLane; kb < I; kb += kstep * kInflight) {
      uint4 wv[kInflight];
#pragma unroll
      for (int u = 0; u < kInflight; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) wv[u] = load_stream(wr + (k0 >> 1));
      }
#pragma unroll
      for (int u = 0; u < kInflight; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) {
          const int g = k0 / G;
          const float sc = Fmt<BF>::to_f(sr[g]);
          const float bi = (zmode == 3) ? bias_of<BF>(z2, ze, h, groups, g) : 0.f;
          const std::uint32_t zb = Fmt<false>::base + static_cast<std::uint32_t>(zero_of(z2, zmode, ze, h, groups, g));
          std::uint32_t wq[16];
          decode32_w4(wv[u], zb | (zb << 16), wq);
          for (int c = 0; c < chunk; ++c) {
            acc[c] += dot32_w4_f16(wq, ip[c] + k0) * sc;
            if (zmode == 3) acc[c] += sum32<false, true>(ip[c] + k0) * bi;
          }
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
__global__ __launch_bounds__(kThreads) void moe_w4_combine_kernel(
    const float* __restrict__ down_part, const float* __restrict__ topk_w, int top_k,
    std::uint16_t* __restrict__ out, std::int64_t out_stride, int H) {
  const int h = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  const int t = static_cast<int>(blockIdx.y);
  if (h >= H) return;
  float v = 0.f;
  const int p0 = t * top_k;
  for (int s = 0; s < top_k; ++s) {
    const int p = p0 + s;
    v += down_part[static_cast<std::int64_t>(p) * H + h] * topk_w[p];
  }
  out[static_cast<std::int64_t>(t) * out_stride + h] = Fmt<BF>::from_f(v);
}

// ---------------------------------------------------------------------------------------------
// Dequantise NK4 weights of one expert to a dense [N][K] 16-bit matrix (prefill path).
template <bool BF>
__global__ __launch_bounds__(kThreads) void w4_dequant_kernel(const std::uint8_t* __restrict__ w,
                                                              const std::uint16_t* __restrict__ scales,
                                                              const std::uint8_t* __restrict__ zeros, int zmode,
                                                              std::uint16_t* __restrict__ out, int N, int K, int G,
                                                              std::int64_t ldw) {
  const std::int64_t idx = (blockIdx.x * static_cast<std::int64_t>(kThreads) + threadIdx.x);  // one byte pair = 8 k
  const std::int64_t words_per_row = K / 8;
  const std::int64_t n = idx / words_per_row;
  if (n >= N) return;
  const int k0 = static_cast<int>(idx % words_per_row) * 8;
  const std::uint32_t wv = *reinterpret_cast<const std::uint32_t*>(w + n * ldw + k0 / 2);
  const int groups = K / G;
  const int g = k0 / G;
  const float s = Fmt<BF>::to_f(scales[n * groups + g]);
  const int z = zero_of(zeros, zmode, 0, static_cast<int>(n), groups, g);
  const float b = (zmode == 3) ? bias_of<BF>(zeros, 0, static_cast<int>(n), groups, g) : 0.f;
  std::uint16_t vals[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int q = (wv >> (4 * j)) & 0xF;
    vals[j] = Fmt<BF>::from_f(static_cast<float>(q - z) * s + b);
  }
  *reinterpret_cast<uint4*>(out + n * K + k0) = *reinterpret_cast<const uint4*>(vals);
}

// ---------------------------------------------------------------------------------------------
// Tuning variants (benchmark only): single-token dense GEMV with LPR lanes per row, INF loads in
// flight per lane and optional non-temporal loads; plus a pure streaming-read roofline kernel.
template <bool NT>
__device__ inline uint4 load_w(const std::uint8_t* p) {
  if constexpr (NT) return load_stream(p);
  return *reinterpret_cast<const uint4*>(p);
}

template <bool BF, int LPR, int INF, bool NT>
__global__ __launch_bounds__(kThreads) void w4_tune_kernel(const std::uint16_t* __restrict__ x,
                                                          const std::uint8_t* __restrict__ w,
                                                          const std::uint16_t* __restrict__ scales,
                                                          const std::uint8_t* __restrict__ zeros,
                                                          std::uint16_t* __restrict__ out, int N, int K, int G) {
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  constexpr int kstep = LPR * kKPerLane;
  const int lane = threadIdx.x % LPR;
  const int n = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  const int groups = K / G;
  const std::uint16_t* xr[1] = {x};
  float acc[1] = {0.f};
  if (n < N) {
    const std::uint8_t* wr = w + static_cast<std::int64_t>(n) * (K / 2);
    const std::uint16_t* sr = scales + static_cast<std::int64_t>(n) * groups;
    for (int kb = lane * kKPerLane; kb < K; kb += kstep * INF) {
      uint4 wv[INF];
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < K) wv[u] = load_w<NT>(wr + (k0 >> 1));
      }
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < K) {
          const int g = k0 / G;
          const float sc = Fmt<BF>::to_f(sr[g]);
          const std::uint32_t zb = Fmt<BF>::base + zeros[static_cast<std::int64_t>(n) * groups + g];
          dot32<BF, 1>(wv[u], zb | (zb << 16), sc, xr, k0, 1, acc);
        }
      }
    }
  }
  float v = acc[0];
#pragma unroll
  for (int o = 1; o < LPR; o <<= 1) v += __shfl_xor(v, o, LPR);
  if (n < N && lane == 0) out[n] = Fmt<BF>::from_f(v);
}

template <bool NT>
__global__ __launch_bounds__(kThreads) void read_bw_kernel(const std::uint8_t* __restrict__ p, std::uint64_t bytes,
                                                           std::uint32_t* __restrict__ sink) {
  const std::uint64_t tid = blockIdx.x * static_cast<std::uint64_t>(kThreads) + threadIdx.x;
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * kThreads;
  std::uint32_t acc = 0;
  for (std::uint64_t i = tid; i < bytes / 16; i += stride) {
    const uint4 v = load_w<NT>(p + i * 16);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x12345678u) sink[0] = acc;  // keeps the loads alive
}

void check_launch(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: ") + what + ": " + hipGetErrorString(e));
}

// Lanes per row: the widest that still gives every lane kInflight loads (tuned: a whole wave per
// K=4096 row streams at ~200-230 GB/s; short rows such as K=768/1536 do best with 8 lanes).
int pick_lpr(int K) {
  if (K >= 32 * kKPerLane * kInflight) return 32;
  if (K >= 16 * kKPerLane * kInflight) return 16;
  return 8;
}

template <int LPR>
constexpr int rows_per_block() { return (kThreads / 32) * (32 / LPR); }

bool xlds_enabled() {
  const char* v = std::getenv("VLLM_STRIX_W4_XLDS");
  return v && *v == '1';  // measured slower for dense (62 -> 75 us) and neutral for MoE: off by default
}

template <bool BF, int MT, int LPR, bool X_F16 = false>
void launch_gemv_lpr(const W4Gemv& a, hipStream_t s) {
  const std::int64_t ldw = a.ldw > 0 ? a.ldw : a.K / 2;
  const dim3 grid((a.N + rows_per_block<LPR>() - 1) / rows_per_block<LPR>(), (a.M + MT - 1) / MT,
                  a.groups > 0 ? a.groups : 1);
  if (MT == 1 && xlds_enabled() && a.K <= 16384)
    hipLaunchKernelGGL((w4_gemv_kernel<BF, MT, LPR, true, X_F16>), grid, dim3(kThreads), a.K * 2, s, a.x, a.x_stride,
                       a.w, a.scales, a.zeros, a.zmode, a.bias, a.out, a.out_stride, a.M, a.N, a.K, a.G, ldw);
  else
    hipLaunchKernelGGL((w4_gemv_kernel<BF, MT, LPR, false, X_F16>), grid, dim3(kThreads), 0, s, a.x, a.x_stride, a.w,
                       a.scales, a.zeros, a.zmode, a.bias, a.out, a.out_stride, a.M, a.N, a.K, a.G, ldw);
}

template <bool BF, int MT, bool X_F16 = false>
void launch_gemv(const W4Gemv& a, hipStream_t s) {
  switch (pick_lpr(a.K)) {
    case 32: launch_gemv_lpr<BF, MT, 32, X_F16>(a, s); break;
    case 16: launch_gemv_lpr<BF, MT, 16, X_F16>(a, s); break;
    default: launch_gemv_lpr<BF, MT, 8, X_F16>(a, s); break;
  }
}

template <bool BF, int LPR>
void launch_gate_up(const MoeW4& a, hipStream_t s) {
  const dim3 g((a.I + rows_per_block<LPR>() - 1) / rows_per_block<LPR>(), a.T * a.top_k);
  if (a.logits)
    hipLaunchKernelGGL((moe_w4_gate_up_kernel<BF, LPR, false, true>), g, dim3(kThreads), 0, s, a.x, a.x_stride,
                       a.topk_ids, a.expert_map, a.top_k, a.w13, a.s13, a.z13, a.zmode, a.inter, a.I, a.H, a.G, a.act,
                       a.swiglu_limit, RouteArgs{a.logits, a.logits_f32, a.E, a.renorm, a.ids_out, a.w_out});
  else if (xlds_enabled() && a.H <= 16384)
    hipLaunchKernelGGL((moe_w4_gate_up_kernel<BF, LPR, true>), g, dim3(kThreads), a.H * 2, s, a.x, a.x_stride,
                       a.topk_ids, a.expert_map, a.top_k, a.w13, a.s13, a.z13, a.zmode, a.inter, a.I, a.H, a.G, a.act,
                       a.swiglu_limit, RouteArgs{a.logits, a.logits_f32, a.E, a.renorm, a.ids_out, a.w_out});
  else
    hipLaunchKernelGGL((moe_w4_gate_up_kernel<BF, LPR>), g, dim3(kThreads), 0, s, a.x, a.x_stride, a.topk_ids,
                       a.expert_map, a.top_k, a.w13, a.s13, a.z13, a.zmode, a.inter, a.I, a.H, a.G, a.act,
                       a.swiglu_limit, RouteArgs{a.logits, a.logits_f32, a.E, a.renorm, a.ids_out, a.w_out});
}

template <bool BF, int LPR>
void launch_down(const MoeW4& a, hipStream_t s) {
  const dim3 g((a.H + rows_per_block<LPR>() - 1) / rows_per_block<LPR>(), a.T);
  hipLaunchKernelGGL((moe_w4_down_kernel<BF, LPR>), g, dim3(kThreads), 0, s, a.inter, a.topk_ids, a.topk_w,
                     a.expert_map, a.top_k, a.w2, a.s2, a.z2, a.zmode, a.out, a.out_stride, a.I, a.H, a.G);
}

template <bool BF, int LPR>
void launch_down_spw(const MoeW4& a, hipStream_t s) {
  const dim3 g((a.H + 32 / LPR - 1) / (32 / LPR), a.T);
  hipLaunchKernelGGL((moe_w4_down_spw_kernel<BF, LPR>), g, dim3(kThreads), 0, s, a.inter, a.topk_ids, a.topk_w,
                     a.expert_map, a.top_k, a.w2, a.s2, a.z2, a.zmode, a.out, a.out_stride, a.I, a.H, a.G);
}

template <bool BF, int LPR>
void launch_gate_up_dedup(const MoeW4& a, const std::uint16_t* xf16, std::int64_t x_stride, int pairs, hipStream_t s) {
  const dim3 g((a.I + rows_per_block<LPR>() - 1) / rows_per_block<LPR>(), pairs);
  if (pairs <= 64) {
    hipLaunchKernelGGL((moe_w4_gate_up_dedup_kernel<BF, LPR, false>), g, dim3(kThreads), 0, s, xf16, x_stride,
                       a.topk_ids, a.expert_map, a.top_k, pairs, a.w13, a.s13, a.z13, a.zmode, a.inter, a.I, a.H, a.G,
                       a.act, a.swiglu_limit);
  } else {
    hipLaunchKernelGGL((moe_w4_gate_up_dedup_kernel<BF, LPR, true>), g, dim3(kThreads), 0, s, xf16, x_stride,
                       a.topk_ids, a.expert_map, a.top_k, pairs, a.w13, a.s13, a.z13, a.zmode, a.inter, a.I, a.H, a.G,
                       a.act, a.swiglu_limit);
  }
}

template <bool BF, int LPR>
void launch_down_dedup(const MoeW4& a, int pairs, hipStream_t s) {
  const dim3 g((a.H + rows_per_block<LPR>() - 1) / rows_per_block<LPR>(), pairs);
  if (pairs <= 64) {
    hipLaunchKernelGGL((moe_w4_down_dedup_kernel<BF, LPR, false>), g, dim3(kThreads), 0, s, a.inter, a.topk_ids,
                       a.expert_map, pairs, a.w2, a.s2, a.z2, a.zmode, a.down_part, a.I, a.H, a.G);
  } else {
    hipLaunchKernelGGL((moe_w4_down_dedup_kernel<BF, LPR, true>), g, dim3(kThreads), 0, s, a.inter, a.topk_ids,
                       a.expert_map, pairs, a.w2, a.s2, a.z2, a.zmode, a.down_part, a.I, a.H, a.G);
  }
}

int env_int(const char* name, int dflt) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::atoi(v) : dflt;
}

// Tuning knobs (read at launch, i.e. once per graph capture):
//   VLLM_STRIX_W4_DEDUP    1 (default) = deduplicate unique experts for 2 <= T <= 12 (pairs <= 96)
//   VLLM_STRIX_MOE_GU_LPR  gate_up lanes per row (0 = by K)
//   VLLM_STRIX_MOE_DN      down variant: 0 = default, 4/8/16/32 = serial-slot kernel with that LPR,
//                          104/108/116/132 = slot-parallel kernel with LPR = value - 100
//   VLLM_STRIX_MOE_PHASE   benchmark only: 1 = gate_up only, 2 = down only
template <bool BF>
void launch_moe(const MoeW4& a_in, hipStream_t s) {
  MoeW4 a = a_in;
  if (a.logits) {  // down reads the routing gate_up published
    a.topk_ids = a.ids_out;
    a.topk_w = a.w_out;
  }
  const int phase = env_int("VLLM_STRIX_MOE_PHASE", 0);
  const int pairs = a.T * a.top_k;
  const bool use_dedup =
      (phase == 0) && !a.logits && a.down_part != nullptr && a.T >= 2 && a.T <= 12 && pairs <= 128 &&
      env_int("VLLM_STRIX_W4_DEDUP", 1) != 0;
  if (use_dedup) {
    const std::uint16_t* xf16 = a.x;
    std::int64_t x_stride = a.x_stride;
    if constexpr (BF) {
      auto* dst = reinterpret_cast<std::uint16_t*>(a.down_part);
      hipLaunchKernelGGL(w4_x_to_f16_kernel, dim3((a.T * a.H + kThreads - 1) / kThreads), dim3(kThreads), 0, s, a.x,
                         a.x_stride, dst, a.T, a.H);
      xf16 = dst;
      x_stride = a.H;
    }
    int gl = env_int("VLLM_STRIX_MOE_GU_LPR", 0);
    if (gl == 0) gl = pick_lpr(a.H);
    switch (gl) {
      case 32: launch_gate_up_dedup<BF, 32>(a, xf16, x_stride, pairs, s); break;
      case 16: launch_gate_up_dedup<BF, 16>(a, xf16, x_stride, pairs, s); break;
      case 4: launch_gate_up_dedup<BF, 4>(a, xf16, x_stride, pairs, s); break;
      default: launch_gate_up_dedup<BF, 8>(a, xf16, x_stride, pairs, s); break;
    }
    int dn = env_int("VLLM_STRIX_MOE_DN", 0);
    if (dn == 0) dn = pick_lpr(a.I);
    if (dn >= 100) dn -= 100;
    switch (dn) {
      case 32: launch_down_dedup<BF, 32>(a, pairs, s); break;
      case 16: launch_down_dedup<BF, 16>(a, pairs, s); break;
      case 4: launch_down_dedup<BF, 4>(a, pairs, s); break;
      default: launch_down_dedup<BF, 8>(a, pairs, s); break;
    }
    hipLaunchKernelGGL(moe_w4_combine_kernel<BF>, dim3((a.H + kThreads - 1) / kThreads, a.T), dim3(kThreads), 0, s,
                       a.down_part, a.topk_w, a.top_k, a.out, a.out_stride, a.H);
    return;
  }
  if (phase != 2) {
    int gl = env_int("VLLM_STRIX_MOE_GU_LPR", 0);
    if (gl == 0) gl = pick_lpr(a.H);
    switch (gl) {
      case 32: launch_gate_up<BF, 32>(a, s); break;
      case 16: launch_gate_up<BF, 16>(a, s); break;
      case 4: launch_gate_up<BF, 4>(a, s); break;
      default: launch_gate_up<BF, 8>(a, s); break;
    }
  }
  if (phase == 1) return;
  int dn = env_int("VLLM_STRIX_MOE_DN", 0);
  if (dn == 0) dn = pick_lpr(a.I);
  switch (dn) {
    case 32: launch_down<BF, 32>(a, s); break;
    case 16: launch_down<BF, 16>(a, s); break;
    case 4: launch_down<BF, 4>(a, s); break;
    case 104: launch_down_spw<BF, 4>(a, s); break;
    case 108: launch_down_spw<BF, 8>(a, s); break;
    case 116: launch_down_spw<BF, 16>(a, s); break;
    case 132: launch_down_spw<BF, 32>(a, s); break;
    default: launch_down<BF, 8>(a, s); break;
  }
}

void validate(int K, int G) {
  if (K % kKPerLane != 0 || G % kKPerLane != 0 || K % G != 0)
    throw std::invalid_argument("strix_kernels: w4 needs K and group size multiples of 32 and K % G == 0");
}

}  // namespace

template <bool BF, int MT, bool X_F16 = false>
void launch_gemv_rr(const W4Gemv& a, hipStream_t s) {
  constexpr int RR = (MT >= 5) ? 2 : kRR;
  constexpr int kRowsPerBlock = (kThreads / 32) * RR;
  const std::int64_t ldw = a.ldw > 0 ? a.ldw : a.K / 2;
  const dim3 grid((a.N + kRowsPerBlock - 1) / kRowsPerBlock, (a.M + MT - 1) / MT, a.groups > 0 ? a.groups : 1);
  hipLaunchKernelGGL((w4_gemv_rr_kernel<BF, MT, X_F16, RR>), grid, dim3(kThreads), 0, s, a.x, a.x_stride, a.w, a.scales,
                     a.zeros, a.zmode, a.bias, a.out, a.out_stride, a.M, a.N, a.K, a.G, ldw);
}

void w4_gemv(const W4Gemv& a, hipStream_t s) {
  validate(a.K, a.G);
  if (a.M <= 0) return;
  const std::int64_t ldw = a.ldw > 0 ? a.ldw : a.K / 2;
  // 1-2 tokens: one row per lane group (tuned lanes per row). 3+ tokens: either the same kernel
  // with up to 8 tokens per pass, or the row-reuse kernel (wins by 7-30% when K >= 4096 and
  // K % kKPerStepRR == 0, while tuned GEMV stays faster on small-K projections like wq_b K=1536).
  static const char* rr_env = nullptr;
  rr_env = std::getenv("VLLM_STRIX_W4_RR_MIN");
  const bool rr_explicit = (rr_env && *rr_env);
  const int rr_min = rr_explicit ? std::atoi(rr_env) : 4;
  const bool use_rr = (a.M >= rr_min) && (rr_explicit || (a.K >= 4096 && (a.K % kKPerStepRR == 0)));
#define STRIX_GEMV(MT)                                       \
  if (a.bf16) {                                              \
    if (a.x_f16) launch_gemv<true, MT, true>(a, s);          \
    else launch_gemv<true, MT, false>(a, s);                 \
  } else {                                                   \
    launch_gemv<false, MT, true>(a, s);                      \
  }
#define STRIX_GEMV_RR(MT)                                    \
  if (a.bf16) {                                              \
    if (a.x_f16) launch_gemv_rr<true, MT, true>(a, s);       \
    else launch_gemv_rr<true, MT, false>(a, s);              \
  } else {                                                   \
    launch_gemv_rr<false, MT, true>(a, s);                   \
  }
  static const int nr_env = [] {
    const char* v = std::getenv("VLLM_STRIX_W4_NR");
    return (v && *v) ? std::atoi(v) : 1;
  }();
  const int nr_dyn = [] {
    const char* v = std::getenv("VLLM_STRIX_W4_NR_DYN");  // benchmark only: re-read every call
    return (v && *v) ? std::atoi(v) : 0;
  }();
  const int nr = nr_dyn ? nr_dyn : nr_env;
  if (a.M == 1 && nr > 1 && a.groups <= 1 && a.x_stride >= 0 && a.out_stride >= 0) {
    const int lpr = pick_lpr(a.K);
#define STRIX_NR(LPRV, NRV)                                                                                     \
  {                                                                                                             \
    constexpr int gpb = (kThreads / 32) * (32 / LPRV);                                                         \
    const dim3 grid((a.N + gpb * NRV - 1) / (gpb * NRV));                                                     \
    if (a.bf16)                                                                                                 \
      hipLaunchKernelGGL((w4_gemv_nr_kernel<true, LPRV, NRV>), grid, dim3(kThreads), 0, s, a.x, a.w, a.scales, \
                         a.zeros, a.zmode, a.bias, a.out, a.N, a.K, a.G, ldw);                                 \
    else                                                                                                        \
      hipLaunchKernelGGL((w4_gemv_nr_kernel<false, LPRV, NRV>), grid, dim3(kThreads), 0, s, a.x, a.w, a.scales, \
                         a.zeros, a.zmode, a.bias, a.out, a.N, a.K, a.G, ldw);                                 \
  }
    if (lpr == 32 && nr == 2) STRIX_NR(32, 2)
    else if (lpr == 32) STRIX_NR(32, 4)
    else if (lpr == 16 && nr == 2) STRIX_NR(16, 2)
    else if (lpr == 16) STRIX_NR(16, 4)
    else if (nr == 2) STRIX_NR(8, 2)
    else STRIX_NR(8, 4)
#undef STRIX_NR
    check_launch("w4_gemv");
    return;
  }
  if (a.M == 1) {
    STRIX_GEMV(1)
  } else if (a.M == 2) {
    STRIX_GEMV(2)
  } else if (!use_rr) {
    if (a.M <= 4) {
      STRIX_GEMV(4)
    } else if (a.M == 5 || a.M == 10) {
      STRIX_GEMV(5)
    } else if (a.M == 6) {
      STRIX_GEMV(6)
    } else if (a.M == 9) {
      STRIX_GEMV(9)
    } else {
      STRIX_GEMV(8)
    }
  } else if (a.M <= 4) {
    STRIX_GEMV_RR(4)
  } else if (a.M == 5 || a.M == 10) {
    STRIX_GEMV_RR(5)
  } else if (a.M == 6) {
    STRIX_GEMV_RR(6)
  } else if (a.M == 9) {
    STRIX_GEMV_RR(9)
  } else {
    STRIX_GEMV_RR(8)  // MT=16 spills to scratch; more than 9 tokens run several passes
  }
#undef STRIX_GEMV
#undef STRIX_GEMV_RR
  check_launch("w4_gemv");
}

void moe_w4(const MoeW4& a, hipStream_t s) {
  validate(a.H, a.G);
  validate(a.I, a.G);
  if (a.logits && (a.E <= 0 || a.E > 32 * kRouteMaxPerLane || a.top_k > kRouteMaxK || !a.ids_out || !a.w_out))
    throw std::invalid_argument("strix_kernels: moe_w4 fused routing needs E <= 256, top_k <= 8 and outputs");
  if (a.T <= 0) return;
  if (a.bf16) launch_moe<true>(a, s);
  else launch_moe<false>(a, s);
  check_launch("moe_w4");
}

void w4_dequant(const std::uint8_t* w, const std::uint16_t* scales, const std::uint8_t* zeros, int zmode,
                std::uint16_t* out, int N, int K, int G, bool bf16, hipStream_t s, std::int64_t ldw) {
  validate(K, G);
  if (ldw <= 0) ldw = K / 2;
  const std::int64_t words = static_cast<std::int64_t>(N) * (K / 8);
  const dim3 grid(static_cast<unsigned>((words + kThreads - 1) / kThreads));
  if (bf16)
    hipLaunchKernelGGL(w4_dequant_kernel<true>, grid, dim3(kThreads), 0, s, w, scales, zeros, zmode, out, N, K, G, ldw);
  else
    hipLaunchKernelGGL(w4_dequant_kernel<false>, grid, dim3(kThreads), 0, s, w, scales, zeros, zmode, out, N, K, G, ldw);
  check_launch("w4_dequant");
}


void w4_tune(int variant, const std::uint16_t* x, const std::uint8_t* w, const std::uint16_t* scales,
             const std::uint8_t* zeros, std::uint16_t* out, int N, int K, int G, hipStream_t s) {
  // variant = LPR*100 + INF*10 + NT
  const int lpr = variant / 100, inf = (variant / 10) % 10, nt = variant % 10;
#define T(L, I, N_)                                                                                   \
  if (lpr == L && inf == I && nt == N_) {                                                             \
    constexpr int rpb = (kThreads / 32) * (32 / L);                                                   \
    hipLaunchKernelGGL((w4_tune_kernel<false, L, I, N_ != 0>), dim3((N + rpb - 1) / rpb), dim3(kThreads), 0, s, x, w, \
                       scales, zeros, out, N, K, G);                                                  \
    check_launch("w4_tune");                                                                          \
    return;                                                                                           \
  }
  T(8, 4, 0) T(8, 4, 1) T(8, 8, 0) T(8, 8, 1) T(16, 4, 0) T(16, 4, 1) T(16, 8, 0) T(16, 8, 1)
  T(32, 2, 0) T(32, 2, 1) T(32, 4, 0) T(32, 4, 1) T(4, 4, 0) T(4, 8, 0) T(8, 2, 0) T(16, 2, 0)
#undef T
  throw std::invalid_argument("w4_tune: unknown variant " + std::to_string(variant));
}

void read_bw(const std::uint8_t* p, std::uint64_t bytes, std::uint32_t* sink, int blocks, bool nt, hipStream_t s) {
  if (nt)
    hipLaunchKernelGGL(read_bw_kernel<true>, dim3(blocks), dim3(kThreads), 0, s, p, bytes, sink);
  else
    hipLaunchKernelGGL(read_bw_kernel<false>, dim3(blocks), dim3(kThreads), 0, s, p, bytes, sink);
  check_launch("read_bw");
}

}  // namespace strix_kernels
