// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 sparse-attention indexer, paged FP8 MQA logits on gfx1151 (K5 decode part).
// Same result as vLLM's fp8_paged_mqa_logits_torch(shuffled=...), graph-capturable (zero host syncs):
//   logits[r][n] = kscale[n] * sum_h w[r][h] * relu(q[r][h] . k[n])   for n < limit(r), else -inf
// Cache block: block_size * D FP8-E4M3 values (16x16 SHUFFLE tiles when block_size > 1), then block_size
// fp32 scales. q is FP8-E4M3 [B][next_n][H][D]. Row r = b * next_n + j; limit(r) = ctx[b] - next_n + 1 + j
// for per-sequence context lengths, or ctx[b][j] when given per row.
//
// v3 (RDNA3.5 WMMA + packed uint4 K-in-VGPRs + conflict-free LDS Q + fused next_n + early-out):
//   - Fuses all `next_n` verify rows of batch item `b` into one block so each key k[n] is loaded ONCE
//     across all speculative verify tokens (5x less KV bandwidth for DSpark k=4).
//   - Stores each wave's 16 keys as packed uint4 FP8 in VGPRs (32 VGPRs instead of 64 for unpacked
//     FP16) and runs the 4-op branchless fp8_to_f16x2 on the fly inside the WMMA K-loop, keeping
//     VGPR usage low for high wave occupancy while hiding unpack behind WMMA latency.
//   - Pads shared Q row stride to (D/2 + 4) dwords (68 for D=128) to eliminate 16-way LDS bank
//     conflicts on ds_load_b128.
//   - Early-outs before loading Q or K when `n0 >= max_limit` (avoids ~150-210 MiB/step of dead -inf
//     writes across 262K max_model_len; callers only read [0, seq_len)).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "kernels.hpp"
#include "third_party/radiance/halo_wmma.h"

namespace strix_kernels {
namespace {

constexpr int kWaves = 8;
constexpr int kThreads = kWaves * 32;  // 256 threads
constexpr int kBN = kWaves * 16;       // 128 keys per block (16 keys per wave)
constexpr int kMaxH = 64;
constexpr int kMaxD = 128;
constexpr int kMaxQSRow = (kMaxD / 2) + 4;  // +4 dword pad eliminates 16-way ds_load_b128 bank conflicts

int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::atoi(v) : fallback;
}

// Branchless FP8-E4M3 (OCP, fn) x4 bytes -> two packed f16x2 dwords, exact value * 2^-8
// (normal and subnormal codes alike; requires FP16 denormals enabled, the gfx11 HIP default).
__device__ __forceinline__ void fp8_to_f16x2(std::uint32_t w, std::uint32_t& p01, std::uint32_t& p23) {
  p01 = ((w & 0x80u) << 8) | ((w & 0x7Fu) << 7) | ((w & 0x8000u) << 16) | ((w & 0x7F00u) << 15);
  p23 = ((w >> 8) & 0x8000u) | ((w >> 9) & 0x3F80u) | (w & 0x80000000u) | ((w & 0x7F000000u) >> 1);
}

__device__ __forceinline__ v16hf unpack_k16(uint4 v) {
  std::uint32_t u[8];
  fp8_to_f16x2(v.x, u[0], u[1]);
  fp8_to_f16x2(v.y, u[2], u[3]);
  fp8_to_f16x2(v.z, u[4], u[5]);
  fp8_to_f16x2(v.w, u[6], u[7]);
  return halo::mk<v16hf>(u);
}

template <int kDTilesFixed>
__global__ __launch_bounds__(kThreads) void indexer_logits_wmma_kernel(
    const std::uint8_t* __restrict__ q, const std::uint8_t* __restrict__ cache, const float* __restrict__ w,
    const std::int32_t* __restrict__ ctx, int ctx_per_row, const std::int32_t* __restrict__ block_tables,
    int bt_stride, int next_n, int H, int D, int block_size, std::int64_t block_bytes, int max_len, int shuffled,
    int clean_tail, float* __restrict__ logits) {
  const int b = blockIdx.y;
  const int n0 = blockIdx.x * kBN;

  int max_limit = 0;
  if (!ctx_per_row) {
    max_limit = ctx[b];
  } else {
    for (int j = 0; j < next_n; ++j) {
      const int lj = ctx[static_cast<std::int64_t>(b) * next_n + j];
      if (lj > max_limit) max_limit = lj;
    }
  }
  if (max_limit > max_len) max_limit = max_len;

  if (n0 >= max_limit) {
    if (!clean_tail) return;
    const float neg_inf = -__builtin_inff();
    for (int j = 0; j < next_n; ++j) {
      const std::int64_t row_off = static_cast<std::int64_t>(b * next_n + j) * max_len + n0;
      for (int i = threadIdx.x; i < kBN; i += kThreads) {
        if (n0 + i < max_len) logits[row_off + i] = neg_inf;
      }
    }
    return;
  }

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;  // 0 -> even D rows (heads), 1 -> odd D rows (heads)
  const int n_local = wave * 16 + lane16;
  const int n = n0 + n_local;
  const int d_tiles = (kDTilesFixed > 0) ? kDTilesFixed : (D >> 4);
  const int h_tiles = (H + 15) >> 4;
  const int h_pad = h_tiles << 4;

  // Load this wave's 16 keys as packed uint4 FP8 ONCE across all `next_n` verify rows (32 VGPRs).
  constexpr int kTilesMax = (kDTilesFixed > 0) ? kDTilesFixed : (kMaxD / 16);
  uint4 k_raw[kTilesMax];
  float ks_scaled = 0.f;
  const bool n_valid = n < max_limit;
  if (n_valid) {
    const int blk = block_tables[static_cast<std::int64_t>(b) * bt_stride + n / block_size];
    const int t = n % block_size;
    const std::uint8_t* base = cache + static_cast<std::int64_t>(blk) * block_bytes;
#pragma unroll
    for (int dt = 0; dt < kTilesMax; ++dt) {
      if (kDTilesFixed == 0 && dt >= d_tiles) break;
      const std::uint8_t* p = shuffled ? base + ((t >> 4) * d_tiles + dt) * 256 + (t & 15) * 16
                                       : base + static_cast<std::int64_t>(t) * D + (dt << 4);
      k_raw[dt] = *reinterpret_cast<const uint4*>(p);
    }
    ks_scaled = reinterpret_cast<const float*>(base + static_cast<std::int64_t>(block_size) * D)[t] * 65536.f;
  } else {
#pragma unroll
    for (int dt = 0; dt < kTilesMax; ++dt) {
      if (kDTilesFixed == 0 && dt >= d_tiles) break;
      k_raw[dt] = make_uint4(0, 0, 0, 0);
    }
  }

  // Shared staging for one query row: [h_pad, d_stride] as f16 pairs (padded +4 dwords/row) + [h_pad] fp32 weights.
  __shared__ std::uint32_t qs[kMaxH * kMaxQSRow];
  __shared__ float ws[kMaxH];

  const int d_words = D >> 2;         // 4 FP8 bytes per uint32
  const int d_stride = (D >> 1) + 4;  // +4 dword pad for bank-conflict-free ds_load_b128
  const int total_q_words = h_pad * d_words;

  for (int j = 0; j < next_n; ++j) {
    const int r = b * next_n + j;
    const int limit_j = ctx_per_row ? ctx[r] : (ctx[b] - next_n + 1 + j);

    for (int idx = threadIdx.x; idx < total_q_words; idx += kThreads) {
      const int h = idx / d_words;
      const int dw = idx - h * d_words;
      std::uint32_t p01 = 0, p23 = 0;
      if (h < H) {
        const std::uint32_t qw =
            *reinterpret_cast<const std::uint32_t*>(q + (static_cast<std::int64_t>(r) * H + h) * D + (dw << 2));
        fp8_to_f16x2(qw, p01, p23);
      }
      qs[h * d_stride + (dw << 1)] = p01;
      qs[h * d_stride + (dw << 1) + 1] = p23;
    }
    for (int h = threadIdx.x; h < h_pad; h += kThreads) {
      ws[h] = (h < H) ? w[static_cast<std::int64_t>(r) * H + h] : 0.f;
    }
    __syncthreads();

    // WMMA over pairs of head tiles with on-the-fly FP8->FP16 unpack (reuses unpacked k across d0 and d1).
    float acc = 0.f;
    for (int ht = 0; ht < h_tiles; ht += 2) {
      const int h0 = ht << 4;
      const bool has_h1 = (ht + 1) < h_tiles;
      v8f d0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      v8f d1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const std::uint32_t* q0_row = qs + (h0 + lane16) * d_stride;
      const std::uint32_t* q1_row = qs + (h0 + 16 + lane16) * d_stride;
#pragma unroll
      for (int dt = 0; dt < kTilesMax; ++dt) {
        if (kDTilesFixed == 0 && dt >= d_tiles) break;
        const int off = dt << 3;
        const v16hf kf = unpack_k16(k_raw[dt]);
        d0 = halo::mma(halo::mk_ldg<v16hf>(q0_row + off), kf, d0);
        if (has_h1) d1 = halo::mma(halo::mk_ldg<v16hf>(q1_row + off), kf, d1);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc += ws[h0 + (e << 1) + half] * fmaxf(d0[e], 0.f);
        if (has_h1) acc += ws[h0 + 16 + (e << 1) + half] * fmaxf(d1[e], 0.f);
      }
    }
    acc += halo::swap16(acc);

    if (half == 0 && n < max_len) {
      if (n < limit_j) {
        logits[static_cast<std::int64_t>(r) * max_len + n] = acc * ks_scaled;
      } else if (n < max_limit || clean_tail) {
        logits[static_cast<std::int64_t>(r) * max_len + n] = -__builtin_inff();
      }
    }
    if (j + 1 < next_n) __syncthreads();
  }
}

}  // namespace

void indexer_logits(const std::uint8_t* q, const std::uint8_t* cache, const float* w, const std::int32_t* ctx,
                    bool ctx_per_row, const std::int32_t* block_tables, int bt_stride, int B, int next_n, int H, int D,
                    int block_size, std::int64_t block_bytes, int max_len, bool shuffled, float* logits,
                    hipStream_t s) {
  if (H > kMaxH || D > kMaxD || D % 16 != 0) throw std::runtime_error("indexer_logits: unsupported H/D");
  if (shuffled && block_size % 16 != 0) throw std::runtime_error("indexer_logits: shuffled needs block_size % 16");
  const int clean_tail = env_int("VLLM_STRIX_INDEXER_CLEAN", 0) != 0 ? 1 : 0;
  const dim3 grid((max_len + kBN - 1) / kBN, B);
  if (D == 128) {
    hipLaunchKernelGGL((indexer_logits_wmma_kernel<8>), grid, dim3(kThreads), 0, s, q, cache, w, ctx,
                       ctx_per_row ? 1 : 0, block_tables, bt_stride, next_n, H, D, block_size, block_bytes, max_len,
                       shuffled ? 1 : 0, clean_tail, logits);
  } else {
    hipLaunchKernelGGL((indexer_logits_wmma_kernel<0>), grid, dim3(kThreads), 0, s, q, cache, w, ctx,
                       ctx_per_row ? 1 : 0, block_tables, bt_stride, next_n, H, D, block_size, block_bytes, max_len,
                       shuffled ? 1 : 0, clean_tail, logits);
  }
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("indexer_logits: ") + hipGetErrorString(e));
}

}  // namespace strix_kernels
