// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 sparse-attention indexer, paged FP8 MQA logits on gfx1151 (K5 decode part).
// Same result as vLLM's fp8_paged_mqa_logits_torch(shuffled=...), but one kernel without host syncs, so the
// decode step stays CUDA-graph capturable:
//   logits[r][n] = kscale[n] * sum_h w[r][h] * relu(q[r][h] . k[n])   for n < limit(r), else -inf
// Cache block: block_size * D FP8-E4M3 values (16x16 SHUFFLE tiles when block_size > 1), then block_size
// fp32 scales. q is FP8-E4M3 [B][next_n][H][D]. Row r = b * next_n + j; limit(r) = ctx[b] - next_n + 1 + j
// for per-sequence context lengths, or ctx[b][j] when given per row. FP8 values convert exactly to f16;
// v_dot2_f32_f16 with f32 accumulation.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

typedef _Float16 h2 __attribute__((ext_vector_type(2)));

constexpr int kThreads = 256;
constexpr int kMaxH = 64;
constexpr int kMaxD = 128;

// FP8 E4M3 (OCP, fn) byte -> f16 bits, exact (bias 7 -> 15, subnormals become normal f16).
__device__ inline std::uint16_t e4m3_to_f16(std::uint32_t b) {
  const std::uint32_t s = (b & 0x80u) << 8, e = (b >> 3) & 0xFu, m = b & 0x7u;
  if (e == 0) {
    if (m == 0) return static_cast<std::uint16_t>(s);
    // m * 2^-9: normalise
    int sh = 0;
    std::uint32_t mm = m;
    while (!(mm & 0x8u)) { mm <<= 1; ++sh; }
    const std::uint32_t ef = 15 - 6 - sh;  // 2^(1-7) * (m/8) -> exponent -6 - sh
    return static_cast<std::uint16_t>(s | (ef << 10) | ((mm & 0x7u) << 7));
  }
  return static_cast<std::uint16_t>(s | ((e + 8) << 10) | (m << 7));
}

__global__ __launch_bounds__(kThreads) void indexer_logits_kernel(
    const std::uint8_t* __restrict__ q, const std::uint8_t* __restrict__ cache, const float* __restrict__ w,
    const std::int32_t* __restrict__ ctx, int ctx_per_row, const std::int32_t* __restrict__ block_tables,
    int bt_stride, int next_n, int H, int D, int block_size, std::int64_t block_bytes, int max_len, int shuffled,
    float* __restrict__ logits) {
  const int r = blockIdx.y;
  const int b = r / next_n, j = r % next_n;
  const int limit = ctx_per_row ? ctx[r] : ctx[b] - next_n + 1 + j;
  __shared__ std::uint32_t qs[kMaxH * kMaxD / 2];  // f16 pairs
  __shared__ float ws[kMaxH];
  for (int i = threadIdx.x; i < H * D / 2; i += kThreads) {
    const std::uint32_t lo = e4m3_to_f16(q[static_cast<std::int64_t>(r) * H * D + 2 * i]);
    const std::uint32_t hi = e4m3_to_f16(q[static_cast<std::int64_t>(r) * H * D + 2 * i + 1]);
    qs[i] = lo | (hi << 16);
  }
  for (int h = threadIdx.x; h < H; h += kThreads) ws[h] = w[static_cast<std::int64_t>(r) * H + h];
  __syncthreads();
  const int n = blockIdx.x * kThreads + threadIdx.x;
  if (n >= max_len) return;
  float out = -__builtin_inff();
  if (n < limit) {
    const int blk = block_tables[static_cast<std::int64_t>(b) * bt_stride + n / block_size];
    const int t = n % block_size;
    const std::uint8_t* base = cache + static_cast<std::int64_t>(blk) * block_bytes;
    // gather this token's D values (16-byte runs) into f16 pairs
    std::uint32_t kv[kMaxD / 2];
#pragma unroll
    for (int d16 = 0; d16 < kMaxD / 16; ++d16) {
      if (d16 * 16 >= D) break;
      const std::uint8_t* p = shuffled ? base + ((t / 16) * (D / 16) + d16) * 256 + (t % 16) * 16
                                       : base + static_cast<std::int64_t>(t) * D + d16 * 16;
      const uint4 v = *reinterpret_cast<const uint4*>(p);
      const std::uint32_t wd[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          const std::uint32_t b0 = (wd[i] >> (16 * k2)) & 0xFFu, b1 = (wd[i] >> (16 * k2 + 8)) & 0xFFu;
          kv[d16 * 8 + i * 2 + k2] = e4m3_to_f16(b0) | (static_cast<std::uint32_t>(e4m3_to_f16(b1)) << 16);
        }
    }
    float acc = 0.f;
    for (int h = 0; h < H; ++h) {
      float dot = 0.f;
      const std::uint32_t* qh = qs + h * (D / 2);
#pragma unroll
      for (int i = 0; i < kMaxD / 2; ++i) {
        if (2 * i >= D) break;
        dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, qh[i]), __builtin_bit_cast(h2, kv[i]), dot, false);
      }
      acc += ws[h] * fmaxf(dot, 0.f);
    }
    const float ks = reinterpret_cast<const float*>(base + static_cast<std::int64_t>(block_size) * D)[t];
    out = acc * ks;
  }
  logits[static_cast<std::int64_t>(r) * max_len + n] = out;
}

}  // namespace

void indexer_logits(const std::uint8_t* q, const std::uint8_t* cache, const float* w, const std::int32_t* ctx,
                    bool ctx_per_row, const std::int32_t* block_tables, int bt_stride, int B, int next_n, int H, int D,
                    int block_size, std::int64_t block_bytes, int max_len, bool shuffled, float* logits,
                    hipStream_t s) {
  if (H > kMaxH || D > kMaxD || D % 16 != 0) throw std::runtime_error("indexer_logits: unsupported H/D");
  if (shuffled && block_size % 16 != 0) throw std::runtime_error("indexer_logits: shuffled needs block_size % 16");
  const dim3 grid((max_len + kThreads - 1) / kThreads, B * next_n);
  hipLaunchKernelGGL(indexer_logits_kernel, grid, dim3(kThreads), 0, s, q, cache, w, ctx, ctx_per_row ? 1 : 0,
                     block_tables, bt_stride, next_n, H, D, block_size, block_bytes, max_len, shuffled ? 1 : 0, logits);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("indexer_logits: ") + hipGetErrorString(e));
}

}  // namespace strix_kernels
