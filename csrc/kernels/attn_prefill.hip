// SPDX-License-Identifier: Apache-2.0
// Causal prefill attention over vLLM's paged KV cache (ROCM_ATTN layout) with WMMA, gfx1151.
//
// Drop-in for vllm.v1.attention.ops.prefix_prefill.context_attention_fwd in the common case:
// f16/bf16, head_dim 128, no ALiBi / sliding window / sinks / FP8 cache. All keys, the context
// and the current chunk alike, are read from the paged cache (vLLM writes the chunk's K/V into it
// before attention runs).
//
// Scores are computed transposed, S^T = K Q^T, so a WMMA result column is one (token, head) pair
// and its softmax is lane-private (one lane pair per column). A fragment's 16 columns are
// 16/g tokens x the g query heads of one KV head (g = GQA group, a divisor of 16), so all
// columns share the same K/V. Each 16-key cache block is staged in LDS once per block of 8
// waves. Online softmax in f32; O^T += V^T P^T accumulates in f32.
// Fragment layout (lane -> row/col/k): radiance's measured gfx1151 layout (halo_wmma.h).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "kernels.hpp"
#include "third_party/radiance/halo_wmma.h"

namespace strix_kernels {
namespace {

constexpr int HD = 128;          // head dim
constexpr int KB = 16;           // keys per cache block == per tile
constexpr int kWaves = 8;
constexpr int kThreads = kWaves * 32;
constexpr int KS = HD + 8;       // LDS row stride for K (keys x d), 16-bit elements
constexpr int VS = KB + 8;       // LDS row stride for V^T (d x keys)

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

struct AttnArgs {
  const std::uint16_t* q;      // [tokens][Hq][HD]
  std::int64_t q_tok, q_head;  // strides (elements)
  const std::uint16_t* kc;     // [blocks][Hkv][HD/X][KB][X]
  const std::uint16_t* vc;     // [blocks][Hkv][HD][KB]
  std::int64_t kc_block, kc_head, vc_block, vc_head;
  std::int64_t kc_tok, vc_tok;      // layout 1
  const std::int32_t* block_table;  // [seqs][max_blocks]
  int bt_stride;
  const std::int32_t* q_start;      // [seqs+1]
  const std::int32_t* seq_lens;     // [seqs]
  std::uint16_t* o;                 // [tokens][Hq][HD]
  std::int64_t o_tok, o_head;
  int hq, hkv, g;                   // g = hq / hkv
  float scale;                      // softmax scale * log2(e)
};

template <bool BF, int LAYOUT>
__global__ __launch_bounds__(kThreads) void attn_prefill_kernel(AttnArgs a) {
  using Frag = std::conditional_t<BF, v16bf, v16hf>;
  __shared__ alignas(16) std::uint16_t sK[2][KB * KS];
  __shared__ alignas(16) std::uint16_t sV[2][HD * VS];

  const int s = blockIdx.z, kvh = blockIdx.y;
  const int q0 = a.q_start[s], qlen = a.q_start[s + 1] - q0;
  if (qlen <= 1) return;  // decode rows: the paged decode kernel handles them
  const int seq_len = a.seq_lens[s];
  const int ctx = seq_len - qlen;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int tpf = 16 / a.g;  // tokens per fragment
  const int tok_base = blockIdx.x * kWaves * tpf;
  if (tok_base >= qlen) return;

  // this lane's column: token (within the sequence chunk) and query head
  const int col = halo::b_col(lane);
  const int tok = tok_base + wave * tpf + col / a.g;
  const int head = kvh * a.g + col % a.g;
  const bool col_ok = tok < qlen;
  const int qpos = ctx + tok;  // absolute position: keys 0..qpos are visible

  // Q^T fragments (B operand: lane holds column = (tok, head), elements = 16 consecutive d)
  Frag qf[HD / 16];
  {
    const std::uint16_t* qp = a.q + static_cast<std::int64_t>(q0 + (col_ok ? tok : 0)) * a.q_tok +
                              static_cast<std::int64_t>(head) * a.q_head;
#pragma unroll
    for (int c = 0; c < HD / 16; ++c) qf[c] = halo::mk_ldg<Frag>(qp + c * 16);
  }
  v8f oacc[HD / 16];
#pragma unroll
  for (int c = 0; c < HD / 16; ++c) oacc[c] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  float m_run = -INFINITY, l_run = 0.f;

  // keys this block needs: up to the last visible key of its last token
  const int last_tok = min(qlen, tok_base + kWaves * tpf) - 1;
  const int nkeys = ctx + last_tok + 1;
  const int ntiles = (nkeys + KB - 1) / KB;
  const std::int32_t* bt = a.block_table + static_cast<std::int64_t>(s) * a.bt_stride;

  // staging: K tile 16 keys x 128 d (x-packed in the cache), V tile 128 d x 16 keys
  auto stage = [&](int buf, int tile) {
    const std::int64_t blk = bt[tile];
    const std::uint16_t* kb = a.kc + blk * a.kc_block + static_cast<std::int64_t>(kvh) * a.kc_head;
    const std::uint16_t* vb = a.vc + blk * a.vc_block + static_cast<std::int64_t>(kvh) * a.vc_head;
    const int t = threadIdx.x;
    if constexpr (LAYOUT == 0) {
      // K: (HD/8) chunks x 16 keys x 8 values = 256 x 16 B: one per thread
      {
        const int dchunk = t / KB, key = t % KB;
        const uint4 v = *reinterpret_cast<const uint4*>(kb + (static_cast<std::int64_t>(dchunk) * KB + key) * 8);
        *reinterpret_cast<uint4*>(&sK[buf][key * KS + dchunk * 8]) = v;
      }
      // V: 128 d x 16 keys = 256 x 16 B: one per thread
      {
        const int d = t / 2, half = t % 2;
        const uint4 v = *reinterpret_cast<const uint4*>(vb + static_cast<std::int64_t>(d) * KB + half * 8);
        *reinterpret_cast<uint4*>(&sV[buf][d * VS + half * 8]) = v;
      }
    } else {
      // token-major: key row = 128 contiguous d. 16 keys x 16 chunks of 8 d = 256 x 16 B
      const int key = t / (HD / 8), dchunk = t % (HD / 8);
      {
        const uint4 v = *reinterpret_cast<const uint4*>(kb + key * a.kc_tok + dchunk * 8);
        *reinterpret_cast<uint4*>(&sK[buf][key * KS + dchunk * 8]) = v;
      }
      {
        const uint4 v = *reinterpret_cast<const uint4*>(vb + key * a.vc_tok + dchunk * 8);
        const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
        std::uint16_t* dst = &sV[buf][(dchunk * 8) * VS + key];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          dst[(2 * i) * VS] = static_cast<std::uint16_t>(w[i]);
          dst[(2 * i + 1) * VS] = static_cast<std::uint16_t>(w[i] >> 16);
        }
      }
    }
  };

  stage(0, 0);
  __syncthreads();
  for (int tile = 0; tile < ntiles; ++tile) {
    const int cur = tile & 1;
    if (tile + 1 < ntiles) stage(cur ^ 1, tile + 1);
    // S^T tile: rows = 16 keys, cols = 16 (tok, head)
    v8f st = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int c = 0; c < HD / 16; ++c) {
      const Frag kf = halo::mk_ldg<Frag>(&sK[cur][halo::a_row(lane) * KS + c * 16]);
      st = halo::mma(kf, qf[c], st);
    }
    // mask + online softmax (base 2). This lane holds keys 2e + half of its column.
    const int half = lane >> 4;
    float mx = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int key = tile * KB + 2 * e + half;
      float v = st[e] * a.scale;
      if (!col_ok || key > qpos) v = -INFINITY;
      st[e] = v;
      mx = fmaxf(mx, v);
    }
    mx = fmaxf(mx, halo::swap16(mx));
    const float m_new = fmaxf(m_run, mx);
    const float alpha = m_run == -INFINITY ? 0.f : exp2f(m_run - m_new);
    float psum = 0.f;
    float p[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      p[e] = m_new == -INFINITY ? 0.f : exp2f(st[e] - m_new);
      psum += p[e];
    }
    psum += halo::swap16(psum);
    l_run = l_run * alpha + psum;
    m_run = m_new;
#pragma unroll
    for (int c = 0; c < HD / 16; ++c)
#pragma unroll
      for (int e = 0; e < 8; ++e) oacc[c][e] *= alpha;
    // P^T as a B fragment: this column's 16 keys in order (own keys 2e+half, partner's the rest)
    std::uint32_t pk[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float mine = p[e];
      const float other = halo::swap16(p[e]);  // partner's key 2e + (1 - half)
      const float k_even = half == 0 ? mine : other;
      const float k_odd = half == 0 ? other : mine;
      pk[e] = static_cast<std::uint32_t>(to16<BF>(k_even)) | (static_cast<std::uint32_t>(to16<BF>(k_odd)) << 16);
    }
    const Frag pf = halo::mk<Frag>(pk);
    // O^T[d][col] += V^T[d][keys] . P^T[keys][col]
#pragma unroll
    for (int c = 0; c < HD / 16; ++c) {
      const Frag vf = halo::mk_ldg<Frag>(&sV[cur][(c * 16 + halo::a_row(lane)) * VS]);
      oacc[c] = halo::mma(vf, pf, oacc[c]);
    }
    __syncthreads();
  }

  if (!col_ok) return;
  const float inv = l_run > 0.f ? 1.f / l_run : 0.f;
  std::uint16_t* op = a.o + static_cast<std::int64_t>(q0 + tok) * a.o_tok + static_cast<std::int64_t>(head) * a.o_head;
#pragma unroll
  for (int c = 0; c < HD / 16; ++c)
#pragma unroll
    for (int e = 0; e < 8; ++e) op[c * 16 + halo::d_row(lane, e)] = to16<BF>(oacc[c][e] * inv);
}

}  // namespace

void attn_prefill(const AttnPrefill& p, hipStream_t s) {
  if (p.head_dim != HD) throw std::invalid_argument("strix_kernels: attn_prefill supports head_dim 128");
  if (p.hq % p.hkv != 0 || 16 % (p.hq / p.hkv) != 0)
    throw std::invalid_argument("strix_kernels: attn_prefill needs a GQA group dividing 16");
  if (p.block_size != KB) throw std::invalid_argument("strix_kernels: attn_prefill needs cache block size 16");
  if (p.layout != 0 && p.layout != 1) throw std::invalid_argument("strix_kernels: attn_prefill layout must be 0 or 1");
  AttnArgs a{p.q, p.q_tok, p.q_head, p.kc, p.vc, p.kc_block, p.kc_head, p.vc_block, p.vc_head, p.kc_tok, p.vc_tok,
             p.block_table,
             p.bt_stride, p.q_start, p.seq_lens, p.o, p.o_tok, p.o_head, p.hq, p.hkv, p.hq / p.hkv,
             p.sm_scale * 1.4426950408889634f};
  const int tpb = kWaves * (16 / a.g);  // tokens per block
  const dim3 grid((p.max_query_len + tpb - 1) / tpb, p.hkv, p.num_seqs);
  auto k = p.layout == 0 ? (p.bf16 ? attn_prefill_kernel<true, 0> : attn_prefill_kernel<false, 0>)
                         : (p.bf16 ? attn_prefill_kernel<true, 1> : attn_prefill_kernel<false, 1>);
  hipLaunchKernelGGL(k, grid, dim3(kThreads), 0, s, a);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: attn_prefill: ") + hipGetErrorString(e));
}

}  // namespace strix_kernels
