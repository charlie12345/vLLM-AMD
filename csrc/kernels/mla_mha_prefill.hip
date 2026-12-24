// SPDX-License-Identifier: Apache-2.0
// High-occupancy, zero-spill RDNA 3.5 (gfx1151) WMMA causal/SWA MHA prefill for MLA models
// with QK_NOPE=192, QK_ROPE=64 (QK=256), V=256, BF16 inputs/output, and native learnable sinks.
//
// Reads K_nope[0:192] and V[192:448] directly from the kv_b_proj output [klen, H, 448]
// and shared K_rope [klen, 64] without any intermediate split/concat/expand copies.
//
// High-occupancy 64-token geometry (8 waves = 256 threads, 64 query tokens x 1 head per WG):
//   - 2 wave-groups (wm = 0..1) x 4 dim-quarters (wq = 0..3, 64 dims each).
//   - Each wave handles MT=2 tiles of 16 query tokens (= 32 tokens/group -> 64 tokens/WG, 64x KV reuse!).
//   - Single-buffered LDS: sK[16 x 264] (8.4 KB) + sV[16 x 264] (8.4 KB) + sST[2][4][256] (8.2 KB)
//     = 25.1 KB < 32 KB -> 2 WGs/CU (16 waves/CU)!
//   - Grid (H, cdiv(qlen, 64)): adjacent workgroups process adjacent heads of the same key rows.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "third_party/radiance/halo_wmma.h"

namespace strix_kernels {
namespace {

constexpr int kQkNope = 192;
constexpr int kQkRope = 64;
constexpr int kQkDim = kQkNope + kQkRope;  // 256
constexpr int kKB = 16;                    // keys per tile
constexpr int kMT = 2;                     // 16-token tiles per wave -> 64 tokens/WG
constexpr int kWaves = 8;
constexpr int kThreads = kWaves * 32;      // 256
constexpr int kKS = kQkDim + 8;            // 264 bf16 (16 B aligned, bank-conflict-free)
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ v16bf zero_bf16_frag() {
  uint32_t z[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  return halo::mk<v16bf>(z);
}

__global__ __launch_bounds__(kThreads, 2) void mla_mha_prefill_256_bf16_kernel(
    const std::uint16_t* __restrict__ q, std::int64_t q_tok, std::int64_t q_head,
    const std::uint16_t* __restrict__ kv_b, std::int64_t kv_tok, std::int64_t kv_head,
    const std::uint16_t* __restrict__ k_pe, std::int64_t kpe_tok,
    const float* __restrict__ sinks,
    std::uint16_t* __restrict__ out, std::int64_t o_tok, std::int64_t o_head,
    int qlen, int klen, int H, int ctx_len, int window, float scale_log2e) {
  __shared__ alignas(16) std::uint16_t sK[kKB * kKS];
  __shared__ alignas(16) std::uint16_t sV[kKB * kKS];
  // 2 wave-groups x 2 token-tiles x 3 slots x 256 floats = 12288 B (total LDS = 29184 B < 32 KB).
  // Phase A: wq in {1,2,3} stores st[mt] into sST[wm][mt][wq - 1].
  // Phase B: wq == 0 writes packed P^T into sST[wm][mt][0] and alpha into sST[wm][mt][1][0..31].
  __shared__ alignas(16) float sST[2][kMT][3][256];

  const int head = static_cast<int>(blockIdx.x);
  const int tok_base = static_cast<int>(blockIdx.y) * (32 * kMT);  // 64 tokens/WG
  if (tok_base >= qlen || head >= H) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int wm = wave >> 2;  // 0..1
  const int wq = wave & 3;   // 0..3 (64 dims each)
  const int half = lane >> 4;
  const int col = halo::b_col(lane);

  int tok[kMT];
  bool col_ok[kMT];
  int qpos[kMT];
  v16bf qf[kMT][4];
  v8f oacc[kMT][4];
  float m_run[kMT];
  float l_run[kMT];

#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    tok[mt] = tok_base + (wm * kMT + mt) * 16 + col;
    col_ok[mt] = tok[mt] < qlen;
    qpos[mt] = ctx_len + tok[mt];
    m_run[mt] = -INFINITY;
    l_run[mt] = 0.f;
    if (col_ok[mt]) {
      const std::uint16_t* qp =
          q + static_cast<std::int64_t>(tok[mt]) * q_tok + static_cast<std::int64_t>(head) * q_head + wq * 64;
#pragma unroll
      for (int c = 0; c < 4; ++c) qf[mt][c] = halo::mk_ldg<v16bf>(qp + c * 16);
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) qf[mt][c] = zero_bf16_frag();
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) oacc[mt][c] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  }

  const int first_qpos = ctx_len + tok_base;
  const int last_tok = min(qlen, tok_base + 32 * kMT) - 1;
  const int last_qpos = ctx_len + last_tok;
  const int min_key = (window > 0) ? max(0, first_qpos - window + 1) : 0;
  const int max_key = min(klen - 1, last_qpos);
  const int tile_start = min_key / kKB;
  const int tile_end = (max_key >= min_key) ? (max_key / kKB + 1) : tile_start;

  const std::uint16_t* kv_h = kv_b + static_cast<std::int64_t>(head) * kv_head;
  const int kr = halo::a_row(lane);
  const int d_base = wq * 64 + kr;

  const int k_p0 = tid >> 5;
  const int dc_p0 = tid & 31;
  const int k_p1 = (tid + kThreads) >> 5;
  const int dc_p1 = (tid + kThreads) & 31;

  for (int tile = tile_start; tile < tile_end; ++tile) {
    const int k0 = tile * kKB;

    // 1) Coalesced 16-byte global loads -> coalesced 16-byte LDS stores (64x KV reuse!).
    {
      const int kpos0 = k0 + k_p0;
      uint4 kv0 = {0, 0, 0, 0}, vv0 = {0, 0, 0, 0};
      if (kpos0 < klen) {
        const std::uint16_t* row0 = kv_h + static_cast<std::int64_t>(kpos0) * kv_tok;
        kv0 = (dc_p0 < 24)
                  ? *reinterpret_cast<const uint4*>(row0 + dc_p0 * 8)
                  : *reinterpret_cast<const uint4*>(k_pe + static_cast<std::int64_t>(kpos0) * kpe_tok + (dc_p0 - 24) * 8);
        vv0 = *reinterpret_cast<const uint4*>(row0 + kQkNope + dc_p0 * 8);
      }
      const int kpos1 = k0 + k_p1;
      uint4 kv1 = {0, 0, 0, 0}, vv1 = {0, 0, 0, 0};
      if (kpos1 < klen) {
        const std::uint16_t* row1 = kv_h + static_cast<std::int64_t>(kpos1) * kv_tok;
        kv1 = (dc_p1 < 24)
                  ? *reinterpret_cast<const uint4*>(row1 + dc_p1 * 8)
                  : *reinterpret_cast<const uint4*>(k_pe + static_cast<std::int64_t>(kpos1) * kpe_tok + (dc_p1 - 24) * 8);
        vv1 = *reinterpret_cast<const uint4*>(row1 + kQkNope + dc_p1 * 8);
      }
      *reinterpret_cast<uint4*>(&sK[k_p0 * kKS + dc_p0 * 8]) = kv0;
      *reinterpret_cast<uint4*>(&sK[k_p1 * kKS + dc_p1 * 8]) = kv1;
      *reinterpret_cast<uint4*>(&sV[k_p0 * kKS + dc_p0 * 8]) = vv0;
      *reinterpret_cast<uint4*>(&sV[k_p1 * kKS + dc_p1 * 8]) = vv1;
    }
    __syncthreads();

    // 2) Compute both MT=2 token tiles' QK WMMAs loading each sK fragment ONCE!
    v8f st[kMT];
    st[0] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    st[1] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    const std::uint16_t* krow = &sK[kr * kKS + wq * 64];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const v16bf kf = halo::mk_ldg<v16bf>(krow + c * 16);
      st[0] = halo::mma(kf, qf[0][c], st[0]);
      st[1] = halo::mma(kf, qf[1][c], st[1]);
    }

    // 3) Reduce & softmax BOTH mt=0 and mt=1 in a single barrier pair (only 3 syncs/tile total!).
    if (wq != 0) {
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) sST[wm][mt][wq - 1][e * 32 + lane] = st[mt][e];
      }
    }
    __syncthreads();

    if (wq == 0) {
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt) {
        float mx = -INFINITY;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int idx = e * 32 + lane;
          const float sum_score = st[mt][e] + sST[wm][mt][0][idx] + sST[wm][mt][1][idx] + sST[wm][mt][2][idx];
          const int key = k0 + 2 * e + half;
          const bool vis = col_ok[mt] && (key < klen) && (key <= qpos[mt]) && (window <= 0 || key > qpos[mt] - window);
          const float v = vis ? (sum_score * scale_log2e) : -INFINITY;
          st[mt][e] = v;
          mx = fmaxf(mx, v);
        }
        mx = fmaxf(mx, halo::swap16(mx));
        const float m_new = fmaxf(m_run[mt], mx);
        const float a = (m_run[mt] == -INFINITY || m_new == -INFINITY) ? 0.f : exp2f(m_run[mt] - m_new);
        float psum = 0.f;
        float p[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          p[e] = (m_new == -INFINITY || st[mt][e] == -INFINITY) ? 0.f : exp2f(st[mt][e] - m_new);
          psum += p[e];
        }
        psum += halo::swap16(psum);
        l_run[mt] = l_run[mt] * a + psum;
        m_run[mt] = m_new;
        sST[wm][mt][1][lane] = a;
        std::uint32_t* sPF = reinterpret_cast<std::uint32_t*>(&sST[wm][mt][0][0]);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float mine = p[e];
          const float other = halo::swap16(p[e]);
          const float k_even = (half == 0) ? mine : other;
          const float k_odd = (half == 0) ? other : mine;
          sPF[e * 32 + lane] = halo::pk_bf16(k_even, k_odd);
        }
      }
    }
    __syncthreads();

    // 4) Rescale O and accumulate V^T loading each sV fragment ONCE for both mt=0 & mt=1!
    v16bf pf[kMT];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const float a = sST[wm][mt][1][lane];
      if (__ballot(a != 1.f) != 0) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
          for (int e = 0; e < 8; ++e) oacc[mt][c][e] *= a;
        }
      }
      const std::uint32_t* sPF = reinterpret_cast<const std::uint32_t*>(&sST[wm][mt][0][0]);
      std::uint32_t pk[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) pk[e] = sPF[e * 32 + lane];
      pf[mt] = halo::mk<v16bf>(pk);
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = d_base + c * 16;
      std::uint32_t vw[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint16_t v0 = sV[(2 * i) * kKS + d];
        const std::uint16_t v1 = sV[(2 * i + 1) * kKS + d];
        vw[i] = static_cast<std::uint32_t>(v0) | (static_cast<std::uint32_t>(v1) << 16);
      }
      const v16bf vf = halo::mk<v16bf>(vw);
      oacc[0][c] = halo::mma(vf, pf[0], oacc[0][c]);
      oacc[1][c] = halo::mma(vf, pf[1], oacc[1][c]);
    }
    __syncthreads();
  }

  // 5) Finalize with optional learnable attention sink and write BF16 output.
  if (wq == 0) {
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      float inv_l = 0.f;
      if (col_ok[mt]) {
        float m_final = m_run[mt];
        float l_final = l_run[mt];
        float scale_o = 1.f;
        if (sinks != nullptr) {
          const float sink_log2 = sinks[head] * kLog2E;
          m_final = fmaxf(m_run[mt], sink_log2);
          const float alpha_s = (m_run[mt] == -INFINITY) ? 0.f : exp2f(m_run[mt] - m_final);
          l_final = l_run[mt] * alpha_s + exp2f(sink_log2 - m_final);
          scale_o = alpha_s;
        }
        inv_l = (l_final > 0.f) ? (scale_o / l_final) : 0.f;
      }
      sST[wm][mt][1][lane] = inv_l;
    }
  }
  __syncthreads();

#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    if (col_ok[mt]) {
      const float inv_l = sST[wm][mt][1][lane];
      std::uint16_t* op =
          out + static_cast<std::int64_t>(tok[mt]) * o_tok + static_cast<std::int64_t>(head) * o_head + wq * 64;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          op[c * 16 + halo::d_row(lane, e)] = halo::f32_to_bf16(oacc[mt][c][e] * inv_l);
        }
      }
    }
  }
}

void check_err(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: ") + what + ": " + hipGetErrorString(e));
}

}  // namespace

void mla_mha_prefill_256_bf16(const std::uint16_t* q, std::int64_t q_tok, std::int64_t q_head,
                              const std::uint16_t* kv_b, std::int64_t kv_tok, std::int64_t kv_head,
                              const std::uint16_t* k_pe, std::int64_t kpe_tok,
                              const float* sinks,
                              std::uint16_t* out, std::int64_t o_tok, std::int64_t o_head,
                              int qlen, int klen, int H, int ctx_len, int window, float scale, hipStream_t s) {
  if (qlen <= 0 || H <= 0) return;
  const dim3 grid(H, (qlen + 63) / 64);
  hipLaunchKernelGGL(mla_mha_prefill_256_bf16_kernel, grid, dim3(kThreads), 0, s,
                     q, q_tok, q_head, kv_b, kv_tok, kv_head, k_pe, kpe_tok, sinks,
                     out, o_tok, o_head, qlen, klen, H, ctx_len, window, scale * kLog2E);
  check_err("mla_mha_prefill_256_bf16");
}

}  // namespace strix_kernels
