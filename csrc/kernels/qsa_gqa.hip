// SPDX-License-Identifier: Apache-2.0
// Paged sparse GQA (HEAD_DIM=256, GROUP_SIZE<=16, BF16 Q/K/V) with RDNA 3.5 WMMA.
//
// Each workgroup has 8 waves (256 threads) processing one (tok, kv_head[, split]) tile.
// Partitioning HEAD_DIM=256 across 8 waves (32 dims = 2 WMMA fragments per wave) keeps
// VGPR usage ~52/thread (0 spills) and LDS 24.8 KB (2 workgroups/CU occupancy):
//   - Threads 0..15 resolve 16 paged logical indices -> (phys_page, page_off); empty tiles
//     (all -1, common during early prefill positions) are skipped immediately.
//   - All 256 threads collaboratively stage K[16][256] and V[16][256] into LDS (2 uint4s each).
//   - Each wave computes partial S^T[16 keys x 16 heads] = K_slice @ Q_slice^T (2 WMMAs)
//     and reduces across the 8 waves in sST[8][256].
//   - Every wave runs identical lane-private base-2 online softmax and updates its 32-dim
//     slice of O^T[32 x 16] += V^T_slice @ P^T (2 WMMAs).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"
#include "third_party/radiance/halo_wmma.h"

namespace strix_kernels {
namespace {

constexpr int kDim = 256;
constexpr int kKS = kDim + 8;            // 264 bf16 (16 B aligned, bank-conflict free)
constexpr int kKB = 16;                  // keys per tile
constexpr int kWaves = 8;
constexpr int kThreads = kWaves * 32;    // 256
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ v16bf zero_bf16_frag() {
  uint32_t z[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  return halo::mk<v16bf>(z);
}

template <bool SPLIT>
__global__ __launch_bounds__(kThreads) void qsa_sparse_gqa_bf16_kernel(
    const std::uint16_t* __restrict__ q, std::int64_t q_row, std::int64_t q_head,
    const std::uint16_t* __restrict__ kc, std::int64_t k_block, std::int64_t k_tok, std::int64_t k_head,
    const std::uint16_t* __restrict__ vc, std::int64_t v_block, std::int64_t v_tok, std::int64_t v_head,
    const std::int32_t* __restrict__ indices, std::int64_t idx_row,
    const std::int32_t* __restrict__ block_table, std::int64_t bt_req,
    const std::int32_t* __restrict__ token_to_req,
    int num_blocks, int page_size, int page_table_width, int num_reqs,
    int topk, int group_size, int num_heads, int num_splits, float scale_log2e,
    std::uint16_t* __restrict__ out, std::int64_t o_row, std::int64_t o_head,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l) {
  __shared__ alignas(16) std::uint16_t sK[kKB * kKS];
  __shared__ alignas(16) std::uint16_t sV[kKB * kKS];
  __shared__ alignas(16) float sST[kWaves][256];
  __shared__ std::int32_t sPhysPage[kKB];
  __shared__ std::int32_t sPageOff[kKB];
  __shared__ int sAnyValid;

  const int tok = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int split = SPLIT ? static_cast<int>(blockIdx.z) : 0;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int half = lane >> 4;
  const int col = halo::b_col(lane);
  const bool head_ok = col < group_size;
  const int head = kv_h * group_size + col;

  const int req = token_to_req[tok];
  const bool req_ok = (req >= 0 && req < num_reqs);

  const int total_tiles = (topk + kKB - 1) / kKB;
  int tile_begin = 0;
  int tile_end = total_tiles;
  if constexpr (SPLIT) {
    const int tps = (total_tiles + num_splits - 1) / num_splits;
    tile_begin = split * tps;
    tile_end = min(total_tiles, tile_begin + tps);
    if (tile_begin >= tile_end) {
      if (wave == 0 && half == 0 && head_ok) {
        const std::int64_t slot = (static_cast<std::int64_t>(tok) * num_splits + split) * num_heads + head;
        part_m[slot] = -INFINITY;
        part_l[slot] = 0.f;
      }
      return;
    }
  }

  // Load wave's 32-dim Q slice (2 WMMA fragments).
  v16bf q_frag[2];
  if (head_ok) {
    const std::uint16_t* qp = q + static_cast<std::int64_t>(tok) * q_row + static_cast<std::int64_t>(head) * q_head;
    q_frag[0] = halo::mk_ldg<v16bf>(qp + wave * 32);
    q_frag[1] = halo::mk_ldg<v16bf>(qp + wave * 32 + 16);
  } else {
    q_frag[0] = zero_bf16_frag();
    q_frag[1] = zero_bf16_frag();
  }

  v8f oacc[2];
  oacc[0] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  oacc[1] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  float m_run = -INFINITY;
  float l_run = 0.f;

  const int kr = halo::a_row(lane);
  const int d_base = wave * 32 + kr;
  const std::uint16_t* kc_h = kc + static_cast<std::int64_t>(kv_h) * k_head;
  const std::uint16_t* vc_h = vc + static_cast<std::int64_t>(kv_h) * v_head;
  const std::int32_t* idx_p = indices + static_cast<std::int64_t>(tok) * idx_row;
  const std::int32_t* bt_p = req_ok ? (block_table + static_cast<std::int64_t>(req) * bt_req) : nullptr;

  for (int tile = tile_begin; tile < tile_end; ++tile) {
    const int k0 = tile * kKB;
    if (tid < 32) {
      int phys = -1;
      int poff = 0;
      if (tid < kKB && req_ok) {
        const int pos = k0 + tid;
        if (pos < topk) {
          const int ltok = idx_p[pos];
          if (ltok >= 0) {
            const int lpage = ltok / page_size;
            if (lpage < page_table_width) {
              const int pp = bt_p[lpage];
              if (pp >= 0 && pp < num_blocks) {
                phys = pp;
                poff = ltok - lpage * page_size;
              }
            }
          }
        }
        sPhysPage[tid] = phys;
        sPageOff[tid] = poff;
      }
      const bool any = (__ballot(tid < kKB && phys >= 0) != 0ull);
      if (tid == 0) sAnyValid = any ? 1 : 0;
    }
    __syncthreads();
    if (!sAnyValid) {
      __syncthreads();
      continue;
    }

    // Collaboratively stage 16 K rows + 16 V rows (512 uint4s each = 2 uint4s/thread for K and V).
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int i = tid + iter * kThreads;
      const int k = i >> 5;        // i / 32 (256 bf16 / 8 = 32 uint4s per row)
      const int dc = i & 31;
      const int pp = sPhysPage[k];
      uint4 kv = {0, 0, 0, 0};
      uint4 vv = {0, 0, 0, 0};
      if (pp >= 0) {
        const int po = sPageOff[k];
        kv = *reinterpret_cast<const uint4*>(
            kc_h + static_cast<std::int64_t>(pp) * k_block + static_cast<std::int64_t>(po) * k_tok + dc * 8);
        vv = *reinterpret_cast<const uint4*>(
            vc_h + static_cast<std::int64_t>(pp) * v_block + static_cast<std::int64_t>(po) * v_tok + dc * 8);
      }
      *reinterpret_cast<uint4*>(&sK[k * kKS + dc * 8]) = kv;
      *reinterpret_cast<uint4*>(&sV[k * kKS + dc * 8]) = vv;
    }
    __syncthreads();

    // Partial S^T[16 keys x 16 heads] = K_slice @ Q_slice^T (2 WMMAs per wave).
    const std::uint16_t* krow = &sK[kr * kKS];
    v8f st = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    st = halo::mma(halo::mk_ldg<v16bf>(krow + wave * 32), q_frag[0], st);
    st = halo::mma(halo::mk_ldg<v16bf>(krow + wave * 32 + 16), q_frag[1], st);

#pragma unroll
    for (int e = 0; e < 8; ++e) sST[wave][e * 32 + lane] = st[e];
    __syncthreads();

#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float sum = sST[0][e * 32 + lane];
#pragma unroll
      for (int w = 1; w < kWaves; ++w) sum += sST[w][e * 32 + lane];
      st[e] = sum;
    }

    // Lane-private base-2 online softmax.
    float mx = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int k_idx = 2 * e + half;
      const float v = (head_ok && sPhysPage[k_idx] >= 0) ? (st[e] * scale_log2e) : -INFINITY;
      st[e] = v;
      mx = fmaxf(mx, v);
    }
    mx = fmaxf(mx, halo::swap16(mx));
    const float m_new = fmaxf(m_run, mx);
    const float alpha = (m_run == -INFINITY || m_new == -INFINITY) ? 0.f : exp2f(m_run - m_new);
    float psum = 0.f;
    float p[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      p[e] = (m_new == -INFINITY || st[e] == -INFINITY) ? 0.f : exp2f(st[e] - m_new);
      psum += p[e];
    }
    psum += halo::swap16(psum);
    l_run = l_run * alpha + psum;
    m_run = m_new;

#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
      for (int e = 0; e < 8; ++e) oacc[c][e] *= alpha;
    }

    uint32_t pk[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float mine = p[e];
      const float other = halo::swap16(p[e]);
      const float k_even = (half == 0) ? mine : other;
      const float k_odd = (half == 0) ? other : mine;
      pk[e] = halo::pk_bf16(k_even, k_odd);
    }
    const v16bf pf = halo::mk<v16bf>(pk);

    // Update O^T[32 dims x 16 heads] += V^T_slice @ P^T (2 WMMAs per wave).
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int d = d_base + c * 16;
      uint32_t vw[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint16_t v0 = sV[(2 * i) * kKS + d];
        const std::uint16_t v1 = sV[(2 * i + 1) * kKS + d];
        vw[i] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
      }
      oacc[c] = halo::mma(halo::mk<v16bf>(vw), pf, oacc[c]);
    }
    __syncthreads();
  }

  if (!head_ok) return;

  if constexpr (!SPLIT) {
    const float inv_l = (l_run > 0.f) ? (1.f / l_run) : 0.f;
    std::uint16_t* op = out + static_cast<std::int64_t>(tok) * o_row + static_cast<std::int64_t>(head) * o_head;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        op[wave * 32 + c * 16 + halo::d_row(lane, e)] = halo::f32_to_bf16(oacc[c][e] * inv_l);
      }
    }
  } else {
    const std::int64_t slot = (static_cast<std::int64_t>(tok) * num_splits + split) * num_heads + head;
    float* po = part_o + slot * kDim;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        po[wave * 32 + c * 16 + halo::d_row(lane, e)] = oacc[c][e];
      }
    }
    if (wave == 0 && half == 0) {
      part_m[slot] = m_run;
      part_l[slot] = l_run;
    }
  }
}

__global__ __launch_bounds__(256) void qsa_gqa_reduce_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
    int num_heads, int num_splits,
    std::uint16_t* __restrict__ out, std::int64_t o_row, std::int64_t o_head) {
  const int tok = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;  // 0..255 -> 1 dim per thread

  float m_final = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    const std::int64_t slot = (static_cast<std::int64_t>(tok) * num_splits + s) * num_heads + head;
    m_final = fmaxf(m_final, part_m[slot]);
  }
  float l_final = 0.f;
  float acc = 0.f;
  for (int s = 0; s < num_splits; ++s) {
    const std::int64_t slot = (static_cast<std::int64_t>(tok) * num_splits + s) * num_heads + head;
    const float ms = part_m[slot];
    if (ms == -INFINITY) continue;
    const float w = exp2f(ms - m_final);
    l_final += w * part_l[slot];
    acc += w * part_o[slot * kDim + d];
  }
  const float inv_l = (l_final > 0.f) ? (1.f / l_final) : 0.f;
  out[static_cast<std::int64_t>(tok) * o_row + static_cast<std::int64_t>(head) * o_head + d] =
      halo::f32_to_bf16(acc * inv_l);
}

void check_err(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: ") + what + ": " + hipGetErrorString(e));
}

}  // namespace

void qsa_sparse_gqa_bf16(const QsaSparseGqa& p, hipStream_t s) {
  if (p.T <= 0 || p.num_kv_heads <= 0 || p.group_size <= 0) return;
  if (p.group_size > 16) {
    throw std::invalid_argument("strix_kernels: qsa_sparse_gqa_bf16 requires group_size <= 16");
  }
  const int num_heads = p.num_kv_heads * p.group_size;
  const float scale_log2e = p.scale * kLog2E;
  if (p.num_splits <= 1) {
    hipLaunchKernelGGL((qsa_sparse_gqa_bf16_kernel<false>), dim3(p.T, p.num_kv_heads), dim3(kThreads), 0, s,
                       p.q, p.q_row, p.q_head, p.kc, p.k_block, p.k_tok, p.k_head, p.vc, p.v_block, p.v_tok, p.v_head,
                       p.indices, p.idx_row, p.block_table, p.bt_req, p.token_to_req,
                       p.num_blocks, p.page_size, p.page_table_width, p.num_reqs,
                       p.topk, p.group_size, num_heads, 1, scale_log2e,
                       p.out, p.o_row, p.o_head, nullptr, nullptr, nullptr);
    check_err("qsa_sparse_gqa_bf16");
  } else {
    hipLaunchKernelGGL((qsa_sparse_gqa_bf16_kernel<true>), dim3(p.T, p.num_kv_heads, p.num_splits), dim3(kThreads), 0, s,
                       p.q, p.q_row, p.q_head, p.kc, p.k_block, p.k_tok, p.k_head, p.vc, p.v_block, p.v_tok, p.v_head,
                       p.indices, p.idx_row, p.block_table, p.bt_req, p.token_to_req,
                       p.num_blocks, p.page_size, p.page_table_width, p.num_reqs,
                       p.topk, p.group_size, num_heads, p.num_splits, scale_log2e,
                       p.out, p.o_row, p.o_head, p.part_o, p.part_m, p.part_l);
    check_err("qsa_sparse_gqa_bf16_split");
    hipLaunchKernelGGL(qsa_gqa_reduce_kernel, dim3(p.T, num_heads), dim3(256), 0, s,
                       p.part_o, p.part_m, p.part_l, num_heads, p.num_splits, p.out, p.o_row, p.o_head);
    check_err("qsa_gqa_reduce");
  }
}

}  // namespace strix_kernels
