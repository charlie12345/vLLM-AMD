// SPDX-License-Identifier: Apache-2.0
// Fused mHC seam for DeepSeek-V4.1 decode on gfx1151 (hc_mult = 4). Replaces vLLM's torch fallback
// (~120 small kernels per seam) with two kernels:
//
//  1. mhc_seam_partial, grid (T, C): for a chunk of the hidden dimension, optionally apply the previous
//     sublayer's post-mix (res_j = post_j * sub + sum_i comb_ij * res_i, rounded to bf16 like the torch
//     path), accumulate the 24 hc_fn projections of the flattened stream and its sum of squares, and
//     collapse the streams with the carried pre-mix (layer input, rounded to bf16) plus its sum of squares.
//  2. mhc_seam_finish, grid T: reduce the C partials in a fixed order, RMS-scale the projections, build
//     pre / post / comb (softmax + Sinkhorn in fp32, same epsilon placement as vLLM's reference), and
//     RMS-normalise the layer input in place.
// Deterministic (no atomics).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kHC = 4;
constexpr int kMix = (2 + kHC) * kHC;  // 24
constexpr int kPart = kMix + 2;        // + sumsq(stream) + sumsq(layer input)

__device__ inline float bf(std::uint16_t v) { return __uint_as_float(static_cast<std::uint32_t>(v) << 16); }
__device__ inline std::uint16_t tobf(float v) {
  std::uint32_t u = __float_as_uint(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

__global__ __launch_bounds__(kThreads) void mhc_seam_partial_kernel(
    const std::uint16_t* __restrict__ res, const std::uint16_t* __restrict__ sub, const float* __restrict__ post_prev,
    const float* __restrict__ comb_prev, std::uint16_t* __restrict__ res_out, const float* __restrict__ fn,
    const float* __restrict__ pre_mix, std::uint16_t* __restrict__ li_out, float* __restrict__ part, int T, int H,
    int chunk, int do_mix, int immediate) {
  const int t = blockIdx.x, c = blockIdx.y;
  const int k0 = c * chunk, k1 = min(H, k0 + chunk);
  const std::int64_t rb = static_cast<std::int64_t>(t) * kHC * H;
  float pp[kHC], cm[kHC][kHC], pm[kHC];
  if (sub) {
#pragma unroll
    for (int j = 0; j < kHC; ++j) {
      pp[j] = post_prev[t * kHC + j];
#pragma unroll
      for (int i = 0; i < kHC; ++i) cm[i][j] = comb_prev[(t * kHC + i) * kHC + j];
    }
  }
  if (!immediate && pre_mix) {
#pragma unroll
    for (int h = 0; h < kHC; ++h) pm[h] = pre_mix[t * kHC + h];
  }
  float acc[kMix];
#pragma unroll
  for (int n = 0; n < kMix; ++n) acc[n] = 0.f;
  float ss = 0.f, ls = 0.f;
  for (int k = k0 + threadIdx.x; k < k1; k += kThreads) {
    float x[kHC];
#pragma unroll
    for (int i = 0; i < kHC; ++i) x[i] = bf(res[rb + static_cast<std::int64_t>(i) * H + k]);
    if (sub) {
      const float s = bf(sub[static_cast<std::int64_t>(t) * H + k]);
      float y[kHC];
#pragma unroll
      for (int j = 0; j < kHC; ++j) {
        float v = pp[j] * s;
#pragma unroll
        for (int i = 0; i < kHC; ++i) v += cm[i][j] * x[i];
        const std::uint16_t b = tobf(v);
        res_out[rb + static_cast<std::int64_t>(j) * H + k] = b;
        y[j] = bf(b);
      }
#pragma unroll
      for (int j = 0; j < kHC; ++j) x[j] = y[j];
    }
    if (do_mix) {
#pragma unroll
      for (int j = 0; j < kHC; ++j) {
        ss += x[j] * x[j];
#pragma unroll
        for (int n = 0; n < kMix; ++n) acc[n] += x[j] * fn[static_cast<std::int64_t>(n) * kHC * H + j * H + k];
      }
      if (!immediate) {
        float li;
        if (pre_mix) {
          li = 0.f;
#pragma unroll
          for (int h = 0; h < kHC; ++h) li += pm[h] * x[h];
        } else {
          li = x[0];
        }
        const std::uint16_t lb = tobf(li);
        li_out[static_cast<std::int64_t>(t) * H + k] = lb;
        ls += bf(lb) * bf(lb);
      }
    }
  }
  if (!do_mix) return;
  __shared__ float red[kPart][kThreads / 32];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
#pragma unroll
  for (int n = 0; n < kPart; ++n) {
    float v = n < kMix ? acc[n] : (n == kMix ? ss : ls);
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    if (lane == 0) red[n][wave] = v;
  }
  __syncthreads();
  if (threadIdx.x < kPart) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) v += red[threadIdx.x][w];
    part[(static_cast<std::int64_t>(c) * T + t) * kPart + threadIdx.x] = v;
  }
}

// Prefill variant: grid (ceil(T / kTPB), C) with chunk = H / C <= 128. The block stages its 24 x 4 x chunk
// slice of hc_fn in LDS once; each wave then takes its own tokens (4 hidden columns per lane) and reduces
// with shuffles only, so there is no block barrier per token.
constexpr int kTPB = 256;
constexpr int kChunkMT = 128;
__global__ __launch_bounds__(kThreads) void mhc_seam_partial_mt_kernel(
    const std::uint16_t* __restrict__ res, const std::uint16_t* __restrict__ sub, const float* __restrict__ post_prev,
    const float* __restrict__ comb_prev, std::uint16_t* __restrict__ res_out, const float* __restrict__ fn,
    const float* __restrict__ pre_mix, std::uint16_t* __restrict__ li_out, float* __restrict__ part, int T, int H,
    int chunk, int immediate) {
  __shared__ float fs[kMix][kHC][kChunkMT];
  const int c = blockIdx.y, k0 = c * chunk;
  const int kc = min(chunk, H - k0);
  {
    // 96 rows (n, j) x 128 floats = 3072 float4, 12 per thread, all loads issued before the LDS stores
    constexpr int kVec = kMix * kHC * kChunkMT / 4 / kThreads;
    float4 v[kVec];
#pragma unroll
    for (int q = 0; q < kVec; ++q) {
      const int i = threadIdx.x + q * kThreads;  // float4 index
      const int row = i / (kChunkMT / 4), c4 = (i % (kChunkMT / 4)) * 4;
      const int n = row / kHC, j = row % kHC;
      v[q] = (c4 + 3 < kc) ? *reinterpret_cast<const float4*>(fn + static_cast<std::int64_t>(n) * kHC * H + j * H + k0 + c4)
                           : float4{0.f, 0.f, 0.f, 0.f};
    }
#pragma unroll
    for (int q = 0; q < kVec; ++q) {
      const int i = threadIdx.x + q * kThreads;
      const int row = i / (kChunkMT / 4), c4 = (i % (kChunkMT / 4)) * 4;
      *reinterpret_cast<float4*>(&fs[row / kHC][row % kHC][c4]) = v[q];
    }
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  for (int tt = wave; tt < kTPB; tt += kThreads / 32) {
    const int t = blockIdx.x * kTPB + tt;
    if (t >= T) break;
    const std::int64_t rb = static_cast<std::int64_t>(t) * kHC * H;
    float pp[kHC], cm[kHC][kHC], pm[kHC];
    if (sub) {
#pragma unroll
      for (int j = 0; j < kHC; ++j) {
        pp[j] = post_prev[t * kHC + j];
#pragma unroll
        for (int i = 0; i < kHC; ++i) cm[i][j] = comb_prev[(t * kHC + i) * kHC + j];
      }
    }
    if (!immediate && pre_mix) {
#pragma unroll
      for (int h = 0; h < kHC; ++h) pm[h] = pre_mix[t * kHC + h];
    }
    float acc[kMix];
#pragma unroll
    for (int n = 0; n < kMix; ++n) acc[n] = 0.f;
    float ss = 0.f, ls = 0.f;
#pragma unroll
    for (int q = 0; q < kChunkMT / 32; ++q) {
      const int kk = lane + 32 * q;
      if (kk >= kc) break;
      const int k = k0 + kk;
      float x[kHC];
#pragma unroll
      for (int i = 0; i < kHC; ++i) x[i] = bf(res[rb + static_cast<std::int64_t>(i) * H + k]);
      if (sub) {
        const float sv = bf(sub[static_cast<std::int64_t>(t) * H + k]);
        float y[kHC];
#pragma unroll
        for (int j = 0; j < kHC; ++j) {
          float v = pp[j] * sv;
#pragma unroll
          for (int i = 0; i < kHC; ++i) v += cm[i][j] * x[i];
          const std::uint16_t b = tobf(v);
          res_out[rb + static_cast<std::int64_t>(j) * H + k] = b;
          y[j] = bf(b);
        }
#pragma unroll
        for (int j = 0; j < kHC; ++j) x[j] = y[j];
      }
#pragma unroll
      for (int j = 0; j < kHC; ++j) {
        ss += x[j] * x[j];
#pragma unroll
        for (int n = 0; n < kMix; ++n) acc[n] += x[j] * fs[n][j][kk];
      }
      if (!immediate) {
        float li;
        if (pre_mix) {
          li = 0.f;
#pragma unroll
          for (int h = 0; h < kHC; ++h) li += pm[h] * x[h];
        } else {
          li = x[0];
        }
        const std::uint16_t lb = tobf(li);
        li_out[static_cast<std::int64_t>(t) * H + k] = lb;
        ls += bf(lb) * bf(lb);
      }
    }
    float* dst = part + (static_cast<std::int64_t>(c) * T + t) * kPart;
#pragma unroll
    for (int n = 0; n < kPart; ++n) {
      float v = n < kMix ? acc[n] : (n == kMix ? ss : ls);
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
      if (lane == 0) dst[n] = v;
    }
  }
}

__global__ __launch_bounds__(kThreads) void mhc_seam_finish_kernel(
    const float* __restrict__ part, int C, int T, int H, const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base, float rms_eps, float pre_eps, float sk_eps, float post_mult, int sk_iters,
    float* __restrict__ post_out, float* __restrict__ comb_out, float* __restrict__ pre_out,
    std::uint16_t* __restrict__ li, const std::uint16_t* __restrict__ norm_w, float norm_eps,
    const std::uint16_t* __restrict__ res_src, int immediate) {
  const int t = blockIdx.x;
  __shared__ float tot[kPart];
  __shared__ float s_pre[kHC];
  if (threadIdx.x < kPart) {
    float v = 0.f;
    for (int c = 0; c < C; ++c) v += part[(static_cast<std::int64_t>(c) * T + t) * kPart + threadIdx.x];
    tot[threadIdx.x] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    // Negative rms_eps signals ERNIE-5.5's outside-sqrt convention: 1 / (sqrt(mean) + |rms_eps|).
    const float mean_sq = tot[kMix] / static_cast<float>(kHC * H);
    const float rs = rms_eps < 0.f ? (1.f / (sqrtf(mean_sq) - rms_eps)) : rsqrtf(mean_sq + rms_eps);
    float m[kMix];
#pragma unroll
    for (int n = 0; n < kMix; ++n) m[n] = tot[n] * rs;
#pragma unroll
    for (int j = 0; j < kHC; ++j) {
      const float pv = 1.f / (1.f + __expf(-(m[j] * hc_scale[0] + hc_base[j]))) + pre_eps;
      s_pre[j] = pv;
      pre_out[t * kHC + j] = pv;
      post_out[t * kHC + j] = 1.f / (1.f + __expf(-(m[kHC + j] * hc_scale[1] + hc_base[kHC + j]))) * post_mult;
    }
    float cb[kHC][kHC];
#pragma unroll
    for (int i = 0; i < kHC; ++i) {
      float mx = -3.0e38f;
#pragma unroll
      for (int j = 0; j < kHC; ++j) {
        cb[i][j] = m[2 * kHC + i * kHC + j] * hc_scale[2] + hc_base[2 * kHC + i * kHC + j];
        mx = fmaxf(mx, cb[i][j]);
      }
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < kHC; ++j) {
        cb[i][j] = __expf(cb[i][j] - mx);
        s += cb[i][j];
      }
#pragma unroll
      for (int j = 0; j < kHC; ++j) cb[i][j] = cb[i][j] / s + sk_eps;
    }
    // comb / (comb.sum(-2) + eps), then (sk_iters - 1) x [row-normalise, column-normalise]
    for (int it = 0; it < sk_iters; ++it) {
      if (it > 0) {
#pragma unroll
        for (int i = 0; i < kHC; ++i) {
          float s = 0.f;
#pragma unroll
          for (int j = 0; j < kHC; ++j) s += cb[i][j];
#pragma unroll
          for (int j = 0; j < kHC; ++j) cb[i][j] /= (s + sk_eps);
        }
      }
#pragma unroll
      for (int j = 0; j < kHC; ++j) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kHC; ++i) s += cb[i][j];
#pragma unroll
        for (int i = 0; i < kHC; ++i) cb[i][j] /= (s + sk_eps);
      }
    }
#pragma unroll
    for (int i = 0; i < kHC; ++i)
#pragma unroll
      for (int j = 0; j < kHC; ++j) comb_out[(t * kHC + i) * kHC + j] = cb[i][j];
  }
  if (immediate) {
    __syncthreads();
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const std::uint16_t* rb = res_src + static_cast<std::int64_t>(t) * kHC * H;
    std::uint16_t* row = li + static_cast<std::int64_t>(t) * H;
    float ls = 0.f;
    for (int k = threadIdx.x; k < H; k += kThreads) {
      const float v = p0 * bf(rb[k]) + p1 * bf(rb[H + k]) + p2 * bf(rb[2 * H + k]) + p3 * bf(rb[3 * H + k]);
      const std::uint16_t lb = tobf(v);
      row[k] = lb;
      if (norm_w) ls += bf(lb) * bf(lb);
    }
    if (norm_w) {
      __shared__ float wred[kThreads / 32];
      const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
      for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 32);
      if (lane == 0) wred[wave] = ls;
      __syncthreads();
      if (threadIdx.x == 0) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) s += wred[w];
        wred[0] = rsqrtf(s / static_cast<float>(H) + norm_eps);
      }
      __syncthreads();
      const float r = wred[0];
      for (int k = threadIdx.x; k < H; k += kThreads) row[k] = tobf(bf(row[k]) * r * bf(norm_w[k]));
    }
  } else if (norm_w) {
    const float r = rsqrtf(tot[kMix + 1] / static_cast<float>(H) + norm_eps);
    std::uint16_t* row = li + static_cast<std::int64_t>(t) * H;
    for (int k = threadIdx.x; k < H; k += kThreads) row[k] = tobf(bf(row[k]) * r * bf(norm_w[k]));
  }
}

// Standalone post-mix (do_mix = 0), any T: res_out_j = bf16(post_j * sub + sum_i comb_ij * res_i), one thread per
// 8 hidden columns of one token, same arithmetic order as mhc_seam_partial_kernel (bit-identical). The (T, C) grid
// of the partial kernel left half of each block idle and ran ~10 ms per seam at T = 2048.
__global__ __launch_bounds__(kThreads) void mhc_post_kernel(const std::uint16_t* __restrict__ res,
                                                            const std::uint16_t* __restrict__ sub,
                                                            const float* __restrict__ post_prev,
                                                            const float* __restrict__ comb_prev,
                                                            std::uint16_t* __restrict__ res_out, int T, int H) {
  const int g8 = H / 8;
  const std::int64_t g = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (g >= static_cast<std::int64_t>(T) * g8) return;
  const int t = static_cast<int>(g / g8), k = static_cast<int>(g % g8) * 8;
  float pp[kHC], cm[kHC][kHC];
#pragma unroll
  for (int j = 0; j < kHC; ++j) {
    pp[j] = post_prev[t * kHC + j];
#pragma unroll
    for (int i = 0; i < kHC; ++i) cm[i][j] = comb_prev[(t * kHC + i) * kHC + j];
  }
  const std::int64_t rb = static_cast<std::int64_t>(t) * kHC * H;
  uint4 xv[kHC];
#pragma unroll
  for (int i = 0; i < kHC; ++i) xv[i] = *reinterpret_cast<const uint4*>(res + rb + static_cast<std::int64_t>(i) * H + k);
  const uint4 sv = *reinterpret_cast<const uint4*>(sub + static_cast<std::int64_t>(t) * H + k);
  const std::uint16_t* xs[kHC];
#pragma unroll
  for (int i = 0; i < kHC; ++i) xs[i] = reinterpret_cast<const std::uint16_t*>(&xv[i]);
  const std::uint16_t* ss = reinterpret_cast<const std::uint16_t*>(&sv);
  uint4 ov[kHC];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float x[kHC];
#pragma unroll
    for (int i = 0; i < kHC; ++i) x[i] = bf(xs[i][e]);
    const float s = bf(ss[e]);
#pragma unroll
    for (int j = 0; j < kHC; ++j) {
      float v = pp[j] * s;
#pragma unroll
      for (int i = 0; i < kHC; ++i) v += cm[i][j] * x[i];
      reinterpret_cast<std::uint16_t*>(&ov[j])[e] = tobf(v);
    }
  }
#pragma unroll
  for (int j = 0; j < kHC; ++j) *reinterpret_cast<uint4*>(res_out + rb + static_cast<std::int64_t>(j) * H + k) = ov[j];
}

void check(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

}  // namespace

void mhc_seam(const MhcSeam& a, hipStream_t s) {
  if (a.T == 0) return;
  const int chunk = ((a.H + a.C - 1) / a.C + 7) & ~7;
  const int C = (a.H + chunk - 1) / chunk;
  if (C > a.C) throw std::runtime_error("mhc_seam: chunk count overflow");
  const bool aligned = (a.H % 8) == 0 && (reinterpret_cast<std::uintptr_t>(a.res) % 16) == 0 &&
                       (reinterpret_cast<std::uintptr_t>(a.sub) % 16) == 0 &&
                       (reinterpret_cast<std::uintptr_t>(a.res_out) % 16) == 0;
  if (!a.do_mix && a.sub && aligned) {
    const std::int64_t n = static_cast<std::int64_t>(a.T) * (a.H / 8);
    hipLaunchKernelGGL(mhc_post_kernel, dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                       s, a.res, a.sub, a.post_prev, a.comb_prev, a.res_out, a.T, a.H);
    check("mhc_post");
    return;
  }
  if (a.do_mix && a.T > 64 && chunk <= kChunkMT) {
    hipLaunchKernelGGL(mhc_seam_partial_mt_kernel, dim3((a.T + kTPB - 1) / kTPB, C), dim3(kThreads), 0, s, a.res, a.sub,
                       a.post_prev, a.comb_prev, a.res_out, a.fn, a.pre_mix, a.li_out, a.part, a.T, a.H, chunk,
                       a.immediate ? 1 : 0);
  } else {
    hipLaunchKernelGGL(mhc_seam_partial_kernel, dim3(a.T, C), dim3(kThreads), 0, s, a.res, a.sub, a.post_prev,
                       a.comb_prev, a.res_out, a.fn, a.pre_mix, a.li_out, a.part, a.T, a.H, chunk, a.do_mix ? 1 : 0,
                       a.immediate ? 1 : 0);
  }
  check("mhc_seam_partial");
  if (!a.do_mix) return;
  const std::uint16_t* res_src = a.sub ? a.res_out : a.res;
  hipLaunchKernelGGL(mhc_seam_finish_kernel, dim3(a.T), dim3(kThreads), 0, s, a.part, C, a.T, a.H, a.hc_scale,
                     a.hc_base, a.rms_eps, a.pre_eps, a.sk_eps, a.post_mult, a.sk_iters, a.post_out, a.comb_out,
                     a.pre_out, a.li_out, a.norm_w, a.norm_eps, res_src, a.immediate ? 1 : 0);
  check("mhc_seam_finish");
}

}  // namespace strix_kernels
