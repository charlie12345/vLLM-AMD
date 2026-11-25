// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace pybind11 {
class module_;
}

namespace strix_kernels {

// 16-bit tensors are passed as raw uint16 bit patterns; `bf16` selects bf16 vs f16.
struct W4Gemv {
  const std::uint16_t* x = nullptr;  // [M][K] activations, row stride x_stride (elements)
  std::int64_t x_stride = 0;
  const std::uint8_t* w = nullptr;   // [N][K/2]
  const std::uint16_t* scales = nullptr;  // [N][K/G]
  const std::uint8_t* zeros = nullptr;
  int zmode = 0;
  const std::uint16_t* bias = nullptr;    // [N] or null
  std::uint16_t* out = nullptr;           // [M][N], row stride out_stride
  std::int64_t out_stride = 0;
  int M = 0, N = 0, K = 0, G = 128;
  bool bf16 = false;
};

struct MoeW4 {
  const std::uint16_t* x = nullptr;  // [T][H]
  std::int64_t x_stride = 0;
  const std::int32_t* topk_ids = nullptr;  // [T][top_k]
  const float* topk_w = nullptr;           // [T][top_k]
  const std::int32_t* expert_map = nullptr;  // [E_global] -> local expert or -1, or null
  int T = 0, top_k = 0;
  const std::uint8_t* w13 = nullptr;  // [E][2I][H/2]
  const std::uint16_t* s13 = nullptr; // [E][2I][H/G]
  const std::uint8_t* z13 = nullptr;
  const std::uint8_t* w2 = nullptr;   // [E][H][I/2]
  const std::uint16_t* s2 = nullptr;  // [E][H][I/G]
  const std::uint8_t* z2 = nullptr;
  int zmode = 0;
  std::uint16_t* inter = nullptr;     // workspace [T*top_k][I]
  std::uint16_t* out = nullptr;       // [T][H]
  std::int64_t out_stride = 0;
  int I = 0, H = 0, G = 128;
  int act = 0;                        // 0 silu, 1 gelu(tanh)
  bool bf16 = false;
};

struct W8Gemv {
  const std::uint16_t* x = nullptr;  // [M][K]
  std::int64_t x_stride = 0;
  const std::uint8_t* w = nullptr;   // [N][K] fp8 e4m3fn (fmt 0) or int8 (fmt 1)
  int fmt = 0;
  const float* scale = nullptr;      // smode 0: [1], 1: [N], 2: [ceil(N/bn)][ceil(K/bk)]
  int smode = 0, bn = 128, bk = 128;
  const std::uint16_t* bias = nullptr;
  std::uint16_t* out = nullptr;
  std::int64_t out_stride = 0;
  int M = 0, N = 0, K = 0;
  bool bf16 = false;
};

struct MoeW8 {
  const std::uint16_t* x = nullptr;  // [T][H]
  std::int64_t x_stride = 0;
  const std::int32_t* topk_ids = nullptr;
  const float* topk_w = nullptr;
  const std::int32_t* expert_map = nullptr;
  int T = 0, top_k = 0;
  const std::uint8_t* w13 = nullptr;  // [E][2I][H] e4m3fn
  const float* s13 = nullptr;         // [E][ceil(2I/bn)][ceil(H/bk)]
  const std::uint8_t* w2 = nullptr;   // [E][H][I]
  const float* s2 = nullptr;          // [E][ceil(H/bn)][ceil(I/bk)]
  int bn = 128, bk = 128;
  std::uint16_t* inter = nullptr;     // [T*top_k][I]
  std::uint16_t* out = nullptr;
  std::int64_t out_stride = 0;
  int I = 0, H = 0;
  bool bf16 = false;
};

void moe_fp8(const MoeW8& a, hipStream_t s);
void w4_gemv(const W4Gemv& a, hipStream_t s);
void w8_gemv(const W8Gemv& a, hipStream_t s);
void w8_dequant(const std::uint8_t* w, int fmt, const float* scale, int smode, int bn, int bk, std::uint16_t* out,
                int N, int K, bool bf16, hipStream_t s);
void moe_w4(const MoeW4& a, hipStream_t s);
void w4_dequant(const std::uint8_t* w, const std::uint16_t* scales, const std::uint8_t* zeros, int zmode,
                std::uint16_t* out, int N, int K, int G, bool bf16, hipStream_t s);

void w4_tune(int variant, const std::uint16_t* x, const std::uint8_t* w, const std::uint16_t* scales,
             const std::uint8_t* zeros, std::uint16_t* out, int N, int K, int G, hipStream_t s);
void read_bw(const std::uint8_t* p, std::uint64_t bytes, std::uint32_t* sink, int blocks, bool nt, hipStream_t s);

void bind(pybind11::module_& m);

}  // namespace strix_kernels
