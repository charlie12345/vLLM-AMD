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

void w4_gemv(const W4Gemv& a, hipStream_t s);
void moe_w4(const MoeW4& a, hipStream_t s);
void w4_dequant(const std::uint8_t* w, const std::uint16_t* scales, const std::uint8_t* zeros, int zmode,
                std::uint16_t* out, int N, int K, int G, bool bf16, hipStream_t s);

void bind(pybind11::module_& m);

}  // namespace strix_kernels
