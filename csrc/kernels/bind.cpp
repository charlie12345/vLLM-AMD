// SPDX-License-Identifier: Apache-2.0
#include <pybind11/pybind11.h>

#include "kernels.hpp"

namespace py = pybind11;

namespace strix_kernels {
namespace {
template <typename T>
T* P(std::uintptr_t p) { return reinterpret_cast<T*>(p); }
inline hipStream_t S(std::uintptr_t s) { return reinterpret_cast<hipStream_t>(s); }
}  // namespace

void bind(py::module_& m) {
  m.def(
      "w4_gemv",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t w, std::uintptr_t scales, std::uintptr_t zeros,
         int zmode, std::uintptr_t bias, std::uintptr_t out, std::int64_t out_stride, int M, int N, int K, int G,
         bool bf16, std::uintptr_t stream) {
        W4Gemv a;
        a.x = P<const std::uint16_t>(x);
        a.x_stride = x_stride;
        a.w = P<const std::uint8_t>(w);
        a.scales = P<const std::uint16_t>(scales);
        a.zeros = P<const std::uint8_t>(zeros);
        a.zmode = zmode;
        a.bias = P<const std::uint16_t>(bias);
        a.out = P<std::uint16_t>(out);
        a.out_stride = out_stride;
        a.M = M;
        a.N = N;
        a.K = K;
        a.G = G;
        a.bf16 = bf16;
        w4_gemv(a, S(stream));
      },
      "W4A16 GEMV for small M (decode).");
  m.def(
      "moe_w4",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t topk_ids, std::uintptr_t topk_w,
         std::uintptr_t expert_map, int T, int top_k, std::uintptr_t w13, std::uintptr_t s13, std::uintptr_t z13,
         std::uintptr_t w2, std::uintptr_t s2, std::uintptr_t z2, int zmode, std::uintptr_t inter, std::uintptr_t out,
         std::int64_t out_stride, int I, int H, int G, int act, bool bf16, std::uintptr_t stream) {
        MoeW4 a;
        a.x = P<const std::uint16_t>(x);
        a.x_stride = x_stride;
        a.topk_ids = P<const std::int32_t>(topk_ids);
        a.topk_w = P<const float>(topk_w);
        a.expert_map = P<const std::int32_t>(expert_map);
        a.T = T;
        a.top_k = top_k;
        a.w13 = P<const std::uint8_t>(w13);
        a.s13 = P<const std::uint16_t>(s13);
        a.z13 = P<const std::uint8_t>(z13);
        a.w2 = P<const std::uint8_t>(w2);
        a.s2 = P<const std::uint16_t>(s2);
        a.z2 = P<const std::uint8_t>(z2);
        a.zmode = zmode;
        a.inter = P<std::uint16_t>(inter);
        a.out = P<std::uint16_t>(out);
        a.out_stride = out_stride;
        a.I = I;
        a.H = H;
        a.G = G;
        a.act = act;
        a.bf16 = bf16;
        moe_w4(a, S(stream));
      },
      "W4A16 fused MoE decode (gate_up+act, down+weighted combine).");
  m.def(
      "w4_dequant",
      [](std::uintptr_t w, std::uintptr_t scales, std::uintptr_t zeros, int zmode, std::uintptr_t out, int N, int K,
         int G, bool bf16, std::uintptr_t stream) {
        w4_dequant(P<const std::uint8_t>(w), P<const std::uint16_t>(scales), P<const std::uint8_t>(zeros), zmode,
                   P<std::uint16_t>(out), N, K, G, bf16, S(stream));
      },
      "Dequantise NK4 weights to a dense [N][K] matrix.");
}

}  // namespace strix_kernels
