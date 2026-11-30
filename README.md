# vllm-strix

An out-of-tree **vLLM plugin for AMD Strix Halo (`gfx1151`, Radeon 8060S)** that turns a single Strix Halo—or a pair connected over **dual USB4 / Thunderbolt cables (`TP=2`)**—into a high-throughput local inference engine for frontier Mixture-of-Experts (MoE) models up to **400B–600B parameters**.

Stock vLLM assumes CDNA data-center GPUs (`gfx942`/`gfx950`, wave64, AITER/CK) on ROCm and has no consumer dual-USB4 tensor-parallel transport. `vllm-strix` fills both gaps cleanly without modifying vLLM's core files:

- **Dual-USB4 Tensor Parallelism (`TP=2`, 4 streams):** Two Strix Halo machines linked by two USB4 cables (4 `/dev/tbstreamN` channels) run one model in **FULL and PIECEWISE HIP graphs** (`~17–22 µs` in-graph 8 KiB all-reduce, `6.8 GB/s` per direction on 16 MiB payloads, fused `all_reduce + residual + RMSNorm`).
- **Native RDNA 3.5 (`gfx1151`, wave32) HIP & WMMA Kernels:** Hand-tuned decode GEMVs, fused MoE kernels, and RDNA 3.5 WMMA grouped-GEMM prefill kernels built directly against the `~250 GB/s` LPDDR5X-8000 memory bandwidth roofline:
  - **NVFP4** (`E2M1` + per-16 `FP8-E4M3FN` + per-expert global scale): decode, verify dedup, WMMA prefill, `swiglu_limit` clamping, and SiTU softcaps.
  - **MXFP4** (`E2M1` + per-32 `E8M0`): decode, verify dedup (up to 96 pairs, `kDedupChunk=6`), SwiGLU & SiTU-GLU (`SituAndMul`), and WMMA prefill.
  - **FP8 / MXFP8** (`E4M3FN` per-tensor, per-channel, and `128×128` block scales, opt-in 128 B row padding for `K % 4096 == 0`) & **INT8** per-channel / `lm_head`: decode GEMV, grouped `wo_a`, vectorized dequant, and WMMA MoE prefill.
  - **INT4 (AWQ / GPTQ)** & **3-bit (NK3 / MLX DWQ affine)**: decode GEMV, MoE decode, and WMMA prefill.
  - **Sparse MLA & Indexer:** 8-wave RDNA 3.5 WMMA ragged sparse MLA (`NOPE=512`, `ROPE=0` or `64`, learnable sinks, automatic Split-K) and `24–31×` faster WMMA FP8 paged MQA indexer (`indexer.hip`).
  - **Architecture Primitives:** Fused manifold hyper-connections (`mhc.hip`, deferred, immediate, and outside-sqrt RMS modes), deferred NVMe Engram lookups, and ROCm adapters for ERNIE-5.5-Flash, DeepSeek-V4.1, HY4-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, and Inkling 2.
- **Speculative Decoding Built In:** Full HIP-graph support for **DSpark**, **DFly2** (with TP-sharded argmax), **MTP**, and **EAGLE3**.

---

## Hardware Reference Setup

| Component | Configuration |
|---|---|
| **Nodes** | 2 × AMD Ryzen AI Max+ 395 / Strix Halo (`gfx1151`, Radeon 8060S, 40 CUs, wave32) |
| **Unified Memory** | 2 × 188 GiB usable (192 GiB LPDDR5X-8000 total per node, ~250 GB/s peak bandwidth/node) |
| **Interconnect** | 2 × USB4 / Thunderbolt 4 cables (`4 × /dev/tbstreamN` streams, striped 64 B aligned) |
| **Software Stack** | ROCm 10.2 / PyTorch + vLLM `0.34+` (`vllm-main` / `vllm-dfly` for newer architectures) |

---

## Models & Quants Tested

Every checkpoint below has been run end-to-end with real weights on Strix Halo using `vllm-strix`. Links go directly to the exact Hugging Face repositories used.

| Model | Hugging Face Checkpoint | Quant Format | Fidelity | Params (Total / Active) | Disk Size | Topology & Context | Spec Decode |
|---|---|---|---|---:|---:|---|---|
| **Qwen3.8-Flash-Next** | [`Qwen/Qwen3.8-Flash-Next-FP8`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) | **Official blockwise FP8** (512E / top-10 + 51B FP8 PLE, refined `[64,64]` @ TP=2), BF16 dense/KV, INT8 `lm_head` | **Official FP8** (near-lossless) | 176B *(125B + 51B PLE)* / 6B | 173 GiB | TP=2 USB4 · **128K** ctx · Vision | Built-in **MTP (`k=5` or `k=3`)** |
| **Baidu ERNIE-5.5-Flash-Preview** | [`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) *(via [`baidu/vLLM-ERNIE`](https://github.com/baidu/vLLM-ERNIE))* | **MXFP4** experts (512E / top-10, SiTU-GLU) + **128×128 block FP8** dense/attn + native BF16 `lm_head`/MultiMax/DSA KV + official `fp8_ds_mla` HCA KV | **Lossless** (official release) | 43L · 512E / top-10 (37 HCA + 6 DSA + mHC) | 155 GiB | TP=2 USB4 · **128K** ctx | Built-in **DSpark (`k=7`)** |
| **GLM-5.3-Flash** | [`RedHatAI/GLM-5.3-Flash-NVFP4`](https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4) *(base: [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash))* | `compressed-tensors` **NVFP4** MoE (`swiglu_limit=10`), 128×128 FP8 MTP, BF16 dense/KV | Official vLLM recipe NVFP4 | 321B / 18B | 185 GiB | TP=2 USB4 · **128K** ctx | Built-in Layer-45 **MTP (`k=5`)** |
| **Tencent HY4-Flash** | [`tencent/Hy4-flash-FP8`](https://huggingface.co/tencent/Hy4-flash-FP8) | **128×128 block FP8** (`E4M3FN`), BF16 KV, FP32 `lm_head` | **Lossless** (official release) | 42L · 512E / top-16 + Engram + ViT | 268 GiB | TP=2 USB4 · **64K** ctx · Vision | Built-in **DFly2 (`k=5`)** |
| **DeepSeek-V4.1-Flash-1017** | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) *(per-rank split via `tools/ds41_fetch_rank.py`)* | **MXFP4** experts + **MXFP8** dense/attn + **INT8** `lm_head` + Engram K7 + ViT *(opt-in GPTQ INT4 dense)* | **Lossless** native precision *(INT8 head ppl-neutral)* | MoE + Engram + ViT | ~161 GiB / rank | TP=2 USB4 · **256K** ctx · Vision | Built-in **DSpark (`k=4`, adaptive)** |
| **Inkling 2 Mini** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | **NVFP4** experts (SiTU softcaps) + **MXFP8 / BF16** dense | **Lossless** (native QAT) | 26B looped MoE + ViT | 19 GiB | **Single-node TP=1** · Vision | Built-in **DSpark (`k=7`)** |
| **Qwen3-235B-A22B (AWQ)** | [`QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ`](https://huggingface.co/QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ) + [`RedHatAI/...-speculator.eagle3`](https://huggingface.co/RedHatAI/Qwen3-235B-A22B-Instruct-2507-speculator.eagle3) | **AWQ INT4** (`g128`) + INT8 `lm_head` | 4-bit AWQ | 235B / 22B | ~120 GiB + 2.3 GiB | TP=2 USB4 · **256K** ctx | **EAGLE3 (`k=1`)** |
| **Qwen3-235B-A22B (3-bit DWQ)** | [`mlx-community/Qwen3-235B-A22B-Instruct-2507-3bit-DWQ`](https://huggingface.co/mlx-community/Qwen3-235B-A22B-Instruct-2507-3bit-DWQ) *(experts over AWQ attn/dense)* + EAGLE3 | **3-bit MLX DWQ** affine experts (`NK3`) + AWQ INT4 attn/dense | Distilled 3-bit experts | 235B / 22B | ~95 GiB (hybrid) | TP=2 USB4 · **256K** ctx | **EAGLE3 (`k=1`)** |

---

## Real-Weight Benchmark Stats

All numbers below are **real-weight, single-user** measurements on Strix Halo (`gfx1151`).

### Prefill Throughput (Uncached Prompts)

| Model & Quant | Short (~2K–2.7K) | Medium (~7K–10.7K) | Long (~32K–82K) | Notes |
|---|---:|---:|---:|---|
| **Qwen3.8-Flash-Next** *(Official FP8)* | **1,376.9 tok/s** *(2.7K)* | **1,495.8 tok/s** *(10.5K)* | **1,509.5 tok/s** *(42.1K)* | 36 Gated DeltaNet + 12 QSA (`qsa_gqa.hip` WMMA); **1,510 tok/s** @ 21.6K needle |
| **DeepSeek-V4.1-Flash-1017** *(MXFP4 + MXFP8)* | — | **1,142.5 tok/s** *(8K)* | **1,133.4 tok/s** *(82K)* | `MNBT=4096`, bounded SWA replay + WMMA indexer; flat scaling |
| **Tencent HY4-Flash** *(Official FP8)* | **836.2 tok/s** *(2K)* | **850.3 tok/s** *(8K)* | **851.8 tok/s** *(32K)* | Native `sparse_mla.hip` WMMA; flat to 32K |
| **Qwen3-235B-A22B** *(3-bit DWQ hybrid)* | **682 tok/s** *(2K)* | **625 tok/s** *(7K)* | — | Split MoE prefill + WMMA `NK3` |
| **Qwen3-235B-A22B** *(AWQ INT4)* | **674 tok/s** *(2K)* | **621 tok/s** *(7K)* | — | WMMA grouped GEMM prefill |
| **GLM-5.3-Flash** *(RedHatAI NVFP4)* | **544.2 tok/s** *(2.5K)* | **595.1 tok/s** *(10.6K)* | **590.9 tok/s** *(41.9K)* | 34 KDA linear + 11 NoPE sparse MLA; zero slowdown to 42K |
| **Baidu ERNIE-5.5-Flash-Preview** *(Lossless MXFP4 + FP8)* | **613.6 tok/s** *(2.8K)* | **587.4 tok/s** *(11.3K)* | **542.1 tok/s** *(46.0K)* | `MNBT=4096`, `MOE_WMMA_CFG=3`; **561.9 tok/s** @ 23.3K needle |

### Decode & Speculative Decode Throughput

| Model & Quant | Speculator | Coding | Math / Reasoning | Prose / QA | Acceptance / Cadence | Memory Headroom (2×188 GiB) |
|---|---|---:|---:|---:|---|---|
| **Inkling 2 Mini** *(NVFP4 + MXFP8, TP=1)* | **DSpark `k=7`** | **73.6 tok/s** *(overall)* | — | — | Full HIP graphs, single node | ~160+ GiB free (1 node) |
| **Qwen3.8-Flash-Next** *(Official FP8)* | **MTP `k=5`** | **71.1 tok/s** *(code)* / **59.0** *(think)* | **67.7 tok/s** *(math)* / **52.1** *(comb.)* | **42.9 tok/s** | `5.12 tok/step` (82.4% code) · `70.9–72.5 ms/step` | **47–62 GiB free / node** (`885K` KV tok) |
| **Qwen3.8-Flash-Next** *(Official FP8)* | **MTP `k=3`** | **67.8 tok/s** *(code)* / **54.7** *(think)* | **63.9 tok/s** *(math)* / **55.8** *(comb.)* | **48.9 tok/s** | `3.65 tok/step` (88.4% code) · `53.3–55.0 ms/step` | **49–63 GiB free / node** (`966K` KV tok) |
| **Baidu ERNIE-5.5-Flash-Preview** *(Lossless MXFP4 + FP8)* | **DSpark `k=7`** | **43.5 tok/s** *(code)* / **43.2** *(think)* | **51.2 tok/s** *(math)* / **35.0** *(comb.)* | **20.3–25.7 tok/s** | `5.09–5.98 tok/step` (58–71% acc) · `115.9–117.1 ms/step` | **64–77 GiB free / node** (`329K` KV tok) |
| **DeepSeek-V4.1-Flash-1017** *(MXFP4 + MXFP8)* | **DSpark `k=4`** | **35.7 tok/s** *(34.3 long-code)* | **37.9 tok/s** *(long-QA)* | **26.8 tok/s** *(plain: ~20.5)* | `2.99 tok/step` · `~84 ms/step` *(29.8 tok/s @ 82K ctx)* | ~20–25 GiB free / node |
| **GLM-5.3-Flash** *(RedHatAI NVFP4)* | **MTP `k=5`** | **34.6 tok/s** *(code)* / **25.5** *(plan)* | **35.1 tok/s** *(math)* / **31.4** *(comb.)* | **20.9 tok/s** | `4.69–4.81 tok/step` (73.7–76.2% acc) · `133–135 ms/step` | **55–69 GiB free / node** (`938K` KV tok) |
| **Qwen3-235B-A22B** *(3-bit DWQ hybrid)* | **EAGLE3 `k=1`** | **30.2 tok/s** *(avg chat, +13.4%)* | — | **26.7 tok/s** *(plain)* | `k=1` optimal for MoE verify cost | ~90+ GiB free / node |
| **Qwen3-235B-A22B** *(AWQ INT4)* | **EAGLE3 `k=1`** | **30.0 tok/s** *(peak)* / **26.6** *(chat)* | — | **26.0–26.6 tok/s** *(plain)* | INT8 `lm_head` (+0.6 tok/s, ppl-neutral) | ~80+ GiB free / node |
| **Tencent HY4-Flash** *(Official FP8)* | **DFly2 `k=5`** | **26.3 tok/s** *(32.7–37.7 `quick_bench`)* | **24.1 tok/s** | **17.4 tok/s** | `3.69 tok/step` (53.8% acc) · `~140 ms/step` | ~15–20 GiB free / node (`342K` KV tok) |

---

## Kernel Microbenchmarks (`gfx1151`)

Measured on Radeon 8060S (`gfx1151`) with rotated buffers (cold 32 MB MALL cache):

| Kernel / Primitive | `vllm-strix` | Baseline (Stock vLLM / Triton / PyTorch) | Speedup / Bandwidth |
|---|---:|---:|---|
| **AWQ INT4 GEMV** (`12288×4096`, `M=1`) | `114 µs` | `252 µs` | **2.2×** (`230 GB/s`) |
| **FP8 block-128 GEMV** (`4096×7168`, `M=1`) | `142 µs` | `3,982 µs` *(Triton)* | **28.0×** (`207 GB/s`) |
| **Vectorized `w8_dequant16`** (`5120×8192`) | — | — | **233.8 GB/s** (bit-exact) |
| **Grouped FP8 `wo_a` GEMV** (`T=5` / `T=6`; +`W8_PAD` `K=4096`) | `166 µs` / `173 µs` *(+1.37–1.42× w/ pad)* | `228 µs` / `273 µs` | **1.38× – 1.58×** (bit-exact) |
| **MXFP4 SiTU-GLU dedup** (`T=8, k=10`, 80 pairs, `HI=true`) | `1.013 ms` | `2.074 ms` *(non-dedup)* | **2.05×** (bit-exact) |
| **W4 MoE decode** (`E=128, H=4096, I=768, k=8, T=1`) | `190 µs` | — | **205 GB/s** |
| **NK3 3-bit MoE decode** (same shape) | `138 µs` | `180 µs` *(W4)* | **1.30×** (`217 GB/s`) |
| **WMMA FP8 Paged Indexer** (`8K` / `100K` ctx, 40L) | `0.79 ms` / `6.60 ms` | `24.9 ms` / `189.8 ms` *(scalar)* | **31.2× / 28.8×** |
| **WMMA Sparse MLA (`sparse_mla.hip`)** (HY4 2K prefill / decode) | `252 ms` / `<27 ms` | `13,215 ms` / `2,405 ms` *(Triton)* | **52.4× / ~100×** |
| **WMMA QSA Sparse GQA (`qsa_gqa.hip`)** (4K×2048 full / masked / decode) | `19.1 ms` / `10.2 ms` / `0.02 ms` | `44.5 ms` / `41.5 ms` / `0.06 ms` *(Triton)* | **2.32× – 4.08×** (`438 GB/s` L2/MALL) |
| **Fused mHC (`mhc.hip`, immediate)** (GLM-5.3, 23 steps) | `175.6 ms` | `2,118 ms` *(PyTorch)* | **12.1×** (`-57.3 ms/step`) |
| **USB4 All-Reduce** (`8 KiB` eager / in-graph / fused AR+RMSNorm; incl. `int8`) | `17 µs` / `22 µs` / `24 µs` | — | **6.8 GB/s** per direction (`16 MiB`) |

---

## Architecture & Plugin Entry Points

`vllm-strix` hooks cleanly into vLLM via standard Python entry points:

- `vllm.platform_plugins` → `StrixRocmPlatform` (`RocmPlatform` subclass selecting the USB4 communicator and enabling ROCm quantization targets).
- `vllm.general_plugins` → registers custom quantization methods (`strix_awq`, `strix_gptq`, `strix_fp8`), RDNA 3.5 WMMA attention/indexer/mHC hooks, post-grad `all_reduce + RMSNorm` fusion (`arfuse.py`), and model-specific adapters (`ernie55.py`, `ds41/`, `hy4flash.py`, `glm53.py`, `qwen38.py`, `inkling2/`).

### USB4 Transport (`csrc/usb4/`)

Each collective is a **post kernel → CPU progress thread → finish kernel** pipeline with a device-resident sequence counter, keeping collectives **100% HIP-graph capturable**:

1. **Post kernel** copies operands to pinned coherent host memory and publishes the next sequence number.
2. **Per-stream CPU threads** stripe large payloads in 64-byte-aligned chunks across all 4 `/dev/tbstreamN` channels with 16-byte sequence/desync headers.
3. **Finish kernel** polls in a single block until completion and combines peer data (optionally fusing residual add + RMSNorm in `Channel.allreduce_add_rmsnorm`).

Lifecycle guarantees (to avoid AMD v1 USB4 NHI hangs): open each stream once, rendezvous over gloo before writing, exchange hellos to auto-remap crossed cables, never close on error paths, and run a quiesce + goodbye barrier on teardown.

---

## Quick Start

### Install (build natively on each Strix Halo node)

```bash
uv pip install --python <path-to-vllm-venv>/bin/python --no-deps -e /path/to/vllm-strix
```

> **Note:** Build the C++/HIP extension (`vllm_strix/_C*.so`) natively on each node rather than copying compiled `.so` binaries across machines.

### Launch a TP=2 Pair

```bash
# Generic launcher (rank 0 API server + rank 1 headless peer)
scripts/strix_pair.sh up <model_path> [vllm serve args...]
scripts/strix_pair.sh down

# Preconfigured model profiles (ernie55 | qwen38 | glm53 | hy4 | ds41 | w4 | dwq)
scripts/serve_hermes.sh up ernie55
scripts/serve_hermes.sh up qwen38
scripts/serve_hermes.sh up glm53
scripts/serve_hermes.sh up hy4
scripts/serve_hermes.sh up ds41
scripts/serve_hermes.sh down
```

### Key Environment Variables

| Env Var | Default | Meaning |
|---|---|---|
| `VLLM_STRIX_PLATFORM` | `1` | `0` disables the platform plugin (stock ROCm) |
| `VLLM_STRIX_USB4` | `1` | `0` keeps stock collectives |
| `VLLM_STRIX_QUANT` | `1` | `0` keeps stock quantization kernels |
| `VLLM_STRIX_W8` | `1` | `0` keeps stock FP8/INT8 linear kernels |
| `VLLM_STRIX_W8_PAD` | `0` (`1` in profiles) | Pads 4 KiB-multiple FP8 rows by +128 B to avoid MALL/DRAM channel aliasing |
| `VLLM_STRIX_USB4_DEVICES` | `/dev/tbstream0,...,3` | Explicit stream list (never auto-pairs) |
| `VLLM_STRIX_USB4_CAPACITY_MB` | `64` | Pinned TX/RX buffer size per stream |
| `VLLM_STRIX_USB4_TIMEOUT_MS` | `600000` | Per-op transport timeout (covers compile skew) |
| `VLLM_STRIX_W4_GEMV_MAX_M` / `W8_GEMV_MAX_M` | `16` | Decode GEMV cutoff (above uses dequant + hipBLASLt) |
| `VLLM_STRIX_MOE_MAX_T` | `16` | Custom MoE decode cutoff (above uses WMMA/Triton prefill) |
| `VLLM_STRIX_LOAD_CLONE` | `0` (`1` in profiles) | Clones small CPU tensors during load and filters MTP shards to prevent GTT spikes & speed up sshfs loads |
| `VLLM_STRIX_QWEN38` / `QSA_WMMA` | `1` | Enables Qwen3.8 QSA WMMA kernel, INT8 `lm_head`, and `k=5` ring capacity alignment |
| `VLLM_STRIX_ERNIE55` | `1` | Enables lazy ROCm/gfx1151 adapter for `baidu/vLLM-ERNIE` (`ERNIE-5.5-Flash-Preview`) |
| `VLLM_STRIX_MOE_WMMA_CFG` | `-1` (auto) | Overrides WMMA grouped-GEMM MoE tile config (`3` = `BM=128` for 512E MXFP4 prefill) |
| `VLLM_STRIX_GLM53` / `HY4FLASH` / `INKLING2` | `0` | Enables model-specific gfx1151 adapters |

---

## Credits & Attribution

This plugin incorporates ideas and/or code patterns from the following open-source projects (see [NOTICE](NOTICE)):

- **radiance / `libhalo`** (Deadcode and contributors, Apache-2.0): `gfx1151` FP8/WMMA kernel design and tuning methodology.
- **GORGON Engine 2** (`strix-halo-engine-lab` / hyukudan, Apache-2.0): `tbstream` USB4 wire contract.
- **ggml / `llama.cpp`** (ikawrakow and contributors, MIT): i-quant lookup grids (`csrc/kernels/iq_grids.h`).
- **AngelSpec / Tencent** (Apache-2.0 / MIT TorchSpec headers): DFly2 speculative decoding reference.
- **Baidu `vLLM-ERNIE`** (`baidu/vLLM-ERNIE`, Apache-2.0): upstream ERNIE-5.5-Flash model definitions bridged onto ROCm/`gfx1151` by `vllm_strix/ernie55.py`.
