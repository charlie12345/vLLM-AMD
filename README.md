# vllm-strix

A vLLM 0.34 plugin for AMD Strix Halo (gfx1151, Radeon 8060S). It adds two things:

- **Dual-USB4 tensor parallelism.** Two machines connected by two USB4/Thunderbolt cables (4
  `/dev/tbstreamN` streams) run one model with `--tensor-parallel-size 2`. The collectives can
  be recorded into CUDA/HIP graphs, so vLLM's FULL and PIECEWISE graph modes stay on.
- **gfx1151 decode kernels for quantised weights:**
  - int4: AWQ, GPTQ MoE;
  - FP8 e4m3: per-tensor, per-channel and 128x128 block scales, dense and MoE;
  - INT8 per-channel.

  The plugin also ships tuned Triton fused-MoE configs for prefill.

It is an out-of-tree plugin: vLLM's own files are not modified. Entry points:

- `vllm.platform_plugins` → `StrixRocmPlatform`, a `RocmPlatform` subclass that selects the
  USB4 communicator.
- `vllm.general_plugins` → registers `strix_awq`, `strix_gptq` and `strix_fp8`, which win the
  checkpoint override probe. It also puts the FP8, FP8-block and INT8 kernels at the front of
  vLLM's ROCm kernel lists.

## Use

```bash
uv pip install --python ~/vllm-usb4/venv/bin/python --no-deps -e ~/vllm-strix   # both machines
scripts/strix_pair.sh up <model> [vllm serve args...]   # rank 0 here (API :8000), rank 1 headless on amd-halo
scripts/strix_pair.sh down                              # SIGTERM -> vLLM teardown -> USB4 goodbye barrier
```

### Settings

| Env var | Default | Meaning |
|---|---|---|
| `VLLM_STRIX_PLATFORM` | 1 | 0 disables the platform plugin (stock ROCm) |
| `VLLM_STRIX_USB4` | 1 | 0 keeps stock collectives |
| `VLLM_STRIX_QUANT` | 1 | 0 keeps stock quantisation kernels |
| `VLLM_STRIX_W8` | 1 | 0 keeps stock FP8/INT8 linear kernels |
| `VLLM_STRIX_USB4_DEVICES` | `/dev/tbstream0,...,3` | explicit list; never auto-pairing |
| `VLLM_STRIX_USB4_CAPACITY_MB` | 64 | pinned TX/RX buffer size (larger messages are chunked) |
| `VLLM_STRIX_USB4_TIMEOUT_MS` | 600000 | per-op transport timeout (covers compile skew between ranks) |
| `VLLM_STRIX_USB4_PROGRESS_CPU` | -1 | pin the progress thread to this CPU |
| `VLLM_STRIX_W4_GEMV_MAX_M` / `VLLM_STRIX_W8_GEMV_MAX_M` | 16 | GEMV up to this many tokens, dequant + hipBLASLt above |
| `VLLM_STRIX_MOE_MAX_T` | 16 | strix MoE decode kernel up to this many tokens, Triton above |

## Design notes

### USB4 channel (`csrc/usb4/`)

Each collective is two kernels plus a CPU progress thread:

1. The **post kernel** copies the operand into pinned coherent host memory. It takes the next
   sequence number from a *device-resident* counter and publishes it.
2. The **progress thread** moves the bytes over the four tbstreams. Large messages are striped
   in 64-byte-aligned parts, alternating cables. Every part carries a 16-byte header that is used
   to detect desync.
3. The **finish kernel** spins until the transfer is done, then combines the peer's data.

Nothing the graph needs is baked in at capture time, so replays stay in sequence.

Lifecycle rules (from root-causing NHI hangs on AMD v1 USB4 hosts):

- Open each stream once.
- Rendezvous over the gloo CPU group before the first byte is written.
- Exchange hellos to verify the pairing; crossed cables are remapped.
- Never close on an error path.
- On shutdown: quiesce, then a monitored barrier, then a goodbye on every stream, then close.

### Decode kernels (`csrc/kernels/`)

- **Structure.** Decode is a weight stream. Each lane keeps 4×16-byte non-temporal loads in
  flight, and lanes per row are chosen from K: a whole wave per row for K ≥ 4096, 8 lanes for
  short rows. This was tuned against a 250 GB/s read roofline (`tests/tune_w4.py`).
- **Widening.** Weights are widened in registers with exact exponent tricks:
  - int4 → f16/bf16, minus the zero point;
  - e4m3 → f16 or bf16 (both ×2^-8; for bf16 the exponent is rebiased, so products never become
    f32 denormals, which v_dot2 flushes to zero);
  - int8 → f16.

  Results accumulate in f32 via `v_dot2_f32_{f16,bf16}`.
- **MoE.** Gate+up and SiLU are fused. The down projection is fused with the top-k weighted sum,
  in fixed slot order with no atomics, so results are deterministic.
- **Prefill.** Dense layers dequantise, then run hipBLASLt. MoE layers use vLLM's Triton
  kernels with tuned configs.

## Measurements

All numbers are on gfx1151. The weights are dummy (random) and rotated so the 32 MB cache serves
nothing.

| Kernel | strix | stock vLLM 0.34 |
|---|---|---|
| AWQ int4 GEMV 12288x4096, 1 token | 114 µs (230 GB/s) | 252 µs |
| AWQ int4 GEMV 6144x4096, 4 tokens | 80 µs | 138 µs |
| FP8 block-128 GEMV 4096x7168, 1 token | 142 µs (207 GB/s) | 3982 µs (Triton) |
| FP8 block MoE decode, E128 H4096 I768 top-8, 1 token | 443 µs (170 GB/s) | — |
| W4 MoE decode, E128 H4096 I768 top-8, 1 token | 190 µs (205 GB/s) | — |
| USB4 all-reduce, 8 KiB | 17 µs eager, ~22 µs inside the decode graph | — |

End to end, dummy Qwen3-235B-A22B, TP=2 over USB4 (single user):

| Setup | Decode | Prefill 2K | Prefill 7K |
|---|---|---|---|
| stock vLLM 0.34 kernels + strix USB4 | 6.8 tok/s | 476 tok/s | 423 tok/s |
| strix, AWQ | 25.5 tok/s | 714 tok/s | 594 tok/s |
| strix, AWQ, `VLLM_STRIX_LMHEAD_W8=1` | 26.1 tok/s | 710 tok/s | 595 tok/s |
| strix, AWQ, `--attention-backend TRITON_ATTN` | 26.0 tok/s | 716 tok/s | 556 tok/s |
| strix, FP8 block | 12.8 tok/s | 635 tok/s | 530 tok/s |

What changed along the way, in order of effect:

- **Decode GEMV:** the tuned W4/W8 decode GEMV (about 3.7x over stock vLLM's ROCm AWQ path).
- **USB4 collectives:**
  - in-graph all-reduce of about 18 us for 8 KiB;
  - 6.8 GB/s per direction for 16 MiB, with per-stream I/O threads;
  - one-block host polling.
- **MoE prefill:** the WMMA grouped GEMM, 1.5x over vLLM's Triton WNA16 path and 4.6x for FP8.

Measured and rejected:

- staging activations in LDS (slower);
- 2 or 4 MoE down slots in flight (register pressure);
- split-tile MoE alignment (neutral on uniform routes, opt-in);
- WMMA prefetch depth 2 or 6, or a 128x256 tile;
- 8192-token prefill chunks.

Remaining levers, from the Neon and Codex reviews:

- speculative decoding (needs a real checkpoint);
- a WMMA flash-attention prefill kernel for head_dim 128 (about 14% of 2K prefill, more at long context);
- overlapping all-reduce with compute;
- an all-reduce payload compressed with rank-consistent INT8 (lossy);
- fusing all-reduce + residual + RMSNorm.

## Credits

This plugin includes ideas from these Apache-2.0 projects (see NOTICE):

- **radiance's libhalo** (Deadcode and the radiance contributors): the gfx1151 kernel design
  (fp8 widening, tuning approach).
- **GORGON Engine 2** (strix-halo-engine-lab): the tbstream wire contract.
