# SPDX-License-Identifier: Apache-2.0
"""Two-node test over the real USB4 streams, using the same open/pair/close path as vLLM.

Run on both nodes at about the same time:
  desktop: python tests/test_usb4_pair.py 0 <desktop-ip>
  halo:    python tests/test_usb4_pair.py 1 <desktop-ip>
"""

import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vllm_strix.communicator import _acquire, _release  # noqa: E402

DT = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}


def main():
    rank, master = int(sys.argv[1]), sys.argv[2]
    dist.init_process_group("gloo", init_method=f"tcp://{master}:29561", rank=rank, world_size=2,
                            timeout=__import__("datetime").timedelta(seconds=120))
    torch.cuda.set_device(0)
    t0 = time.perf_counter()
    ch = _acquire(dist.group.WORLD, rank, (0, 1))
    print(f"[{rank}] paired in {(time.perf_counter() - t0) * 1e3:.0f} ms", flush=True)
    s = torch.cuda.current_stream()
    ok = True

    def ar(x):  # the current stream at call time: inside graph capture that is the capture stream
        o = torch.empty_like(x)
        ch.all_reduce(o.data_ptr(), x.data_ptr(), x.numel(), DT[x.dtype], torch.cuda.current_stream().cuda_stream)
        return o

    # correctness: both ranks derive both inputs from seeds
    for dtype in (torch.bfloat16, torch.float32):
        for n in (1, 2048, 4096, 7168, 65536, 1 << 20, 24 << 20):
            g = [torch.Generator(device="cuda").manual_seed(1000 * r + n) for r in (0, 1)]
            xs = [torch.randn(n, device="cuda", generator=g[r]).to(dtype) for r in (0, 1)]
            o = ar(xs[rank])
            torch.cuda.synchronize()
            want = (xs[0].float() + xs[1].float()).to(dtype)
            good = torch.equal(o, want)
            ok &= good
            print(f"[{rank}] {'OK ' if good else 'BAD'} all_reduce {dtype} n={n}", flush=True)
    dist.barrier()

    # latency, eager
    for nbytes in (2048, 8192, 14336, 65536, 1 << 20, 16 << 20):
        x = torch.randn(nbytes // 2, device="cuda").bfloat16()
        it = 400 if nbytes <= 65536 else 40
        for _ in range(20):
            ar(x)
        torch.cuda.synchronize()
        dist.barrier()
        a = time.perf_counter()
        for _ in range(it):
            ar(x)
        torch.cuda.synchronize()
        us = (time.perf_counter() - a) / it * 1e6
        print(f"[{rank}] eager {nbytes:>9d} B: {us:8.1f} us  ({nbytes / us / 1e3:.2f} GB/s per direction)", flush=True)

    # latency inside a captured graph: 94 chained 8 KiB all-reduces (one decode step of a 94-layer
    # model has ~188), replayed 30 times
    n = 4096
    xin = torch.randn(n, device="cuda").bfloat16()
    gr = torch.cuda.CUDAGraph()
    dist.barrier()
    with torch.cuda.graph(gr):
        y = xin
        for _ in range(94):
            y = ar(y) * 0.5
    torch.cuda.synchronize()
    dist.barrier()
    a = time.perf_counter()
    for _ in range(30):
        gr.replay()
    torch.cuda.synchronize()
    us = (time.perf_counter() - a) / 30 / 94 * 1e6
    print(f"[{rank}] graph: {us:.1f} us per 8 KiB all-reduce", flush=True)
    # identical results on both ranks
    h = torch.tensor([float(y.float().sum())])
    hs = [torch.zeros(1), torch.zeros(1)]
    dist.all_gather(hs, h)
    same = hs[0].item() == hs[1].item()
    ok &= same
    print(f"[{rank}] {'OK ' if same else 'BAD'} ranks agree after graph replays", flush=True)
    print(f"[{rank}] stats: {ch.stats()}", flush=True)

    _release((0, 1), graceful=True)
    dist.barrier()
    print(f"[{rank}] {'ALL OK' if ok else 'FAILURES'}", flush=True)
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
