# SPDX-License-Identifier: Apache-2.0
"""USB4 channel protocol test without USB4: two ranks in one process, linked by socketpairs,
on two HIP streams of one GPU. Covers eager ops and captured HIP graphs replayed many times."""

import os
import socket
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vllm_strix import _C  # noqa: E402

dev = "cuda"
NSTREAMS = 4
CAP = 8 << 20


def make_pair():
    a_fds, b_fds = [], []
    for _ in range(NSTREAMS):
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        a_fds.append(a.detach())
        b_fds.append(b.detach())
    c0 = _C.Channel.from_fds(a_fds, 0, CAP)
    c1 = _C.Channel.from_fds(b_fds, 1, CAP)
    import threading

    out = {}
    t = threading.Thread(target=lambda: out.setdefault(1, c1.pair(1234, 5000)))
    t.start()
    out[0] = c0.pair(1234, 5000)
    t.join()
    print("paired:", out[0], "|", out[1])
    return c0, c1


def all_reduce_both(chs, streams, xs):
    outs = []
    for r in (0, 1):
        with torch.cuda.stream(streams[r]):
            o = torch.empty_like(xs[r])
            chs[r].all_reduce(o.data_ptr(), xs[r].data_ptr(), xs[r].numel(), {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}[xs[r].dtype], streams[r].cuda_stream)
            outs.append(o)
    return outs


def main():
    c0, c1 = make_pair()
    chs = (c0, c1)
    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    ok = True
    # eager: various sizes and dtypes, including one larger than the channel capacity
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for n in (1, 7, 4096, 7168, 100_000, (CAP // 2) + 123):
            xs = [torch.randn(n, device=dev).to(dtype) for _ in range(2)]
            torch.cuda.synchronize()
            o0, o1 = all_reduce_both(chs, streams, xs)
            torch.cuda.synchronize()
            want = (xs[0].float() + xs[1].float()).to(dtype)
            good = torch.equal(o0, want) and torch.equal(o1, want)
            ok &= good
            print(f"{'OK ' if good else 'BAD'} eager all_reduce {dtype} n={n}")
    # swap (all_gather building block)
    a = torch.arange(1000, device=dev, dtype=torch.int32)
    b = -torch.arange(1000, device=dev, dtype=torch.int32)
    ra, rb = torch.empty_like(a), torch.empty_like(b)
    with torch.cuda.stream(streams[0]):
        c0.swap(ra.data_ptr(), a.data_ptr(), a.numel() * 4, streams[0].cuda_stream)
    with torch.cuda.stream(streams[1]):
        c1.swap(rb.data_ptr(), b.data_ptr(), b.numel() * 4, streams[1].cuda_stream)
    torch.cuda.synchronize()
    good = torch.equal(ra, b) and torch.equal(rb, a)
    ok &= good
    print(f"{'OK ' if good else 'BAD'} swap")
    # send/recv
    with torch.cuda.stream(streams[0]):
        c0.send(a.data_ptr(), a.numel() * 4, streams[0].cuda_stream)
    with torch.cuda.stream(streams[1]):
        c1.recv(rb.data_ptr(), a.numel() * 4, streams[1].cuda_stream)
    torch.cuda.synchronize()
    good = torch.equal(rb, a)
    ok &= good
    print(f"{'OK ' if good else 'BAD'} send/recv")

    # graph capture: 20 chained all-reduces per graph, replayed 50 times with new inputs
    n = 4096
    static = [torch.zeros(n, device=dev, dtype=torch.bfloat16) for _ in range(2)]
    results = [None, None]
    graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    torch.cuda.synchronize()
    # capture one rank at a time; capture does not execute, so nothing is published yet
    for r in (0, 1):
        with torch.cuda.graph(graphs[r], stream=streams[r]):
            y = static[r]
            for _ in range(20):
                o = torch.empty_like(y)
                chs[r].all_reduce(o.data_ptr(), y.data_ptr(), n, 0, streams[r].cuda_stream)
                y = o * 0.5
            results[r] = y
    torch.cuda.synchronize()
    for it in range(50):
        xs = [torch.randn(n, device=dev).bfloat16() for _ in range(2)]
        static[0].copy_(xs[0])
        static[1].copy_(xs[1])
        torch.cuda.synchronize()
        for r in (0, 1):  # each rank's graph on its own stream, or rank 0 waits on rank 1 forever
            with torch.cuda.stream(streams[r]):
                graphs[r].replay()
        torch.cuda.synchronize()
        want = [xs[0], xs[1]]
        y0, y1 = xs[0], xs[1]
        for _ in range(20):
            s = (y0.float() + y1.float()).bfloat16()
            y0 = y1 = s * 0.5
        good = torch.equal(results[0], y0) and torch.equal(results[1], y0)
        if not good:
            ok = False
            print(f"BAD graph replay {it}")
            break
    else:
        print("OK  graph capture + 50 replays x 20 all-reduces")

    # latency: eager small all-reduce round trips on the loopback
    import time

    x = [torch.randn(4096, device=dev).bfloat16() for _ in range(2)]
    for _ in range(50):
        all_reduce_both(chs, streams, x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(500):
        all_reduce_both(chs, streams, x)
    torch.cuda.synchronize()
    print(f"loopback eager 8 KiB all_reduce: {(time.perf_counter() - t0) / 500 * 1e6:.1f} us")
    print("stats:", c0.stats())
    import threading

    res = {}
    t = threading.Thread(target=lambda: res.setdefault(1, c1.goodbye(5000)))
    t.start()
    res[0] = c0.goodbye(5000)
    t.join()
    ok &= res[0] and res[1]
    print(f"{'OK ' if res[0] and res[1] else 'BAD'} goodbye")
    c0.close()
    c1.close()
    print("ALL OK" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
