# SPDX-License-Identifier: Apache-2.0
"""vLLM's _C top_k_per_row_prefill / _decode (used by the DeepSeek-V4.1 indexer) vs torch.topk on gfx1151."""
import torch
import vllm._custom_ops  # noqa: F401  (loads torch.ops._C)

torch.manual_seed(0)
K = 512
for N in (600, 1000, 2048, 3000, 6000, 20000, 65536):
    rows = 4
    logits = torch.randn(rows, N, device="cuda")
    # decode: valid length per row = seq_len
    seq_lens = torch.tensor([N - 3 * i for i in range(rows)], dtype=torch.int32, device="cuda")
    for i in range(rows):
        logits[i, seq_lens[i]:] = float("-inf")
    out = torch.full((rows, K), -1, dtype=torch.int32, device="cuda")
    try:
        torch.ops._C.top_k_per_row_decode(logits, 1, seq_lens, out, rows, logits.stride(0), logits.stride(1), K)
    except Exception as e:
        print(f"N={N} decode op error: {e}")
        continue
    torch.cuda.synchronize()
    ok = 0
    for i in range(rows):
        ref = set(torch.topk(logits[i, :seq_lens[i]], min(K, int(seq_lens[i]))).indices.tolist())
        got = set(x for x in out[i].tolist() if x >= 0)
        ok += len(ref & got) / len(ref)
    print(f"N={N:6d} decode top-512 overlap with torch.topk: {ok / rows:.4f}")
    # prefill variant: row_starts / row_ends
    starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ends = seq_lens.clone()
    out2 = torch.full((rows, K), -1, dtype=torch.int32, device="cuda")
    try:
        torch.ops._C.top_k_per_row_prefill(logits, starts, ends, out2, rows, logits.stride(0), logits.stride(1), K)
        torch.cuda.synchronize()
        ok = 0
        for i in range(rows):
            ref = set(torch.topk(logits[i, :seq_lens[i]], min(K, int(seq_lens[i]))).indices.tolist())
            got = set(x for x in out2[i].tolist() if x >= 0)
            ok += len(ref & got) / len(ref)
        print(f"N={N:6d} prefill top-512 overlap: {ok / rows:.4f}")
    except Exception as e:
        print(f"N={N} prefill op error: {e}")
