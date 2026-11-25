# SPDX-License-Identifier: Apache-2.0
"""Summarise a rocprofv3 kernel trace (CSV): total / count / mean per kernel name."""
import csv
import glob
import sys
from collections import defaultdict

files = glob.glob(sys.argv[1] + "/**/*kernel_trace.csv", recursive=True)
tot = defaultdict(float)
cnt = defaultdict(int)
for f in files:
    for r in csv.DictReader(open(f)):
        n = r["Kernel_Name"][:120]
        d = (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3
        tot[n] += d
        cnt[n] += 1
allt = sum(tot.values())
print(f"{len(files)} trace files, {sum(cnt.values())} kernels, {allt / 1e3:.1f} ms total GPU time")
for n, v in sorted(tot.items(), key=lambda kv: -kv[1])[:30]:
    print(f"{v / 1e3:9.1f} ms {cnt[n]:7d} x {v / cnt[n]:8.1f} us  {n}")
