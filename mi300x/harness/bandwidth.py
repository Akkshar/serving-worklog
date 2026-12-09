#!/usr/bin/env python3
"""#7 part 2 (MI300X), PROTOCOL v1.4: device-to-device copy bandwidth, the ceiling E1 compares batch-1 decode
against. On the laptop that ceiling came from gpu-qsim's measurement on the same GPU; here it's measured at step 0 on
the VM, inside the vLLM image, so nothing needs compiling.

Method (the same as gpu-qsim's):
- a torch tensor copy dst.copy_(src) of N bytes; each copy reads N and writes N, so 2N bytes move;
- 11 timed copies per size, synchronizing the device before and after each; the first is dropped as warm-up;
- reported: the median of the other 10, as GB/s = 2N / median / 1e9.
Sizes: 2 GiB (gpu-qsim's) and 8 GiB, both far beyond MI300X's 256 MB Infinity Cache, so the copy runs from HBM.
torch on ROCm keeps the torch.cuda API, so the same code runs on an AMD GPU and on CPU (the laptop's end-to-end test).

Usage: bandwidth.py [--gib 2,8] [--iters 11] [--device cuda|cpu] [--out bandwidth.json]
"""
import argparse
import json
import statistics
import sys
import time

import torch


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gib", default="2,8")
    ap.add_argument("--iters", type=int, default=11)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    out = {"device": a.device, "torch_version": torch.__version__,
           "hip_version": getattr(torch.version, "hip", None), "cuda_version": torch.version.cuda,
           "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "method": "dst.copy_(src), 2N bytes per copy, median of iters-1 after dropping the first", "results": []}
    for gib in [float(x) for x in a.gib.split(",")]:
        n = int(gib * 2**30)
        src = torch.empty(n, dtype=torch.uint8, device=dev).fill_(1)
        dst = torch.empty_like(src)
        times = []
        for _ in range(a.iters):
            sync()
            t0 = time.perf_counter()
            dst.copy_(src)
            sync()
            times.append(time.perf_counter() - t0)
        med = statistics.median(times[1:])
        out["results"].append({"gib": gib, "bytes": n, "iters": a.iters, "times_s": [round(t, 6) for t in times],
                               "median_s": round(med, 6), "gb_per_s": round(2 * n / med / 1e9, 1)})
        print(f"{gib:g} GiB: median {med * 1e3:.3f} ms -> {2 * n / med / 1e9:.1f} GB/s", flush=True)
        del src, dst
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    else:
        print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
