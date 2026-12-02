"""Step 0: at what dedicated-memory level does WSL2 start putting GPU allocations in shared (system) memory?

Allocates and zero-fills one block at a time (default 64 MiB), holding after each one, and prints a line per step
with the UTC time, MiB allocated, and cudaMemGetInfo free. Run it alongside gpu-shared-mem.ps1, which logs Windows
Dedicated and Shared Usage at 1 Hz: the step where Dedicated stops rising and Shared starts rising is the
threshold. It stops at --max-mib (default 9216, a little past physical VRAM), re-touches every block once and times
it (a spilled block is read over PCIe, so the time jumps), then frees everything.
Use ramp-with-spill.ps1 to run both together. Not a measurement; nothing else may be on the GPU.
"""
import argparse
import datetime
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--max-mib", type=int, default=9216)
p.add_argument("--step-mib", type=int, default=64)
p.add_argument("--hold", type=float, default=1.2)
a = p.parse_args()
MiB = 1 << 20


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


torch.cuda.init()
free0, total = torch.cuda.mem_get_info()
print(f"{now()} start: cudaMemGetInfo free {free0 / MiB:.0f} of {total / MiB:.0f} MiB; torch {torch.__version__}", flush=True)
blocks = []
while len(blocks) * a.step_mib < a.max_mib:
    try:
        blocks.append(torch.zeros(a.step_mib * MiB, dtype=torch.uint8, device="cuda"))
    except torch.OutOfMemoryError:
        print(f"{now()} OOM at {len(blocks) * a.step_mib} MiB", flush=True)
        break
    torch.cuda.synchronize()
    time.sleep(a.hold)
    free, _ = torch.cuda.mem_get_info()
    print(f"{now()} alloc {len(blocks) * a.step_mib} MiB, cudaMemGetInfo free {free / MiB:.0f} MiB", flush=True)

# Re-touch: read+write every byte once. Resident in VRAM this runs at hundreds of GB/s; spilled parts cross PCIe.
for rep in range(2):
    t0 = time.perf_counter()
    for b in blocks:
        b.add_(1)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gb = 2 * len(blocks) * a.step_mib * MiB / 1e9
    print(f"{now()} re-touch {rep}: {len(blocks)} blocks in {dt:.3f} s = {gb / dt:.1f} GB/s effective", flush=True)

# Same timing on just the first 1 GiB (allocated early, so surely in VRAM unless the OS moved it later).
first = blocks[: 1024 // a.step_mib]
t0 = time.perf_counter()
for b in first:
    b.add_(1)
torch.cuda.synchronize()
dt = time.perf_counter() - t0
print(f"{now()} first 1 GiB re-touch: {dt * 1e3:.1f} ms = {2 * 1024 * MiB / 1e9 / dt:.1f} GB/s", flush=True)
time.sleep(3)
del blocks, first
torch.cuda.empty_cache()
print(f"{now()} freed; cudaMemGetInfo free {torch.cuda.mem_get_info()[0] / MiB:.0f} MiB", flush=True)
