"""Step 0: how much VRAM can one CUDA process actually allocate under WSL2?

Compares torch.cuda.mem_get_info() (cudaMemGetInfo) with what really allocates: 64 MiB blocks until the first OOM,
then 4 MiB blocks to refine. Everything is freed at the end. Run with a venv python, nothing else on the GPU.
Usage (WSL): ~/serving-worklog/.venv-vllm/bin/python -I /mnt/c/Users/akksh/OneDrive/Desktop/GPU/vram-probe.py
"""
import subprocess
import torch

MiB = 1 << 20


def smi():
    q = "memory.used,memory.free,memory.total"
    return subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


torch.cuda.init()
free0, total = torch.cuda.mem_get_info()
print(f"torch {torch.__version__}, device {torch.cuda.get_device_name(0)}")
print(f"cudaMemGetInfo at start: free {free0 / MiB:.0f} MiB of total {total / MiB:.0f} MiB")
print(f"nvidia-smi at start (used, free, total): {smi()}")

blocks = []
for size in (64 * MiB, 4 * MiB):
    while True:
        try:
            blocks.append(torch.empty(size, dtype=torch.uint8, device="cuda"))
        except torch.OutOfMemoryError:
            break
alloc = sum(b.numel() for b in blocks)
free1, _ = torch.cuda.mem_get_info()
print(f"allocated before OOM: {alloc / MiB:.0f} MiB ({len(blocks)} blocks); cudaMemGetInfo free then: {free1 / MiB:.0f} MiB")
print(f"nvidia-smi at peak (used, free, total): {smi()}")
# context overhead = what this process holds beyond the tensors
print(f"torch reserved {torch.cuda.memory_reserved() / MiB:.0f} MiB")
del blocks
torch.cuda.empty_cache()
print(f"after free: cudaMemGetInfo free {torch.cuda.mem_get_info()[0] / MiB:.0f} MiB; nvidia-smi {smi()}")
