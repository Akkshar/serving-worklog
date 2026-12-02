#!/usr/bin/env python3
"""#7 serving worklog: snapshot the frozen environment into one JSON file (PROTOCOL section 1).

Records:
- GPU, driver and VBIOS (nvidia-smi -q);
- WSL kernel, distro, CPU threads and RAM;
- Windows build;
- Python version;
- both venvs' full package lists and stack versions;
- the CUDA/JIT toolchain pins;
- model revisions.

Usage: python3 env_snapshot.py <out.json>   (run in WSL; no GPU load, nothing installed)
"""
import json
import os
import pathlib
import platform
import subprocess
import sys

R = pathlib.Path.home() / "serving-worklog"


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # recorded, not fatal
        return f"ERROR {e!r}"


def freeze(venv):
    lines = sh(str(R / venv / "bin/python"), "-I", "-m", "pip", "freeze") or sh(
        str(pathlib.Path.home() / ".local/bin/uv"), "pip", "freeze", "--python", str(R / venv / "bin/python"))
    return sorted(l for l in lines.splitlines() if l and not l.startswith("#"))


def pick(pkgs, names):
    out = {}
    for p in pkgs:
        n = p.split("==")[0].lower()
        if n in names:
            out[n] = p.split("==")[-1]
    return out


snap = {
    "nvidia_smi_q": sh("/usr/lib/wsl/lib/nvidia-smi", "-q"),
    "nvidia_smi_query": sh("/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name,driver_version,vbios_version,memory.total,pci.bus_id,display_active,pstate",
                           "--format=csv,noheader"),
    "uname": " ".join(platform.uname()),
    "os_release": pathlib.Path("/etc/os-release").read_text(),
    "nproc": os.cpu_count(),
    "free": sh("free", "-m"),
    "windows_ver": sh("cmd.exe", "/c", "ver"),
    "wsl_version": sh("wsl.exe", "--version").replace("\x00", ""),
    "system_python": sys.version,
    "models": {d.name: (d / "REVISION").read_text().strip() for d in (pathlib.Path.home() / "models").iterdir() if (d / "REVISION").exists()},
}
key = {"vllm", "sglang", "sglang-kernel", "torch", "flashinfer-python", "transformers", "xgrammar", "nvidia-cuda-nvcc",
       "nvidia-cuda-crt", "nvidia-nvvm", "nvidia-cuda-runtime", "nvidia-cudnn-cu13", "nvidia-nccl-cu13", "triton", "aiohttp", "numpy"}
for v in (".venv-vllm", ".venv-sglang"):
    pk = freeze(v)
    snap[v] = {"key": pick(pk, key), "freeze": pk, "python": sh(str(R / v / "bin/python"), "-I", "-V")}
pathlib.Path(sys.argv[1]).write_text(json.dumps(snap, indent=1))
print(f"wrote {sys.argv[1]}: vllm venv {snap['.venv-vllm']['key']}, sglang venv {snap['.venv-sglang']['key']}")
