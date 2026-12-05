# Step 0 log (environment check for the #7 serving worklog)

Moves to `~/serving-worklog/env/step0-log.md` when the repo exists.

## 2026-12-02 ~20:48 IST: pre-install checks (read-only)

| Check | Result |
|---|---|
| Campaign chain running? | No (`chain.py` / `campaign.py` / `sigrok-cli` absent) |
| Power | AC (BatteryStatus 2), battery 79% |
| Games | None. Steam client and webhelper are open, but no game process |
| GPU | RTX 3070 Ti Laptop GPU, driver 592.00, driver CUDA 13.1, 8192 MiB |
| **Display on the dGPU?** | **Yes** (`display_active = Enabled`). Windows apps (explorer, browsers, Steam, NVIDIA overlay, Claude, WhatsApp…) hold ~2.0 GB |
| Free VRAM seen from WSL | **6030 MiB** (1988 used) |
| Idle GPU temperature | 57.0 °C mean over 31 × 1 s samples (min 57, max 57), at P5/P8 and ~18 W. T_start = 62 °C **for this GPU mode**; re-measure if the mode changes |
| WSL distro | Ubuntu-24.04 only (24.04.4 LTS), kernel 6.18.33.2-microsoft-standard-WSL2, hostname SorryGoHome, user akksh |
| WSL CPU / RAM / swap | 20 threads / 7 GB (default 50%; no `.wslconfig`) / 2 GB swap |
| Disk | C: 152.8 GB free (the real limit; the WSL vhdx says 917 GB) |
| Python in WSL | 3.12.3 (system) |
| uv in WSL | `~/.local/bin/uv`, not on the non-login PATH, so scripts call it by full path. `~/.cache/uv` holds 4.7 GB |
| nvcc / nsys / docker in WSL | none / none / none. Nsight Systems 2025.5.2 is installed on **Windows** only |
| Existing project / HF cache | none / none |
| Telemetry fields | `clocks_event_reasons.active` works on driver 592; the old `clocks_throttle_reasons.active` also works. 0x1 = GPU idle |

## Candidate versions (PyPI metadata, 2026-12-02)

| Package | Version | Released | Key pins |
|---|---|---|---|
| vLLM | 0.34.0 | 2026-11-16 | torch==2.14.0, flashinfer-python==0.7.3 |
| SGLang | 1.0.0 | 2026-12-01 (one day old) | torch==2.14.1, flashinfer_python[cu13]==0.7.4; cp312 wheel, manylinux_2_34 (Ubuntu 24.04 has glibc 2.39, so OK) |
| torch 2.14.x | — | — | `cuda-toolkit[...]==13.0.3`, i.e. a **CUDA 13.0 runtime**, which the 13.1 driver supports. No toolkit install needed |

## Candidate models (Hugging Face API, 2026-12-02)

| Model | Size on disk | Architecture | Fit |
|---|---|---|---|
| **Qwen/Qwen3-1.7B** (M1 pick) | 3.78 GB BF16 | Dense, 28 layers, 8 KV heads × 128, tied embeddings | Fits in 6.0 GB |
| Qwen/Qwen3.5-2B | 4.24 GB BF16 | **Hybrid**: 18 linear-attention + 6 full-attention layers, multimodal (vision tower) | Possible later experiment, not M1. Hybrid state changes the KV math |
| **Qwen/Qwen3-8B-AWQ** (M2 pick) | 5.68 GB | Dense, 36 layers, 8 KV heads × 128, AWQ 4-bit g128 | **Does not fit in 6.0 GB.** Needs the display off the dGPU (~7.5+ GB free) |
| Qwen/Qwen2.5-7B-Instruct-AWQ | 5.19 GB | Dense, 28 layers, 4 KV heads | Fallback M2. Still too tight at 6.0 GB |
| Qwen3.5-9B | 17.98 GB BF16 | Hybrid, multimodal | No official 4-bit quant; out |

The most downloaded small Qwen model (Qwen3-4B-Instruct-2507) is ~8 GB in BF16 and doesn't fit. Its official FP8 variant runs as weight-only FP8 on Ampere, and SGLang support on sm_86 is unverified, so it isn't used.

## Estimated downloads (not yet approved)

| Item | Source | Estimate |
|---|---|---|
| vLLM venv: vllm 0.34.0 (228 MB) + torch 2.14.0 (529 MB) + CUDA 13.0 libs (cudnn 527, nccl 206, cusparselt 162, nvshmem 58 MB, plus cuda-toolkit components ~2 GB) + triton 3.8 (236 MB) + flashinfer 0.7.3 (76 MB) + small deps | PyPI | **~4.5–5.5 GB** |
| SGLang venv: sglang 1.0.0 (43 MB) + torch 2.14.1 (529 MB) + flashinfer 0.7.4 (97 MB) + small deps. CUDA libs shared with the vLLM venv through the uv cache | PyPI | **~1–1.5 GB** |
| M1 Qwen/Qwen3-1.7B @ 70d244cc86 | Hugging Face | **3.78 GB** |
| M2 Qwen/Qwen3-8B-AWQ @ 4da05a8edb | Hugging Face | **5.68 GB** |
| Total | | **~15–17 GB download, ~25 GB on disk** |

## Decisions (2026-12-02)

- Downloads approved: **both stacks + M1 (~8.5 GB)**. At first I held them because the laptop was on akksh-hotspot (iPhone). You then said to go ahead on the hotspot, so the install ran on 2026-12-02 (see below).
- Updated size estimate after checking SGLang 1.0.0's full dependency list: its extra kernel packages total only ~200 MB, so the stacks come to ~4.5 GB and M1 adds 3.78 GB.
- **GPU mode for benchmarks: Standard (Optimus).** Before the next step-0 session, switch Armoury Crate to Standard (needs a restart) and unplug any monitor on the dGPU port. Then re-measure free VRAM, `display_active` and idle temperature.
- M2 (Qwen/Qwen3-8B-AWQ, 5.68 GB) downloads after Standard mode is confirmed.

## 2026-12-02 20:57–22:24 IST (15:27–16:54 UTC): install (`setup-step0.sh`, on the hotspot)

Log: `~/serving-worklog/logs/setup-step0.log`. Freezes: `~/serving-worklog/env/freeze-{vllm,sglang}.txt`.

| Item | Result |
|---|---|
| uv | 0.13.9 |
| `.venv-vllm` | 3193 s. 199 packages. vllm 0.34.0, torch 2.14.0+cu130, triton 3.8.0, flashinfer-python 0.7.3, transformers 5.22.2, xgrammar 0.2.8 |
| `.venv-sglang` | 375 s (the CUDA wheels came from the uv cache). 206 packages. sglang 1.0.0, sglang-kernel 0.4.11, torch 2.14.1+cu130, triton 3.8.0, flashinfer-python 0.7.4, transformers 5.19.0, xgrammar 0.2.7 |
| Shared CUDA user-space | cuda-toolkit 13.0.3.0, nvidia-cuda-runtime 13.0.96, cuDNN 9.24.0.43, NCCL 2.30.7 (the same in both venvs) |
| Import check | Both venvs: `torch.version.cuda` = 13.0, `torch.cuda.is_available()` = True |
| M1 | `~/models/Qwen3-1.7B`, revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e (written to `REVISION`). 1604 s, unauthenticated, no HF token used |
| Disk use | `.venv-vllm` 8.8 G, `.venv-sglang` 3.3 G, M1 3.8 G, `~/.cache/uv` 4.6 G. The venvs are hard-linked to the uv cache, so the totals overlap. The WSL root has 56 G used |

The two stacks pin different torch patch versions (2.14.0 vs 2.14.1) and flashinfer versions (0.7.3 vs 0.7.4). This is why they live in separate venvs, and the write-up states it.

**Surprise in both venvs:** `nvidia-cuda-nvcc`, `nvidia-cuda-crt`, `nvidia-nvvm` and `nvidia-nvjitlink` are at **13.5.37**, while the runtime and nvrtc are 13.0.x. No package lists nvcc as a direct dependency, so it probably comes from an unpinned extra of `cuda-toolkit`. 13.5 is newer than the driver's 13.1 limit, so it is **not used** (standing rule). Triton's bundled `ptxas` is 12.9 in both venvs.

## 2026-12-02 22:24–22:28 IST: smoke test (`smoke-step0.sh both`), Ultimate mode, NOT a measurement

Before starting: no chain process, AC (`PowerOnline=True`), GPU idle at 2358 MiB used, 5659 MiB free, 50 °C, `display_active=Enabled`. Logs: `~/serving-worklog/logs/smoke/`.

**vLLM 0.34.0 on M1 (`--gpu-memory-utilization 0.65`): PASS**
- Ready after 86 s. Weights load in 7.8 s, model takes 3.22 GiB, torch.compile takes 17.7 s (AOT-cached to `~/.cache/vllm`), CUDA graphs take 8 s and 0.43 GiB (51 piecewise + 35 full sizes). Engine init takes 44.4 s.
- Attention backend: **FLASH_ATTN** (chosen from FLASH_ATTN, FLASHINFER, TRITON_ATTN, FLEX_ATTENTION). KV layout LBNHC.
- **Extensible KV cache on by default:** `GPU KV cache size: 6,656 tokens` (104 blocks, 0.71 GiB), `Maximum concurrency for 4,096 tokens per request: 1.62x`. The log suggests `--kv-cache-memory=…` to pin it.
- vLLM read `Free memory on device (6.87/8.0 GiB)` while `nvidia-smi` read 5,659 MiB free. WSL readings disagree.
- While serving: 7291 MiB used, 727 MiB free, 61 °C. After stopping: back to 2358 MiB, so VRAM was released.
- Streamed `/v1/completions` with `ignore_eos` and `max_tokens 32`: 34 `data:` lines plus `[DONE]`. The usage chunk works: `prompt_tokens 7, completion_tokens 32`.
- `/v1/chat/completions`: the chat template is applied. **Qwen3 thinks by default** (it returned `<think>…</think>` before "hello world"). Our client uses `/v1/completions`, so this doesn't touch the results. E0's chat check must pass `chat_template_kwargs: {"enable_thinking": false}`, or accept the thinking output.

**SGLang 1.0.0 on M1 (`--mem-fraction-static 0.60`, default backends): FAIL, environment issue**
- Resolved defaults (from the `server_args` dump): attention **flashinfer**, sampling flashinfer, `chunked_prefill_size 2048`, `max_prefill_tokens 16384`, schedule `fcfs`, `page_size 1`, **decode CUDA graphs only up to batch 8** (`bs [1,2,4,8]`), prefill CUDA graphs ("breakable") up to 2048 tokens, radix cache on, `stream_response_default_include_usage False`.
- `KV Cache is allocated. dtype: torch.bfloat16, #tokens: 7967, K size: 0.43 GB, V size: 0.43 GB`.
- It crashed while capturing the prefill CUDA graph. FlashInfer JIT-compiles its prefill kernel and needs nvcc: `RuntimeError: Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist`. Not an OOM (`free -m` showed 7.1 GB free afterwards).
- Fix options:
  - (a) Run without compiling: `--attention-backend triton --sampling-backend pytorch`.
  - (b) Pin `nvidia-cuda-nvcc`, `nvidia-cuda-crt` and `nvidia-nvvm` to **13.0.88** (~99 MB; matches nvrtc 13.0.88) and point `CUDA_HOME` at the venv's `nvidia/cu13`. gcc 13.3 and ninja are already present, so no sudo is needed.
  - (c) apt CUDA 13.0 toolkit (sudo, several GB).

**SGLang retry, 22:30 IST (`smoke-step0.sh sglang nojit` = `--attention-backend triton --sampling-backend pytorch`): FAIL, same root cause.** It got further: 7967 KV tokens again, and the prefill-graph capture began. Then SGLang's **own** JIT kernels failed. Fused RoPE (`sglang/kernels/ops/attention/rope.py` → `kernels/jit/utils/compile/ninja.py`): `FileNotFoundError: 'ninja'`. QK-Norm: `Failed to load JIT QK-Norm kernel`. It also logged `Cannot fingerprint compiler /usr/local/cuda/bin/nvcc`. So **SGLang 1.0.0 needs nvcc and ninja on PATH whatever the attention backend**, and option (a) is ruled out. `Error querying CC state: Not Supported` is harmless (a confidential-computing query). VRAM was released after the kill (2376 MiB used).

## 2026-12-02 22:33–22:35 IST: nvcc fix (`fix-nvcc-13.0.sh`, approved, ~99 MB on the hotspot)

- In both venvs: `nvidia-cuda-nvcc`, `nvidia-cuda-crt` and `nvidia-nvvm` went from 13.5.37 to **13.0.88** (downloaded once: nvcc 35.7 MiB + nvvm 58.7 MiB, then reused from the uv cache). `nvcc --version` gives `release 13.0, V13.0.88`. The headers, `cicc` and `libcudart.so.13` are all present under `<venv>/lib/python3.12/site-packages/nvidia/cu13`.
- The install-time freezes are kept as `env/freeze-{vllm,sglang}.install.txt`, and `env/freeze-*.txt` is now current.
- Still at 13.5.37: `nvidia-nvjitlink`, a runtime library that isn't part of this compile path. Left alone, and recorded.
- **Compile-and-run test:** a tiny kernel built with nvcc 13.0.88 for `sm_86` ran correctly (`h[31]=31`) with runtime 13000 on driver 13010.
- `smoke-step0.sh` now launches each server through `launch <venv>`, which sets `CUDA_HOME`, puts `<venv>/bin:$CUDA_HOME/bin` on PATH, and sets `MAX_JOBS=4` (7 GB WSL RAM). The benchmark harness must do the same.

**SGLang default-mode retry, 22:35 IST: FAIL at the link step** (log kept as `logs/smoke/sglang-default-server.try1-linkfail.log`). nvcc 13.0.88 compiled all 10 FlashInfer prefill objects (`-j 4`). Then `ld` failed with `cannot find -lcudart` and `cannot find -lcuda`. FlashInfer and SGLang's JIT (`toolchain.py`) link with `-L$CUDA_HOME/lib64 -lcudart` and `-L$CUDA_HOME/lib64/stubs -lcuda`. The pip layout has `lib/` with only `libcudart.so.13` and no `stubs/`. WSL's `libcuda.so` lives in `/usr/lib/wsl/lib`.

**Fix #2 (`make-cuda-shim.sh`, no download):** `~/serving-worklog/toolchain/cuda-{vllm,sglang}/` is a standard-layout CUDA_HOME made of symlinks:
- `bin`, `include`, `nvvm` and `lib` point to the venv's pip toolkit;
- `lib64/libcudart.so` points to `libcudart.so.13`;
- `lib64/stubs/libcuda.so` points to `/usr/lib/wsl/lib/libcuda.so`.

Nothing inside the venvs changes, and deleting `toolchain/` undoes it. A link test with exactly those flags passed (driver API plus runtime API, `driver 13010`). `launch()` now sets `CUDA_HOME=$R/toolchain/cuda-<venv>`.

**SGLang 1.0.0 on M1, default backends, 22:38–22:41 IST: PASS** (`smoke-step0.sh sglang default`)
- Ready after **122 s** on the first start, which includes JIT. Timings: `load_weight 9.62 s`, prefill CUDA graph capture **76.77 s** (FlashInfer JIT compile, now cached in `~/.cache/sglang/.cache/flashinfer/0.7.4/86/`), decode graph 9.85 s (bs 1, 2, 4, 8), scheduler end-to-end 101.15 s.
- `max_total_num_tokens=7967, chunked_prefill_size=2048, max_prefill_tokens=16384, max_running_requests=2048, context_len=4096, available_gpu_mem=0.80 GB`.
- While serving: 7674 MiB used, 344 MiB free, 59 °C. After stopping: 2155 MiB used, so VRAM was released.
- Stream: 34 `data:` lines plus `[DONE]`. Usage chunk with `stream_options`: `prompt_tokens 7, completion_tokens 32` (plus `reasoning_tokens 0`).
- Chat: the template is applied, Qwen3 thinks by default, and the greedy output is **identical to vLLM's** (same `<think>` text, then "hello world"). `matched_stop 151645` (`<|im_end|>`).

**Step 0 result: both stacks serve M1 on WSL2.** No fallback is needed. Every *(verify)* item in PROTOCOL.md is settled except nsys in WSL2, which needs the Nsight Systems Linux CLI and is asked about before E6.

## 2026-12-02 22:44–23:13 IST: M2 download (`download-m2.sh`, approved, on the hotspot)

- **Qwen/Qwen3-8B-AWQ @ `4da05a8edb55c6046cce958586c33b61da07bb79`.** The Hub's head still matched the step-0 prefix. Saved to `~/models/Qwen3-8B-AWQ` with a `REVISION` file.
- The Hub API lists 12 files totalling **6.11 GB** (decimal; `du` says 5.7 G). The earlier "5.68 GB" figure was in GiB. **All 12 file sizes match the Hub.** Took 1731 s, unauthenticated. Expected sizes are in `logs/m2-expected.txt`.
- Config: `Qwen3ForCausalLM`, 36 layers, 32 attention heads, **8 KV heads × 128**, hidden 4096, `torch_dtype float16` (so the KV cache is **FP16** for M2, vs BF16 for M1).
- Quantization: `awq`, 4-bit, `group_size 128`, `zero_point True`, `version gemm`.
- KV bytes per token = 2 × 8 × 128 × 2 B × 36 = **147,456 B**, matching PROTOCOL §3.
- WSL disk use is now 63 G.

## 2026-12-03 00:53–01:05 IST: Standard GPU mode baseline

You switched Armoury Crate's GPU Mode to **Standard** (MSHybrid/Optimus) and restarted. The Armoury Crate **operating mode is Manual** (screenshot 2026-12-02: Max TGP 120 W, CPU fan 4700 rpm, GPU fan 4300 rpm). It stays fixed for the study.

| Check | Result |
|---|---|
| Chain / AC / games | No chain process; AC (`PowerOnline=True`, 79%); Steam open, no game |
| Display | **`display_active = Disabled`**. The panel (2560×1600 @ 165 Hz) runs on the Intel Iris Xe |
| dGPU memory | **0 MiB used, 8017 MiB free** (Windows `nvidia-smi`). From WSL: **8014 MiB free**, 4 MiB used. No compute apps |
| Idle power | ~10.3 W at P8 (Ultimate mode: ~18 W) |
| Idle temperature | 3 windows (`idle-check.sh`, 1 Hz, logs `~/serving-worklog/logs/idle-standard*.csv`). 1st, 60 s right after waking the GPU: 54 → 49 °C. 2nd, 293 s: mean 44.70 °C (42–52, falling). **3rd, 293 s, P8 throughout: mean 44.99 °C (41–48)**. The temperature wanders by ±3–4 °C with CPU heat on the shared heat pipes and the Manual fan curve (CPU load 13–28% from background apps), so there's no single settled value |
| **T_start (Standard mode)** | Idle reference 45.0 °C (3rd window) + 5 = **50 °C** |
| **Free-VRAM floor** | 8014 − 100 = **7914 MiB** (from WSL) |

## 2026-12-03 01:06–01:15 IST: M2 load attempts, Standard mode (`serve-check.sh`, logs in `~/serving-worklog/logs/serve-check/`)

| Try | Result |
|---|---|
| vLLM, `--gpu-memory-utilization 0.90` | **FAIL.** `Using MarlinLinearKernel for AutoAWQMarlinLinearMethod`, FLASH_ATTN, `Model loading took 5.71 GiB`, torch.compile 22.4 s. `Available KV cache memory: 0.12 GiB`, but one 4096-token request needs 0.56 GiB (`estimated maximum model length is 768`) |
| vLLM, default (unset, so the extensible KV cache uses up to 1.0) | **FAIL.** `Free memory on device (6.87/8.0 GiB)`. Usage: 5.9 GiB weights plus non-torch, 0.53 GiB peak activation, 0.6 GiB CUDA graphs (`max_cudagraph_capture_size 512`, FULL_AND_PIECEWISE). That's 7.03 GiB, more than the 6.87 GiB budget, so `No available memory for the cache blocks` |
| SGLang, default | **FAIL.** `Using awq_marlin kernel`. Auto `mem_fraction_static 0.504`. `Load weight end … mem usage=5.73 GB, avail mem=1.16 GB`. `Loaded weights leave no GPU memory for the KV cache … Raise --mem-fraction-static above 0.832` (the fraction is measured against the pre-load available memory) |

**Key WSL2 finding (`vram-probe.py`): the real budget is ~6.9 GiB, and over-allocation spills silently.**
- `cudaMemGetInfo` reports **7097 MiB free** of 8192, while `nvidia-smi` shows 7861 MiB free (157 MiB of that is the probe's own context). vLLM's view, measured after its own setup, is 6.87 GiB. Ultimate mode gave the same 6.87 GiB.
- Allocating 64 MiB blocks succeeded up to **14,912 MiB on an 8 GiB card**. The WDDM driver backs the excess with **shared (system) memory**, which looks like dedicated VRAM plus about half of the 16 GB of RAM. `nvidia-smi` showed only 7,901 MiB used at the peak, so the spill is invisible there.
- Implication: anything allocated outside a stack's own budget check (for example an explicit `--kv-cache-memory-bytes`) can spill without an error and quietly slow a run.
- **Detector:** the Windows counter `\GPU Adapter Memory(luid_…_0x0000EFD6_phys_0)\Shared Usage` (the NVIDIA adapter's LUID in this boot). It sat at 5 MiB idle and 85 MiB while SGLang loaded weights. `gpu-shared-mem.ps1` logs it at 1 Hz. (Adapter `…EB89` is the Intel iGPU at ~1.2 GB shared, which is the display.)

**Trimmed M2 loads, 01:14–01:21 IST, KV fixed at N = 4096 tokens.** The shared-memory log is in `logs-step0/shared-m2-trim-20261203T011453.csv`, in this folder.

| Try | Result |
|---|---|
| vLLM `--kv-cache-memory-bytes 603979776 --max-num-batched-tokens 2048 --max-cudagraph-capture-size 64` | **FAIL at startup.** A fixed KV size turns the extensible cache off, so the util default becomes 0.92: `Free memory on device cuda:0 (6.87/8.0 GiB) on startup is less than desired GPU memory utilization (0.92, 7.36 GiB)`. Needs `--gpu-memory-utilization ≤ 0.85` as well. Not tried yet |
| SGLang `--mem-fraction-static 0.93 --max-total-tokens 4096` | **Served** (`READY after 362 s`; stream and usage OK; chat with thinking off: `hello world`). `KV Cache is allocated. dtype: torch.float16, #tokens: 4096, K 0.28 GB, V 0.28 GB`. After that, **`avail mem=0.00 GB`**. Prefill graph capture took **318.6 s** (M1: 76.8 s; includes JIT for the FP16 variants). **Spill:** the NVIDIA adapter's dedicated memory hit **8013 MiB** at the end of capture (01:21:29), and its shared usage jumped **117 → 231 MiB**. Not valid for benchmarking |

**What this shows:**
1. The hard limit is physical VRAM, ~8000 MiB of dedicated memory, after which spill starts. The stacks' own "free" figure (6.87 GiB from `cudaMemGetInfo`) is a softer, lower budget.
2. Qwen3-8B-AWQ **can't run on either stack's defaults under WSL2**. It fits only when you set KV below about 4k tokens (≈ one full 4096-token request), trim CUDA graphs and override the memory limits by hand. Even then SGLang at 0.93 spilled.

**Options for M2 (your decision):**
- **(a) Switch M2 to Qwen/Qwen2.5-7B-Instruct-AWQ** @ `b25037543e9394b818fdfca67ab2a00ecc7dd641`. 5.58 GB download, 5.19 GiB weights, 28 layers, **4 KV heads**, so **57,344 B per token** of KV (2.6× less). Ungated, 1.1 M downloads. Rough math: about 0.5 GiB less weights plus the cheaper KV gives roughly 6–8k+ KV tokens inside the 6.87 GiB budget. Unverified until it loads.
- **(b) Keep Qwen3-8B-AWQ, trimmed to fit.** No download. KV ≤ ~4k tokens, so W1 tops out around c = 4–8 and W2 around c = 1–2. Every setting is non-default, and both stacks need hand-tuning to stay spill-free.
- **(c) Qwen/Qwen3-4B-AWQ** @ `74d4bd2b…` (2.68 GB download, 2.48 GiB weights, 147,456 B per token). Lots of headroom, but it's no longer the "7–8B on 8 GB" case.
- Whichever you choose, the Qwen3-8B "does it fit?" result is itself a finding for the write-up.

**Decision (you, 2026-12-03 ~01:24 IST): (a) M2 = Qwen/Qwen2.5-7B-Instruct-AWQ.** Its download was approved and started (`download-model.sh`). Before going to sleep you also approved a **local** git commit of the v1 freeze (no push), and building and testing the harness overnight with short, non-measurement runs on M1. No sudo is needed.

## 2026-12-03 01:26–01:29 IST: M1 in Standard mode, both stacks (`check-with-spill.ps1`, which wraps `serve-check.sh` with the Windows memory logger)

| | vLLM default (extensible KV) | SGLang `--mem-fraction-static 0.85` |
|---|---|---|
| Ready | 86 s | 48 s (JIT cached) |
| Weights | `Model loading took 3.22 GiB` | `mem usage=3.28 GB`, `avail mem=3.61 GB` after load |
| KV | **`GPU KV cache size: 12,800 tokens`**, 200 blocks, 1.37 GiB, `Maximum concurrency for 4,096 tokens per request: 3.12x` | **`#tokens: 24124`** (K 1.29 + V 1.29 GB), `max_running_requests=3015`, then **`available_gpu_mem=0.00 GB`** |
| Other memory | 3.45 GiB weights plus non-torch, 0.59 GiB peak activation, 0.43 GiB CUDA graphs. Budget `6.87/8.0 GiB` | prefill graph 0.36 GB (8.1 s), decode graph bs 1, 2, 4, 8 |
| Windows dedicated, peak / serving | 6,143 / ~5,617 MiB | **7,389** / 7,311 MiB |
| Windows shared | 5 → 85, flat | 5 → 117, then 151 at 01:28:52, while dedicated fell 7,389 → 7,311 |
| Probe | stream 34 lines, usage OK, chat `hello world` | same |

I first read SGLang's 117 → 151 step as eviction. **That was wrong**, as the next two runs show: the same +34 MiB step, with dedicated dropping ~75 MiB, happens at fraction 0.75 with only 5,967 MiB dedicated. It belongs to SGLang's startup.

**N for M1** = 0.9 × vLLM's automatic 12,800 = **11,520 tokens** (180 × 64).
- vLLM: `--kv-cache-memory-bytes 1321205760 --gpu-memory-utilization 0.85`
- SGLang: `--max-total-tokens 11520 --mem-fraction-static 0.75`

## 2026-12-03 01:29–01:32 IST: M1 verified at N = 11,520 on both stacks (`check-with-spill.ps1 … -Label N11520`)

| | vLLM | SGLang (fraction 0.75) |
|---|---|---|
| Ready | 50 s (compile cache warm) | 38 s |
| KV | **`GPU KV cache size: 11,520 tokens`**, `Maximum concurrency for 4,096 tokens per request: 2.81x` | **`KV Cache is allocated … #tokens: 11520, K size: 0.62 GB, V size: 0.62 GB`**, `max_running_requests=2048`, **`available_gpu_mem=1.33 GB`** after graphs |
| Windows dedicated max | 5,975 MiB | 5,967 MiB |
| Windows shared | 5 → 85, flat | 5 → 81 → 85 → 117 → 151 at 01:31:33 (dedicated 5,967 → 5,895): the same startup step as at 0.85 |
| Probe | stream 34 lines, usage OK, chat `hello world` | same |

Logs: `~/serving-worklog/logs/serve-check/{vllm,sglang}-Qwen3-1.7B-N11520-*.log`, `logs-step0\shared-*-Qwen3-1.7B-N11520-*.csv`.

## 2026-12-03 01:34–01:37 IST: where WSL2 really starts spilling (`ramp-with-spill.ps1`, which runs `vram-ramp.py`)

The probe zero-fills 64 MiB blocks one at a time, holding 1.2 s after each, up to 9,216 MiB, while the Windows counters log at 1 Hz. Results:
- `cudaMemGetInfo` free: 7,097 MiB at start, **0 at ~7,100 MiB allocated**. Allocation continued without error.
- Windows `Dedicated Usage` rose linearly to **7,867 MiB** at 01:36:39 (~7,616 MiB allocated), then stayed at 7,867–7,870.
- From that step on, every block went to `Shared Usage`: 81 → 145 → 273 … → 1,617 MiB at 9,216 MiB allocated.
- Re-touch (read and write every byte):
  - all 9 GiB: **29.8 GB/s** effective (first pass), 53.9 GB/s (second pass);
  - the first 1 GiB, resident in VRAM: **345.8 GB/s**.

  Spilled memory runs over PCIe at a fraction of VRAM speed.
- After freeing: dedicated 251, then 8 MiB; shared back to 5.

**Conclusions** (now in PROTOCOL §1 and §7 condition 7):
- The ceiling is the Windows `Dedicated Usage` plateau, 7,867 MiB. The validity limit is 7,800 MiB, and shared must not rise after warm-up.
- Both stacks size memory from `cudaMemGetInfo`, which stops ~770 MiB short of what really fits.
- SGLang/M1 at 0.85 (7,389 MiB) was under the ceiling: no spill.
- Qwen3-8B on SGLang at 0.93 peaked at 8,013 MiB, over the ceiling, with shared 117 → 231 (+80 beyond SGLang's normal step): that one was a spill.

Files: `logs-step0\ramp-probe-20261203T013408.txt`, `logs-step0\ramp-shared-20261203T013408.csv`.

## 2026-12-03 01:24–01:42 IST: M2 download (Qwen/Qwen2.5-7B-Instruct-AWQ)

`download-model.sh Qwen/Qwen2.5-7B-Instruct-AWQ b25037543e Qwen2.5-7B-Instruct-AWQ` on the hotspot:
- 12 files, 5.58 GB expected; done in 1,104 s; **all file sizes match the Hub**. Revision `b25037543e9394b818fdfca67ab2a00ecc7dd641`.
- Config: `Qwen2ForCausalLM`, 28 layers, 28 attention heads, **4 KV heads**, hidden 3584 (head dim 128), untied embeddings, `torch_dtype float16`.
- Quantization: `awq`, 4 bits, group 128, zero point, `gemm`.
- KV bytes per token = 2 × 4 × 128 × 2 × 28 = **57,344**.

## 2026-12-03 01:43–01:50 IST: M2 on both stacks (`check-with-spill.ps1`)

| Run | Result |
|---|---|
| vLLM, defaults | **FAIL at startup:** `No available memory for the cache blocks. The extensible KV cache already takes all device memory left after the model, its activations, CUDA graphs and warmup`. `Model loading took 5.29 GiB`; `Actual usage is 5.52 GiB for consumed memory (weights + non-torch), 1.03 GiB for peak activation, and 0.5 GiB for CUDAGraph memory` against `Free memory on device (6.87/8.0 GiB)`. Kernel `MarlinLinearKernel for AutoAWQMarlinLinearMethod`, FLASH_ATTN. Windows: dedicated max 7,997 MiB, **shared max 1,425 MiB** (a spill) before it failed |
| SGLang, `--mem-fraction-static 0.85` | **Ready in 59 s.** `awq_marlin`, flashinfer. `Load weight end … avail mem=1.51 GB, mem usage=5.38 GB`. **`#tokens: 8862`** (K 0.24 + V 0.24 GB). Prefill graph 0.43 GB in 26.3 s; then `available_gpu_mem=0.00 GB`. Windows: **dedicated max 7,689 MiB**, shared 5 → 151 (the normal startup step) |
| SGLang, `--mem-fraction-static 0.86` | Ready in 50 s. **`#tokens: 10154`**. Windows: **dedicated max 7,781 MiB**, above the 7,700 capacity line, so 0.85 is the largest qualifying fraction; shared 151 |
| vLLM, `--kv-cache-memory-bytes 455081984 --gpu-memory-utilization 0.85` (N = 7,936) | **Ready in 50 s.** **`GPU KV cache size: 7,936 tokens`**, `Maximum concurrency for 4,096 tokens per request: 1.94x`. Serving at 7,347–7,353 MiB. **Load-time spill:** 01:48:43–46 dedicated 7,995–7,998 MiB and shared 185 → 885 → 1,425 → 1,825 MiB, then at 01:48:47 dedicated 5,863 and shared back to 85, flat for the rest. `Model loading took 5.29 GiB … 8.9 s` finished at 01:48:46, so this is the AWQ→Marlin repack after loading, briefly needing ~3.4 GB more |
| SGLang, `--max-total-tokens 7936 --mem-fraction-static 0.85` | **Ready in 68 s.** **`#tokens: 7936`** (K 0.21 + V 0.21 GB), prefill graph 0.48 GB, `available_gpu_mem=0.00 GB`. Windows: **dedicated max 7,639 MiB**, shared 151 (normal) |

All probes answered: stream 34 lines with usage, chat `hello world`.

**N for M2:** vLLM gives no capacity at defaults, so SGLang's 8,862 at 0.85 sets it. N = 0.9 × 8,862 = 7,975.8, rounded down to a multiple of 64 = **7,936** (124 × 64).

**Rule changes this caused** (PROTOCOL §3 and §7, before v1):
1. The N rule takes each stack's spill-free capacity, and a stack that can't start at defaults contributes none.
2. Condition 7 now judges the measured window (warm-up end → client end), plus a resident shared level ≤ 160 MiB at warm-up end. That way vLLM's 4 s load-time repack spill doesn't invalidate runs, while any spill that persists or happens while measuring still does.
3. The defaults table records vLLM's `max_num_batched_tokens 2048` / `max_num_seqs 256`, the `vllm serve` defaults for GPUs under 70 GiB (`engine/arg_utils.py`). So both stacks already prefill in 2,048-token chunks.

**Sampling:** both stacks fill unset request fields from `generation_config.json`; SGLang logs `Using default chat sampling params from model generation config: {'repetition_penalty': 1.05, 'temperature': 0.7, 'top_k': 20, 'top_p': 0.8}` for M2. So the client sends explicit neutral greedy parameters (PROTOCOL §4).

Logs: `~/serving-worklog/logs/serve-check/*Qwen2.5-7B-Instruct-AWQ*`, `logs-step0\shared-*-Qwen2.5-7B-Instruct-AWQ-*.csv`.

## 2026-12-03 01:52–02:01 IST: harness tests on M1 (not measurements; `data/test/`)

The harness is `run.ps1` (Windows) → `bench/run.sh` → `bench/client.py` → `bench/validate.py`, plus `bench/crosscheck.py` and `bench/points.py`. The Windows memory logger was fixed to really sample at 1 Hz (it had been ~0.5 Hz) and to write UTC-offset timestamps.

**Test 1** (`20261202T202236Z-vllm-M1-W1-r1`, vLLM, W1, c = 1 and 8, 16 requests each):
- Preflight: 8014 MiB free, display Disabled, no compute apps. Cooldown gate met after 10 s (mean 45.4 °C). Server ready in 37.4 s.
- All requests returned exact token counts (prompt 256 via token-ID arrays, completion 256), no errors, 256 chunks per request.
- Spill check: 57 measured samples, dedicated max 5,975 MiB, shared flat at 87 MiB.
- `points.py` recomputed every metric from `requests.jsonl`, and it **matches the client's summary exactly**.
- **INVALID on condition 2 only.** The Windows `nvidia-smi` process table shows `...\Steam\steam.exe` as a C+G process on the dGPU at start and end. It's the Steam client, not a game, and it was left alone. **Steam must be closed for real runs.**

**Tests 2 and 3, native-client cross-check** (W1, c=8, 64 requests; ours → native → ours on one server). **Both PASS:**

| | Ours (before / after) | Native | Diff vs our mean |
|---|---|---|---|
| vLLM output tok/s | 565.0 / 520.6 | 552.0 (`vllm bench serve`, random, range ratio 0, `--ignore-eos`) | **+1.7 %** |
| vLLM median TPOT | 13.25 / 14.48 ms | 13.66 ms | **−1.5 %** |
| SGLang output tok/s | 600.3 / 556.8 | 572.6 (`sglang.benchmark.serving`, `random-ids`, range ratio 1) | **−1.0 %** |
| SGLang median TPOT | 12.61 / 13.48 ms | 13.13 ms | **+0.6 %** |

The native clients reported `total_input_tokens 16384` and `total_output_tokens 16384` (64 × 256), so the lengths match. TTFT is shown, not gated (vLLM +5.2 %, SGLang +14.9 %), because the native clients send text.

**Thermal finding.**
- Our second pass ran 7–8 % slower than the first on both stacks. Mean SM clock fell from ~1,540 MHz to ~1,300 MHz.
- In every load phase the GPU reached **87 °C**, with clock-event reasons `0x20` (SW thermal slowdown) and `0x4` (SW power cap). The memory clock held at 6,150 MHz.
- `points.py` gives a **throttle share of 0.79–0.86** for every point, even c=1.
- Protocol changes, made before v1: throttle share, mean SM clock and peak temperature are reported per point; the sweep direction alternates across repeats; the fan setting is part of the frozen environment.

**Other observations:**
- vLLM packed some tokens into shared chunks at c=8: 246.5 chunks per 256-token request, against 256.0 for SGLang. So TPOT, not ITL, is the per-token latency used.
- SGLang's SIGTERM handler kills its own process tree with SIGKILL, so `run.sh` logs `Killed` at stop. It's harmless: VRAM was back to 8014 MiB free.

## 2026-12-03 02:02–02:13 IST: M2 load check at N = 7,936 (not measurements; `data/test/`)

The question: does M2 stay spill-free **under load**, not just at startup? W2 (2,048-token prompts) at c=16 with 32 requests, and W1 at c=64 with 64 requests, on each stack.

| Run | Exact / errors | Measured dedicated max | Shared at warm-up end → max | Startup peak dedicated / shared |
|---|---|---|---|---|
| vLLM W2 c=16 (`20261202T203244Z`) | 32/32, 0 | 7,353 MiB | 87 → 87 | 7,998 / 1,825 MiB (load-time repack) |
| vLLM W1 c=64 (`20261202T203527Z`) | 64/64, 0 | 7,353 MiB | 87 → 87 | 7,998 / 1,505 MiB (load-time repack) |
| SGLang W2 c=16 (`20261202T203748Z`) | 32/32, 0 | 7,417 MiB | 151 → 151 | 7,649 / 151 MiB |
| SGLang W1 c=64 (`20261202T204110Z`) | 64/64, 0 | 7,419 MiB | 151 → 151 | 7,639 / 151 MiB |

**No spill in any measured window**, and every run stayed ≥ 380 MiB under the 7,800 MiB limit. Condition 7 passes on all four. All four are INVALID on condition 2 only (Steam). **N = 7,936 stands.**

**The KV cache limits the sweep:**
- At N = 7,936 only ~3 W2 requests (2,176 tokens each) fit at once. W2 at c=16 queued for a ~25 s median TTFT on both stacks.
- W1 at c=64 is likewise past the ~15 requests that fit.
- So PROTOCOL §4 now runs every sweep in full and marks KV-limited points (c × (input + output) > N), instead of v0's "stop at the server's sequence limit", which these limits never reach.

These test numbers are not results and aren't quoted anywhere else.

## 2026-12-03 02:14 IST: PROTOCOL v1 frozen (local commit, approved)

`freeze-v1.sh` made one commit in `~/serving-worklog`:
- commit `d8aea58` "Freeze measurement protocol v1", tag `protocol-v1`;
- author is the user's own Windows git identity, passed as environment variables, so no git config was changed;
- **no remote, nothing pushed**, no attribution lines.

The commit holds:
- `PROTOCOL.md`, `README.md` and `FROZEN-v1`;
- `bench/` (client, run, servers, validate, crosscheck, points, env_snapshot, sync) and `win/` (run.ps1, memory logger, spill probes);
- `env/` (`env.json`, pip freezes, help dumps), `step0/` scripts, `logs/` and `logs/step0-win/`;
- `docs/step0-log.md`, a copy of this log up to the M2 load check.

`.gitignore` keeps out the venvs, the toolchain shim and `data/test/`.

**After the freeze (not committed, for review):**
- `bench/make_order.py` generates the pre-registered E1 + E2 order `runs/order-e1e2.txt`: 36 runs, 3 repeats, repeat-major, stack order and sweep direction alternating by the PROTOCOL §7 rules.
- `run-order.ps1` executes an order file through `run.ps1`. It resumes past VALID cells, re-runs an INVALID cell once, and stops the session if `run.ps1` refuses to start. Its dry run printed all 36 runs in order.
- `bench/valid_cells.py` lists the cells that already have a VALID run, for the runner's resume.

**Rough time for the 36 runs:** ~7–8 h. This is an estimate from the test throughputs above, not a measurement. M2 × W2 dominates, at ~25–30 min per sweep, because only ~3 requests fit in its KV cache at once.

**Not started:** no real (`data/raw`) run has been made. The user hasn't approved measurement runs, Steam is still on the dGPU, and the Armoury Crate screenshot isn't in `env/` yet.

## 2026-12-03 11:09 IST: E1+E2 session started (user's go)

The user answered "Start E1+E2 runs" to "Start the 36 E1+E2 runs once Steam is closed?".

**Pre-run checklist:**
- **Steam:** it was still running, and the Windows `nvidia-smi` table showed `steam.exe` (PID 19320) on the dGPU as C+G. It was shut down with Steam's own `steam.exe -shutdown`, not killed. Afterwards the dGPU process table was empty.
- **No campaign process** (`chain.py` / `campaign.py`). AC power online. dGPU idle at 41 °C, P8, 4 MiB used, `display_active = Disabled`.
- **Armoury Crate:**
  - The user declined desktop control of Armoury Crate. They took a screenshot of its Home page themselves and pasted it into the chat. It shows **Operating Mode = Manual**, GPU Max TGP 120 W, and the ROG Zephyrus M16 (i9-12900H, RTX 3070 Ti Laptop 8 GB).
  - The image file was not saved to disk. Its contents are transcribed in `env/armoury-crate-2026-12-03.md`.
  - **Deviation from the v1 checklist:** there is a transcription instead of an image file, and the Manual-mode fan curve and power limits ("Edit Manual Mode") weren't captured.
- **Registry snapshot:** `asus-settings.ps1` (new, read-only) wrote the raw ASUS throttle and fan values to `env/asus-settings-20261203T110911-before-e1e2.txt`. `ThrottlePlugin\External SelectedMode = 16` of `EnabledModes = 31` fits Manual being the fifth of the five modes. A second snapshot at the session's end will show whether anything changed.
- The Armoury Crate window was open at the start, but not on the dGPU.
- The harness is unchanged since the freeze. The only post-freeze changes are the runner (`run-order.ps1`, `valid_cells.py`), `make_order.py`, `asus-settings.ps1` and the `sync.sh` file list, none of them used in measurement. Each run's `run.json` records the sha256 of every bench file.

**Started:** `run-order.ps1 -Order runs/order-e1e2.txt` at 11:09:24 IST. Session log: `runs-win/order-session-20261203T110924.log`.

### 11:39 IST: first run refused at the cooldown gate; the GPU no longer idles in P8

- **The refusal.** `run.ps1` for r1 vLLM M1 W3 passed preflight at 11:09:31, but the cooldown gate never got under T_start = 50 °C. After the 1,800 s timeout the mean was 52.9 °C, so `run.sh` exited 4 with "nothing measured" and `run-order.ps1` stopped the session. The run directory `data/raw/20261203T053925Z-vllm-M1-W3-r1` is left as written.
- **The cause is a P-state change, not ambient temperature.**
  - The idle checks and every harness test this boot (00:53–02:11 IST, WSL timestamps are UTC) idled in **P8**: 210/405 MHz, ~10 W, clock-event reason `0x1` (idle), 41–49 °C under the gate's 1 Hz polling.
  - Since 11:09 the GPU sits in **P0** at 1035/6151 MHz whenever it's awake, with no process on it. At first the reason was `0x0` and the driver said "Idle: Not Active".
  - Windows `nvidia-smi` still showed P8 at 41 °C at 11:05:38, so the change happened between 11:05:38 and 11:09:31.
- **Ruled out:**
  - The Armoury Crate window: closed, still P0.
  - WSL: after `wsl --shutdown` the GPU first slept (35 °C after ~80 min untouched), then woke straight into P0 on a Windows-side query and warmed ~1 °C per 6 s.
  - Any process on the adapter: per-process GPU counters show only long-running services (ArmouryCrate.Service, UserSessionHelper, NVIDIA Overlay, PresentMonService ×2, IntelGraphicsSoftware, all since 00:52), with zero engine use.
  - The ASUS registry values: identical between 11:09 and 13:08.
- **Changed in that window, unexplained:** the reported GPU power limit went from 107 W (11:05) to 117.54 W (11:42; default 80, max 120). Also in that window: Steam was shut down (11:06), Snipping Tool was used (11:07), Armoury Crate was opened (~11:07–11:08), and the order started (11:09). The Windows power scheme is ASUS "Turbo".
- **Not done:** no measurement. The order is unchanged and resumes from its first line.

### 13:13 IST: reboot clears the P0 latch; order restarted

- **The reboot cleared it.** The user rebooted (boot 13:13:24 IST). Steam didn't auto-start. Armoury Crate's UI process auto-started at login. (A holder check here reported 0 processes on the NVIDIA adapter, but it filtered on the old LUID `efd6`, so it is void; see 13:27–14:06 below.)
- **Idle P-state recovered.**
  - From 13:15, Windows samples every 10 s showed the GPU settling into **P8** (210/405 MHz, reason `0x1`) within ~20 s, with one short P0 blip like the earlier boot. It cooled from 57 °C to 44 °C in 3 min.
  - A 60 s copy of the gate's polling (one WSL `nvidia-smi` call per second) gave **60/60 samples in P8** and a mean of the last 10 of **43.9 °C**.
- **Cause still unknown.** Whatever pinned P0 between 11:05 and 11:09 didn't survive a reboot.
- **ASUS registry after the reboot:** identical to the 11:09 snapshot except `InternalDisplayAdapterId`, a per-boot ID (`env/asus-settings-20261203T131948-before-e1e2-afterreboot.txt`).
- **The adapter LUID changes per boot** (`0xefd6` before, `0xed1e` / `0xec8c` / `0xe8e5` now). `validate.py` picks the NVIDIA adapter by largest Dedicated Usage, so nothing in the harness depends on the LUID.
- **Order restarted** (`run-order.ps1 -Order runs/order-e1e2.txt`) at ~13:20 IST.

### 13:27–14:06 IST: Steam INVALIDs, then the P0 latch again

- **r1 vLLM M1 W3 was INVALID twice, on condition 2 only.**
  - Steam auto-started after login (HKCU Run, `-silent`) some time after the 13:15 check, and was on the dGPU at the start of both attempts. I shut it down with `steam -shutdown` at ~13:29.
  - The user then turned off Steam autostart. The Run entry was confirmed gone, but Steam had been opened to change the setting, so I shut it down again at 13:33:39.
  - Every other condition passed on both attempts: 32/32 exact, 0 errors, no spill (dedicated max 5,975 MiB, shared 87 → 87), gate 49.9 °C. These are not results; the cell is re-run in a resume pass.
- **The P0 latch came back.**
  - r1 SGLang M1 W3's preflight at 13:36:35 found the GPU in **P0**. It stayed at 1035/6151 MHz and 53–56 °C with nothing on it. The run before had preflighted in P8 at 13:27:36.
  - With the LUID corrected (`ed1e` this boot), the adapter holders are the same seven long-running services as in the morning, with no engine use. The "0 holders" after the reboot was a false negative: the script still filtered on last boot's LUID `efd6`.
  - Stopping the windowless Snipping Tool process (started 13:35:38) didn't release P0 within 90 s.
- **Leading hypothesis (not proven): closing Steam with `steam -shutdown` latches the dGPU in P0 until a reboot.**
  - Both latches followed a Steam shutdown within minutes: 11:06 → 11:09, and 13:29/13:33 → 13:36.
  - In the earlier boot's tests (01:52–02:11 IST) Steam ran the whole time and the GPU idled in P8 before every run. So Steam running doesn't cause it; Steam closing seems to.
  - Snipping Tool was also used before both latches (11:07, 13:35), but stopping it didn't help.
  - **The test:** reboot with Steam autostart now off, and don't start or close Steam. If P8 holds through the whole session, the hypothesis stands.

### 19:49 IST: second reboot. P0 from boot without Steam, so the Steam hypothesis is out

- **Clean boot without Steam.** The user rebooted (boot 19:49:21 IST). Steam didn't start: autostart is off, and the Run entry is confirmed gone. No campaign process; AC power online. This boot's NVIDIA adapter LUID is `f697`, which has the same seven service holders; `f276` is the iGPU that drives the display.
- **P0 from the first sample.** The GPU was in P0 at 1035/6151 MHz (reason `0x1`, idle) from the first sample at 19:51:16 through at least 20:00:30. It cooled 53 → 45 °C and levelled off at 45 °C under 15 s polling.
  - **Steam was never started or closed in this boot, so the "closing Steam latches P0" hypothesis is wrong.**
  - What makes the GPU idle in P0 in some boots and P8 in others (P8 at 00:53–02:11 and 13:15–13:27) is still unknown.
- **The gate can pass in P0 now.** A 60 s copy of the gate's polling (WSL, 1 Hz) gave 60/60 samples in P0, warming 45 → 48 °C, with a mean of the last 10 of **48.0 °C**, under T_start = 50.
  - The P-state isn't a validity condition; preflight records it, and the gate is the temperature condition.
  - The risk is the cool-down after each run while the GPU is held in P0. This morning (daytime) the polled equilibrium was 52.9 °C. A gate timeout stops the session safely.
- **Order restarted** at ~20:01 IST (`run-order.ps1 -Order runs/order-e1e2.txt`). It resumes past VALID cells; there are none yet.

### 20:01–21:00 IST: first VALID cells; one client connection error

- **VALID so far (r1):** vLLM M1 W3, SGLang M1 W3, vLLM M1 W1, SGLang M1 W1. All seven conditions pass; the spill check found the NVIDIA adapter (`f697`) automatically.
- **Cooldown gate waits in P0:** 17, 265, 216, 372 and 370 s. The mean settles at exactly 50.0 °C, so there is little margin under the 1,800 s timeout.
- **r1 vLLM M1 W2 (`20261203T150934Z`) was INVALID** on conditions 4 and 5.
  - **The failure.** One of 820 requests failed: the c=1 point's request #3, the 4th, failed after 0.33 ms with `ServerDisconnectedError('Server disconnected')`. No bytes came back.
  - **The rest was clean.** The server log has no error. The other 819 requests were exact, with no spill (5,971 MiB max, shared 83 → 83).
  - **Likely a client connection-reuse race.** The client's aiohttp pool keeps idle connections for 15 s (default `keepalive_timeout`), while uvicorn closes idle keep-alive connections after 5 s. The exact mechanism isn't confirmed from one event.
  - **The harness stays unchanged** for this dataset, so E1+E2 is not split across two client versions. The runner retries the cell as designed.
  - **Open item:** reproduce outside measurement, then decide on a v1.1 client fix (for example `keepalive_timeout` under 5 s, or retrying a request that failed before sending any bytes) before E3.

### 21:15–22:31 IST: 8/36 VALID, then a gate timeout from the gate's own polling

- **VALID after the earlier four:** vLLM M1 W2 (the retry), SGLang M1 W2, vLLM M2 W3 and SGLang M2 W3. All of r1 for M1 and M2 W3 r1 on both stacks: **8 of 36 cells**. Gate waits: 345, 247, 405 and 283 s, each settling at exactly 50.0 °C.
- **Gate timeout.** r1 vLLM M2 W1 (`20261203T162453Z`) preflighted at 21:54:58 in P0. After 1,800 s the gate mean was **52.6 °C**: exit 4, nothing measured, session stopped at 22:25:03.
- **Cause measured: the gate's own 1 Hz polling heats a P0-latched GPU.**
  - With the order stopped, one WSL `nvidia-smi` query every 30 s for 6 min read **46–48 °C**, all P0. A v1 gate check right after (10 one-second samples) read 45 → 49, **mean 47.8 °C**.
  - So at 1 Hz the GPU heats ~0.4 °C/s, settling at 50–53 °C after a run; at one query per 30 s it sits at 46–48 °C.
  - In P8 (earlier boot) the 1 Hz polling settled at 41–49 °C. Chassis heat soak over hours of back-to-back runs probably moved the 1 Hz settling point past 50.
- **Proposed fix, awaiting the user's decision.** The runner (`run-order.ps1`, not part of the frozen bench files) would wait before each run, one query per 30 s, until a reading ≤ 47 °C, then call `run.ps1` unchanged. The frozen gate (`run.sh`) and its criterion stay byte-identical. The alternative is no change, retrying the order later when it's cooler.

### 22:35 IST: procedure change, a rest step in the runner (user-approved); order restarted

- **The user chose** "Add cool-down, restart".
- **What changed:** `run-order.ps1` now waits before every `run.ps1` call, the retry included. It reads the GPU temperature (Windows `nvidia-smi`) once every 30 s until a reading is ≤ 47 °C, then calls `run.ps1` unchanged. After 2,700 s without reaching 47 °C it calls `run.ps1` anyway, and the frozen gate decides.
- **What is recorded:** the rest result (seconds, final reading) goes into each run's `note` in `win.json`, and a `REST:` line goes into the session log.
- **Unchanged:** the frozen gate (`run.sh`: mean of 10 one-second samples ≤ 50 °C, 1,800 s timeout), every bench file (the sha256s in `run.json` are unaffected) and the run order.
- **Scope:** this applies from E1+E2 run 9 (r1 vLLM M2 W1) on. The 8 VALID cells before it ran without the rest step; the start temperature passed the same gate either way.
- **Tests:**
  - A dry run with `-MaxRuns 2` resumed past the 8 VALID cells correctly.
  - The rest logic run live reached 47 °C in 64 s.
- **Restarted:** order restarted at ~22:36 IST.

### 22:36–23:55 IST: rest step not enough; Dia suspected; Dia set to the iGPU

- **The rest step wasn't enough.**
  - r1 vLLM M2 W1 **VALID** with the rest step (rest 32 s to 47 °C; gate 50.0 °C after 17 s). That makes **9/36**.
  - r1 SGLang M2 W1: rest 379 s to 47 °C, then the gate's 1 Hz polling heated the GPU to 56–57 °C. The gate timed out (**mean 56.0 °C**, exit 4, nothing measured) and the session stopped at 23:28:31.
- **Longer gaps don't help either.** After the stop, one Windows query every 2 min for 12 min read 49–51 °C (P0), and a v1 gate check right after read a **mean of 51.5 °C**. Once the chassis has heat-soaked for the evening, a P0-latched GPU doesn't idle below ~49 °C at this ambient, so no rest setting makes the ≤ 50 °C gate reliable while the latch holds.
- **Suspected trigger: the Dia browser** (Chromium-based, which enumerates every GPU at startup).
  - Dia started just before each of the three P0 episodes: 11:04:33 → P0 at 11:09:31 (P8 at 11:05:38); 13:31:31 → P0 at 13:36:35 (P8 the whole time Dia wasn't running after the 13:13 boot); 19:50:47 → P0 at 19:51:16.
  - Dia never appears among the NVIDIA adapter's holders, so this is a correlation only.
- **Quitting Dia didn't release P0** (23:44–23:47; the GPU heated to 57–58 °C under 10 s polling). That fits the latch being sticky: closing Armoury Crate, Snipping Tool or Dia, or restarting WSL, has never released it; only a reboot has.
- **Fix in place, user-approved:** Dia set to **Power saving** (the iGPU) in HKCU `Software\Microsoft\DirectX\UserGpuPreferences`, under both `TheBrowserCompany.Dia_ttt1ap7aakyb4!Dia` and the versioned exe path (`...\TheBrowserCompany.Dia_1.8.0.324_x64__ttt1ap7aakyb4\Dia.exe`) = `GpuPreference=1;`. The only prior value (ArmouryCrateKeyControl.exe = 1) is unchanged.
- **Test plan:**
  1. Reboot.
  2. Check P8 idle without Dia.
  3. The user opens Dia, and P8 should hold for several minutes.
  4. Then restart the order.
  - If P0 appears only once Dia opens, the preference didn't help. If P0 appears from boot without Dia, Dia isn't the trigger.

### 23:50–23:58 IST: reboot test spoiled; Dia starts itself at sign-in

- **Reboot at 23:50:12.** The user didn't open Dia, but **Dia started at 23:51:50** (13 processes). Its Windows startup task is on: `DiaStartupTask`, `State = 2` (enabled) under HKCU `Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\SystemAppData\TheBrowserCompany.Dia_ttt1ap7aakyb4\DiaStartupTask`. The package manifest ships it disabled, so it was switched on at some point. This also explains Dia's 19:50:47 start, about 1–2 min after the 19:49 boot.
- **GPU at 23:54:43: P0**, 56 °C, 1035/6151 MHz, 25.86 W, no processes in `nvidia-smi`; 57 °C at the next read. AC on, Steam not running, no chain.py/campaign.py.
- **What this does and doesn't show.**
  - The "without Dia" half of the test didn't happen, so it's still open whether P0 came at boot or when Dia started.
  - Dia started after the Power-saving preference was set and the GPU is in P0 anyway. So either the preference doesn't stop what Dia does at startup (Chromium enumerates every adapter whatever the preference), or Dia isn't the trigger.
- **Adapter LUIDs this boot:** f716, fabc and fb4e; all three report 0 MiB Dedicated Usage, so which one is NVIDIA isn't confirmed.
  - f716 is the Intel iGPU (dwm holds 231 MiB local; Dia 73 MiB local).
  - fb4e lists ArmouryCrate.Service, ArmouryCrate.UserSessionHelper, two PresentMonService, NVIDIA Overlay, System and Intel Graphics Software, none with memory beyond 0.3 MiB shared.
  - fabc lists Dia, dwm, WhatsApp, PowerToys, CmdPal and Intel Graphics Software, none with memory.
  - NVIDIA Overlay (the NVIDIA app) and PresentMonService run from sign-in. They haven't been checked against the earlier P0 episodes.
- **Diagnostic scripts saved.** The scratchpad helpers are copied to `GPU\diag\` so they survive a new session. `dgpu-holders.ps1` now requires `-luid`; `long-gap-poll.ps1` points at `diag\gate10.sh`.
- **State:** E1+E2 paused at **9/36 VALID** (all six r1 M1 cells, r1 M2 W3 on both stacks, r1 vLLM M2 W1; confirmed with `bench/valid_cells.py`). The next cell is r1 SGLang M2 W1. No order is running.

## 2026-12-04 00:02 IST: reboot with Dia's startup off. P0 without Dia; a claude-mem backfill is heating the chassis

- **Clean reboot.** The user turned off Dia's startup and rebooted (boot 00:02:37). `DiaStartupTask` is now `State = 1` (disabled). At 00:04:53 Dia and Steam weren't running, AC was online (`PowerOnline` True, `Win32_Battery.BatteryStatus` 2), and there was no chain.py or campaign.py. Only the internal panel is connected (`VideoOutputTechnology` 0x80000000), and `display_active` is Disabled.
- **P0 from boot without Dia.** 16 Windows reads from 00:04:53 to 00:10:10, 13 of them on a 15 s loop, were all **P0** at 1035/6151 MHz, 57–58 °C at first and then 54–55 °C. The clock-event reason was `0x1` (idle), and there were no compute apps. `power.draw` read 24.8–25.4 W on 2 reads and a bogus 751.87 W on the rest; `power.limit` read [N/A].
  - **So Dia isn't the trigger, or not the only one.** The three earlier Dia correlations stand as recorded, but P0 doesn't need Dia.
  - **This boot's NVIDIA adapter is `ef32`**, identified by its `OFA_0` engine; `eb0a` is the Intel iGPU. Its holders are the usual seven: System, ArmouryCrate.Service, ArmouryCrate.UserSessionHelper, PresentMonService ×2, NVIDIA Overlay and IntelGraphicsSoftware, all at 0 % engine use.
  - **Started at sign-in:** PowerToys 00:03:00, the Armoury Crate UI and DenoiseAI 00:03:02–05, NVIDIA Overlay 00:03:09, WhatsApp 00:03:36, Intel Graphics Software 00:03:48.
- **New heat source: claude-mem's chroma backfill.**
  - `chroma-mcp` (python PID 31200, started 00:04:28 with this Claude session) used **4.5–5 CPU cores** continuously: 25.1 CPU-s over 5 s at ~00:09:30, and 45 CPU-s over 10 s at 00:10. The host CPU total was 22–25 %. That process is claude-mem embedding a backlog: `Backfilling observations {project=Claude, missing=1536}` at 00:04:31.
  - The claude-mem log shows the backfill **began at 23:06:37 yesterday** (missing 3,632) and reached 2,424 by the 23:51 boot.
  - **So it overlapped the 22:58–23:28 gate wait that failed at 56.0 °C, and the 23:28–23:47 long-gap and Dia-quit tests.** Their CPU load at the time wasn't measured, so this is a likely contributor, not a measured one. The conclusion at 22:36–23:55 that a P0 GPU "doesn't idle below ~49 °C" was drawn under this load.
  - The last VALID cell, r1 vLLM M2 W1, finished at 22:52:00, before the backfill began.
  - The CPU and GPU share heat pipes. The idle GPU sits at 55 °C now, versus 45 °C under 15 s polling after the 19:49 boot (P0, no backfill).
- **PROTOCOL v1 has no background-load condition**, but a ~5-core host load during a measurement would be a confound. The backfill should finish before any run.
- **Not done:** no measurement and no change to any app. The order hasn't been restarted.

### 00:14–01:39 IST: waited for the backfill; order restarted in P0 (user's choice "Wait, then run in P0")

- **Dia doesn't break validity.** The user opened Dia at 00:16:03. At 00:24 it wasn't on the NVIDIA adapter (`ef32` had the same seven holders) and the `nvidia-smi` process table was empty. Dia was also open for all 9 VALID cells last night.
- **The backfill took 93 min after boot.** Claude finished at 00:37:07, then GPU, IDP and Home server at 00:43, Simulations at 01:06:25, and research paper (2,957 observations) at 01:37:55. That's all 8 projects. By 01:38:49 `chroma-mcp` was at 0.00 cores and the host CPU at 5–7 %.
  - **While it ran, the idle P0 GPU sat at 51–55 °C** under occasional reads. **At 01:39:19, after it ended, it read 43 °C (still P0).** That's one read, not a series, but it fits the backfill load being what kept the idle temperature up.
- **Pre-run check at 01:39:**
  - Steam and Dia weren't running.
  - There was no chain.py or campaign.py, and AC was online.
  - The `nvidia-smi` process table was empty, and `ef32` had the usual seven idle holders.
  - The dry run (00:14) confirmed the resume point: 9 VALID, next r1 SGLang M2 W1, then r1 vLLM M2 W2.
- **Order restarted at 01:39:33 in P0** (the handoff's fallback). Session log: `runs-win/order-session-20261204T013933.log`. First rest: 1 s to 47 °C.

### 01:39–09:42 IST: E1+E2 complete, 36/36 VALID

- **This session:** 27 cells VALID from 28 `run.ps1` calls, ending at 09:42:40. With the 9 from 3 Dec, `bench/valid_cells.py` lists **36 cells, 12 per repeat**.
- **All 28 preflights were in P0.** Every gate passed:
  - gate means 48.1–50.0 °C, after 17–270 s;
  - five waits were over 200 s, the longest after 06:40, as the room warmed after dawn;
  - every rest step took 1–158 s and ended at 46–47 °C.
  - With the claude-mem backfill finished, the P0 latch didn't block the gate overnight.
- **One INVALID, retried VALID: r3 vLLM M1 W2.**
  - The first attempt, `20261204T012542Z-vllm-M1-W2-r3`, failed conditions 4 and 5 only. One of 820 requests failed: the c=32 point's request index 0, after 9.4 ms, with `ServerDisconnectedError('Server disconnected')`, 0 chunks and no server-log error. The other 819 were exact. The run directory stays in `data/raw` as written.
  - The runner's retry (07:12, gate 49.7 °C after 17 s) was VALID at 07:24:39.
  - **It's the same signature as r1 vLLM M1 W2's failure:** the same cell type, the same error, and a request that died before any bytes, here at the first request of a point. That fits the client's 15 s pooled keep-alive vs uvicorn's 5 s idle close. **The v1.1 client fix is due before E3; two occurrences now.**
- **No spill:** peak dedicated memory per run was 5,915–7,415 MiB, under 7,800. The spill check found this boot's NVIDIA adapter `ef32` by itself.
- **The end-of-dataset ASUS snapshot is unchanged:** `env/asus-settings-20261204T094259-after-e1e2.txt` matches the 2026-12-03 11:09 snapshot except for the header and the per-boot `InternalDisplayAdapterId`.
- **Checks after the dataset:**
  - `validate.py` was **not** re-run: it writes into `run.json` under `data/raw`, and each run's verdict was already written by `run.sh` when the run finished.
  - `bench/points.py` was run read-only over all 36 VALID runs with `diag/points-check.sh`. Output: `runs-win/points-check-e1e2-20261204T094335.tsv`, 180 points. Exit 0; **`matches_client_summary` = True and `exact` = True on all 180**.
  - Nothing was written to `data/derived`; PROTOCOL reserves that for `analysis/*.py`, which doesn't exist yet.
- **Open items:**
  - the v1.1 keep-alive fix before E3;
  - `analysis/*.py` → `data/derived`;
  - E3–E7 order files, nsys for E6, an E0 script;
  - committing the post-freeze tooling (rest step, `asus-settings.ps1`, `diag/`), which needs approval;
  - the P0-latch cause, still unknown (not Dia; next suspects NVIDIA Overlay and PresentMonService), which matters for daytime sessions.

## 2026-12-04 18:30–19:06 IST: v1.1 client keep-alive fix (CPU only, no GPU)

- **Cause confirmed from `data/raw`** (`diag/keepalive-evidence.sh`, read-only). In both INVALID vLLM M1 W2 runs, an earlier request had finished **5.0 s** before the failed one was sent:
  - r1: 4.999 and 5.027 s (warm-up requests);
  - r3: 5.004 s (a c=16 request).

  Both servers close idle keep-alive connections at 5 s: `VLLM_HTTP_TIMEOUT_KEEP_ALIVE` and `SGLANG_TIMEOUT_KEEP_ALIVE` are both 5, on uvicorn 0.55.0. aiohttp 3.14.5 keeps pooled connections 15 s and hands out the **oldest** first (`conns.popleft()`). That's why r1's 4th c=1 request got a warm-up connection idle ~5 s rather than the one the 3rd request had just released.
- **Fix:** `bench/client.py` now uses `make_session()`, which sets `TCPConnector(limit=0, keepalive_timeout=2.0)`, and `summary.json` records `client_version: "v1.1"` (sha256 `a5656582…`).
  - I first tried `force_close` (a new connection per request). It was dropped because it added ~0.3–0.4 ms to TTFT p50 at c=8 on every request.
- **Tests** ran against a stand-in uvicorn server with a 5 s keep-alive (`diag/keepalive/`). Results are in `results-20261204*.txt`.
  - Race, 42 trials per client: **v1 failed 2, v1.1 failed 0**.
  - c=8 TTFT p50 is the same for both (0.47–0.51 ms over 4 runs).
  - End-to-end `client.py` v1.1 in open loop at 0.2 and 0.25 req/s: exit 0, all exact.
  - r1's rotation pattern didn't reproduce the race (0 of 120 requests failed for either client).
  - Sequential runs opened more connections with v1.1 in `repro.py` (2–19 per 300, against 1–5 for v1). Instrumented, both opened 1–2, the extra connections came from the client stopping at `[DONE]`, and the 2 s sweep closed nothing. The spread isn't explained, and its cost is under a millisecond on loopback.
- **PROTOCOL is now v1.1:** status line, a "Connections" paragraph in section 4, and section 13 with the change, the reason, the tests and the rejected alternatives. E1+E2 stay v1 data and aren't re-run.
- **Not done yet:**
  - **Nothing is committed.** The v1.1 commit and tag need approval.
  - `sync.sh` copies `bench/` into the repo on the next `run.ps1` call, so the next run uses v1.1 whether or not it's committed. `run.json` records the client's sha256 either way.
  - **v1.1 hasn't been run against a real vLLM or SGLang server yet.** One `-Test` cell (for example vLLM M1 W2) would check it before E3.

### 19:08–20:11 IST: the v1.1 real-server `-Test` cell (vLLM M1 W2) never got past the cooldown gate

- **Pre-checks passed at 19:08.** No campaign process, AC online, Steam closed, chroma backfill idle (0 cores), `nvidia-smi` process table empty, P0 at 47 °C. Dia was open but not on the NVIDIA adapter.
  - Windows `nvidia-smi` read **751.87 W** at idle once. That can't be real; it read 25.23 W at 19:24. Power draw isn't a validity condition.
- **Attempt 1, `20261204T133825Z-vllm-M1-W2-r1` (data/test):** there was no rest step before the gate, and under the gate's 1 Hz polling the GPU climbed 47 → 57 °C. The gate timed out at 19:38:32 with a **mean of 52.5 °C**: exit 4, nothing measured.
- **Attempt 2, `20261204T141053Z-vllm-M1-W2-r1`, run by `diag/retry-test-v11.ps1`:**
  - The rest step (one read every 30 s) brought the GPU from 54 to 47 °C in 2 min.
  - The gate then timed out at 20:11:00 with a **mean of 51.2 °C**: exit 4, nothing measured.
- **Reading.** In P0 at evening room temperature, the gate's own polling holds the GPU above 50 °C even after a rest. Overnight the same rest-plus-gate passed every time (17–270 s), so this is a time-of-day limit, not a fault.
  - OneDrive sync was using ~1.5 CPU cores at 19:24, which may have added heat through the shared heat pipes.
- v1.1 is still unchecked on a real server. The frozen gate wasn't touched.

### 2026-12-04 23:30 to 2026-12-05 03:05 IST: the v1.1 real-server `-Test` cell is VALID

- **Getting past the rest step took three hours.** The night job is `diag/retry-test-v11.ps1`; its logs are `runs-win/test-v11-night-20261204*.log` and `runs-win/test-v11-night2-20261205*.log`.
  - At 23:30 the GPU was at 87 °C from the user's own GPU use, which ended about 23:31:30. It cooled to 48–49 °C by 23:47 and stayed there.
  - It had short spikes to 54–58 °C between 23:43 and 23:54. At 23:54 no process was on the NVIDIA adapter. It then ran at 51–60 °C from 23:55 to 00:10.
  - The rest step timed out at 00:15 (exit 6), and that version of the script stopped on a rest timeout.
  - **Script change:** a rest timeout now uses up the attempt, and the next attempt rests again. I relaunched it at 00:16 with 3 attempts.
  - From 00:16 to about 00:37 it waited for claude-mem's chroma (0.6–3.1 cores, with another Claude session active).
  - Attempts 1 and 2 timed out resting at 01:22 and 02:08. Attempt 3 reached 47 °C at 02:28:46.
- **Run `20261204T205850Z-vllm-M1-W2-r1` (data/test), 02:28:47–03:04:42 IST:**
  - The frozen gate (unchanged) was met at a mean of exactly 50.0 °C after 1,416 s. The server was ready in 49.6 s.
  - **VALID on all 7 conditions.** All 800 requests (c=1–64) came back with 0 errors and exact token counts.
  - `summary.json` has `client_version: "v1.1"`, and `run.json` records client.py sha256 `a5656582…`.
  - No spill: dedicated memory peaked at 5,971 MiB, and shared memory stayed at 83 MiB from warm-up to the end.
  - The client ran for 668.1 s. The five v1 runs of this cell ran 657.4–673.0 s; three were VALID and two INVALID from the race.
  - TTFT p50, TPOT p50 and output tok/s fall inside the range of those five v1 runs at every point. For example, c=8 TTFT p50 is 3,614 ms (v1: 3,544–3,794), and c=64 output is 169.2 tok/s (v1: 168.4–181.1). These are test data, not results.
- **What this shows:** v1.1 runs clean against real vLLM and doesn't move the numbers.
- **What it doesn't show:** that the race is gone. v1 ran this cell clean 3 times out of 5, so one clean run is weak evidence. The case for the fix is still the root cause plus the stand-in test (v1 failed 2/42, v1.1 0/42).
- **Not covered:**
  - SGLang wasn't run with v1.1. It uses the same client and the same 5 s keep-alive, and its first v1.1 run will come in E3.
  - Nothing is committed.
- **For E3 planning:** the gate passed with no margin at 02:28 after 23.6 min, even after resting to 47 °C. Cold nights or early mornings are the reliable window for now.

### 2026-12-05: v1.1 committed (local only, no push)

- With the user's approval, `diag/commit-v1.1.sh` made two commits in `~/serving-worklog`, using the user's Windows git identity passed in through env vars, as `freeze-v1.sh` did:
  - `82c6c13` "Add post-freeze run tooling": `win/run-order.ps1` (rest step), `win/asus-settings.ps1` and the `env/` ASUS / Armoury Crate snapshots, `bench/make_order.py`, `bench/valid_cells.py`, the `bench/sync.sh` change, and the P0-latch / gate checks in `diag/`.
  - `ac79e36` "PROTOCOL v1.1: expire pooled client connections after 2 s idle": `bench/client.py` (sha256 `a5656582…`, checked before committing), `PROTOCOL.md`, `docs/step0-log.md`, `README.md`, and `diag/keepalive*`, `failed-reqs.sh`, `retry-test-v11.ps1` and `commit-v1.1.sh`. Tagged **`protocol-v1.1`** (lightweight, like `protocol-v1`).
- Before committing: the repo has no remote, PROTOCOL.md differed from the v1 copy only by the v1.1 status line, the section 4 paragraph and section 13, and every `bench/` and `win/` file matched this folder.
- Still untracked: 44 run folders under `data/raw` (E1+E2 plus gate-refused and INVALID runs), and `runs/order-e1e2.txt` isn't in the repo yet. Files were added by explicit path, so neither was touched.

### 2026-12-05 late morning: E1+E2 raw data committed; analysis v0 (tables, no plots yet)

- **Data commit `51a82c6`** (approved, local, no push, by `diag/commit-data-e1e2.sh`): `data/raw` exactly as written, plus `runs/order-e1e2.txt`, the pre-registered order written at 02:15 on Dec 3, a minute after the freeze. That's 44 run folders:
  - 36 VALID, one per cell;
  - 4 INVALID: two on condition 2 (Steam on the dGPU) and two from the keep-alive race;
  - 4 stopped at the cooldown gate with nothing measured (no `run.json`).
- **Analysis scripts:** `GPU\analysis\` is mirrored into `~/serving-worklog/analysis/` by `analysis/run.sh` and run with the frozen `.venv-vllm` Python (numpy 2.3.5 only).
  - `weights.py`, `collect.py`, `e1.py`, `e2.py`, with shared definitions in `common.py`. Per-point metrics come from `bench/points.py`.
  - Outputs go to `data/derived/` (CSV + `.md` + `MANIFEST.json` with the repo commit and every script and output hash). The `.md` files are copied to `GPU\analysis\out\`.
  - **Checks:** all 180 points from VALID runs match the client's own `summary.json`. `run.sh` hashes the `data/raw` file list (names, sizes, mtimes) before and after, and stops if anything changed. It didn't.
  - Not committed yet. No plots yet: no venv has matplotlib.
- **Bug caught before it reached a table:** the second number in each `chunks` entry is the chunk's text length in characters (`client.py:104`), not a token count.
  - My first early/late decode rates used it as a token count and gave 97–101 tok/s for M2, above its ceiling.
  - At c=1 every chunk carries one token (chunk count = completion tokens), so chunk index is now used, only on requests where that holds.
- **E1 (batch-1 decode, W3):** median of 3 [min–max], decode tok/s = 1000 / TPOT p50.
  - M1: vLLM 86.9 [86.1–88.0], SGLang 88.8 [88.7–89.3].
  - M2: vLLM 58.2 [57.3–59.6], SGLang 60.1 [60.1–61.0].
  - No clear difference between stacks on decode or TTFT (section 8 rule).
- **PROTOCOL problem: the v1 roofline definition gives over 100 % for M1.** v1 counts every safetensors tensor as read per token.
  - Qwen3-1.7B's embedding is tied but stored twice (0.622 GB each), and Qwen2.5-7B-AWQ's untied input embedding (1.090 GB) has only one row read per decode step.
  - Weights: on disk 4.063 / 5.571 GB; read per step 3.441 / 4.481 GB (M1 / M2).
  - M1 at 358 GB/s: v1 gives 98.9 → 100.4 % (vLLM) and 101.2 → 102.6 % (SGLang); read-per-step gives 83.8 → 85.3 % and 85.7 → 87.2 %.
  - M2, across both stacks and from start to end of decode: v1 gives 90.7–94.1 %; read-per-step gives 72.9–75.8 %.
  - `e1.md` shows both. Whether the write-up's primary figure moves to read-per-step needs a v1.2 decision.
- **Thermal drift inside E1 runs.** The 32 requests run one after another while the GPU heats; every W3 point had a throttled share of 1.00.
  - Median per-request rate, first 4 → last 8 requests: M1 91.0 → 85.7 (vLLM) and 92.7 → 87.9 (SGLang); M2 69.9 → 56.0 and 69.3 → 57.4.
  - Within a request, decode barely slows as the context grows (M2 vLLM 59.5 → 58.5).
  - So M2 loses about a fifth of its decode rate to heat, against about 6 % for M1. Mean SM clock was 771 / 736 MHz for M2 against 1,141 / 1,125 for M1.
  - Reading (not tested): AWQ's dequantisation makes M2 decode depend on the throttled SM clock, while BF16 M1 stays closer to bandwidth-bound.
- **E2 tally over 28 (model, workload, c) points**, counting a difference only under the section 8 rule:

  | Metric | vLLM better | SGLang better | No clear difference |
  |---|---|---|---|
  | Output tok/s | 3 | 0 | 25 |
  | TTFT p50 | 6 | 2 | 20 |
  | TPOT p50 | 1 | 8 | 19 |
  | Goodput | 5 | 0 | 23 |

  - vLLM has higher output tok/s on M1 W1 at c = 16, 32 and 64 (1.23×, 1.17×, 1.13×).
  - SGLang has lower TPOT p50 on M1 W2 at c=2 and c = 8–64 (1.15–1.18×), and on M2 W1 at c = 32 and 64 (1.36×, 1.35×).
- **Not done:**
  - plots;
  - committing `analysis/` and `data/derived/`;
  - the v1.2 decision on the roofline definition;
  - the E3 rates, which come from these E2 curves.

### 2026-12-05 midday: PROTOCOL v1.2, E1's roofline counts bytes read per decode step (user's decision)

- **The user chose v1.2** over keeping v1 with both figures shown.
- **PROTOCOL.md:** the status line, the section 5 "Roofline fraction" row, and a new section 13 entry giving the change, the reason and how it was found.
  - The bytes per decode step are now every weight tensor except the input-embedding table, plus the LM head once, plus the KV cache at the current context.
  - The entry says plainly that this was found after seeing E1 data, because v1's on-disk count put M1 above 100 %.
- **Analysis:** `e1.py` and `weights.py` now make the v1.2 figure the primary column and keep v1's next to it "for reference". The rebuilt `e1.md`:
  - M1: 83.8 → 85.3 % (vLLM) and 85.7 → 87.2 % (SGLang). v1 gave 98.9 → 100.4 % and 101.2 → 102.6 %.
  - M2: 72.9 → 73.4 % (vLLM) and 75.3 → 75.8 % (SGLang). v1 gave 90.7 → 91.1 % and 93.6 → 94.1 %.
  - Ranges run from start to end of decode. The same factor applies to both stacks of a model, so no stack comparison changes.
- **No harness file changed**, so runs are unaffected and nothing needs re-running.
- **Not committed.** The repo still has PROTOCOL v1.1. Committing v1.2 (and tagging `protocol-v1.2`) together with `analysis/` and `data/derived/` needs approval.

### 2026-12-05 afternoon: analysis venv and the five v0 charts (E1 drift is SM-clock throttling, not rising temperature)

- **Analysis venv (user approved the install):** `analysis/make-venv.sh` builds `~/serving-worklog/.venv-analysis` with matplotlib 3.11.2 and numpy 2.3.5 (11 packages, about 37 MB). The freeze is in `env/freeze-analysis.txt`. The table steps still run on the frozen `.venv-vllm`; only the plot steps use the new venv.
- **Charts** in `docs/img/` (copied to `GPU\analysis\out\`), built by `analysis/plot_e1.py` and `plot_e2.py` from `data/derived` only. Every title and subtitle number is computed from the derived tables.
  - `e1-decode.png`: batch-1 decode against the v1.2 ceiling per model and stack.
  - `e1-thermal.png`: per-request decode rate and SM clock against send order.
  - `e2-throughput.png`, `e2-tpot-vs-throughput.png`, `e2-ttft.png`: 2 × 2 small multiples (M1, M2 × W1, W2), with the KV-limited region shaded, a section 8 tally in each title, and SLO lines.
- **Layout checked by eye** after each render. `plotstyle.py` wraps titles to the figure width. Its `place()` puts each in-panel label where it covers no marker, line or error bar, and prints a warning when it can't. The final run printed none.
- **E1 drift is SM-clock throttling.** The earlier entry's wording, "while the GPU heats", was wrong. The temperature is flat at 85–87 °C over every measured request, and SW thermal slowdown (0x20) is the only clock-event reason, in all 2,736 telemetry samples. To hold that temperature, the driver lowers the SM clock and power as the run goes on:

  | Model | Stack | SM MHz, first 4 → last 8 | Power W | Decode tok/s, first 4 → last 8 |
  |---|---|---|---|---|
  | M1 | vLLM | 1,367 → 1,042 | 95.1 → 78.5 | 91.0 → 85.7 |
  | M1 | SGLang | 1,346 → 1,030 | 94.9 → 78.7 | 92.7 → 87.9 |
  | M2 | vLLM | 1,079 → 686 | 90.6 → 77.1 | 69.9 → 56.0 |
  | M2 | SGLang | 1,030 → 638 | 88.2 → 77.3 | 69.3 → 57.4 |

  - The memory clock stays at 6,150 MHz throughout.
  - M1 loses 23–24 % of its SM clock but only 5–6 % of its decode rate. M2 loses 36–38 % and 17–20 %. M2's decode depends on the SM clock much more than M1's.
  - Reading (not tested): AWQ dequantisation makes M2 decode partly compute-bound. That would also fit M2 sitting further below its bandwidth ceiling (73–76 % against 84–87 %).
- **`e1.py` additions:**
  - per-request SM MHz, power and max temperature in `e1-requests.csv`;
  - per run, first-4 / last-8 SM MHz and power, the temperature and memory-clock range over the measured windows, and the reason codes with sample counts;
  - a "Clocks across the run" table in `e1.md`.
  - Telemetry is parsed the way `bench/points.py` parses it.
- **E2 titles** now lead with the "no clear difference" count, and the subtitle gives the breakdown. Output tok/s: 25 of 28 with no clear difference, vLLM better at 3. TPOT p50: 19, SGLang better at 8, vLLM at 1. TTFT p50: 20, vLLM better at 6, SGLang at 2.
- **Not committed:** `analysis/`, `data/derived/`, `docs/img/`, `env/freeze-analysis.txt` and PROTOCOL v1.2. Committing them needs approval.

### 2026-12-05 afternoon: PROTOCOL v1.2 and analysis v0 committed (user approved; local, no push)

- **Made by `diag/commit-v1.2.sh`**, the same way as the v1.1 commits: files added by explicit path, git identity from env vars, no remote, no attribution lines.
- **`b8810ba`, tagged `protocol-v1.2`:** PROTOCOL v1.2, the README (status v1.2, plus rows for `analysis/`, `data/derived/`, `docs/img/` and `runs/`), `docs/step0-log.md`, `env/freeze-analysis.txt`, the ten `analysis/` scripts and the commit script itself.
- **`915cb2c`:** `data/derived/` (11 files) and `docs/img/` (5 charts).
  - These were rebuilt by `analysis/run.sh` at the tag on a clean tree, so `MANIFEST.json` records `b8810ba` with no uncommitted change.
  - Before this run, `run.sh` was changed so the manifest's "dirty" check ignores `docs/img/`.
- **Checks:** `data/raw` was unchanged across the rebuild (`run.sh` checks this), all 180 VALID points still match the client summaries, and `git status` is clean outside the ignored `data/test`.

### 2026-12-05 midday: E3 Poisson rates picked from E2; E3 order written (not run, not committed)

- **Rule.** PROTOCOL section 4 fixes 6 rates × 200 requests with a fixed arrival seed, picked "after E2 so they bracket the point where latency starts to blow up". `bench/make_order_e3.py` makes the pick from the committed `data/derived/e2.csv` (protocol-v1.2), before any E3 data exists. It applies one rule to every (model, workload), and both stacks get the same rates.
  - G* = the best E2 goodput (median of 3) over every c and both stacks.
  - X* = the best E2 request throughput (output tok/s ÷ output length) over every c and both stacks.
  - The 6 rates are spaced geometrically from 0.5 × G* (inside the SLO for both stacks) to 1.1 × X* (past both stacks' capacity), each rounded to 2 significant figures. So the SLO knee and the saturation point both fall inside the sweep.

  | Model, workload | G*, req/s | X*, req/s | Rates, req/s | Est. measured time per run |
  |---|---|---|---|---|
  | M1 W1 | 3.416 (vLLM c=16) | 4.018 (vLLM c=32) | 1.7, 2.1, 2.5, 3, 3.7, 4.4 | 8 min |
  | M1 W2 | 1.309 (SGLang c=4) | 1.434 (SGLang c=8) | 0.65, 0.78, 0.93, 1.1, 1.3, 1.6 | 21 min |
  | M2 W1 | 0.803 (SGLang c=4) | 1.791 (vLLM c=16) | 0.4, 0.55, 0.76, 1, 1.4, 2 | 27 min |
  | M2 W2 | 0.403 (vLLM c=2) | 0.494 (vLLM c=4) | 0.2, 0.25, 0.3, 0.37, 0.45, 0.54 | 64–65 min |

  - Measured time is estimated as 200 ÷ min(rate, that stack's E2 capacity) per rate, plus the 2 s gap.
  - All 24 runs come to about 12.1 h of measurement, plus server start/stop (about 1–1.5 min per run), the gate and the rest step. M2 W2 is about half of it, because 200 requests at 0.2–0.3 req/s take 11–17 min per rate. That will take two or more late-night sessions.
  - At the top rate the server queue peaks at about 10–65 s of waiting (from 200 ÷ capacity − 200 ÷ rate; M2 W2 is the worst), well under the client's 300 s read timeout.
- **`runs/order-e3.txt`:** 24 lines, laid out as PROTOCOL section 7 requires: repeat-major, stack order alternating, rates ascending in r1 and r3 and descending in r2. Each list is written `rate:<list>`.
- **Tooling, not measurement:**
  - `run-order.ps1` sends a `rate:` list to `run.ps1 -Rate`.
  - `bench/valid_cells.py` now adds the pattern (`rate` or `c`, from `run.json` `sweep_args`) to each cell key, so E2's VALID runs don't mark E3 cells as done.
  - Checked by a dry run of both orders (E1+E2 still all VALID; E3 lines become `-Rate` calls) and an argument-binding test against a stand-in script.
- **Before the first E3 session:**
  - Run one short open-loop `-Test` run per stack. SGLang hasn't run the v1.1 client yet, and open loop hasn't run on a real server.
  - Then make `analysis/collect.py` and `e2.py` split runs by pattern. `common.conc()` raises an error on `rate=` points, so `run.sh` would fail loudly, not mix E3 into E2.

### 2026-12-05 12:40: open-loop -Test runs queued for tonight (before E3)

- **What:** `diag/test-e3-openloop.ps1` runs one `-Test` run per stack, vLLM then SGLang. Each is M1 W1 at rates 0.25 and 4.4 req/s with 40 requests per rate (`run.ps1 -Rate 0.25,4.4 -NumRequests 40`), and goes to `data/test`.
  - 0.25 req/s leaves Poisson gaps of several seconds (about 11 of 39 over the servers' 5 s keep-alive), the case where v1's pool race would recur.
  - 4.4 req/s is E3's top M1 W1 rate, past both stacks' E2 capacity.
  - Why: SGLang hasn't run the v1.1 client, and open loop has only run against the stand-in server.
- **How:**
  - It waits until 2026-12-06 01:00, then for each stack makes up to 4 attempts, as `retry-test-v11.ps1` does: chroma idle, rest to ≤ 47 °C (45 min max), then a campaign / AC / Steam check and `run.ps1 -Test`.
  - Exit 4 (gate not met) tries again. If Steam is open, a campaign process runs or the laptop is off AC when a run is due, the job stops.
  - Started as a background task of the Claude session at 12:40 (pid 25252); it logs to `runs-win\test-e3-openloop-20261206.log`.
- **Check:** after both runs, `diag/check-e3-test.py` writes its results into the same log:
  - the verdict and the 7 conditions, `client_version`, errors, exact tokens, and whether `points.py` matches the summary;
  - the arrival schedule recomputed from the seed against the recorded send times (lateness must be under 100 ms);
  - gaps over 2 s and 5 s;
  - that both stacks got the same schedule.

  Tried on the CPU-only stand-in server (two fake runs, rates 2 and 4.4, 12 requests each): every check passed, with lateness at most 3.4 ms and the two runs' schedules within 2.1 ms.
- **Needs from the user:** Steam closed, AC power and the laptop awake overnight, as on earlier nights. Leave the Claude app open: the job is its background task.
- **12:56 change (user asked to start now):** the 01:00 job (pid 25252) was stopped by PID before it did anything. It was relaunched with no start time and 20 attempts per stack, so it keeps trying through the day into tonight (a rest timeout is 45 min per attempt). It runs as pid 12056 and logs to `runs-win\test-e3-openloop-20261205.log`; the first REST read was P0 at 50 °C. The daytime cooldown gate has failed before (52.9 °C), so the runs may not start until late evening or night.

### 2026-12-05 13:45: open-loop -Test runs on both stacks, VALID, all checks pass

- **The cooldown gate passed at midday.** For vLLM the rest step read 48–57 °C (P0) from 12:56 and reached 47 °C at 13:20, 23 min. For SGLang it went from 60 °C to 47 °C in 1.6 min (13:35:21 to 13:36:56).
  - vLLM: `data/test/20261205T075008Z-vllm-M1-W1-r1`, run.ps1 exit 0.
  - SGLang: `data/test/20261205T080659Z-sglang-M1-W1-r1`, run.ps1 exit 0.
  - Both runs: VALID on all 7 conditions, `client_version` v1.1, 0 errors, exact tokens, and `points.py` matches the client summary at every point.
- **SGLang's first v1.1 run** passed, and so did open loop on real servers. At 0.25 req/s, each run had 21 gaps over 2 s and 13 over 5 s (the servers' keep-alive), all with 0 errors, so the case behind v1's race was exercised on both stacks.
- **Schedule:**
  - The client kept to the seeded arrival times: lateness median 0.5–1.1 ms, max 11.2 ms.
  - Both stacks got the same schedule, to within 2.4 ms.
  - At 4.4 req/s the first 40 seeded arrivals come at 5.70 req/s. That is the seed, not the client: recomputing from `default_rng([0, 4400])` gives 5.696.
- **Test runs, not data.** At 4.4 req/s × 40 requests, SGLang's TTFT p99 was 3,124 ms against vLLM's 234 ms (goodput 2.07 against 3.21 req/s). These are `-Test` runs with 40 requests each, so they are not E3 results.
- **For the E3 analysis:** with 200 requests, the fixed seed makes the realised offered rate differ from the nominal one by −9 % to +18 %. The realised rates are still in order within every list, and both stacks see identical arrivals. So E3 should plot and report goodput against the realised rate (from send times), with the nominal rate as the label.

  | Model, workload | Nominal → realised req/s (200 requests, seed 0) |
  |---|---|
  | M1 W1 | 1.7 → 2.005, 2.1 → 2.291, 2.5 → 2.402, 3 → 3.120, 3.7 → 3.561, 4.4 → 4.332 |
  | M1 W2 | 0.65 → 0.638, 0.78 → 0.836, 0.93 → 0.952, 1.1 → 1.035, 1.3 → 1.254, 1.6 → 1.674 |
  | M2 W1 | 0.4 → 0.443, 0.55 → 0.545, 0.76 → 0.815, 1 → 1.103, 1.4 → 1.279, 2 → 1.846 |
  | M2 W2 | 0.2 → 0.199, 0.25 → 0.264, 0.3 → 0.288, 0.37 → 0.376, 0.45 → 0.480, 0.54 → 0.519 |
- **E3 is ready to run** from `runs/order-e3.txt` with `run-order.ps1` (24 runs, about 12 h of measurement). Still open: the E3 tooling commit (`make_order_e3.py`, `valid_cells.py`, `run-order.ps1`, the order file and the `diag/` test scripts), and making `analysis/` split open-loop runs before the next `run.sh`.
