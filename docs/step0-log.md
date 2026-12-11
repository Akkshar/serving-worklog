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

### 2026-12-05 19:05: E3 queued for 22:00

- **Launch.** The user said to start E3 that night. `diag/start-e3.ps1` started at 19:03 as a background task of the Claude session (pid 36012) and waits until 22:00. Its log is `runs-win\start-e3-20261205.log`; each run-order session also writes its own `runs-win\order-session-*.log`.
- **What it runs.** `run-order.ps1 -Order runs\order-e3.txt` (committed in `eddd90f`, 24 runs).
  - Why a wrapper: run-order stops the whole session when run.ps1 refuses to start. On the evening of 2026-12-03, before the rest step existed, the cooldown gate refused 4 times.
  - After a gate refusal on AC power, the wrapper calls run-order again, up to 6 times. run-order skips cells that already have a VALID run, so it resumes where it stopped.
  - Any other stop ends it: a campaign process, battery power, a GPU that isn't clean, a sync failure, or Steam still open after 120 min. A cell that is INVALID twice stays for a later session (PROTOCOL section 7).
  - The frozen gate, run-order.ps1 and the bench files are unchanged.
- **Checks before launch.**
  - A dry run of the order parsed all 24 lines; none was counted VALID from E2.
  - A dry run of the wrapper ended with "session end; runs started: 24".
  - The refusal pattern the wrapper looks for matches the last line of all 4 past refusal logs.
  - At 19:01: on AC, Steam closed, no campaign process, GPU P0 at 47 °C.
  - Windows never idle-sleeps on AC (STANDBYIDLE AC index 0), and the session holds keep-awake.
- **Expected length (estimate).** About 12.1 h measured, plus 2–3 min of rest between runs (as in the 2026-12-04 E1+E2 session) and each run's server start. So about 14 h, ending around noon on 2026-12-06 if the gate never refuses.

### 2026-12-05 22:55: E3 started; first gate refusal; E3 analysis code written (not run on E3 yet)

- **E3 so far.** Session 1 began at 22:00:54.
  - r1 vLLM M1 W1 is VALID (22:01–22:10, `20261205T163108Z-vllm-M1-W1-r1`): all 7 conditions OK, 200 of 200 requests per rate, 0 errors, peak dedicated VRAM 5,971 MiB.
  - r1 SGLang M1 W1 (`20261205T164356Z-sglang-M1-W1-r1`) was refused at the cooldown gate at 22:44:04: mean 54.3 °C after 30 min. The rest step had brought the GPU to 47 °C at 22:13, and the gate's own 1 Hz polling warmed it again in P0 (a single read at 22:36 showed P0, 58 °C). Its folder holds only `win.json` and `win-gpu-mem.csv`, no `run.json`; nothing was measured, and it isn't INVALID (collect.py lists it as STOPPED).
  - The launcher worked as designed: at 22:44:07 it logged the refusal and started session 2 of up to 7 (`order-session-20261205T224418.log`), which skipped the VALID cell and is resting before retrying r1 SGLang M1 W1.
  - No backfill or campaign process was running; chroma-mcp's python was using about 0.8 of a core.
- **Analysis code for E3 (user's go-ahead; not committed).**
  - `common.py`:
    - `pattern(run)` is `rate` when `--rate` is in `run.json` `sweep_args`, otherwise `c`;
    - `conc()` now refuses `rate=` points with a clear error, and `rate_of()` is its open-loop twin;
    - `open_loop_extras()` reads `requests.jsonl` for the realised rate, the schedule lateness and the count of requests meeting both SLOs;
    - `ratio_txt()` moved here from `e2.py`.
  - `collect.py`: `points.csv` gains `pattern` and `rate_nominal` columns (concurrency and the KV-limited flag stay empty on open-loop rows), and `runs.csv` gains `pattern` (empty for STOPPED folders, which have no `run.json`).
  - `e2.py` skips open-loop runs. Checked at 22:53 into a scratch folder: `e2.csv`, `e2-compare.csv` and `e2.md` came out **byte-identical** to the committed ones (36 VALID E1+E2 runs plus the 1 E3 run seen, 0 client-summary mismatches).
  - New `e3.py` writes `e3.csv`, `e3-compare.csv`, `e3-max.csv` and `e3.md`. New `plot_e3.py` draws `e3-goodput.png`, `e3-ttft-p99.png` and `e3-tpot-p99.png`. `run.sh` runs both; `e3.py` exits 1, which stops `run.sh`, until all 24 runs of `runs/order-e3.txt` are VALID.
  - `DERIVED_DIR` / `IMG_DIR` environment overrides (in `common.py` and `plotstyle.py`) exist only to try the scripts without touching the committed outputs; `run.sh` never sets them.
- **E3 definitions in `e3.py`.**
  - Rates are keyed and labelled by the nominal rate from the order file and reported against the **realised rate**: (n − 1) ÷ (last send − first send), the formula of `diag/check-e3-test.py`, taken as the median over both stacks' runs.
  - Per (model, workload, stack, rate): median of 3 with the min–max range, compared across stacks with the section 8 rule.
  - **Max goodput** (section 6's E3 output): each run's highest goodput over its 6 rates; median of 3 per stack, compared with the same rule, and the rate where each run peaked.
  - `slo_share` = the fraction of a point's requests meeting both SLOs. It uses `points.py`'s own SLO table and test, and `e3.py` stops if the count doesn't reproduce `points.py`'s goodput.
  - Schedule lateness over 100 ms is flagged, not gated: it isn't a validity condition.
- **Tried on the one VALID E3 run**, from the workspace copies with outputs in a scratch folder. That took 2.3 s and 3.6 s of CPU during session 2's rest step, before any gate or measurement. `data/derived`, `docs/img` and the repo's `analysis/` were untouched (git status clean).
  - The realised rates matched the 13:45 table exactly (2.005, 2.291, 2.402, 3.120, 3.561, 4.332).
  - Goodput and the p99s matched the client's own lines.
  - The SLO count reproduced goodput at all 6 points, and the worst lateness was 9.0 ms.
  - All three charts were checked by eye. These are a code test on 1 of 24 runs, not E3 results.

### 2026-12-06 00:15: E3 stopped by a Windows bugcheck (0x116, NVIDIA driver) at 23:44; 1 of 24 VALID

- **Two more gate refusals on r1 SGLang M1 W1.**
  - Session 2 rested 821 s to reach 47 °C (22:44–22:58), then the gate refused again at 23:28 (`20261205T172801Z-…`, mean 57.0 °C after 30 min).
  - Session 3 waited for the chroma backfill (23:28–23:31, 0.3–1.2 cores), rested 33 s, and entered the gate at 23:32:34 (`20261205T180228Z-sglang-M1-W1-r1`).
- **The crash.**
  - At about 23:44:14 (the last row of that run's Windows memory log), Windows stopped with **bugcheck 0x116 VIDEO_TDR_FAILURE**: parameter 3 `0xc000009a` (insufficient resources), parameter 4 `0x4`.
  - WER named `nvlddmkm.sys` as the likely driver. Windows rebooted at 23:44:38.
  - Kernel-Power 41: no power-button press, and the lid was open. The dump is `C:\Windows\Minidump\120526-24218-01.dmp`; it's admin-only and wasn't read.
  - The GPU was idle in P0 at the time. No server had started; only the gate's 1 Hz `nvidia-smi` in WSL and the Windows memory logger were reading it.
- **What it killed:**
  - the launcher (pid 36012; its log just stops at 23:30:42, with no STOP or done line);
  - the run waiting at the gate, whose folder is empty;
  - this session's watcher.

  No run was INVALID.
- **History.** This is the first 0x116 in the last 30 days, and there are no recovered TDRs (event 4101) either. There were 4 other bugchecks in that period, none naming nvlddmkm: 0x20001 on 11-11, 0xC2 on 11-24, and 0x101 and 0x50 on 12-01.
- **State at 00:12.**
  - GPU clean: P0, 49 °C, 0 MiB, no compute apps; no serving processes in WSL.
  - No campaign process, Steam closed, on AC; about 0.55 cores busy, plus a git download in WSL from another session.
  - E3 isn't running. A restart needs the user's go-ahead.
- **Restart queued for 02:00 (the user's choice).**
  - Why 02:00 rather than now: tonight's three gate attempts all followed a rest to 47 °C and were pushed over 50 °C by the gate's own polling. The only gate passed tonight (vLLM, 22:01) came after 3 h unpolled, at 42.3 °C. On 2026-12-04 the gates passed overnight after about 02:00.
  - The launcher is `diag/start-e3.ps1 -StartAt '2026-12-06 02:00'`, unchanged: pid 10280, log `runs-win\start-e3-20261206.log`, a background task of this session, with keep-awake held. It resumes at r1 SGLang M1 W1, since run-order skips the VALID cell.
  - The watcher is re-armed on pid 10280 until 22:00. It alerts on the launcher exiting, a new INVALID, or a Steam wait. A second crash would kill the watcher too, so it couldn't alert.
  - Expected end if no gate refuses: about 16:00 on 2026-12-06.

### 2026-12-06 01:11: second bugcheck (0x139) before the 02:00 start; launcher queued again

- **Crash.** At about 01:00, a **bugcheck 0x139 KERNEL_SECURITY_CHECK_FAILURE** (parameter 1 = `0x1d`: corrupted kernel data) rebooted the laptop at 01:08:12.
  - WER named no driver. Kernel-Power 41: no power-button press. Dump `C:\Windows\Minidump\120626-30265-01.dmp`, not read.
  - The launcher was only waiting for 02:00, so nothing of ours was touching the GPU. This crash had nothing to do with the harness.
- **Instability.** That makes 2 bugchecks in about 80 min (0x116 at 23:44, 0x139 at 01:00) and 6 in 26 days, of 5 different kinds. A crash during a run would leave that run without a `run.json` (STOPPED, not INVALID) and kill the launcher.
- **What stopped.** Only this session's two background tasks: the waiting launcher (pid 10280) and the watcher. No order session had started, so no data was affected. Still 1 of 24 VALID, none INVALID.
- **Resumed at the user's request at 01:10.**
  - Same launcher, still `-StartAt '2026-12-06 02:00'`: pid 27940, appending to `runs-win\start-e3-20261206.log`.
  - Keep-awake held; watcher re-armed on pid 27940 until 22:00.
  - Before it: on AC, Steam closed, no campaign process; the GPU was empty (P0, 58 °C, two minutes after boot).

### 2026-12-06 01:25: crash investigation (read-only; nothing on the system changed)

- **The crashes go back to August, not October.**
  - The System log only reaches back to 2026-10-06 15:55, so the earlier "since Oct 8" list was cut off by log retention.
  - Windows Error Reporting still holds 25 unsent kernel reports. The dates are the folder dates in `C:\ProgramData\Microsoft\Windows\WER\ReportQueue`.
- **16 bugchecks of 12 kinds:**

  | Date | Code |
  |---|---|
  | 08-12 | 0xDE |
  | 08-14 | 0xA |
  | 08-16 | 0x139 |
  | 08-20 | 0x101 |
  | 09-01 | 0x133 |
  | 10-08 | 0x9F |
  | 10-13 | 0x3B |
  | 10-14 | 0x11D |
  | 10-23 | 0x3B |
  | 11-04 | 0x50 |
  | 11-11 | 0x20001 |
  | 11-24 | 0xC2 |
  | 12-01 | 0x101 |
  | 12-01 | 0x50 |
  | 12-05 | 0x116 |
  | 12-06 | 0x139 |
- **9 live dumps with no crash.** 8 are GPU hangs or timeouts (0x117, 0x141, 0x193); 0x15F is a connected-standby watchdog:

  | Date | Code | Note |
  |---|---|---|
  | 09-19 | 0x193 | |
  | 10-07 | 0x117 | |
  | 10-08 | 0x193 | |
  | 10-08 | 0x15F | with the 0x9F |
  | 10-08 | 0x141 | with the 0x9F |
  | 11-27 | 0x141 | |
  | 12-02 | 0x141 | |
  | 12-05 23:41 | 0x193 | 3 min before the 0x116 |
  | 12-05 23:42 | 0x141 | 2 min before the 0x116 |

  The 0x116 crash during E3 was therefore a GPU hang, after which the driver failed to recover.
- **5 unclean shutdowns with no bugcheck:** 10-18, 10-26 (twice), 11-19, and 11-30 (power button).
- **Starts with this Windows install.**
  - The Windows Update history begins on 2026-08-11, and the OS install date is 2026-08-12.
  - The first bugcheck (0xDE) came on 08-12 at 19:28, the day after the install.
- **What this rules out.**
  - The ASUS System Driver Update, which added `AsusSAIO.sys` on 10-06, came 2 months after the first crash. The same goes for the 26H2 feature update (12-04) and the CH340 driver (12-05).
  - The ASUS System Analysis service crashed once in user mode (12-01 20:40). That is not a kernel crash.
  - The harness: the 01:00 crash came while the GPU was idle.
  - The 25 WHEA id-3 records at boot are informational and appear on about 1 boot in 3. None appear on the boots right after the crashes, so they are not crash records.
- **What it points to (an inference, not proven).** 12 bugcheck kinds over 4 months, across unrelated subsystems:
  - pool corruption: 0xDE, 0xC2;
  - bad pointers: 0xA, 0x3B, 0x50;
  - corrupted kernel structures: 0x139;
  - a CPU core missing its clock tick: 0x101;
  - a hypervisor error: 0x20001;
  - GPU hangs.

  Repeats of a code have different WER signatures: the two 0x3B, 0x50, 0x139 and 0x101 reports each have different hashes. That pattern usually means unstable hardware or firmware (RAM, CPU or memory controller, power) rather than one bad driver, which tends to repeat one signature.
  - Facts that fit:
    - the memory has never been tested;
    - the two 8 GB DDR5-4800 modules are from different makers (Samsung M425R1GB4BB0 and Micron MTC4C10163S1SC48BA1);
    - the BIOS is GU603ZW.311 from 2022-12-22.
  - Separately, one GPU-timeout signature (0x141 `ee7b41…`) recurs: 10-08, 11-27, 12-02.
- **Dumps not read.** `C:\Windows\Minidump` and the WER report folders are both admin-only, and no debugger is installed. WinDbg from winget is 1,174 MB. Only the dumps would name the faulting modules.
- **What it means for E3.**
  - A crash during a run leaves that run STOPPED (no run.json), not INVALID. Validity is safe; the cost is time.
  - A reboot also kills the launcher and watcher. They resume only once I'm back in this session.
- **Next steps (the user's call; none done).**
  1. Read the dumps: an elevated copy into the scratchpad, plus WinDbg. This is read-only and can run outside any gate or measurement.
  2. Windows Memory Diagnostic. It is built in, needs a reboot, and takes about 20–60 min, so not during E3.
  3. A BIOS update. Not mid-dataset: it can change power and clock behaviour, so E3 would restart from scratch and the change would be logged.

### 2026-12-06 02:00: E3 requeued after an app restart; first two crash dumps read

- **E3 requeued.**
  - At 01:25 the launcher (pid 27940) and the watcher were gone: the Claude app session had restarted. There was no new crash; the last boot was still 01:08.
  - I requeued both at 01:26, under the user's standing "resume stopped tasks" request: launcher `diag/start-e3.ps1 -StartAt '2026-12-06 02:00'` is pid 908, logging to the same `start-e3-20261206.log`; the watcher is on pid 908 until 22:00; keep-awake is held.
- **Dumps copied, with the user's go-ahead and their UAC approval.** A copy-only script running as admin put them in the session scratchpad (`...\s\811423863611\scratchpad\dumps`):
  - 5 minidumps from `C:\Windows\Minidump`, which start 11-24 (older ones are gone);
  - 26 dumps from the WER queue, back to 08-12. The 0x116 copy there is 23 MB and was skipped, but the minidump has it.

  Every bugcheck back to the first is covered.
- **Debugger.**
  - The winget/AppX install of WinDbg stalled: Delivery Optimization got 52 MB of 1,231 MB, then ran at 0 KB/s, probably because the hotspot is metered. I cancelled it, and no Delivery Optimization job is left.
  - Instead I range-downloaded only the `amd64/` debugger files (24 MB) from the same Microsoft URL, out of the x86 msix inside the bundle. All 69 PE files carry valid Microsoft Authenticode signatures.
  - Symbols come from msdl.microsoft.com, cached in the scratchpad.
- **0x139 at 01:00, the "kernel security check" the user saw on screen.**
  - Bucket `0x139_1d_INVALID_BALANCED_TREE_nt!KiFastFailDispatch`; process svchost.exe; OS 10.0.26100.9974.
  - While freeing a kernel object (an ALPC token attribute), the pool allocator found its red-black tree of free chunks corrupted (`RtlRbRemoveNode` ← `ExFreePoolWithTag`). No third-party driver is on the stack.
- **0xDE at 08-12 19:28, the first crash.**
  - Bucket `0xDE_nt!MiPurgeSubsection`; process System; OS 10.0.26100.8037.
  - The memory manager's own segment-dereference thread found a corrupted cached file page. No third-party driver is on the stack.
  - BIOS at the time: GU603ZW.311 (12/22/2022), so the BIOS has not changed since the first crash.
- **Reading so far.**
  - In both dumps the kernel caught memory that had already been corrupted. The code that crashed found the damage but didn't cause it.
  - That fits bad RAM or a driver writing where it shouldn't. Neither dump says which.
- **Still to analyse: 14 dumps,** listed in `scratchpad\dumps-todo.txt`.
  - They must not run during a gate or a measurement; the first August dump took 248 s because of first-time symbol downloads.
  - Plan: after E3, `analyze.ps1 -DumpList` with 8 in parallel.

### 2026-12-06 02:05: E3 paused for the dump analysis; all 16 bugcheck dumps read; E3 requeued

- **Pause (the user's call: "Pause E3 for them").**
  - At 02:01 the launcher (pid 908) was still waiting for the chroma backfill to go idle (0.3 cores). No order session had started and nothing was on the GPU.
  - I stopped the watcher, then the launcher, and added a "paused by hand" line to `start-e3-20261206.log`.
  - The 14 remaining dumps ran from 02:02 to 02:04 (136 s, 8 in parallel).
  - I requeued the launcher at 02:05 with `-StartAt` 02:06: pid 34176, same log. The watcher is re-armed on pid 34176 until 22:00.
- **The 16 bugchecks, read with cdb `!analyze -v`.** Each row gives the failure bucket, the process, and what the kernel was doing.

  | Date | Code | Bucket | Process | What the kernel was doing |
  |---|---|---|---|---|
  | 08-12 | 0xDE | `MiPurgeSubsection` | System | found a corrupted cached file page |
  | 08-14 | 0xA | `AV_nt!RtlRbRemoveNode` | svchost | pool allocator's free tree was corrupt |
  | 08-16 | 0x139/e | `INVALID_REFERENCE_COUNT` | svchost | security-descriptor reference count was corrupt (`ObDeassignSecurity`) |
  | 08-20 | 0x101 | `CLOCK_WATCHDOG_TIMEOUT_IDLE_THREAD` | System | a CPU stopped answering clock interrupts |
  | 09-01 | 0x133/1 | `0x133_ISR_nt!KeAccumulateTicks` | System | stuck waiting on a spinlock |
  | 10-08 | 0x9F/3 | `0x9F_3_nvlddmkm_IMAGE_pci.sys` | System | the NVIDIA driver didn't finish a power transition; live dumps 0x141 and 0x15F at the same moment |
  | 10-13 | 0x3B | `AV_nt!KeAbPreAcquire` | PresentMonServ | thread wait structure was corrupt |
  | 10-14 | 0x11D | `nt!EtwpValidateBuffer` | sihost | event-tracing buffer was corrupt |
  | 10-23 | 0x3B | `AV_nt!KeAbPreAcquire` | PresentMonServ | identical to 10-13 |
  | 11-04 | 0x50 | `AV_nt!RtlpHpLfhSubsegmentDelayFreeListProcess` | System | pool free list was corrupt |
  | 11-11 | 0x20001/6 | `intelppm!HvRequestIdle` | System | the hypervisor raised an NMI while a CPU was being put to idle |
  | 11-24 | 0xC2/99 | `ExpFreeTablePagedPool` | DAX3API (Dolby) | freeing a corrupted handle table at process exit |
  | 12-01 03:06 | 0x101 | `CLOCK_WATCHDOG_TIMEOUT_IDLE_THREAD` | System | same as 08-20 |
  | 12-01 05:11 | 0x50 | `AV_nvlddmkm!unknown_function` | System | the NVIDIA driver itself touched a bad address |
  | 12-05 23:44 | 0x116 | `0x116_IMAGE_nvlddmkm.sys` | System | GPU hang; the TDR reset failed |
  | 12-06 01:00 | 0x139/1d | `INVALID_BALANCED_TREE` | svchost | pool free tree was corrupt |
- **Three groups.**
  1. **Kernel memory found already corrupted (9 of 16).** No third-party driver is on any of these stacks; the kernel was the victim that found the damage, not the cause. They span the pool allocator, the memory manager, the object manager, event tracing and thread wait blocks.
  2. **A CPU stopped responding (4: 0x101 twice, 0x133, 0x20001).** Two of them hit in the idle loop and one while a CPU was being put to idle.
  3. **NVIDIA driver (3: 0x9F, 0x50, 0x116).**
- **Across Windows builds.** The crashes span 5 builds (26100.8037, 9168, 9457, 9711, 9974), so they have persisted through every OS update since the 08-11 install. The dumps that record a BIOS show GU603ZW.311.
- **Side note.** The two identical 0x3B crashes were both in Intel's PresentMon shared service (`C:\Program Files\Intel\PresentMonSharedService`). It is a user-mode program, so it can't corrupt kernel memory by itself. It is the only repeat with the same process and the same instruction.
- **Reading (an inference).**
  - No single driver is to blame. The pattern is memory corruption that the kernel keeps tripping over, plus CPUs hanging around idle-state transitions.
  - Corruption fits bad or unstable RAM, or a driver that corrupts memory without appearing on the stack. The idle hangs fit firmware or CPU power management.
  - **Next steps, cheapest and most telling first:**
    1. Windows Memory Diagnostic, extended pass, after E3 (needs a reboot).
    2. If the memory is clean, a BIOS update, between datasets; the BIOS dates from 2022.
    3. Driver Verifier, only as a last resort, because it can make the machine fail to boot.

### 2026-12-06 02:10: launcher detached from the session; memory test planned for after E3

- **Launcher stopped again by an app session restart.** Pid 34176 stopped at about 02:07 while it was still waiting for the chroma backfill (0.34 cores). There was no reboot (last boot still 01:08) and no order session had started.
  - I relaunched it at 02:07 through `Win32_Process.Create`, so its parent is WmiPrvSE and not the Claude session. It now survives session restarts and rewinds, but it no longer shows up as a task in the app.
  - New pid **12184**, `-StartAt 02:08`, same log. To stop it by hand: `Stop-Process -Id 12184`.
  - The watcher is a session background task on pid 12184 until 22:00. A session restart still kills the watcher, but no longer the launcher.
  - Keep-awake isn't needed: the AC sleep timeout is already "never".
- **Memory test after E3 (the user's go-ahead: "Yes, after E3").**
  - When the launcher logs `done`, start Windows Memory Diagnostic with `Start-Process mdsched.exe`. That needs UAC, so the user has to be there. Pick "Restart now", or "next time I start" if they'd rather reboot later.
  - At the test screen, F1 switches Test Mix to Extended (slower, catches marginal faults); F10 applies.
  - Back in Windows, `diag\memtest-results.ps1` reads the result from the System log (provider MemoryDiagnostics-Results). No result exists yet: the test has never been run on this install.
  - Not scheduled through BCD now: a crash-reboot during E3 would start the test mid-dataset, and the user asked for after E3.

### 2026-12-06 16:50: E3 complete, 24 of 24 VALID

- **Done.** The launcher (pid 12184) logged `done` at 16:50:09 with "E3 cells VALID after: 24 of 24". Session 2 (`order-session-20261206T033010.log`, 03:30–16:50) started 22 runs and all 22 were VALID. There was no gate refusal after 03:28.
- **Checks at 16:50.**
  - The order-session logs hold 24 distinct VALID lines, which is all 8 cells (2 stacks × 2 models × 2 workloads) for r1–r3, and no INVALID line.
  - `data/raw` holds 27 new, untracked E3 folders: the 24 VALID runs plus 3 gate-refused attempts. The refused ones are `20261205T164356Z-sglang-M1-W1-r1` (22:44), `20261205T172801Z-sglang-M1-W1-r1` (23:28) and `20261205T212838Z-vllm-M1-W2-r1` (03:28). Each holds only `win.json` and `win-gpu-mem.csv`, with no `run.json`, so they count as STOPPED, not INVALID. They stay where they are, because data/raw is never edited.
  - No crash since the 01:08 boot: the System log has no Kernel-Power 41, BugCheck 1001 or EventLog 6008 event after 01:30.
- **E3 overall.** It ran from 22:01 on Dec 5 to 16:50 on Dec 6. Along the way there were two crash-reboots (23:44 and 01:00), three gate refusals (22:44, 23:28 and 03:28) and one pause by hand for the dump analysis.
- **Next.**
  1. Windows Memory Diagnostic. The user's go-ahead stands; it needs the user at the laptop for UAC.
  2. `analysis/run.sh`, which now includes e3.py and plot_e3.py, then a check of the E3 charts by eye.
  3. Commit with approval. The commit covers the E3 data/raw, diag/start-e3.ps1, diag/memtest-results.ps1, the E3 analysis code and outputs, and step0-log.

### 2026-12-06 16:55: analysis/run.sh with E3 (preview; the tree is not clean yet)

- **Run.** `wsl.exe -e bash …/analysis/run.sh` finished with no error. collect.py saw 72 run folders (60 VALID, 4 INVALID, 8 STOPPED) and 0 client-summary mismatches on VALID points. e3.py found 24 of 24 VALID open-loop runs, 144 points.
- **E1 and E2 unchanged.** `git diff` is empty for e1.csv, e1.md, e2.csv, e2-compare.csv, e2.md and the E1/E2 charts. Only points.csv, runs.csv and MANIFEST.json changed, because they now include the E3 runs. The new outputs are e3.csv, e3-compare.csv, e3-max.csv, e3.md and three charts (e3-goodput, e3-ttft-p99, e3-tpot-p99), copied to `analysis\out`.
- **MANIFEST.** It records `repo_head` eddd90f and a dirty tree, because the E3 data/raw folders and the analysis code are uncommitted. The run that counts comes after the commit.
- **What the E3 tables say (e3.md; section 8 rule).**
  - Goodput: no clear difference at 17 of 24 rates; vLLM better at 5, SGLang at 2.
  - Max goodput: vLLM 1.30× on M1 W1 (2.97 vs 2.29 req/s); ≈ on M1 W2, M2 W1 and M2 W2.
  - TTFT p99: vLLM better at 10 rates, SGLang at 4, no clear difference at 10. TPOT p99: no clear difference at 19.
  - M2 W2 misses the 2000 ms TTFT SLO at p99 even at its lowest rate (vLLM 3,140 ms, SGLang 3,635 ms at 0.2 req/s), but goodput there is still 0.19 / 0.18 req/s.
- **Spread follows the SM clock.** vLLM M1 W1 at nominal 4.4 req/s has goodput 1.49 [1.04–3.75]. The 3.75 run (r2) averaged 1442 MHz SM, against 1093 MHz (r1) and 1118 MHz (r3). It is the same throttling at a flat 87 °C as in E1.
- **Charts checked by eye.** Axes, SLO lines, legends and the realised-rate x axis are right. One cosmetic issue: the "SGLang max" labels in M1 W1 and M2 W2 of e3-goodput have no leader line. It can be fixed before the commit if wanted.

### 2026-12-06 17:10: Windows Memory Diagnostic started (the user's go-ahead: "Start it now")

- E3 is finished and no benchmark process is running. I flushed the WSL disk (`wsl -e sync`) so the uncommitted E3 `data/raw` folders are on disk before the reboot.
- Opened `mdsched.exe` through UAC, which the user approved. The user picks "Restart now". At the blue test screen, F1 → Test Mix Extended → F10 is optional: it is slower and catches marginal faults; Standard is the default.
- **After the reboot:** run `pwsh -File diag\memtest-results.ps1` to read the result from the System log (provider MemoryDiagnostics-Results). Then log it here. If errors are found, the RAM is the suspect (mixed Samsung + Micron 8 GB DDR5-4800). If it's clean, the BIOS update is next, between datasets.

### 2026-12-06 18:30: memory test result: no errors (Standard mix)

- **Timeline (System log).**
  - 17:10:07: mdsched.exe initiated the restart (event 1074).
  - 17:10:37: the OS shut down cleanly (event 13).
  - 17:27:44: the OS started again (event 12).
  - 17:38:04: MemoryDiagnostics-Results logged events 1101 and 1201: "tested the computer's memory and detected no errors."
- **Test mix: Standard, by inference.** The test took about 17 minutes, which fits the default Standard mix; Extended takes hours on 16 GB. The event doesn't record the mix.
- **No crash and no unexpected shutdown since 17:00.** The one event 1001 at 17:10:07 is from MemoryDiagnostics-Schedule, not a bugcheck.
- **E3 data intact after the reboot.** There are 27 untracked E3 folders in `data/raw`, of which 24 have a `run.json`, and `git fsck` is clean.
- **What it means.** A clean Standard pass makes grossly bad RAM unlikely. It doesn't rule out marginal faults, which only an Extended pass (or a longer dedicated tester) would catch. The next steps from the 02:05 plan stand:
  - an optional Extended pass on a night with no dataset;
  - the BIOS update (GU603ZW.311 from 2022) between datasets;
  - Driver Verifier as a last resort.

### 2026-12-06 18:45: committing E3 (the user's go-ahead: "Yes, commit")

- `diag/commit-e3.sh` makes three local commits on top of `eddd90f` (no push, no tag) and stops at the first surprise:
  1. **Raw data:** the 27 new E3 folders in `data/raw`, unedited: 24 VALID open-loop runs and 3 gate refusals.
     - It checks that every `run.json` is VALID and open-loop, and that each refused folder holds only its two Windows-side files.
     - The gate attempt cut short by the 23:44 bugcheck (`20261205T180228Z-sglang-M1-W1-r1`) left an **empty folder**. Git can't track an empty folder, and data/raw is never edited, so it stays on disk only.
  2. **Analysis code and tooling:** the E3 analysis code (`e3.py`, `plot_e3.py`, and the load-pattern split in common, collect, e2, plotstyle and run.sh), `diag/start-e3.ps1`, `diag/memtest-results.ps1` and the script itself.
  3. **Outputs:** `analysis/run.sh` re-run on the clean tree, then its outputs and this log. The E3 tables must come out byte-identical to the 16:55 preview, the MANIFEST must show a clean tree, and the E1/E2 outputs must be unchanged.
- The two "SGLang max" labels without a leader line in `e3-goodput.png` are committed as they are; the user chose to commit without fixing them.

### 2026-12-06 18:44: E3 committed (local; no push, no tag)

- `af67d03`, **Add E3 raw data: 24 VALID open-loop runs.** 27 folders, 198 files. The empty folder `20261205T180228Z-sglang-M1-W1-r1` stays on disk, untracked.
- `77e159f`, **E3 analysis: goodput at the SLO over the open-loop sweep, and the E3 run tooling.** 10 files.
- `a50ebbb`, **Add E3 analysis outputs.** 11 files.
  - `run.sh` ran on the clean tree. The MANIFEST shows `77e159f` with no dirty files.
  - The E3 tables came out byte-identical to the 16:55 preview, and the E1/E2 outputs are unchanged.
  - This log is included up to the commit-plan section above.
- `git status` is clean, and there is no remote.

### 2026-12-06 19:05: E0 drafted (CPU only; not run, not committed) (the user's go-ahead: "Yes, draft it")

- **Files, all new; bench/ is untouched.**
  - `e0/prompts.json`: 20 hand-written chat prompts (explanations, instructions, code, arithmetic, summarising, rewriting, creative, comparison, lists). Each asks for more than 32 tokens of answer.
  - `e0/chat_client.py`: sends each prompt alone to `/v1/chat/completions`. It uses bench/client.py's greedy, neutral sampling (imported), `max_tokens` 32, the top-2 logprobs and `enable_thinking: false`, and records the whole response.
  - `e0/run-e0.sh`: for M1 vLLM, M1 SGLang, M2 SGLang and M2 vLLM, in that order:
    - the same GPU-clean preflight as run.sh;
    - the frozen servers.sh command;
    - the client;
    - a stop, and a run.json.
    There's no cooldown gate, because nothing is timed. Output goes to `data/e0/`. `--test` runs M1 only, with 2 prompts, into `data/test/`.
  - `analysis/e0.py`: the checks and the match rule.
    - Answers: 20/20 with HTTP 200 and text.
    - Template applied: the server's `prompt_tokens` equals the model tokenizer's own chat-template length, and M1 shows no `<think>`.
    - Coherence: by eye.
    - Match: the first 32 logprob token strings and the reply text are identical on both stacks.
    - Each mismatch is classed at its first differing token. It's a **near tie** if the two stacks' top 2 are the same tokens swapped and both gaps are ≤ 0.25 nats; otherwise it's marked **investigate**. There is no threshold on the rate.
- **Why token strings:** SGLang's chat endpoint returns no token ids. Both servers decode each id with the model's tokenizer; the byte arrays differ between the stacks for fragmentary tokens, so the comparison doesn't use them.
- **Checked offline:**
  - `bash -n` and `py_compile` pass.
  - On made-up data (scratchpad `e0-selftest.py`, written to /tmp, never under data/), e0.py found the planted template error, the near tie, the clear divergence and the reply one token short.
  - Both tokenizers load and apply their templates on the CPU.
- **Next, with the user:**
  1. The user reviews the prompts and the 0.25-nat near-tie bar.
  2. `run-e0.sh --test`, about 2 server starts' worth of GPU, to check the logprob and usage fields on both stacks.
  3. Commit the prompts, scripts and e0.py before any real E0 data exists.
  4. The real run, about 10 min of GPU.

### 2026-12-06 19:10: E0 --test (M1, both stacks, 2 prompts): plumbing works; near-tie rule fixed

- **Ran** `e0/run-e0.sh --test` at 19:06–19:09 (the user's go-ahead: "OK, run the test").
  - Preflight before each server: 8017 MiB free, display Disabled, no compute apps.
  - Servers ready after 56.7 s (vLLM) and 67.2 s (SGLang). 2 of 2 requests answered on each stack.
  - The output is in `data/test/` (git-ignored). Test results, not findings.
- **The fields e0.py needs are there on both stacks:**
  - `logprobs.content` entries have `token`, `logprob`, `bytes` and 2 `top_logprobs`.
  - `usage.prompt_tokens` equals the local chat-template length (27 and 24) on both stacks.
  - Each reply has 32 tokens and `finish_reason` length. There's no `<think>`, and the reply text equals the joined tokens.
  - The first-token logprobs are close on both stacks, so both report raw log-softmax.
- **Bug found and fixed in the near-tie rule.**
  - On e0-02 the stacks diverged at token 0. vLLM chose "The" at −0.6726, over "A" at −0.9226. SGLang gave both −0.8333 and chose "A", but listed "The" first.
  - The draft took each stack's first listed token as its choice, so it would have called this "investigate".
  - e0.py now uses the token each stack actually generated, its best other alternative, and a 1e-6 tolerance. The "all tokens top-1" count now compares logprobs, so an exact tie counts as greedy.
  - The scratchpad self-test gained an exact tie and a swap with a clear gap, and all cases come out as expected.
- **Logprob resolution (M1).** All 128 chosen-vs-alternative gaps in the test are exact multiples of 0.125 nats, and the smallest non-zero gap is 0.25 on both stacks. M1's logits are bf16, so a gap can only move in steps of 0.125–0.25 nats here. The 0.25-nat near-tie bar is therefore one such step, and the e0-02 tie sits exactly on it. **Raising the bar to 0.5 (two steps) is for the user to decide before the real run.**

### 2026-12-06 19:15: E0 near-tie bar set to 0.5 nats (the user's decision: "Yes, use 0.5"); pre-registration ready

- **Near-tie bar: `TIE_NATS = 0.5` in `analysis/e0.py`.** That's two bf16 logit steps at M1's logit sizes, for the reason in the 19:10 entry. It's set before any real E0 data exists.
- **`analysis/run.sh` changes:**
  - It runs `e0.py` once `data/e0` exists.
  - `data/e0` joins `data/raw` in the check that analysis never changes raw data.
  - Syntax checked with `bash -n`; not yet run end to end, because no E0 data exists.
- **Self-test moved:** `diag/e0-selftest.py` is the scratchpad self-test, now importing e0.py from beside it. With the 0.5 bar it still gives the expected result: M1 15/20 with 2 near ties and 3 investigate, M2 20/20, and the planted template error caught.
- **`diag/commit-e0-prereg.sh` is written, not run.** It makes one local commit on `a50ebbb`.
  - It covers the e0/ files, analysis/e0.py and run.sh, the self-test, the script itself and this log.
  - It stops if anything is unexpected, if `data/e0` already exists, or if e0.py doesn't reproduce the self-test.
  - The repo currently holds only the three e0/ copies the --test run made, and they match the workspace.

### 2026-12-06 19:25: E0 pre-registered (`ee11d85`) and run; the first attempt stopped at a free-memory dip, runner fixed, resumed

- **Pre-registration committed as `ee11d85`** on `a50ebbb`, after the user's "Commit and run". The script's self-test check passed before the commit.
- **Attempt 1, 19:15 (log `runs-win\e0-20261206.log`):**
  - M1 vLLM completed, 20 of 20: `data/e0/20261206T134506Z-vllm-M1-E0`.
  - M1 SGLang's preflight then read 7865 MiB free, under the 7914 floor, right after the vLLM server stopped. It was back to 8017 MiB by 13:47 UTC. The runner stopped, as written.
  - The stop left the empty folder `data/e0/20261206T134612Z-sglang-M1-E0`. It stays: data isn't edited, git doesn't track empty folders, and e0.py lists it as incomplete.
- **Runner fix in `e0/run-e0.sh`.** It isn't committed yet; it goes in with the E0 data.
  - A failed preflight is re-checked every 30 s, up to 7 checks (3 min).
  - A configuration that already has a complete run in `data/e0` is skipped.
  - The run folder is made only after the preflight passes.
  - The floor and the check itself are unchanged; the runner only waits longer. E0 has no gate, as nothing is timed.
- **Attempt 2, 19:17:**
  - M1 vLLM was skipped.
  - M1 SGLang completed, 20 of 20: `20261206T134720Z-sglang-M1-E0`, ready after 106.6 s.
  - M2 SGLang's client exited 0 at 13:52:32 UTC (19:22 IST).
  - M2 vLLM runs last.
  - The replies and the match rate haven't been read yet. Next: preview e0.py outside the repo, read all 80 replies, then propose the commit (see `HANDOFF-2026-12-06.md`).

---

### 2026-12-06 19:27: E0 run complete, 4 of 4 configurations

- The resumed run ended at 13:56:21 UTC (19:26 IST) with "E0 done: 4 configurations", and the task exited 0.
- **Complete runs.** Each run.json has `client_exit` 0, `responses` 20 and `prompt_limit` 0. The time is how long each server took to be ready.

  | Model | Stack | Folder | Ready |
  |---|---|---|---|
  | M1 | vLLM | `20261206T134506Z-vllm-M1-E0` | 50.7 s |
  | M1 | SGLang | `20261206T134720Z-sglang-M1-E0` | 106.6 s |
  | M2 | SGLang | `20261206T134938Z-sglang-M2-E0` | 144.0 s |
  | M2 | vLLM | `20261206T135248Z-vllm-M2-E0` | 180.6 s |

- Free memory was 8017 MiB before and after every run. M2 vLLM passed its first preflight.
- **Repo state:** `ee11d85`, with `e0/run-e0.sh` modified (the runner fix) and `data/e0/` untracked.
- Not analysed yet. Next: preview e0.py outside the repo, read the 80 replies, report, then commit with the user's approval.

---

### 2026-12-06 19:40: E0 analysed: E0 passes; match M1 19 of 20, M2 17 of 20, all 4 mismatches near ties

- **Preview, outside the repo.** `analysis/e0.py` ran with `DERIVED_DIR=/tmp/e0-preview`, reading the repo's `data/e0` and `e0/prompts.json`. It printed "e0: answers+template pass; match M1 19/20, M2 17/20".
  - The repo is untouched: `git status` still shows only ` M e0/run-e0.sh` and `?? data/e0/`.
  - sha256: e0.csv `6f1186e1…`, e0.md `d148a304…`. `diag/commit-e0.sh` pins both.
- **Checks: pass on all 4.**

  | Model | Stack | Answers | Template applied | All tokens top-1 |
  |---|---|---|---|---|
  | M1 | vLLM | 20/20 | 20/20 | 20/20 |
  | M1 | SGLang | 20/20 | 20/20 | 20/20 |
  | M2 | vLLM | 20/20 | 20/20 | 20/20 |
  | M2 | SGLang | 20/20 | 20/20 | 20/20 |

  - Every run ended 19 prompts at 32 tokens (finish `length`). e0-15 stopped at 16 tokens on all 4 (finish `stop`; the 16th token is `<|im_end|>`).
  - **Template.** The server's `prompt_tokens` equals the local chat-template length for all 80 requests.
    - M1: the thinking-off template is 4 tokens longer than the thinking-on one, because of its empty `<think>\n\n</think>\n\n` block. All 40 M1 requests match the thinking-off length.
    - M2: Qwen2.5's template adds its default system message ("You are Qwen, created by Alibaba Cloud. …", 21 tokens), because the request sends none.
    - No `<think>` in any M1 reply, and no reasoning content on either stack.
- **Match rate: M1 19 of 20, M2 17 of 20.** All 4 mismatches are near ties; none is marked investigate.

  | Model | Prompt | First differing token | vLLM chose (gap, nats) | SGLang chose (gap, nats) |
  |---|---|---|---|---|
  | M1 | e0-02 | 0 | "The" (0.25) | "A" (0.0: an exact tie with "The") |
  | M2 | e0-02 | 0 | "Vir" (0.1094) | "The" (0.0312) |
  | M2 | e0-13 | 0 | "Certainly" (0.0938) | "To" (0.0938) |
  | M2 | e0-16 | 7 | "Wh" (0.0: an exact tie with "Br") | "Br" (0.0156) |

  - In each, a stack's choice is the other stack's runner-up. The largest gap is 0.25 nats, half the 0.5 bar.
  - M1 e0-02 repeats the --test values exactly: vLLM "The" −0.6726 over "A" −0.9226; SGLang both −0.8333.
- **Coherence, by eye: all 80 replies read as coherent.** I read all 80, and so did two separate readers, one for content and one for serving artifacts.
  - None has garbled text, a repetition loop, the wrong language, a role marker, a leftover think block or broken characters.
  - The 76 replies cut at 32 tokens stop mid-sentence, by design. Where the stacks differ, both versions read well.
  - Minor points, none incoherent; each is model behaviour, and identical on both stacks where their text matches:
    - e0-15, the formal rewrite. Both models fuse an assent word into the rewritten message: M1 "Sure, could you please send me the report by tomorrow? Thank you."; M2 "Certainly, could you please send me …".
    - e0-02 wording: M1 SGLang calls viruses "microscopic organisms", and M2 vLLM calls both "microorganisms". Loose, but common phrasing.
    - M2 e0-16, the monsoon poems: weak rhymes. vLLM has "Whipping leaves into a tease."; SGLang's "dew" breaks its breeze / seas / glee rhyme.
- **Independent recompute.** A script written from scratch over the raw `responses.jsonl`, not using e0.py, reproduced every row of e0.csv: match, first differing token, class, token counts, finish reasons, prompt tokens and texts. The only difference: e0.csv rounds gaps to 4 decimals (0.109375 is 0.1094).
- **Observations (not checks):**
  - **Exact ties are common on M1.** The top 2 have exactly equal logprobs at 8 of 624 positions on vLLM and 10 on SGLang; on M2, at 2 on vLLM and none on SGLang. Six M1 positions are exact ties on both stacks, and both chose the same token each time. So part of M1's 19 of 20 rests on the two stacks breaking ties the same way.
  - SGLang lists its chosen token second in its M1 ties. e0.py compares logprobs, not list order, so its top-1 count is unaffected.
  - **Logprobs agree closely** on the tokens both stacks share before any divergence: M1 592 tokens, largest difference 0.219 (e0-18, token 21); M2 535 tokens, largest 0.052.
  - **Logprob grid.** In the real data the smallest non-zero gap on M1 is 0.125 on both stacks, not the 0.25 seen in the --test. M2's gaps sit on a 1/64-nat grid (smallest 0.0156). The 0.5 bar stays as pre-registered; a 0.25 bar would give the same classes.
  - vLLM shows one runner-up token as an empty string with no bytes: M1 e0-06, token 30, a partial UTF-8 character that SGLang shows as " �". It is only a runner-up, never chosen, so nothing changes.
- **Provenance.** Each run.json records the sha256 of the E0 files it ran with.
  - M1 vLLM ran with ee11d85's `run-e0.sh` (`d20c8ef2…`). The other 3 ran with the fixed runner (`1e4539fd…`), which is the working copy.
  - `prompts.json`, `chat_client.py`, `bench/servers.sh` and `bench/client.py` are the same in all 4.
  - The fixed runner's comment says "changed 2026-12-06 19:20", but the file was saved at 19:17:10 and the resume began at 19:17:18. The file is committed as it ran, since three run.json files hold its hash, and the commit message gives the right time.
- **Server logs.** No ERROR or Traceback in any of the 4.
  - M1 ran in bf16 on both stacks. M2 ran in fp16 with AWQ Marlin kernels on both.
  - Both servers log the model's generation_config sampling defaults (M2: repetition_penalty 1.05, temperature 0.7, top_k 20, top_p 0.8). Every request sets those fields to neutral values, so the defaults don't apply.
  - **SGLang M2 runs with no memory headroom:** 0.00 GB free after CUDA graph capture, and 9 warnings that a Triton kernel was "device-loaded after serving started (free device mem: 0.00 GiB)". Every SGLang M2 run since Dec 3 (E1–E3) shows the same, and none failed. It's a risk to keep in mind for E4 and E5, not an E0 problem.
- **Deviations.**
  - e0-15 stops at 16 tokens, against prompts.json's "Each asks for more than 32 tokens of answer". Its 16 tokens are compared as they are, and they match on both models. The prompt stays, since it is pre-registered.
  - prompts.json's "with no system message" is true of the request, but M2's template adds its default one.
  - PROTOCOL section 7's validity list is written for timed sweep runs. E0 times nothing and has no cooldown gate or spill check, so its runs are "complete", not VALID.
    - The previous session's pre-run check at 19:15 found no chain.py or campaign.py process, Steam closed and AC power. It was noted in that session, not in this log until now.
    - PROTOCOL has no explicit E0 exemption. Whether to add one in a later version is the user's call.
- **Verdict: E0 passes:** answers, template and coherence hold on all 4. There is no investigate mismatch to look into before E4.
- **Next:** `diag/commit-e0.sh` is written, not run. Its pre-commit checks pass in a dry run, with no `git add` and no commit. It commits only with the user's approval.

### 2026-12-06 19:45: committing E0 (the user's go-ahead: "Yes, commit")

- `diag/commit-e0.sh` makes two local commits on top of `ee11d85` (no push, no tag) and stops at the first surprise:
  1. **Raw data and runner fix:** the 4 complete runs in `data/e0` (16 files), unedited, with the runner fix in `e0/run-e0.sh` and the script itself.
     - Before adding anything it checks that HEAD is `ee11d85`, that the only changes are ` M e0/run-e0.sh` and the new `data/e0`, that each run.json is complete, and that the data/e0 files and the runner match the hashes taken at the 19:30 preview.
     - The empty folder `20261206T134612Z-sglang-M1-E0` stays on disk only; git can't track it.
     - The runner is committed byte-for-byte as it ran. Its comment's "19:20" should read 19:17, and the commit message says so.
  2. **Outputs:** `analysis/run.sh` on the clean tree, then `data/derived/e0.csv`, `e0.md`, `MANIFEST.json` and this log. e0.csv and e0.md must be byte-identical to the 19:30 preview, the MANIFEST must show a clean tree at HEAD, and every E1, E2 and E3 output and chart must be unchanged.
- This log is included up to this entry.

### 2026-12-06 19:47: E0 committed (local; no push, no tag)

- `835344b`, **Add E0 raw data: 4 complete runs, and the runner's resume fix.** 18 files: the 16 data/e0 files, `e0/run-e0.sh` and `diag/commit-e0.sh`. The empty folder `20261206T134612Z-sglang-M1-E0` stays on disk, untracked.
- `7e4ce04`, **Add E0 analysis outputs.** 4 files: `data/derived/e0.csv`, `e0.md`, `MANIFEST.json` and `docs/step0-log.md`.
  - `run.sh` ran on the clean tree. The MANIFEST shows `835344b` with no dirty files and lists e0.csv and e0.md.
  - e0.csv and e0.md are byte-identical to the 19:30 preview (`6f1186e1…`, `d148a304…`). The E1, E2 and E3 outputs and charts are unchanged since `a50ebbb`.
  - This log is included up to the 19:45 entry.
- After the commits: `git status` is clean, there is no remote and no tag, the commit messages have no trailer lines, and `git fsck` is clean.
- **Next:** E4–E7 (PROTOCOL section 6), each with a pre-registered order file before any data. The BIOS update goes between datasets, if the user wants it.

### 2026-12-06 23:50: E4+E5 drafted as PROTOCOL v1.3 (workspace only; nothing run on the GPU, nothing committed)

- The user's go-ahead: "Yes, draft E4+E5". The draft is in the workspace only. The repo is untouched (`git status` clean at 7e4ce04). The originals are backed up in the session scratchpad (`pre-v13/`).
- **PROTOCOL.md v1.3** (section 13, plus the status line, section 6's E0/E4/E5 rows, the data layout and the section 12 outline):
  - the knob table and its reasons;
  - `kv-half` replaces v1's memory fraction 0.80/0.90, because with the KV size fixed a fraction changes only one stack's KV size;
  - the FP8 note: vLLM's FLASH_ATTN can't use an FP8 KV cache on sm_86, so vLLM's `fp8-kv` runs on FlashInfer and is also read against `attn-flashinfer`;
  - the E4 and E5 designs;
  - the analysis rules: an in-session default baseline, fixed extra comparisons, the knob-evidence rule, the failure rule, and keeping knob runs out of E1–E3;
  - the plumbing-test rule;
  - E0 recorded as exempt from section 7's validity conditions;
  - the harness changes.
- **Harness:**
  - `bench/servers.sh`: `server_cmd <stack> <model> <port> [knob]` sets `SERVER_KV_TOKENS`. The knobs are `default`, `kv-half`, `maxseqs-15`, `chunk-1024`, `chunk-4096`, `graphs-8` (vLLM), `graphs-64` (SGLang), `attn-flashinfer` (vLLM), `fp8-kv` and `prefix-off`.
  - `bench/run.sh`: new env vars `EXPERIMENT` and `KNOB`, both or neither. `run.json` gains `experiment`, `knob`, and the knob's `kv_tokens`.
  - `run.ps1`: `-Experiment E4|E5 -Knob <id>`. The run id becomes `<ts>-<stack>-<model>-<wl>-<exp>-<knob>-r<rep>`.
  - `run-order.ps1` and `bench/valid_cells.py`: an optional sixth field `<exp>:<knob>`, which is part of the resume key.
  - `analysis/e1.py`, `e2.py`, `e3.py`: skip knob runs.
- **Order:** `bench/make_order_e4e5.py` writes `runs/order-e4e5.txt` (sha256 `b76bfc50…`).
  - 57 runs: E4 is M2 W1 with 15 cells × 3 repeats; E5 is M2 W4, default and prefix-off on both stacks, × 3.
  - Repeat-major. r2 reverses the stacks, the cell order and the sweep.
  - Estimated 14.7–18.3 h of wall time from E2's M2 medians: server-on 12.8 (vLLM) and 12.9 (SGLang) min for W1, 29.9 and 32.0 min for W2. W4 is bracketed by those, with 0.4 min overhead and a 2.2 min gap per run.
- **Plumbing tests, written but not run:**
  - `diag/test-e4e5.ps1`: 17 `-Test` runs, M2 at c=64 with 128 requests, one per knob and stack, plus W4 default and prefix-off on both stacks.
  - `diag/check-e4e5-test.py`: checks the knob evidence in server.log, the KV tokens logged against `kv_tokens`, and validity, and shows the memory margins.
  - Rough duration 1.5–2 h, from E2's M2 c=64 point times (W1 144–190 s and W2 513–588 s for 256 requests) and M2 start times (median 59 s for vLLM, 53 s for SGLang).
- **Offline checks (CPU only), all passed:**
  - `bash -n` passes on run.sh and servers.sh. The PowerShell parser accepts run.ps1, run-order.ps1 and test-e4e5.ps1.
  - With no knob or `default`, the server command is identical to HEAD's servers.sh for all 4 stack × model pairs. `SERVER_EXTRA` is still appended.
  - Each knob's command differs from the default only by its own flags. Its KV size is 7,936, or 3,968 for `kv-half`.
  - The generator reproduces the order file. All 57 lines name a knob defined for their stack: 19 cells × 3, with r2's blocks reversed.
  - With the knob guards, the E1, E2 and E3 outputs are byte-identical to the committed ones.
  - With three fake knob runs added (VALID copies of an E2 W1, an E1 W3 and an E3 run), e1, e2 and e3 still give the committed outputs. Without the guard (HEAD's e2.py), e2 picks the fake up (25 runs), so the test catches a missing guard.
  - `valid_cells.py` prints 6 fields, with tag `-` on all real data and `E4:kv-half` etc. on the fakes. `collect.py` parses the new run ids.
  - `run.ps1`'s argument rules (tested on a copy cut before the harness sync): run ids as above; exit 2 for experiment-only, knob-only, knob + ServerExtra, a bad knob id, or `-r<digit>` in a knob. `E9` is refused.
  - `run-order.ps1 -DryRun`: order-e4e5 gives 57 runs. order-e1e2 (36) and order-e3 (24) are all "already VALID", so the old 5-field orders still resume.
  - The fakes lived in /tmp and were removed.
- **For the user to decide before the plumbing tests and the pre-registration commit:**
  - `kv-half` in place of the memory fraction;
  - the values `maxseqs-15` and `chunk-1024`/`4096`;
  - FP8 at the same N tokens (with `kv-half` as the same-bytes comparison), and e4m3;
  - re-running the defaults inside E4;
  - running the 17 plumbing tests;
  - what to do with a knob that can't start in its test;
  - the BIOS update's timing.
- **Risk to watch in the tests:** SGLang M2 has 0.00 GB free after graph capture. `graphs-64` (more decode graphs) and `chunk-4096` (larger prefill) need more memory there and may fail to start or spill.

### 2026-12-06 23:55: v1.3 choices approved; E4/E5 plumbing tests launched

- The user's answer: "Approve, run tests". That approves the draft's choices as recommended:
  - `kv-half` instead of the memory fraction;
  - the values `maxseqs-15` and chunk 1024/4096;
  - FP8 at the same N tokens, e4m3;
  - the in-session defaults;
  - running the 17 plumbing tests;
  - a knob that can't start stays in the order, so the failure is on record in data/raw.
- The BIOS update timing is still open.
- Before the launch:
  - `diag/test-e4e5.ps1` now runs the checker with the vLLM venv's python (`bench/points.py` needs numpy).
  - `diag/check-e4e5-test.py` was exercised on fakes in /tmp: copies of a VALID E2 M2 W1 run on each stack, labelled `E4:default` and `E4:kv-half`. The two defaults pass. Both mislabelled `kv-half` runs are caught: logged KV 7,936 instead of 3,968, and the setting missing from the resolved arguments.
- Pre-flight at 23:50: no campaign process, on AC, Steam closed, no compute app on the GPU, display off. The GPU is at P0 and 59 °C idle, so the rest step waits for 47 °C or below.
- The tests run detached. `run.ps1` calls `sync.sh`, so the drafted bench and win files are mirrored into the repo working tree. That is expected: they are what the pre-registration commit will hold. The test runs go to `data/test/`.

### 2026-12-07 00:09–12:20: the plumbing tests haven't run; a crash, then driver, Windows and WSL changes found and recorded

- **00:09:** the test launcher was relaunched with `-RestMaxS 14400` (the launcher's new rest-time parameter). From 23:54 to 00:08 the idle GPU stayed at 52–60 °C in P0, with the CPU at 0.85 cores. At 45 minutes per attempt, the first cell would have been skipped at about 02:11. The first launcher was stopped while it was still resting, before any run.
- **About 00:32: bugcheck 0x50** (PAGE_FAULT_IN_NONPAGED_AREA). WER names `nvlddmkm.sys` as possibly related; the dump is `C:\WINDOWS\Minidump\120726-19500-01.dmp`. The launcher was only reading the temperature every 30 s, at 58–61 °C. Its last log line is 00:32:13, and no test had started (`data/test` has none). This is the same pattern as the earlier crashes (0x116, 0x139 and others since 2026-08-12).
- **01:06–01:09:** NVIDIA's installer, not Windows Update, replaced driver 592.00 with **621.47** (driver date 2026-11-28, CUDA cap 13.5). The user restarted at 01:16, and the machine booted again at 09:52. 592.00 is no longer in the driver store.
- **12:08, the user's question:** roll back or keep 621.47. **The user's answer: "Keep 621.47, record it".**
- **Checked on 621.47:**
  - torch 2.14.0 and 2.14.1 (cu130) see the GPU in both venvs, and a matmul runs.
  - `cudaMemGetInfo` shows 7,097 MiB free, the same as at step 0. `nvidia-smi` shows 8,017 MiB free (step 0: 8,014), so the floor holds.
  - The telemetry columns are unchanged. The temperature now prints with two decimals ("50.00"), which points.py, e1.py, the gate's awk and PowerShell's `[int]` all handle.
- **Also found, by comparing the new snapshot (`env/env-20261207-driver-621.47.json`) with `env/env.json`:**
  - **Windows 26200 → 26300 (26H2).** Windows Update installed it on 2026-12-04 at 16:08, and the first boot on 26300 was 2026-12-05 at 04:15 (event 6009). So E1+E2 ran on 26200; E3, E0 and later runs on 26300.
  - **`.wslconfig`:**
    - `memory=9GB`, `swap=8GB` from 2026-12-05 23:51 (the .bak file's time). That covers E3 after the 01:08 boot on 2026-12-06, and E0.
    - `memory=6GB`, `swap=8GB`, `autoMemoryReclaim=dropcache` from 2026-12-07 00:07, the user's lag fix. WSL now sees 5,922 MiB of RAM and 8,192 MiB of swap; step 0 saw 7,784 and 2,048.
- **Recorded:**
  - PROTOCOL v1.3 section 13 gets an "Environment changes found on 2026-12-07" part, and the section 1 rows for driver, OS and WSL resources are updated.
  - `bench/run.sh`: `DRIVER=621.47`, with exit 3 on any other driver. The preflight records `driver_version`, host RAM and swap used, and `post` records swap used. Tested on the live GPU without a run: 621.47 passes, and a "592.00" setting refuses.
  - `run.ps1`: `win.json` gains `windows_build` and `wslconfig`, tested standalone.
  - `diag/check-e4e5-test.py` prints the environment and requires 621.47. `diag/test-e4e5.ps1` gains `-RestMaxS`.

### 2026-12-07 12:14–13:03: tests relaunched; vLLM can't start kv-half; the user chose 4,224 tokens (kv-4224)

- **12:14:** batch 1 relaunched (pid 33808, `-RestMaxS 86400`; log `runs-win/test-e4e5-20261207T121435.log`). The chroma backfill went idle, and the rest reached 47.06 °C at 12:50.
- **vLLM `kv-half` (12:50, `20261207T072053Z-vllm-M2-W1-E4-kv-half-r1`):**
  - The preflight passed: driver 621.47, 8,017 MiB free, host RAM 5,922 MiB, 2 MiB of swap in use. The gate passed at 50.0 °C after 17 s.
  - The engine then refused to start: "To serve at least one request with the model's max seq len (4096), (0.22 GiB KV cache is needed, which is larger than the available KV cache memory (0.21 GiB). Based on the available memory, the estimated maximum model length is 3904."
  - So vLLM needs KV for one full 4,096-token request plus about 64 tokens, about 4,160 in all. That is above `kv-half`'s 3,968.
  - INVALID (conditions 4, 5 and 7; nothing served).
- **SGLang `kv-half` (12:54):** exit 0, VALID. SGLang serves with 3,968 tokens, less than one full-context request. Dedicated Usage peaked at 7,461 MiB at startup and 7,247 MiB measured; Shared stayed at 149 MiB. So the limit is vLLM's alone.
- **The user's choice: "Use 4,224 tokens"** (over keeping 3,968 and reporting vLLM as "doesn't start"). 4,224 is the next multiple of 64 above about 4,160, with a 64-token margin; W1 then holds 8 full requests, against 15 at N.
  - The knob is renamed `kv-4224` in servers.sh, make_order_e4e5.py, check-e4e5-test.py (which keeps the `kv-half` patterns for the test run above), test-e4e5.ps1, and the run.ps1 and run-order.ps1 comments.
  - PROTOCOL v1.3: the knob table row, a "Why 4,224 tokens" item quoting the error, the cells, the KV-limited rule (`kv-4224` from c = 16, as at N), the knob-evidence size, and the fp8-kv comparison (now 6 % apart in bytes, not equal).
  - `runs/order-e4e5.txt` was regenerated: sha256 `116d765c…`, 6 `kv-4224` lines.
- **Offline checks re-run (steps 1–4 at 12:59, while the next test was still resting):** `bash -n`; the default commands are identical to HEAD's on all 4 pairs; the `kv-4224` commands are vLLM `--kv-cache-memory-bytes 242221056` and SGLang `--max-total-tokens 4224`; the generator matches the file; all 57 lines are defined.
  - My output filter stopped the script after step 4, so steps 5–6 (the analysis guards, which don't depend on knob names) weren't repeated. They passed on 2026-12-06. The /tmp files were removed.
- **13:02:** `chain-kv4224.ps1` (in the session scratchpad; pid 29920; log `runs-win/test-e4e5-kv4224-20261207T130244.log`) waits for batch 1 to end, then runs `test-e4e5.ps1 -Only` for vLLM and SGLang `kv-4224`.

### 2026-12-07 13:57–15:57: batch 1 done, 12 of 17 pass; 4 knobs spill (condition 7); kv-4224 re-test relaunched

- **Batch 1 ended at 15:53** (`runs-win/test-e4e5-20261207T121435.log`). vLLM `maxseqs-15` first missed the cooldown gate (56.9 °C, exit 4) and passed on its second attempt. Every other cell ran once. These are `-Test` runs, so no timing from them is a result.
- **Pass every check (12):**
  - SGLang `kv-half` (3,968 tokens; kept as a record);
  - `maxseqs-15` and `chunk-1024` on both stacks;
  - vLLM `chunk-4096` and `graphs-8`;
  - SGLang `fp8-kv` (KV dtype `torch.float8_e4m3fn`, 7,936 tokens);
  - E5 W4 `default` and `prefix-off` on both stacks.

  Each logged its setting and the KV tokens asked for. All 128 requests were exact, with no errors.
  - Prefix caching in W4 (`-Test`, plumbing only): vLLM `default` logged a prefix cache hit rate of up to 88.3 %, and `prefix-off` logged none. SGLang `default` had cached tokens in 17 of 20 prefill batches, and `prefix-off` in 0 of 100.
  - Swap in use stayed at or below 138 of 8,192 MiB (WSL at 6 GB).
- **vLLM `kv-half`:** didn't start (entry above).
- **INVALID on condition 7 (spill), 4 cells.** The values come from validate.py's spill record: the Dedicated Usage peak in the measured window (limit 7,800 MiB), and Shared Usage at warm-up end (bar 160 MiB).
  - vLLM `attn-flashinfer`: 7,998 MiB measured; Shared 560 MiB.
  - vLLM `fp8-kv` (also FlashInfer): 7,954 MiB; Shared 388 MiB.
  - SGLang `chunk-4096`: 7,568 MiB, but Dedicated hit 8,014 MiB at startup, and 422 MiB stayed in Shared.
  - SGLang `graphs-64`: 7,568 MiB. Dedicated peaked at 7,653 MiB at startup and never filled, but Shared stayed at 212 MiB (default: 147–148). It captured decode graphs for 12 batch sizes, 1–64.
  - For comparison: vLLM `default` (E2, and the E5 W4 test) measured 7,349–7,351 MiB with Shared 83–84. SGLang `default` measured 7,415–7,467 MiB with Shared 147–148.
  - So in the measured window, FlashInfer on vLLM uses about 600 MiB more than FLASH_ATTN. That is more than the whole KV cache at N (455,081,984 B, 434 MiB). No KV size vLLM accepts would bring it under the limit, and FP8's halved KV still spills.
  - Reported to the user before the commit (PROTOCOL v1.3, plumbing-test rule). Under the approved failure rule, these cells stay in the order with 3 repeats × 2 attempts.
- **Plumbing fix:** vLLM 0.34.0 logs an explicitly chosen backend as `Using AttentionBackendEnum.FLASHINFER backend.`, not `Using FLASHINFER attention backend`.
  - Fixed in `diag/check-e4e5-test.py`: the evidence patterns and the backend list. vLLM `fp8-kv` also gets FlashInfer's `kv_cache_dtype=torch.float8_e4m3fn` line.
  - Fixed in PROTOCOL v1.3's knob-evidence item.
- **The kv-4224 chain didn't start the re-tests (15:53:07).**
  - Cause: `& pwsh -File test-e4e5.ps1 -Only 'a', 'b'` passed the second cell positionally to `-StartAt`, and `[datetime]::Parse` threw before the script logged anything.
  - Replaced by `run-kv4224.ps1` (scratchpad), which calls the script in-process.
  - Launched at 15:56:56, pid 35408, log `runs-win/test-e4e5-kv4224-20261207T155656.log`. The first `Win32_Process.Create`, with a bare `pwsh`, returned 9 (path not found), so the relaunch uses pwsh's full path.

### 2026-12-07 15:57–16:05: kv-4224 VALID on both stacks; checker re-run over all 19 tests

- **vLLM `kv-4224`** (`20261207T102710Z-vllm-M2-W1-E4-kv-4224-r1`): VALID. The gate passed at 46.6 °C. The server started in 49.6 s with `--kv-cache-memory-bytes 242221056` and logged `GPU KV cache size: 4,224 tokens`. Dedicated Usage peaked at 8,015 MiB at startup (the usual AWQ repack) and 7,149 MiB measured; Shared was 84 MiB.
- **SGLang `kv-4224`** (`20261207T103156Z-sglang-M2-W1-E4-kv-4224-r1`): VALID. The chroma backfill was busy for about 2 minutes first, and the gate passed at 49.0 °C. The server started in 52.8 s with `--max-total-tokens 4224` and logged `#tokens: 4224` (float16). Dedicated Usage peaked at 7,499 MiB at startup and 7,249 MiB measured; Shared was 148 MiB.
- Both served all 128 requests exactly, with no errors. The launcher's own check passed (2/2).
- **The fixed checker, run over all 19 test runs since `20261207T064435Z`:** 14/19 pass every check.
  - vLLM `attn-flashinfer` and `fp8-kv` now show the FlashInfer evidence. Their only problem left is condition 7.
  - The 5 failures are vLLM `kv-half` (no start; superseded by `kv-4224`) and the 4 spills from the entry above.
  - Of the 17 cells as they stand now, 13 pass and 4 spill: vLLM `attn-flashinfer` and `fp8-kv`, SGLang `chunk-4096` and `graphs-64`.
- **Waiting on the user:** what the order does with those 4 cells. The options are 3 repeats as approved, one formal repeat each, or dropping them. After that comes the pre-registration commit.

### 2026-12-07 17:20–17:45: the user chose one formal repeat for the 4 spilling cells; order regenerated (49 runs); pre-registration commit script drafted

- **The user's choice: "One formal run each"** over keeping 3 repeats (as the approved rule had it) or dropping the cells. So vLLM `attn-flashinfer`, vLLM `fp8-kv`, SGLang `chunk-4096` and SGLang `graphs-64` run in r1 only, at their places, with `run-order.ps1`'s usual re-run of an INVALID run.
  - If a pair's r1 run is VALID after all, its r2 and r3 run after the main order. `bench/make_order_e4e5.py --contingent` prints them, for pairs with a VALID r1 run in data/raw only.
  - Like `kv-4224`, this is the user's decision, not the test's. It changes repeats only, not a knob's value.
- **`bench/make_order_e4e5.py`:** `ONE_REPEAT` and `--contingent`. The header now gives the estimate for 49 runs: 12.6–16.2 h, +1.0 h if the four r1 runs need their re-run, and +2.1 h for up to 8 contingent runs.
  - `runs/order-e4e5.txt` was regenerated (sha256 `edbcd165…`, 49 lines). It equals the old file minus exactly the 8 r2/r3 lines of the four pairs, with order kept.
  - The r2 E4 block is r1's reversed without the pairs, and r3's is r1's without them.
- **`--contingent` checked offline** on a fake HOME whose data/raw had copies of the real run.json/win.json plus two fake VALID r1 runs (vLLM `attn-flashinfer`, SGLang `graphs-64`). It printed exactly those two pairs' r2 and r3 lines, and the main lines were unchanged. On the real data it prints "none, so no runs".
- **PROTOCOL v1.3:**
  - the section 6 E4 row;
  - E4's run counts (15 in r1, 11 in each of r2 and r3, 37 in all);
  - a new item, "Four cells get one formal repeat", with the four pairs' memory numbers and the rule;
  - the order item (49 runs, with the first draft's 57 noted);
  - a further-comparisons rule: a comparison that uses a one-repeat pair needs 3 VALID repeats;
  - the failure rule for one-repeat pairs (r1 decides);
  - the plumbing-test results;
  - the new-files list and the v1.3 heading.
- **Offline checks (`v13check.sh`, all 6 steps), 17:39:**
  - `bash -n`;
  - the default commands are identical to HEAD's on all 4 pairs;
  - every knob's flags;
  - the generator reproduces the file, all 49 lines are defined, and the sweeps are right;
  - E1/E2/E3 outputs are byte-identical with the guards, including with fake knob runs present.

  All pass. ("r2's E4 block is r1's reversed" now reads False, as expected; the check above with the pairs removed is True.) `run-order.ps1 -DryRun` gives 49 runs, 0 already VALID, 0 malformed.
- **Pre-registration commit script `diag/commit-e4e5-prereg.sh`:** one commit on HEAD 7e4ce04, plus the tag `protocol-v1.3`. It holds PROTOCOL, the README status line, the harness, the generator and order, the analysis guards, the test tooling, the env snapshot, this log and the script itself.
  - Before staging, it checks that the default commands equal v1.2's, that the generator reproduces the order from the committed data/raw, that `--contingent` lists nothing, and that the E1–E3 outputs are unchanged. It stops on any unexpected repo state or any knob run in data/raw.
  - Tested end to end at 17:43 on a throwaway local clone (`/tmp/cdr-home`, dummy identity, removed afterwards): all checks passed, the commit and tag were made, and the tree was clean after. The real repo was untouched (still 7e4ce04 with the 6 expected changes).
  - **Not run on the real repo: waiting for the user's go-ahead.**

### 2026-12-07 17:50: PROTOCOL v1.3 committed and tagged (user: "Yes, commit")

- `diag/commit-e4e5-prereg.sh` ran on the real repo with the global git identity. Every check passed: the default commands equal v1.2's on all 4 pairs; the generator reproduces `runs/order-e4e5.txt` (49 lines, sha256 `edbcd165…`) from the committed data/raw; `--contingent` lists nothing; and the E1–E3 outputs are unchanged.
- **Commit `dea919e`** "PROTOCOL v1.3: pre-register E4 (server knobs) and E5 (prefix caching)", 17 files, on 7e4ce04. **Tag `protocol-v1.3`** points at it. Local only: there is no remote, nothing was pushed, and there are no attribution lines.
- Checked afterwards: the tree is clean; PROTOCOL, the order, the generator, the checker, the commit script and the log equal the workspace copies; data/raw is unchanged, with no knob runs.
- Next: the 49 E4/E5 runs (`run-order.ps1 -Order runs\order-e4e5.txt`), when the user says so.

### 2026-12-07 19:00: #7 write-up drafted (E0–E3); nothing committed or published

- User: "Schedule the runs for later and instead let's work on something that doesn't require my gpu and laptop under minimal use please". Answers: the 49 E4/E5 runs are "Not scheduled yet"; the work is the "#7 write-up draft". No GPU use since.
- New in the workspace, not in the repo:
  - `writeup/README-draft.md`, the worklog README, following PROTOCOL section 12;
  - `writeup/post-draft.md`, the blog post;
  - `writeup/notes.md`: where every number comes from, the corrections, and a pre-publish checklist;
  - `writeup/checks/`: 4 read-only check scripts.
- Number check: every number in both drafts is either a whole token in `e0.md`–`e3.md` or PROTOCOL, or derived and recomputed by script from the committed tables. Every comparison claim was checked against all non-tie Δ cells in `e2.md` and `e3.md`. Seven corrections:
  - v1 ceiling 98.9–102.6 % (was rounded to 99–103);
  - SM clock drop 23–38 % (was 24–38);
  - M1's SM clock drop 23–24 % (was "about 24");
  - M1 RAG goodput 1.103× (was 1.10×);
  - vLLM's M1 chat goodput past 2.5 req/s qualified (it falls at 4.4);
  - vLLM's other two E2 goodput wins added;
  - vLLM's 1.12× at 1.4 req/s on 7B chat added.
- Privacy finding for publishing, the user's decision (counts only; nothing changed):
  - the user's personal email is on every commit;
  - the username is in 209 tracked files, including all 128 in `data/raw` (never edited);
  - the computer name is in 3 files.
- Repo untouched: `dea919e`, clean.

### 2026-12-07 19:22–20:12: no-GPU work (E4/E5 analysis code, MI300X plan, E6 draft, teardown offer and prospect list); nothing committed

- User: "Let's go in the order of 1,2,3,4". No GPU use, no downloads, no commits.
- Repo still `dea919e`, clean.
- **E4/E5 analysis code**, written before the data:
  - **Files** (in the workspace `analysis/`, which `run.sh` mirrors into the repo only when run there):
    - new: `e4.py`, `e5.py`, `plot_e4.py`, `plot_e5.py`;
    - `collect.py` gains the `experiment` and `knob` columns v1.3 calls for, and marks KV-limited points at each run's
      own KV size;
    - also edited: `common.py`, `knobs.py`, `run.sh`.
  - Stricter than v1.3, which only asks for the scripts "once the data exists".
  - Smoke-tested on the plumbing-test runs, with outputs going to a scratch folder. No test numbers quoted.
- **Found:** `weights.py` ignores `DERIVED_DIR` and writes `model-bytes.json` straight into the repo's `data/derived/`.
  - The smoke test rewrote it at 19:34 with identical bytes: `git status` is clean, and only the mtime changed.
  - Fix before E4's analysis.
- **MI300X part 2 plan:** `mi300x/PLAN.md`.
  - Credit facts were checked today, with sources.
  - The design pre-registers as v1.5.
  - The budget is planned to 38 h at $2.59/h.
  - Waiting on the user: requesting the credit, the larger model, and the concurrency range.
- **E6 draft:** `e6/PROTOCOL-v1.4-draft.md`, `e6/extract.py`, `e6/e6.py`, `e6/test_e6.py`.
  - Tested on synthetic traces: 90 ok, 0 FAIL.
  - Waiting on the user: the 222 MB nsys CLI download, 8 runs or 24, trace storage outside git, and version numbering.
- **GPU bet:**
  - `gpu-bet/teardown-offer.md`: one page built from the report's offer terms. The name, contact and proof links are
    placeholders.
  - `gpu-bet/prospects.md`:
    - 58 companies: (a) 24, (b) 14, (c) 12, (d) 8;
    - fit: 11 High, 31 Medium, 16 Low;
    - each has a public evidence link from today;
    - nobody contacted; roughly 110–120 Firecrawl credits used.
- **Still waiting on the user:**
  - the E4/E5 launch time;
  - the write-up's privacy decisions;
  - the decisions above.

### 2026-12-07 20:16: `weights.py` now honours `DERIVED_DIR` (user: "Yes, fix it")

- **Change** (workspace `analysis/weights.py` only):
  - the default output is `common.DERIVED / "model-bytes.json"`, the same definition every other script uses, in place
    of a hard-coded `~/serving-worklog/data/derived/model-bytes.json`;
  - a path given as the first argument still takes precedence;
  - the docstring says so.
- **No effect on `run.sh`:** it never sets `DERIVED_DIR`, and with it unset the path resolves to the same repo file.
- **Checked in WSL:**
  - with `DERIVED_DIR` set to a temp folder, the file was written there, byte-identical to the committed one (1,029
    bytes);
  - the repo copy's mtime didn't change;
  - the explicit-argument path works;
  - the repo is still `dea919e`, clean.
- Not committed: it goes into the repo with the E4/E5 analysis code, on the user's OK.

### 2026-12-07 20:26–20:51: MI300X harness ported to native Linux; CPU test 66/66 (user: "Yes, start the port")
- **Where:** `mi300x/harness/`, workspace only.
  - Nothing committed, `bench/` untouched, the repo is still `dea919e` and clean.
  - Files:
    - `run-linux.sh` (one run) and `servers-mi300x.sh`;
    - `validate_linux.py` and `run_order.py` (resume, one re-run, credit meter, `--stop-after-uptime-h`);
    - `amd_telemetry.py`, and `pins.json` + `pins.py` (a run refuses while any pin is TBD);
    - `bootstrap.sh` (the VM's first hour) and `bandwidth.py`;
    - `watchdog.sh`, `sync-to-vm.sh`, `pull-from-vm.sh`;
    - `README.md` and `test/`.
- **Design:**
  - `amd-smi` at 1 Hz, kept raw (`telemetry-amd.jsonl`) and also written in nvidia-smi's CSV layout (`telemetry.csv`),
    so `points.py` and `collect.py` run unchanged.
  - Throttle mapping: any thermal violation → 0x40 and PROCHOT → 0x08 (both counted); PPT → 0x04 (recorded only, as on
    the laptop).
  - Servers run in Docker, pinned by digest and bound to 127.0.0.1.
  - Validity:
    - condition 7 becomes VRAM used < total − 1 GiB while measuring;
    - out-of-memory and preemption log lines are reported, not decided on.
  - The watchdog only logs by default: a powered-off VM may still bill.
- **CPU test** (`test/run-cpu-test.sh`): a fake `amd-smi`, a fake `docker` and a stand-in server; the laptop's CPU only,
  no GPU.
  - Result: **66 ok, 0 FAIL**, 20:43–20:50 IST.
  - Output in `~/mi300x-cputest/20261207T151329Z` (3 MB). Every number there is a test value.
  - Covered:
    - both `amd-smi` layouts, and a broken one refused;
    - the throttle mapping and `pins.py`;
    - `bootstrap.sh`, with CPU bandwidth and the KV probe;
    - a 4-line order on both stacks: closed loop, open loop and the E5 knob. One run was made to fail; it was re-run
      once and passed, and the resume started nothing;
    - `points.py`, which matches the client's summary on every point;
    - thermal and PPT bits, where `throttle_share` is 1.0 and the run stays VALID;
    - the refusals: TBD pins (exit 2), wrong ROCm, a foreign process and a running container (exit 3), the gate timing
      out (exit 4);
    - VRAM headroom: INVALID on condition 7 only;
    - `collect.py` on the test data;
    - the watchdog in log mode.
  - Afterwards the repo was still clean and `~/models` untouched.
- **Not tested:**
  - the sync and pull scripts (they need a VM);
  - real image pulls, model downloads and the client venv;
  - the real `amd-smi` JSON. `bootstrap.sh` checks it first and stops if a field is missing.
- **Analysis changes needed before part 2 (listed in the README, not done):**
  - `common.py`: the M3 constants and the raw path;
  - `collect.py`: `kv_limited` from each run's own `kv_tokens`;
  - `e1.py`: the bandwidth ceiling from step 0.
- `mi300x/PLAN.md` now points at the harness. Item 4 (v1.5 and the order) waits on the user's decisions.

### 2026-12-07 20:55–21:27: MI300X decisions recorded; M3 hybrid KV rule drafted and wired; CPU test 87/87
- **Decisions (user, "Yes, decide now"):**
  - M3 = **Qwen/Qwen3.8-27B, BF16** ("Qwen3.8-27B (Recommended)").
  - Concurrency = **c = 1…64 as part 1, plus a c = 128, 256 run per E2 cell with `--num-requests 1024`** ("1–64 + a
    high-c run (Recommended)").
    - Order lines say it as `128,256/n1024`.
    - The resume key's pattern is `c-n1024`, so the two runs of a cell resume separately.
    - `client.py` is unchanged.
  - Recorded in `mi300x/PLAN.md`, `harness/pins.json`, `harness/run_order.py` and the CPU test.
  - The CPU test re-run after these changes: 67 ok, 0 FAIL.
- **Hybrid KV rule (user: "draft the hybrid KV rule next"),** in `mi300x/hybrid-kv-rule.md`:
  - **Why a new rule.** Read from the laptop's vLLM 0.34.0 and SGLang 1.0.0 source:
    - vLLM keeps M3's tokens and per-sequence states in one shared page pool, sized by `--kv-cache-memory-bytes`.
    - SGLang keeps two fixed pools: tokens and state slots. Its unified pool is opt-in (`--enable-unified-memory`).
      By default the state pool gets 0.9 / 1.9 of the memory, and with the radix cache on a running request holds 3
      state slots, so at most S // 3 requests run at once.
    - So "the same N tokens" can't be set on vLLM.
  - **The rule:** equal pool bytes.
    - B = 90 % of the smaller default pool, from the step-0 probe. vLLM gets `--kv-cache-memory-bytes B`.
    - SGLang gets `--max-total-tokens N --max-mamba-cache-size S`, in its own default split.
    - The runtime difference between the two designs is measured, not equalized. Cells where c is above a stack's
      logged running cap are flagged slot-limited.
  - **Correction:** M3's state per sequence is **153,944,064 B (≈ 154 MB)**: 48 layers × (fp32 SSM 3,145,728 B + conv
    61,440 B). The earlier ≈ 151 MB in PLAN.md counted the SSM state only. Both stacks read `mamba_ssm_dtype` from
    the config.
  - **Consequence to note:** SGLang's running cap S // 3 may bind in M3's c = 128 and 256 runs, and M3's E5 changes
    capacity as well as caching work. The probe gives the real numbers.
- **Wired into the harness** (workspace only, uncommitted):
  - new `kv_rule.py`: bytes from config.json, both stacks' log lines, both rules;
  - `bootstrap.sh`'s probe uses it, and stops if a log line is missing, if SGLang's logged pools differ from the config
    arithmetic by more than 1 %, or if config.json's bytes differ from the pins;
  - `servers-mi300x.sh` has a hybrid branch;
  - `run-linux.sh` writes `kv_logged`, `kv_pool_bytes` and `state_slots` into run.json (vLLM's M3 runs:
    `kv_tokens` null);
  - `pins.json`: M3 has `hybrid`, the two byte sizes, and B, N, S as TBD; M2 has `hybrid: false`;
  - `pins.py get` prints JSON booleans.
- **CPU test** (`test/run-cpu-test.sh`): **87 ok, 0 FAIL**, 21:17–21:26 IST. Output in
  `~/mi300x-cputest/20261207T154708Z` (4.1 MB). Every number there is a test value.
  - New checks:
    - `kv_rule.py` gives 57,344 B per token from M2's real config (part 1's figure);
    - a fake M3-shaped config gives 65,536 B and 153,944,064 B;
    - a layer type neither rule covers is refused, and the SGLang cross-check stops on wrong state bytes;
    - the M3 probe's B, N, S equal a hand calculation (82,991,126,937 B; 632,064; 269);
    - 3 M3 runs, all VALID, with the right flags on each stack, `kv_logged` as pinned, and the radix-off run's running
      cap = S.
  - Afterwards the repo was still `dea919e` and clean, and `~/models` untouched.
- **Still to draft for v1.5:** `runs/order-mi300x.txt` and the analysis changes (listed in `harness/README.md`).
  Requesting the AMD credit stays with the user.

### 2026-12-07 21:30: M3's KV split decided (user: "Keep SGLang's split")
- SGLang keeps its own default split of the M3 pool between tokens and state slots, even where its running cap
  (S // 3 with the radix cache on) binds in the c = 128 and 256 runs. Those cells are reported as slot-limited, not
  tuned away.
- Recorded in `mi300x/hybrid-kv-rule.md` and `mi300x/PLAN.md`. No harness change: the wiring already did this.

### 2026-12-07 21:32–21:45: MI300X run orders drafted (user: "draft the MI300X order file next")
- **Generator:** `mi300x/harness/make_order_mi300x.py` writes three files into `mi300x/runs/`, the same output every
  time. They go into the repo's `runs/` at pre-registration. Workspace only, nothing committed.
- **Files and sequence:**

  | Order | File | What | Runs |
  |---|---|---|---|
  | 1 | `order-mi300x-e1e2.txt` | E1 (W3, c = 1) and E2 (W1, W2, c = 1..64) for M2 and M3 | 36 |
  | 2 | `order-mi300x-e2hc.txt` | E2's high-c runs: c = 128, 256 with `--num-requests 1024` | 24 |
  | 3 | E3 | written on the VM from E2 | 24 |
  | 4 | `order-mi300x-e5.txt` | E5: M3 × W4, prefix caching default and off | 12 |

  - Total 96, as PLAN.md's budget.
  - The high-c runs come before E3, because E3's ceiling uses both E2 runs of a cell.
- **Rules,** as in part 1:
  - 3 repeats, repeat-major;
  - stacks r1 vllm → sglang, r2 sglang → vllm, r3 vllm → sglang;
  - sweeps descend in r2, the high-c runs too;
  - E1 and E2 keep part 1's cell order in every repeat, so the E1 + E2 file has part 1's layout with M2 and M3;
  - E5's r2 also reverses the cell order (v1.3).
- **Why separate files:** a budget cut skips whole blocks (first high-c, then E5, then M3's E3 lines), never part of a
  cell or a repeat. Each file resumes on its own; run them one after another (`&&`).
- **No time estimate** in the headers: nothing has run on an MI300X, so the pilot measures run length.
- **Checked:**
  - `run_order.py --dry-run` on all three: 36 + 24 + 12 lines, none malformed;
  - the high-c lines pass `--num-requests 1024`, and the E5 lines set EXPERIMENT and KNOB;
  - all 72 resume keys are unique across the files: 24 cells × 3 repeats.
- **Also:** `sync-to-vm.sh` takes several order files (shellcheck clean, still untested without a VM). README and
  PLAN.md updated.
- **Still to do before pre-registration:**
  - the analysis changes, including a part 2 `make_order_e3.py` that runs on the VM;
  - a Docker version of E0, which runs outside the orders.

### 2026-12-07 21:47–22:20: part 2 analysis changes drafted (user: "Analysis changes")
- **What:** `PLATFORM=mi300x` in the workspace `analysis/`, so the same scripts read part 2's data:
  - `data/raw-mi300x` → `data/derived-mi300x`;
  - models M2 and M3; c up to 256;
  - KV sizes per run (pins, `kv_logged`); the VM's own bandwidth and weight bytes from its step 0.
  Workspace only, nothing committed; the repo is untouched at `dea919e`.
- **Files:**
  - `common.py`: the switch, `limits()` (KV-limited and slot-limited per point), `bandwidth()`;
  - `collect.py`, `e2.py`: flags per stack, high-c cells, a check that no point is counted twice;
  - `e1.py`: M3's state, 2 × 153,944,064 B read and written per step;
  - `weights.py`: vision and MTP groups, left out of the bytes read per step; explicit models for the VM;
  - `e3.py`: reads `runs/order-mi300x-e3.txt`;
  - new `run-mi300x.sh`.
- **Harness:**
  - `make_order_e3_mi300x.py` (new) writes E3's order on the VM: it runs e2.py, then part 1's rule over both E2 runs
    of a cell; `--models M2`, `--without-high-c`; it never replaces an existing order;
  - `bootstrap.sh` writes `step0/model-bytes.json`;
  - `sync-to-vm.sh` also copies the three committed analysis scripts;
  - `pull-from-vm.sh` brings the orders back into `runs/` (new files only) and checks them.
- **Part 1 unchanged:** all part 1 tables were rebuilt in a temp folder with `PLATFORM` unset: 14 outputs
  byte-identical to the committed `data/derived`. `points.csv` and `runs.csv` differ only by the E4/E5 draft's two
  empty columns, which predate this change.
- **Tests:**
  - `test_analysis_part2.py` (new): 28 ok, 0 FAIL. The E3 rates on synthetic E2 cells were worked out by hand first
    (3.2, 4.3, 5.7, 7.7, 10, 14; 13, 17, 23, 31, 41, 55 with the high-c runs);
  - `run-cpu-test.sh`: 100 ok, 0 FAIL (was 87; 13 new checks). New checks: weight bytes, two more stand-in runs (W3, and SGLang at c = 128 above its
    logged cap 89), the part 2 collect/E1/E2 on them.
  - These are test values, not measurements.
- **Still to do for part 2's analysis:**
  - E5's evidence lines for the VM, after the pilot shows ROCm's log lines;
  - part 2's plots.
- **A choice for v1.5:** E3's 200 requests per rate may last only seconds at MI300X's top rates. Keep 200, or set more
  requests or a fixed duration for part 2.

### 2026-12-08 00:50–01:25: E0 for the MI300X drafted (user: "Docker E0")
- **What:** E0 on the VM, the Docker port of `e0/run-e0.sh`. Workspace only, nothing committed; the repo is untouched
  at `dea919e`.
- **Same as part 1:**
  - the 20 prompts and `e0/chat_client.py`, unchanged (copied to the VM from the repo by `sync-to-vm.sh`);
  - the order: M2 vLLM, M2 SGLang, M3 SGLang, M3 vLLM;
  - the skip rule for a resumed E0, and `--test` (the first model, both stacks, 2 prompts);
  - no cooldown gate and no telemetry.
- **New files:**
  - `mi300x/harness/run-e0-mi300x.sh`: preflight as `run-linux.sh` (repeated while the GPU settles, as `run-e0.sh`),
    the servers in Docker with the frozen commands, `run.json` with image, pins, `kv_logged` and hashes;
  - `mi300x/harness/e0_template.py`: the template lengths, computed on the VM in a CPU-only container of the vLLM image,
    because M3 isn't on the laptop. On M2 it gives part 1's committed lengths, all 20.
- **A risk found and handled:** `watchdog.sh` acts once an order's state file has said "ended" for 30 min, so it could
  have stopped the VM in the middle of E0. E0 now writes the same state file, and refuses to start while an order runs.
- **Changed:**
  - `analysis/e0.py`: `PLATFORM=mi300x` reads `data/e0-mi300x`, takes the template lengths from each run's
    `template.json`, applies the `<think>` check to M3 as well as M1, and reports a model with no run (exit 1). Part 1's
    `e0.csv` and `e0.md` come out byte-identical;
  - `analysis/run-mi300x.sh` runs `e0.py` once `data/e0-mi300x` exists;
  - `sync-to-vm.sh` and `pull-from-vm.sh` carry E0's files and data;
  - the CPU test's stand-in server has a chat endpoint.
- **Tests:** `run-cpu-test.sh`: 118 ok, 0 FAIL (100 before + 18 for E0). The 18 new checks cover:
  - `--test`, the full E0 and a resume;
  - a near tie and an "investigate" case scripted into the stand-in;
  - refusals while an order runs and with another container up;
  - `e0.py` catching an untemplated prompt count, `<think>` in an M3 reply, and stacks that disagree on a template
    length;
  - M2 alone.
  These are test values, not measurements.
- **Not tested until the VM:** the real images' `python3` entry point and transformers, M3's real chat template (it is
  a vision-language model), and both stacks' chat endpoints on ROCm.

### 2026-12-08 01:25–01:57: E3's requests per rate on the MI300X decided (user: "120 s minimum")
- **What:** v1.5's choice of how many requests each E3 rate gets on the VM. Workspace only, nothing committed; the repo
  is untouched at `dea919e`.
- **The problem:** part 1 gives every rate 200 requests. Goodput counts from first send to last finish, and the last
  requests drain for about one request lifetime after the final arrival. At MI300X's rates (tens of req/s if E2 says
  so), 200 requests would be seconds of arrivals, the tail a large share of the point, and the goodput capped by the
  point's length: at 20 req/s, 10 s of arrivals and a ~5 s tail cap it near 13 req/s.
- **Part 1's evidence** (read-only, from `data/derived/points.csv` and `data/raw/*/requests.jsonl`; nothing written):
  - 144 VALID rate points; the best-goodput points lasted 60–694 s, 9.8–161 request lifetimes;
  - the drain tail was 0.4–6.8 % of each best-goodput point (median 2.5 %, max 33.3 % over all points);
  - 20 of 48 (model, workload, stack, rate) cells differ by ≥ 0.10 in SLO share between a point's first and last
    quarter: 14 with the first quarter better, 6 with the last (corrected 02:10: first written as "far more
    often" in the first quarter). So a point's length changes what it measures.
- **Decision (user):** N = max(200, ⌈120 s × the top rate⌉) per model × workload, the same for
  every rate, stack and repeat (the client takes one `--num-requests` per run). Part 1's 200 stays where it already
  lasts 120 s at the top rate.
- **Cost:** where N is above 200, an E3 run measures for about 20–31 min (part 1's rate spans, 2.4–4.9×); all 24 E3
  runs about 8–12 h of measurement, against the ~6 h `mi300x/PLAN.md` first assumed. With a guessed 5 min of load
  per run, the total estimate moves from about 22–24 h to about 26–32 h of the 38 h; the pilot decides, and the
  pre-registered cuts apply.
- **Changed:**
  - `mi300x/harness/make_order_e3_mi300x.py`: `n_requests()`, N in the header and the summary, `rate:<list>/n<N>`
    where N is above 200, the estimate at N;
  - `mi300x/harness/run_order.py`: docstrings only (it already passed `/n<N>` as `--num-requests`);
  - `analysis/e3.py`: each cell's N from the order, a stop if a run's count differs, the counts named in the text,
    `E3_ORDER` for the test. Part 1's 4 E3 outputs come out byte-identical;
  - `mi300x/PLAN.md`, `mi300x/harness/README.md`: the decision, its reason and its cost.
- **Tests:** `test_analysis_part2.py` 35 ok, 0 FAIL (N at seven top rates, the header, `/n6600` parsed into
  `--num-requests 6600`, the cut and `--without-high-c` orders); `run-cpu-test.sh`: 120 ok, 0 FAIL (an E3 line with `/n30`
  in the test order; `e3.py` on a matching and a mismatching order). These are test values, not measurements.
- **Still for v1.5's text:** this change and its reason, recorded as a protocol change from part 1.

### 2026-12-08 01:58–02:15: PROTOCOL v1.5 text drafted (user: "PROTOCOL v1.5 text")
- **What:** `mi300x/PROTOCOL-v1.5-draft.md`, the text that goes into the repo's `PROTOCOL.md` when part 2 is
  pre-registered. It holds a new status line, a new section 10 with part 2's whole design (platform, stacks, models,
  KV rules, load, telemetry, experiments, order, gate, validity, data layout, analysis, budget, step 0,
  pre-registration), and a section 13 entry that lists each change from part 1 with its reason. Workspace only,
  nothing committed; the repo is untouched at `dea919e`.
- **Six decisions for the user are listed at its top:**
  1. the version number;
  2. what is fixed before activation and what at step 0;
  3. how the budget cuts are decided;
  4. the native-client cross-check on the VM;
  5. vLLM's memory fraction;
  6. the uptime limit and cells left short.
- **Gaps found while writing it:**
  - PLAN's "if the pilot projects past 32 h" never said what the pilot runs or how the projection is made. The draft
    proposes 6 `--test` runs plus E0's `--test`, and two scripted checkpoints: after E1 + E2, and after E3's order is
    written. The script isn't written.
  - The harness pins vLLM's `--gpu-memory-utilization` at 0.9 in the KV probe and every run, with nothing measured
    behind it. vLLM 0.34.0's own default is 1.0 with its extensible KV cache and 0.92 otherwise (`vllm/config/cache.py`).
  - Section 4's cross-check "for each stack version" was not ported.
  - NUMA balancing is set only if asked, pending AMD's guide.
- **Two figures corrected,** in the E3 entry above, PLAN.md and the draft, after re-running the read-only scripts on
  part 1's data:
  - the first-vs-last-quarter SLO drift is 14 cells one way and 6 the other, not "far more often" in the first
    quarter;
  - with part 1's measured tails (2.5–5.4 s at its best points), a 120 s point's tail is about 2–4 %, not "3–5 %".
- **Also:** `make_order_mi300x.py`'s docstring no longer says E3's order is "not done". The three orders regenerate
  byte-identical.

### 2026-12-08 02:15–03:13: v1.5's six decisions built and CPU-tested (user: "Take all six")
- **What:** all six of the PROTOCOL v1.5 draft's recommendations, built in the workspace. Nothing committed; the repo
  is untouched at `dea919e`.
  1. The version number goes by commit order; the "v1.5" labels stay until the commit.
  2. Two-stage pins: image digests and model revisions go into the commit. `pins.py fill <step0>` fills the measured
     pins at step 0 by rule and refuses, writing nothing, on another digest, revision or sensor, or a pin already set
     to another value. `sync-to-vm.sh` copies only clean, committed files.
  3. `harness/budget_check.py` (stages `pilot`, `after-e2`, `before-e3`; decisions kept in `budget.json`, never
     recomputed), `harness/chain-mi300x.sh` and the pilot order `runs/order-mi300x-pilot.txt` (6 runs). Cut order:
     high-c, then E5, then M3's E3. The line is credit − 6 h.
  4. The native-client cross-check, ported: `run-linux.sh` `CROSSCHECK=1` and `harness/crosscheck-mi300x.sh`. Part 1's
     `bench/crosscheck.py` is unchanged. It checks our client and doesn't gate the data: a FAIL, or a native client
     that can't run, is reported (exit 1 or 3) and the pilot goes on.
  5. vLLM's `--gpu-memory-utilization` is left unset in the servers and the KV probe.
  6. Uptime limit H = credit hours − 2 h − hours used before a reboot (`CREDIT_H`, `HOURS_BEFORE_BOOT`).
     `common.short()` marks cells with fewer than 3 VALID repeats in E1, E2 and E3 as short, and section 8's rule
     isn't applied to them.
- **Found while building it:**
  - E3 is about as long with the high-c runs as without them: N = max(200, ⌈120 s × top rate⌉) scales with the top
    rate, so the unit test now checks "differs, about as long".
  - The stand-in server sent its usage chunk (`choices: []`) on every stream, and SGLang's native client crashed on
    it with an IndexError. It now sends usage only when the request asks for it (`stream_options.include_usage`), as
    the real servers do.
  - At a 2 ms fake token delay our after-run read 20 % slow, which is noise on a CPU stand-in. The cross-check
    section of the CPU test runs at 20 ms.
  - A first full CPU-test run stopped at section 3 because the test script was edited while it ran (bash reads a
    script as it goes). Rerun without touching it.
- **Tests:** `test_analysis_part2.py` 56 ok, 0 FAIL (budget checks at every stage, short cells); `run-cpu-test.sh`
  142 ok, 0 FAIL (adds the pins fill, the cross-check on both stacks with the laptop's own native clients, a
  native client made to fail, short cells in E1 and E2, and dry runs of the chain for each budget outcome). Part 1's
  E1, E2 and E3 outputs and plots come out byte-identical. These are test values, not measurements.
- **Still before the v1.5 commit:** NUMA balancing; moving the harness into the repo; the digests and revisions, with
  the native clients' flags checked against each image's version; renaming the version labels.

### 2026-12-08 03:23: E4/E5 order launched (user: "go ahead and run" the 14-16 h runs before sleeping)
- **What runs:** the pre-registered `runs/order-e4e5.txt` (49 runs, sha256 `edbcd165…`, 12.6–16.2 h estimated;
  PROTOCOL v1.3, commit `dea919e`). E3 was already done (24/24 VALID, 2026-12-06), so this is the 14–16 h set the user
  meant.
- **Launcher:** new `diag/start-e4e5.ps1`, a copy of `start-e3.ps1` with the order changed. It keeps the same checks
  before each session (chroma backfill idle, no campaign process, AC, Steam closed) and relaunches `run-order.ps1`
  after a cooldown-gate refusal, up to 10 times (E3's launcher had 6). Added, as v1.3 says: once the main order ends,
  it writes `runs/order-e4e5-contingent.txt` with `make_order_e4e5.py --contingent` and runs it if any one-repeat pair
  has a VALID r1 (up to 8 runs, about 2.1 h; none expected, since all four spilled in their tests). The frozen gate,
  `run-order.ps1` and every bench file are unchanged.
  - Dry run first: 49 runs, 0 VALID before, "session end". The contingent command, run to a scratch file, listed no
    runs.
  - Launched at 03:23:00 through `Win32_Process.Create` (pid 18904), so it survives a Claude app restart; log
    `runs-win/start-e4e5-20261208T032300.log`.
- **Checks before launch:**
  - repo `dea919e`, clean;
  - workspace `bench/` and the six synced Windows scripts identical to the repo's;
  - order sha256 identical in the workspace and the repo; no knob runs in data/raw;
  - driver 621.47; GPU idle, no processes, 47 °C in P0; AC; Steam closed;
  - Windows build 26300.9974, the same as the last E4/E5 test run's;
  - `.wslconfig` 6 GB + 8 GB swap + dropcache, as in v1.3;
  - sleep and hibernate on AC: never.
- **Reboots since the tests:** 19:02, 19:15 and 21:42 on Dec 7, all started from the Start menu (event 1074). No
  bugcheck and no new minidump.
- **First run:** 1 vllm M2 W1 E4:default rested 65 s to 46 °C, passed the gate in 17 s (49.0 °C), server ready in 61.8 s; VALID at 03:38:09 (). Run 2 (SGLang, same knob) follows.
- Nothing else uses the GPU until the launcher logs `done`. Not committed: the launcher, this entry, and the
  uncommitted drafts listed above.

### 2026-12-08 13:17: E4/E5 order status (user: "how are the runs going")
- **Progress:** 31 of 49 lines done, 32nd running (r2 vLLM W4 `E5:prefix-off`, started 13:15). One session, no gate
  refusal, no reboot (last boot still 21:42 Dec 7), and the launcher (pid 18904) is alive.
- **data/raw (E4/E5 folders):** 26 VALID, 10 INVALID, plus one stopped attempt without a `run.json` and the run in
  progress.
- **Lines that ended INVALID twice (5), all on condition 7 (spill):**
  - the four one-repeat pairs, as their plumbing tests did: SGLang `chunk-4096`, SGLang `graphs-64`, vLLM
    `attn-flashinfer`, vLLM `fp8-kv`. So no pair has a VALID r1, and the contingent order will list no runs;
  - **new:** r1 vLLM `chunk-4096`, a 3-repeat cell whose plumbing test passed. Both attempts spilled; its r2 run was
    VALID at 10:51. Under section 7 the r1 cell stays open for a later session.
- **Stopped attempt:** r1 SGLang W4 `E5:default`, attempt 1 (`20261208T034529Z-…`), 09:15:30–09:16:36. The server log
  and telemetry are empty and `run.sh` printed nothing after the server line, not even "server NOT ready", so it was
  killed. Windows' Hyper-V switch events show the WSL VM's network port deleted at 09:16:33, mid-run, and a new VM
  starting at 09:16:37 (`validate.py`'s call). A VBScript deprecation alert was logged at 09:16:26. The cause is not
  known. `run-order.ps1` counted it as INVALID and re-ran it; attempt 2 was VALID at 09:23. The folder stays in
  data/raw, unedited, as STOPPED.
- **Between runs** the WSL VM idles out and restarts (WSL booted at 13:15:18 for the current run), as before; only the
  09:16 stop came during a run.

### 2026-12-08 14:20–15:00: drive C: full; WSL down; order stopped at 34 of 49; space freed (user-approved); r3 resumed
- **Stop:** at 14:19:48 the r3 `E4:default` vLLM run's `run.ps1` couldn't start WSL ("The distribution failed to
  start. Error code: 6, failure step: 2", `Wsl/Service/CreateInstance/E_FAIL`), so `sync.sh` failed (exit 5) and the
  launcher stopped at 14:20:48 with "done". Nothing was measured and no run folder was made. Lines 1–34 (r1 and r2) were
  all tried: 29 VALID runs, 10 INVALID (the five lines that ended INVALID twice), one stopped attempt.
- **Cause: drive C: had 0 bytes free** (863 GB volume). WSL's own disk file (`ext4.vhdx`) was 168 GiB and growing,
  written by another Claude session's `vcdata` job inside WSL (DuckDB work files under `~/vcdata/tmp`; ~/vcdata is
  79 GB). Its own disk guard stopped it at 14:52 ("C: has 2 GB free"). At 14:16 three processes from that work
  crashed in WSL (`uv`, `/usr/bin/time`, a uv Python 3.14), with empty dumps in `Temp\wsl-crashes`.
- **The 09:16 stop explained:** `Temp\wsl-crashes\kernel-panic-…{9072b8cb…}.txt` shows WSL's swap disk (`sdc`, the
  8 GB swap.vhdx in Temp on C:) going offline after I/O errors, then "Kernel panic - not syncing: Attempted to kill
  init!" at 09:16:33, the minute the SGLang W4 `E5:default` attempt was killed. A swap file that can't grow on a full
  drive fits; free space at 09:16 wasn't measured.
- **Data checked** with WSL back up: 29 VALID and 10 INVALID E4/E5 runs plus the stopped attempt, as before; repo
  `dea919e`, clean apart from the new data/raw folders; no ext4 errors in `dmesg`. A safety copy, outside the vhdx:
  `backups/e4e5-raw-20261208T1500.tar.gz` (35 MB, all 40 folders, 39 `run.json`).
- **Space freed, each with the user's OK from their phone:**
  - uv's download cache (user: "uv cache, 20.8 GB"). `uv cache clean` waits for a running browser-use MCP server that
    runs from the cache, and `--force` would delete its files, so every `archive-v0` entry except that one was removed
    by hand: 645 of 647 (2 in use), 20.68 GB → 0.11 GB. The vcdata job used most of it up before its guard stopped it.
  - five Downloads items (user: "Downloads images, ~8.4 GB"): the ubuntu-24.04.5 server ISO, the archlinux ISO, the
    Raspberry Pi image, the memtest86-usb folder and the NVIDIA 621.47 installer. Free: 1.69 → 10.13 GB.
- **Resume (user: "Resume; I'll keep vcdata paused"):** `runs/order-e4e5-resume.txt`, the 15 r3 lines of
  `order-e4e5.txt` verbatim and in order, then r1 vLLM `chunk-4096` (section 7's re-run in a later session; its r2 is
  VALID, so v1.3's failure rule doesn't stop it). Running the full order again would also re-run the four one-repeat
  pairs, which v1.3 settles at r1. `diag/start-e4e5.ps1` gained `-OrderFile`. Dry run: 16 runs, 29 VALID before.
  Launched at 14:59:36 (pid 30788, `Win32_Process.Create`), log `runs-win/start-e4e5-20261208T145937.log`.
  A watcher alerts below 3 GB free.

### 2026-12-08 15:01–15:05: pagefile grew at the first vLLM start; second cleanup (user-approved)
- **What happened:** the r3 vLLM `E4:default` server start at 15:00 grew the system-managed pagefile from 15.7 to
  21.7 GB (commit charge 35.6 of 38.3 GB; ~446 MB of RAM available, with `vmmemWSL` at ~13.5 GB), and C: fell to
  2.45 GB free. The run itself went on and was VALID at 15:12.
- **Freed (user: "Delete caches + old temp"):** the NVIDIA DXCache and D3DSCache shader caches, the npm cache (one
  file in use, skipped), four stale WSL swap folders in `Temp` from earlier VMs, and 175 Claude scratchpad folders
  with no file changed today (30 kept: this session's, those touched today, or locked). Nothing was forced. Free:
  2.45 → 6.28 GB (6.43 GB at 15:05), less than the ~8.6 GB estimate because the old scratchpads had already shrunk.
  The pagefile keeps its new size until a reboot.
- **Watcher:** now alerts below 1.5 GB free. C: had 10.57 GB free at 17:15; the rise wasn't traced.

### 2026-12-08 17:15: r3 lines 1–8 VALID; r3 vLLM `chunk-4096` INVALID (condition 7)
- r3 `E4` `default`, `kv-4224`, `maxseqs-15` and `chunk-1024` on both stacks: all VALID on the first attempt
  (15:12–17:00).
- r3 vLLM `chunk-4096` (`20261208T113244Z-…-r3`): INVALID on condition 7 only. Dedicated Usage peaked at 7,931 MiB
  in the measured window (limit 7,800); Shared Usage was 84 MiB at the end of warm-up and stayed there. Every client
  point completed with exact tokens and no errors. `run-order.ps1` re-runs it once, as for every INVALID line.

### 2026-12-08 17:30–19:25: E4/E5 order finished; 43 VALID, 14 INVALID, 1 stopped
- **Rest of the resume order:** r3 vLLM `chunk-4096` attempt 2 INVALID at 17:30 (condition 7 only; Dedicated Usage
  7,931 MiB). r3 vLLM `graphs-8`, SGLang `fp8-kv` and the four E5 lines: all VALID on the first attempt
  (17:45–18:56). The r1 vLLM `chunk-4096` re-run (section 7): INVALID twice (19:11, 19:25), condition 7 only,
  Dedicated Usage 7,931 and 7,913 MiB.
- **Launcher:** "session end; runs started: 16" at 19:25:38; contingent order written with 0 runs (sha256
  `b30c74b9…`); E4/E5 cells with a VALID run 29 → 43; `done`. GPU idle afterwards (38 °C, 0 MiB, no process).
- **Totals (58 folders):** 43 VALID, 14 INVALID (all on condition 7 alone), 1 stopped (09:16). E4: 10 cells with 3
  VALID repeats; the four one-repeat pairs INVALID twice at r1, so v1.3 runs no r2/r3 for them; vLLM `chunk-4096`
  has r2 VALID (Dedicated Usage peak 7,653 MiB) and six INVALID attempts (r1 ×4, r3 ×2; 7,913–7,931 MiB against the
  7,800 limit). E5: 12 of 12 VALID.
- **vLLM `chunk-4096` is open:** section 7 re-runs an INVALID run, and v1.3's failure rule (all 3 repeats INVALID for
  the same reason) doesn't apply because r2 is VALID. `analysis/knobs.py` reports it as incomplete (1 used repeat),
  so it isn't compared. Whether to try r1 and r3 again is the user's call.
- **Low disk at 17:51:** C: fell from 10.57 to 1.49 GB free. `pagefile.sys` was resized at 17:51:49 (19.73 GB;
  commit 34.4 of 35.4 GB: `vmmemWSL` 13.3 GB, Claude processes 4.0, SearchIndexer 2.5, Dia 2.3). The user was asked
  whether to pause after the run in progress and chose "Pause after this run", but the answer came at ~21:05, after
  the order had ended, so nothing was paused or stopped. C: had 4.76 GB free at 21:06.

### 2026-12-08 21:06–21:30: E4/E5 analysis preview, two plot fixes, commit script tested
- **Preview** (workspace `analysis/` on the repo's data/raw, outputs to a scratch folder; repo and data/raw checked
  unchanged): every step exit 0. E4: 45 attempts, 31 used; 10 cells complete, 4 failed (the one-repeat pairs: "doesn't
  fit / doesn't work on this GPU", with each attempt's memory peaks), 1 incomplete (vLLM `chunk-4096`), 0 awaiting.
  E5: 12 attempts, 12 used, 4 cells complete. The E0–E3 tables and charts are byte-identical to the committed ones.
- **Plot fixes after the first preview** (`plot_e4.py`, `plot_e5.py`; display only, no number or rule changed):
  - y tick labels near 1× overlapped when the axis spanned more than ~2× (E4 TTFT, E5), and E5's TTFT axis had no
    labels above 4×. Ticks are now picked by the span: fine steps up to 2×, coarser up to 5×, powers of 2 beyond.
    The E4 throughput and TPOT charts keep their ticks;
  - "no comparison possible yet" and "can't be compared yet" read wrongly with every planned run done. Empty panels
    now say how many used repeats each stack's cell has (e.g. "vLLM: 1 used repeat, SGLang: no used run"), and a
    panel missing one stack says so at its foot.
  The preview was run again with the final code; `diag/e4e5-preview.sha256` holds its 14 E4/E5 output hashes.
- **`diag/commit-e4e5.sh`** (new): commit 1, the 58 data/raw folders, after checking each one's name, run.json and
  verdict (43 VALID, 14 INVALID, 1 stopped with exactly its 4 files), and that the harness that ran is the committed
  one; commit 2, the tooling (`diag/start-e4e5.ps1`, the resume and contingent orders, the script), plus with
  `--with-analysis` the analysis code and the preview hashes; commit 3 (`--with-analysis` only), `analysis/run.sh` on
  the clean tree, its E4/E5 outputs checked against the preview hashes, the E0–E3 outputs against HEAD, then the
  outputs and this log. Without `--with-analysis`, this log goes into commit 2.
- **Tested** on a throwaway copy (`/tmp/c45-home`, dummy identity, run data hard-linked and only read, removed after):
  both modes made their commits and left a clean tree. Two bugs fixed on the way: the guard against unfilled
  placeholders matched its own message, and the after-staging check counted staged files. In the test, the E0–E3
  check flagged only `model-bytes.json`'s two `dir` lines, which name the test HOME; the last steps were then run by
  hand and committed cleanly. The real repo was unchanged throughout (`dea919e`, 58 new folders). The test copy grew
  WSL's disk file; C: had 3.98 GB free after.
- **Not run on the real repo: waiting for the user's go-ahead**, and their choice of with or without the analysis
  code (which also carries the inert MI300X part 2 draft).

### 2026-12-08 21:45: E4/E5 commit approved (user: "Yes, with analysis")
- `diag/commit-e4e5.sh --with-analysis` runs on the real repo with the global git identity: the 58 data/raw folders,
  then the tooling and the analysis code (with the inert MI300X part 2 draft), then `analysis/run.sh` on the clean tree
  and its outputs with this log. Local commits only, no push, no tag.
- Before it: WSL failed to start once at 21:40 ("Failed to attach disk … ext4.vhdx … being used by another process",
  `ERROR_SHARING_VIOLATION`), then started on a retry; no ext4 or I/O errors in `dmesg`. Repo `dea919e` with the 58
  new folders; C: 4.04 GB free.

### 2026-12-08 21:47: E4/E5 committed (user: "Yes, with analysis")
- `diag/commit-e4e5.sh --with-analysis` ran on the real repo with the global git identity, exit 0, every check
  passing: `5820ea2` raw data (58 folders: 43 VALID, 14 INVALID, 1 stopped), `49469fa` analysis code and tooling
  (21 files), `7d1be11` outputs (16 files; `analysis/run.sh` on the clean tree, MANIFEST head `49469fa`, not dirty).
- Checked after: tree clean, no remote, no tag; no attribution lines; the E4/E5 outputs match
  `diag/e4e5-preview.sha256`; the E0–E3 outputs unchanged since `dea919e`; the committed `docs/step0-log.md` equals
  the workspace log as of 21:46 (this entry and later ones aren't in it).
- C: showed 59.77 GB free right after, up from 4.04 GB at 21:40; nothing in this session freed it.
- Still open: vLLM `chunk-4096` (r2 VALID only; trying r1 and r3 again is the user's call).

### 2026-12-08 21:48: vLLM `chunk-4096` r1 and r3 re-run launched (user: "Yes, re-run them")
- **Why:** the cell has r2 VALID only. Section 7 re-runs an INVALID run, and v1.3's failure rule doesn't settle it
  (r2 is VALID). I had recommended reporting it as incomplete; the user chose the re-run.
- **Order:** new `runs/order-e4e5-rerun.txt`, the r1 and r3 lines of `order-e4e5.txt` verbatim (lines 21 and 55,
  checked with `diff`), with a header giving the reason. `run-order.ps1` re-runs each INVALID line once, so at most 4
  runs (~1 h). Caveat for the analysis: these runs are in a later session than the `E4:default` runs they're compared
  with, as the r1 re-run at 18:58 already was.
- **Checks before launch:** repo `7d1be11`, clean; workspace `bench/` identical to the repo's; driver 621.47; GPU idle
  (46 °C, P0, 0 MiB, display off, no compute process); AC; Steam closed; no campaign or other launcher; C: 59.75 GB
  free; WSL 6 GB + 8 GB swap, nothing else running in it. Dry run: 2 runs, 43 E4/E5 cells VALID before.
- **Launched** at 21:48:52 through `Win32_Process.Create` (pid 33880): `diag/start-e4e5.ps1 -OrderFile
  runs\order-e4e5-rerun.txt`, log `runs-win/start-e4e5-20261208T214852.log`. Nothing else uses the GPU until it logs
  `done`.

### 2026-12-08 22:07: #7 write-up drafts gain E4 and E5 (workspace only; nothing committed or published)

- The user, while the chunk-4096 re-run goes: "Yes, draft it". Text only; the only commands were light reads of the committed tables and CSVs.
- `writeup/README-draft.md`: status line (121 runs, 103 VALID, 2026-12-03 to 12-08), a paragraph under the headline, new sections "E4: which server knobs matter on 8 GB" and "E5: prefix caching on vs off" (charts e4-tpot and e5-prefix), the INVALID section (E4's 14, and the 9 folders with no run.json, 8 of them in git), limitations (driver, WSL 6 GB, drive C:), "Still to come" down to E6 and E7.
- `writeup/post-draft.md`: title and intro counts, two short-version bullets, "Result 4" (knobs) and "Result 5" (prefix caching), invalid-run count, "What's next".
- `writeup/notes.md`: E4/E5 rows in "Where each number comes from", checklist updated (E4/E5 item done; new items for the re-run, the post's "no run chosen after a result" sentence, the headline, the two readings marked as hypotheses).
- Checks: `writeup/checks/numcheck.py` now also reads e4.md and e5.md; the new `writeup/checks/e4e5.py` recomputes the numbers not printed verbatim (E4 tallies 56 / 7 / 13 / 8, E5 31 / 4 / 7 of 42, verdict counts, memory peaks, 647 MiB, 88.9 %). Every flagged token is accounted for in notes.md.
- Every place that changes after the vLLM chunk-4096 re-run is marked `RERUN` in both drafts.

### 2026-12-08 22:20: drive C: nearly full again; Windows Search's indexer was filling it; stopped at 22:17 (the user approved the admin prompt)

- The re-run watcher fired at 22:14:59 with C: at 4,272 MiB free. Sampled after that: 3.45 GB (22:15:30), 2.92, 2.38, 1.76 (22:16:06), 1.23, 1.00, 0.47, 0.36 (22:16:56), **0.076 GB (22:17:06)**. WSL's ext4.vhdx stayed at 145.312 GB, and the pagefile was 15.70 GB with 1.1 GB in use.
- Over 5 s, `SearchIndexer.exe` (Windows Search) wrote 36.7 MB/s; no other process wrote more than 0.5 MB/s.
- `Stop-Service WSearch` without admin rights failed, so an elevated `Stop-Service WSearch -Force` was started with a UAC prompt; the user clicked Yes. The service was StopPending at 22:16:56 and Stopped by 22:17:26. C: free: 23.1 GB at 22:17:16, 38.3 GB at 22:17:26, so the indexer's growing files were released when it stopped.
- The re-run was not hurt: r1 (`20261208T162458Z-vllm-M2-W1-E4-chunk-4096-r1`) was still in the cooldown gate (Dedicated Usage 0–4 MiB, no server loaded), and WSL's kernel log shows no I/O error or panic.
- Likely the same cause as the earlier drive-C: fills on 12-07 and 12-08 (free space swung 10.57 -> 1.49 -> 4.76 -> 59.77 GB with no matching change in our files). That is a guess: the indexer wasn't checked then.
- WSearch stays stopped until the next boot (its start type is unchanged). Disabling it for good, or excluding folders from the index, is the user's call. A new watcher (`watch4.sh`, scratchpad) checks C: every 20 s and also fires if WSearch runs again.

- 22:19: the user chose "Disable it". An elevated `Set-Service WSearch -StartupType Disabled` (UAC prompt, approved) changed WSearch from Automatic to **Disabled**; it is Stopped. Windows search now runs without the index. Undo, from an admin PowerShell: `Set-Service WSearch -StartupType AutomaticDelayedStart; Start-Service WSearch` (Windows' default is Automatic, delayed start).

### 2026-12-08 22:28: chunk-4096 re-run paused (the user will say when the laptop is idle)

- Session 1's r1 attempt (`20261208T162458Z-vllm-M2-W1-E4-chunk-4096-r1`) was refused at the cooldown gate at 22:25:19: mean 55.2 C after 30 min, GPU in P0 with nothing loaded (exit 4, nothing measured). The indexer's writes (about 55 GB from 21:47 to 22:15) and the CPU load that came with them likely kept the shared heat pipes warm.
- The launcher started session 2 at 22:25:23. The user then asked to hold the runs until the laptop is idle. At 22:27:48, with session 2 still resting (run-order.ps1 had no child process: no run, no server), the launcher (pid 33880) and run-order (pid 16648) were stopped. No session-2 log or run folder was written. GPU idle at 51.8 C, 0 MiB.
- To resume, relaunch detached: `diag/start-e4e5.ps1 -OrderFile runs\order-e4e5-rerun.txt` (r1 and r3 both still have no VALID run, so both run).

### 2026-12-08 22:30-23:55: MI300X prep for part 2's pre-registration (the user chose "MI300X prep")

Registry and source lookups only, nothing downloaded; nothing committed. The chunk-4096 re-run stays paused.

- **Images pinned** in `mi300x/harness/pins.json` (the digests the tags resolved to on Docker Hub):
  - vLLM `rocm/vllm@sha256:380efeed0d5fa65fc044253adc1ce53a04907d1202b30fb36e175370ee39a003`, tag `rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0` (= `latest`, pushed 2026-11-20): vLLM 0.32.0, ROCm 10.2.0, torch 2.14.0.
  - SGLang `lmsysorg/sglang-rocm@sha256:ef2b3c755c3cb398d161a5f75663daca56fc54f41f46881b879d33c283f2205d`, tag `v1.0.0-rocm10-mi30x-20261208` (the ROCm 10 nightly of 12-08): `SGL_BRANCH` 994642fbc8dbae7c9e8ebdb1dbcc9d258f4a0b34, ROCm SDK 10.0.0, torch 2.11.0.
- **Revisions pinned:** M2's BF16 fallback `a09a35458c702b33eeacc393d103063234e8bc28`; M3 `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (main's head, last changed 2026-11-07; its config.json is byte-identical to the 12-07 reading). M2 AWQ keeps part 1's revision, still main.
- **Flags against the pinned source (vLLM v0.32.0, SGLang 994642f): one bug found and fixed.** vLLM 0.32.0 has no `--disable-prefix-caching` (the `--disable-` aliases arrived in 0.33.0), so E5's prefix-off, which the pilot also runs, would have stopped vLLM on the VM. `servers-mi300x.sh` now passes `--no-enable-prefix-caching`; the fake docker refuses the old spelling; a new CPU-test check covers both stacks' flags. Everything else checked out: the native clients' flags, SGLang's server fields, `kv_rule.py`'s log patterns, E5's vLLM evidence line, M3's architecture in both registries, vLLM 0.32.0's defaults (memory fraction 0.92, running cap 1,024 on >= 160 GiB).
- **Driver range:** ROCm 10.0.0 lists amdgpu 30.10.0-31.50.0 and ROCm 10.2.0 lists 30.30.0-31.70.0, so both images are supported on 30.30.0-31.50.0. The VM's driver is unknown until step 0; it is compared before the pilot.
- **NUMA (built as a recommendation, needs the user's OK):** AMD's MI300X system-optimization guide says applications in general benefit from `kernel.numa_balancing=0` and suggests testing both. Built: pin `numa_balancing: 0`; `bootstrap.sh` step 3 sets it and writes `/etc/sysctl.d/90-mi300x-numa.conf`; `run-linux.sh` and `run-e0-mi300x.sh` refuse another value (exit 3); run.json records it; CPU-test checks for the set, the refusal and the record. The old opt-in `NUMA_BALANCING_OFF` is gone.
- Draft updated: `mi300x/PROTOCOL-v1.5-draft.md` (a "Checked 2026-12-08" section; 10.1, 10.2, 10.3, 10.4, 10.12, 10.13 and the section 13 entry), `mi300x/PLAN.md` (no links to the uncommitted draft), `harness/README.md`.
- **CPU test** (workspace harness, 22:52-23:15): 142 ok, 3 FAIL, all three the native-client cross-check's 5 % gate. Our own client disagreed with itself between its before and after passes on the CPU stand-in (vLLM 318 -> 388 tok/s), so that's timing noise, not the harness; every length was exact. The same checks passed in the next run.
- **Commit staged, not run:** `diag/commit-mi300x-prereg.sh`. It is v1.4 by commit order: it needs HEAD 7d1be11, so E6 isn't committed first. It relabels "v1.5 DRAFT" to v1.4 (36 files, including 15 comment and part-2 label lines in analysis/). It checks:
  - only the step-0 pins are TBD;
  - make_order_mi300x.py reproduces the 4 orders (78 run lines);
  - HEAD's analysis and the relabelled one write byte-identical part 1 tables (24 files).

  It then builds PROTOCOL.md (status, section 10, v1.4 entry) and the README status, and commits with the tag protocol-v1.4. Dry run on a throwaway clone (~/mi300x-prereg-dry/20261208T175611Z, dummy identity, no tag): exit 0, 48 files, 6,068 insertions.
- CPU test from the clone's relabelled harness (23:27-23:48): 139 ok, 6 FAIL, all timing on the CPU stand-in. The cross-check passed this time. One M3 run's 1 Hz telemetry had 2.1-3.7 s gaps (the earlier run's worst was 1.7 s), so e1.py refused it (5 checks), and an E3 test run's SLO count didn't reproduce points.py's goodput (1 check). Re-run at 23:5x with the laptop at 7 % CPU: see the next line.
- Re-run from the same clone (23:48 to about 00:10): 144 ok, 1 FAIL. The telemetry checks passed this time, so the gaps were timing on the stand-in. The one failure was E3's again: e3.py stopped because the SLO count, 30, "doesn't reproduce points.py's goodput".
- **e3.py's goodput check was too tight; fixed in the workspace.**
  - `points.py` rounds a point's `duration_s` and `goodput_req_per_s` to 3 decimals. e3.py allowed a fixed 6e-4 req/s between n_good / duration and that rounded goodput.
  - The two failing test points were correct. One was 4.01 s, with a difference of 7.03e-4; the other was 3.893 s, with 1.14e-3. The rounding alone allows up to 1.43e-3 and 1.49e-3 on them.
  - At part 2's E3 rates (above about 24 req/s on a 120 s point), the fixed 6e-4 could have stopped real data.
  - The check now allows exactly the rounding: 5e-4 + n_good x 5e-4 / (d (d - 5e-4)). A count off by one is still caught on any point shorter than about 30 min, as before.
  - On the 3.893 s run's data, the fixed e3.py gives the test's expected result.
  - The change is 7 lines in, 1 out. It rides in the pre-registration commit and is described in the draft's section 13 entry.
- **Commit script updated** for the fix:
  - it checks that every other workspace analysis file equals the repo's;
  - it copies e3.py and requires exactly that 7-in, 1-out diff;
  - its part 1 table check now covers the e3.py change as well as the relabel.
  - Two lines in that block were broken by how they were written (a raw CR inside a quote; a literal "\n" where a line continuation was meant); fixed before any run.
- Harness comments brought up to date: `crosscheck-mi300x.sh`, `kv_rule.py`, `harness/README.md` and `hybrid-kv-rule.md` said the flags and log patterns were checked only against the laptop's vLLM 0.34.0 and SGLang 1.0.0. They now also name today's check against the pinned versions' source.
- **Fresh dry run (2026-12-09 00:06-00:24; ~/mi300x-prereg-dry/20261208T183636Z, dummy identity, no tag):**
  - the commit script exited 0: e3.py check passed, 36 files relabelled, 4 orders reproduced, part 1's tables byte-identical (24 files), 48 files committed (6,125 insertions);
  - nothing labelled v1.5 or DRAFT was left;
  - **the CPU test from that clone: 145 ok, 0 FAIL.**
- Waiting on the user, nothing committed:
  - OK NUMA balancing pinned at 0;
  - OK the two images;
  - part 2 as v1.4 (before E6);
  - the go-ahead to run `diag/commit-mi300x-prereg.sh` on the real repo.
- **19:51 Dec 9: user: "Yes, commit"** (the go-ahead covers NUMA balancing pinned at 0, the two images and v1.4). Committed with `diag/commit-mi300x-prereg.sh`, DATE=2026-12-09, on the real repo; the hash is in the next entry.
- **Committed 19:53 Dec 9: `a4a189d` "PROTOCOL v1.4: pre-register #7 part 2 on one MI300X", tag `protocol-v1.4`** (local repo, not pushed). 48 files, 6,149 insertions, 22 deletions. The script's checks all passed on the real repo: e3.py's change, 36 files relabelled, the 4 orders reproduced, and part 1's tables byte-identical (24 files). Its section 10 is 358 lines. The workspace's `analysis/` and `mi300x/` now match the commit byte for byte; `mi300x/PROTOCOL-v1.5-draft.md` stays as the drafting record. E6's draft becomes v1.5 by commit order. The only untracked item is still the stopped chunk-4096 r1 folder; the re-run stays paused until the user says the laptop is idle.

### 2026-12-09 23:00: idle watcher for the chunk-4096 re-run (the user: "set up a watcher.. if the laptop doesn't reach the idle conditions, let's work on something else and I'll tell you when you can do the runs")

- `diag/wait-idle-e4e5.ps1` (new) decides only when to call the unchanged launcher, `diag/start-e4e5.ps1 -OrderFile runs\order-e4e5-rerun.txt -MaxRelaunch 3`. The launcher, the frozen gate, run-order.ps1 and bench/ do every check they did before.
- **Idle** means all of these at once, held for 15 min in a row and polled every 60 s:
  - no keyboard or mouse input for 10 min;
  - CPU < 15 % (mean of 6 samples a poll);
  - dGPU <= 50 C (the gate's value), <= 5 % utilization and <= 64 MiB used (one nvidia-smi call a poll);
  - AC power, Steam closed, C: >= 10 GB free, Windows Search not running, no launcher already running.
- It gives up after 96 h without starting anything. To stop it early, create `runs-win\wait-idle.stop`. `runs-win\wait-idle-status.txt` shows the latest poll.
- Before the launch: C: 265 GB free, WSearch stopped and Disabled, AC, Steam closed, driver 621.47, sleep and display-off Never on AC. A detached process runs in session 1 and reads the input-idle time (tested).
- Two dry runs: with loose thresholds it would have started the launcher (command logged, nothing started); with the real ones it found "not idle: input, cpu, gpu-temp" and exited.
- Started 23:00:24 detached (pid 29292, log `runs-win\wait-idle-20261209T230024.log`). First poll 23:01: input idle 0 min, CPU 51 %, GPU 58.6 C, so not idle. The user can still say "run now".

### 2026-12-09 23:02-23:07: E6 prep (the user chose "E6 prep" while the idle watcher waits)

No GPU work, no download, nothing committed. The draft keeps its file name, `e6/PROTOCOL-v1.4-draft.md`.
- **Now v1.5** by commit order (part 2 went in first as v1.4, `a4a189d`). Relabelled in the draft, `e6/e6.py` (4 lines) and `e6/extract.py` (2 lines). Decision 4 is settled.
- **Refreshed against the committed E4/E5 data (read-only):**
  - `E4:default` M2 × W1 ITL p50 (median of 3 VALID repeats, ms): vLLM 14.73 at c = 1 and 22.00 at c = 16; SGLang 14.78 and 24.53. Chunks per request are 256.0 in every cell.
  - Their repeats differ by up to 13.5 % (vLLM c = 1: 14.35-16.30; max ÷ min 1.09-1.14 across the four cells).
  - Memory peaks in the 6 VALID `E4:default` runs: vLLM 7,351 MiB, SGLang 7,417 MiB. That puts SGLang's headroom to 7,800 at about 383 MiB, not the draft's 333 (from v1.3's test, 7,467).
  - `data/raw` is 361 MB now.
- **New decision 5 (the cost measure's reference).** The draft flags a graph-level trace as "inflated by tracing" when its decode step is more than 1.10 × `E4:default`'s ITL p50. E4's own repeat spread is that large, so drift alone could raise the flag. Proposed instead: an in-run reference, the trace run's own requests that complete before the capture starts. They are untraced, in the same session and server process, with per-token times in `requests.jsonl`. `E4:default` is kept as context and as a plumbing-test check. Alternatives: E4's slowest repeat, or as drafted.
- **nsys package:** 2026.6.1.251 is still the newest in NVIDIA's Ubuntu 24.04 devtools repo (`Packages.gz`, 23 KB, read 2026-12-09). It is 232,894,230 bytes, sha256 3455b6832266542fcf3b5a4c60a3abcdd1340444c7307c9ad20731efbeb0686a.
- Proposed status-line text added for the commit. PROTOCOL.md's E6 row is still v1's.
- `e6/test_e6.py`: 90 ok, 0 failures. `e6.e4_itl()` read the committed `e4.csv` and returned the four values above.
- Open for the user: the nsys download, 8 or 24 runs, traces outside git, the cost reference.
- **23:08-23:13: the user's E6 decisions, all four as recommended:**
  - "Download now", "8 runs", "Outside git" and "In-run reference".
  - **nsys:** downloaded 23:08 in 34 s to `~/downloads/nsys-2026.6.1.251/`. 232,894,230 bytes; sha256 3455b683... matches NVIDIA's index. Extracted with `dpkg-deb -x` (no sudo) into `~/nsys-2026.6.1.251/` (627 MB); `bin/nsys --version` gives 2026.6.1.251-266139333969v0. No GPU use.
  - **Cost reference built:** `e6/e6.py` gained `precap_itl()`, the ITL p50 of the run's point requests that completed before `run.json`'s `profile.trigger_wall`. `cost_vs_precap` sets the 1.10 flag (graph level only). E4:default's median, range, step ÷ median and pre-capture ÷ slowest repeat are context columns.
  - `e6/test_e6.py` now 112 ok, 0 failures (was 90). Synthetic pre-capture requests stream 1.05x (vLLM) and 1.25x (SGLang) faster than the traced steps, so the checks see 1.0500 (no flag) and 1.2500 (flagged on graph traces only). A run without a trigger time has no reference.
  - The draft's "Decisions" section now records all five; the cost, data, plumbing and harness text follow decision 5. No "[you]" item is left.
- **Found:** `run.ps1` calls `bench/sync.sh` before every run, copying the workspace's `bench/*.py`, `bench/*.sh`, `run.ps1` and `run-order.ps1` into the repo. So nothing E6 goes into those until the chunk-4096 re-run is done, or it would land in the re-run's recorded harness. E6's harness changes are drafted in `e6/` until then.
- The client writes each `requests.jsonl` line as the request completes (line-buffered), so the trigger can count completions.
### 2026-12-09 23:15-23:36: E6 harness drafted (the user: "Yes, draft them")
- **All in `e6/harness/`, at the live paths; nothing installed.** `bench/`, `run.ps1`, `run-order.ps1`, `analysis/` and the repo are untouched, so the chunk-4096 re-run's harness is what it was.
  - `e6/harness/BASE.sha256` holds the live files' hashes the drafts start from.
  - `e6/install-harness.ps1` puts the drafts in place after the re-run. It refuses:
    - while any launcher, order, run, test or the idle watcher runs;
    - unless the re-run's cells are VALID, or `-Force`;
    - if a live file changed since the drafts were made.
  - It backs up whatever it replaces.
- **How an E6 run goes:**
  - It is an order line `E6:<level>` (node, graph or torch), sent as `-Experiment E6 -Knob <level>`.
  - `run.sh` sets `E6_PROFILE` and runs the server at `default`. node and graph run under nsys, launched via `env --default-signal=INT`.
  - `bench/e6_trigger.py` sends `/start_profile` after 25 % of the point's requests and watches `server.log` for the capture end.
  - After the point: SIGINT to nsys, a wait of up to 600 s for the report, then `nsys export` and the extractor.
  - `run.json` gains `profile`.
  - SGLang gets a random `SGLANG_ADMIN_API_KEY` per run. Source check: that leaves `/v1/models` and `/v1/completions` open, because they are "normal" auth level.
- **Found while drafting.** bash starts background commands with SIGINT ignored when job control is off, and an ignored signal stays ignored across `exec`. So nsys might never have seen the SIGINT that makes it write its report. Fixed with `env --default-signal=INT`. A stub showed SigIgn 0x4 (SIGQUIT only).
- **Added: `e6.py` reads the torch fallback's runs (knob `torch`).** Same measures; the fallback's values are marked ‡ in `e6.md`. `test_e6.py` now has 123 checks, 0 failures (it had 112).
- **Checked without a GPU:**
  - All 40 stack × model × knob commands are byte-identical, drafted vs live `servers.sh`, with `E6_PROFILE` unset or empty.
  - vLLM 0.34.0's `ProfilerConfig` accepts both configs, and `StartProfileRequest` accepts `{"max_iterations": 1024}`.
  - The drafted `run.sh` ran end to end against stubs (fake SGLang-like server, stub nsys, stub nvidia-smi; real client, trigger and extractor): plain, node and torch runs all finished.
    - The trigger fired at 8 of 32 requests.
    - The capture end was seen 6.8 s before the last request.
    - The stub nsys got SIGINT and wrote its report.
  - The plain run's log lines and `run.json` keys and values match the live `run.sh`.
  - 5 bad invocations exit 2 before any GPU step.
  - `check-e6-test.py`, `make_order_e6.py` and `install-harness.ps1 -DryRun` work. The dry run is refused while the watcher runs; in a scratch copy without that check, it reports the re-run cells not VALID yet, `BASE.sha256` matching, and the copy plan.
- The draft's harness section, fallback paths (`~/serving-worklog-traces/<run_id>/torch`), `profile` fields and Files table are updated.
- **Next for E6, after the re-run:** install, then the plumbing test (6 runs, GPU), then the v1.5 pre-registration commit (the user's approval).

### 2026-12-09 23:40 to 2026-12-10 00:14: E7 drafted as PROTOCOL v1.6 (the user: "Let's draft E7 next")

- **What E7 is.** PROTOCOL v1's "Does an 8B model fit?" row. It asks:
  - which smallest changes from default let Qwen3-8B-AWQ (M4) start with no spill on each stack, under WSL2;
  - how many KV tokens are left over;
  - one W3 c = 1 point and one W1 c = 4 point per stack.

  Step 0's failed starts are data.
- **Where it is.** Everything is in `e7/`: `PROTOCOL-v1.6-draft.md`, `e7.py`, `test_e7.py`, `install-harness.ps1`, and `harness/` on top of E6's drafts.
  - Nothing is installed, committed or run.
  - Nothing was downloaded: the model has been on disk since step 0 (rev 4da05a8e).
- **Proposed design.** All of it waits on the user's decisions 1-5 in the draft.
  - **The fit grid.** 7 configurations per stack:
    - `default`;
    - `kv` (N = 4,224, E4's kv-4224);
    - `kv-chunk` (prefill budget 1,024);
    - `kv-trim` (vLLM capture size 8; SGLang without prefill graphs);
    - `kv-chunk-trim`;
    - `kv-nograph`;
    - `kv-chunk-nograph`.

    Each is a W1 c = 4 probe (14), and all of them run.
  - **The fit rule.** Each attempt is one of:
    - fits: ready, exact KV, settings in evidence, conditions 2, 5, 6 and 7 hold;
    - doesn't fit: a memory error, a spill, or an OOM;
    - inconclusive.
  - **The choice.** A pre-registered preference order picks the first configuration that fits.
  - **KV left over.** An estimate from the measured peak (7,800 MiB − P, in tokens), plus one confirming probe per stack, rounded down to a multiple of 64.
  - **The timed points.** W3 c = 1 and W1 c = 4 × 3 repeats at each stack's choice: 12 runs.
  - **Time.** About 4-5 h in two launches, after the chunk-4096 re-run and E6.
- **Found by the offline test.** SGLang's `--mem-fraction-static` reaches 1.00 above 7,168 tokens (F(7,232) = 1.00), so SGLang's confirming probe is capped at 7,168 (decision 2). `e7.py`, `servers.sh` and the draft now carry the cap.
- **Checked without a GPU:**
  - `test_e7.py`: 152 ok, 0 failures.
    - The fit rule on step 0's 5 committed logs (4 didn't start, each with its own error line; SGLang trim served at 8,013 MiB with 231 MiB Shared, a spill).
    - A 38-run synthetic E7 dataset built from real M2 folders: every outcome, both choices, the headroom arithmetic (449 MiB → N′ 7,360), both order stages, and the points equal to E1's and E2's committed medians (M4 / M2 = 1.00).
    - M1/M2 commands identical to E6's draft: 192 results.
    - Every M4 command equals `e7.flags()`, and bad knobs are refused.
    - F(N) in bash equals Python's.
    - 6 `run.sh` refusals fire before preflight.
  - The real-data smoke run of `e7.py` works with 0 E7 runs.
  - The PowerShell files parse.
  - `install-harness.ps1 -DryRun` is refused while the watcher (pid 29292) runs.
  - The `BASE.sha256` hashes match E6's drafts and the live `analysis/common.py`.
- **Next for E7:**
  - the user's decisions 1-5;
  - after the re-run and E6: install, then the plumbing test (6 `-Test` runs, GPU; the vLLM `cudagraph_mode` evidence pattern is a guess until then), then the v1.6 pre-registration commit (with the user's approval).

### 2026-12-10 00:14: E7's five decisions taken (the user: "Accept all five")

All five were accepted as recommended, and the draft now records them:
1. the full grid (14 fit probes, all run; the preference order picks);
2. the KV-left-over estimate plus one confirming probe per stack (SGLang's capped at 7,168 tokens);
3. 3 repeats for the timed points;
4. FP8 KV left out;
5. E6 first, then E7.

Nothing is installed, committed or run.

Next, after the chunk-4096 re-run and E6:
- `e7/install-harness.ps1`;
- `diag/test-e7.ps1` (6 GPU `-Test` runs);
- the v1.6 pre-registration commit, with the user's approval.

### 2026-12-10 00:15-00:27: #7 write-up privacy prep (the user: "I'll tell you when the laptop is idle let's do something else until I give you the say so"; chose "#7 write-up: privacy prep")

- **Changed:** nothing in the repo, its history or the drafts. New files:
  - `writeup/privacy-decisions.md`;
  - `writeup/checks/privacy.sh`: the inventory; read-only, and it masks the e-mail address;
  - `writeup/checks/rewrite-email-dryrun.sh`: runs on a scratch clone in `~/.cache/privtest`.

  `notes.md`'s privacy section now points to `privacy-decisions.md`.
- **Inventory (`~/serving-worklog`, HEAD a4a189d, no remote):**
  - **The Gmail address** is on all 18 commits, as author and committer.
  - **Already clean:**
    - no e-mail address in any tracked file;
    - no commit message naming the user;
    - lightweight tags only;
    - PNG text chunks: matplotlib only;
    - the drafts.
  - **The username** is in 327 of 1,269 tracked files, 1,732 times: data/raw 242 files, logs 23, env 10, step0 10, diag 24, plus a few elsewhere.
  - **Computer name, UUID, hotspot:**
    - the computer name (user-chosen, not personal) is in 3 files;
    - the GPU UUID is in the 2 env snapshots;
    - the hotspot name is in 3 files.
  - **Cited commit IDs:** 17 short IDs are cited in tracked files:
    - docs/step0-log.md (all 17);
    - PROTOCOL.md (2);
    - 8 diag/commit-*.sh;
    - data/derived/MANIFEST.json.
- **Rewrite dry run** (`git filter-branch --env-filter`, a placeholder no-reply address, on the scratch clone):
  - all 18 commits kept the same tree, author and committer dates, and message; only the IDs changed;
  - the 5 tags moved to the new commits;
  - the old address appears 0 times in the commit and tag objects a branches+tags push would send;
  - fsck passed.
- **Recommendations put to the user:**
  1. rewrite the commit e-mail to the GitHub no-reply address before the first push, with a mirror backup and a commit-ID table (old, new, tree);
  2. leave the username;
  3. leave the computer name;
  4. leave the GPU UUID;
  5. leave the hotspot name (or rename the phone's hotspot).

  The name "Akkshar" stays unless the user wants their full name.

### 2026-12-10 00:27-00:32: privacy decisions taken (the user: "Accept all five"); rewrite script ready, not run

- **The decisions, all as recommended:**
  1. rewrite the commit e-mail to the GitHub no-reply address before the first push; the commit name stays "Akkshar";
  2. leave the username;
  3. leave the computer name;
  4. leave the GPU UUID;
  5. leave the hotspot name.

  `privacy-decisions.md` and `notes.md` record this.
- **New: `writeup/rewrite-email.sh <no-reply address>`.** It:
  - refuses on a non-no-reply address, a remote, tracked changes, or an active server or run;
  - makes a mirror backup at `~/serving-worklog-backup-<time>.git` and checks its refs;
  - runs `filter-branch` on the e-mail only;
  - checks trees, dates, messages, tags, the old e-mail in pushed objects, and fsck;
  - writes `docs/commit-ids.md`, uncommitted;
  - sets the repo's own `user.name` and `user.email`.

  Nothing is deleted: `refs/original` stays local.
- **Tested on scratch clones** (`~/.cache/rwtest`; the real repo was only read, HEAD still a4a189d):
  - 3 refusals, with no backup made;
  - the full path: 18 commits keep the same tree, dates and message; the backup HEAD equals the original; the tree of HEAD is unchanged; tags moved; 0 old e-mail; fsck ok; the table is written; the config is set;
  - a second run says "nothing to do".
- **Old commit IDs still in scripts:** only `diag/commit-mi300x-prereg.sh` pins one, and that script is done.
- **Commit identity after the rewrite:** commit scripts must get the repo's own `user.name` and `user.email` (the no-reply address), not the Windows global git config (still Gmail).
- **Waiting on:** the user's no-reply address and an OK to run, at a moment with no run active. Then the user's OK to commit `docs/commit-ids.md`.

### 2026-12-10 00:29: the e-mail rewrite runs after E7 (the user: "After E7")

`writeup/rewrite-email.sh` runs once E7 is committed, before the first push, with the user's no-reply address and OK. Until then, commits keep the Windows identity (Gmail). The script rewrites every commit that carries it.

### 2026-12-10 01:05: #7 write-up wording proposed (the user: "Draft the write-up wording next"; workspace only)

- New `writeup/wording.md`: proposed text, an alternative and the facts for each open content item. Nothing is applied to the drafts yet.
  1. The post's "No run was chosen after seeing a result" becomes three sub-bullets: E1/E2's order was committed with the data; E3's rates came from E2, as v1 said; the chunk-4096 re-run was a choice made after a result.
  2. The README headline gets a fourth number, E5's 3.98-4.79x (alternative: keep three).
  3. The post title drops "121 runs", so the re-run doesn't change it.
  4. The crash-history bullet adds the 14 bugchecks of 11 kinds from 2026-08-12 to 12-01, the clean memory test and the indexer.
  5. The post's closing, "open an issue" (no e-mail), with REPO_URL placeholders.
  6. What each RERUN marker becomes, as formulas in the re-run's attempts (a) and VALID runs (v), plus a bullet for the incomplete case.
- Checked while drafting (read-only): git commit times; the step-0 log's crash tables; the Windows event log since 12-03 (bugchecks 0x116, 0x139, 0x50, plus one Kernel-Power 41 with no bugcheck at 12-07 01:19, after the driver-install restart); `e4-compare.csv` (largest knob-vs-default throughput change 1.46x over 56 points).
- Found: the 2026-12-08 gate-refused folder `20261208T162458Z-vllm-M2-W1-E4-chunk-4096-r1` (no run.json, untracked) adds one to the README's "folders with no run.json" count after the re-run.
- Still needed from the user: the GitHub path (repo, chart URLs) and the gpu-qsim link.

### 2026-12-10 01:20: #7 write-up wording applied to both drafts (the user: "Apply all"; workspace only)

- `writeup/post-draft.md`: title without "121 runs"; "How I kept myself honest" now says when each order was committed, that E3's rates came from E2, and that the chunk-4096 re-run was a choice after a result (RERUN marker added); new closing section "The data" with `REPO_URL` placeholders (branch master) and "open an issue".
- `writeup/README-draft.md`: "The headline in four numbers" (E5's 3.98-4.79x added; its sentence removed from the paragraph below); the crash-history limitation now gives the 14 earlier bugchecks of 11 kinds since 2026-08-12, the clean memory test and the indexer.
- `writeup/notes.md`: three checklist items ticked, the RERUN item lists the new places, and the number-source table has rows for the new claims. `wording.md` item 6 waits for the re-run.
- Checks: `numcheck.py` on both drafts flags only lines it flagged before (none in the edited text); `derived.py`, `deltas.py`, `rates.py` and `e4e5.py` print what they printed before.
- Still open: the GitHub path (REPO_URL, chart URLs) and the gpu-qsim link; Reproduce-it paths after E7; the RERUN updates.

### 2026-12-10 01:55: chunk-4096 re-run go-ahead (the user: "Go ahead with the runs the laptop will be idle for a long time now")

- **The old watcher (pid 29292) was gone.** Its last poll was at 01:07:45; its log has no exit line, so it was ended from outside. WSL had been restarted around 01:16 (its oldest process is from then).
- **Another project is running in WSL.** `~/vcdata/tmp/wxf/run_pp5b.sh` (vulnchrono person-period rebuilds, not this study) started about 01:16. Its `vc pp build --policy n2` step used about 790 % CPU and 2 GB RSS at 01:54, the last of its five policies before an audit. The script waits between steps while `serving-worklog/bench/run.sh` runs, but a step already started keeps going. I didn't touch it.
- **Checks at 01:54:**
  - driver 621.47; GPU 58 C, P0, 0 MiB, display off, no compute process; AC; Steam closed;
  - C: 264.11 GB free; WSearch Stopped and Disabled; build 26300.9974;
  - `.wslconfig` 6 GB + 8 GB swap + dropcache; WSL swap in use 105.9 MiB (the vc job);
  - repo `a4a189d`, clean apart from the untracked 2026-12-08 gate-refused folder; no remote; workspace `bench/`, `run.ps1` and `run-order.ps1` identical to the repo's (only `__pycache__` differs);
  - re-run order sha256 `b85e9fadea3150de...`; no launcher or run-order process.
- **Watcher restarted** at 01:55:21, detached (pid 12544): `diag/wait-idle-e4e5.ps1 -IdleMin 0 -HoldMin 10 -MaxRelaunch 3 -OrderFile runs\order-e4e5-rerun.txt`. `-IdleMin 0` drops the keyboard and mouse condition, which the user's go-ahead replaces. Everything else stays: CPU < 15 % (so it waits for the vc job), GPU <= 50 C, idle, AC, no Steam, C: >= 10 GB, WSearch stopped, no launcher. All of these must hold for 10 minutes, and then it starts the unchanged launcher.
- **After the re-run**, as already decided: verify it, run the analysis preview, and ask before committing. Then install E6, run test-e6, install E7, and run test-e7 (`-Test` runs only; the v1.5 and v1.6 commits wait for the user's approval).

### 2026-12-10 02:45-03:40: chunk-4096 re-run done; all 4 attempts INVALID on condition 7; the cell stays incomplete

- **Start:** the watcher held 10.6 min idle (CPU 10.8-11.2 %, GPU 36.6 C; the vulnchrono job had ended after its `audit_n2` step) and started the launcher at 02:45:03 (pid 4020). Session log `runs-win/order-session-20261210T024507.log`.
- **Runs:** every condition but 7 passed in each. Exact tokens, no errors, and Shared Usage stayed at 84 MiB, as at warm-up end.

  | Run | Dedicated Usage peak while measuring (limit 7,800 MiB) |
  |---|---|
  | `20261209T211509Z-...-r1` | 7,913 MiB |
  | `20261209T212911Z-...-r1` (section 7 re-run) | 7,877 MiB |
  | `20261209T214321Z-...-r3` | 7,931 MiB |
  | `20261209T215734Z-...-r3` (section 7 re-run) | 7,931 MiB |

  Startup peaks were 8,014-8,015 MiB dedicated and 1,264-1,804 MiB shared; startup peaks don't decide validity.
- **Launcher:** "session end; runs started: 2" at 03:39:34. The contingent order is still 0 runs (`b30c74b9...`), and VALID cells stay at 43; `done`. The GPU was idle afterwards: 49.9 C, 0 MiB.
- **The cell now:** r2 VALID (7,653 MiB); r1 INVALID 6 times and r3 4 times, all on condition 7 alone at 7,877-7,931 MiB. `e4.py` reports it as incomplete (1 used repeat, 11 attempts: 1 / 10), so it isn't compared. In wording.md item 6 terms: a = 4, v = 0.
- **Preview** (the committed analysis code, identical to the workspace copy, run on the repo's data/raw, outputs to `/tmp/e4e5r-preview`): every step exited 0, and data/raw and data/e0 were unchanged.
  - Only `e4.md` (that row: 7 -> 11 attempts), `e4-runs.csv`, `points.csv` (+28 rows) and `runs.csv` (+5 rows: the 4 runs and the 2026-12-08 gate refusal) differ from the committed outputs.
  - Every chart and every E0-E3 and E5 output is byte-identical.
- Nothing committed. The 5 new folders are untracked in data/raw; committing them, with the outputs, waits for the user's OK.

### 2026-12-10 03:42: E6 harness installed (with -Force) and E6 plumbing tests started

- **Why `-Force`:** the installer refuses while the re-run's cells have no VALID run. Its own comment says the user may report chunk-4096 as incomplete instead. The re-run the user asked for is over: 10 of 10 r1/r3 attempts spilled at 7,877-7,931 MiB. So the plan agreed on 2026-12-09 (install after the re-run, then the plumbing test) goes ahead.
  - Undo: copy back `e6\harness\backup-20261210T034233\`.
  - If the user wants yet another chunk-4096 attempt, restore the backup first, so it runs on the committed E4 harness.
- **Checks:** dry run first; the live files matched `BASE.sha256`; nothing was running (the watcher had exited after its launch, and the launcher was done).
- **Installed:** 11 files (sha256 in the install output):
  - replaced, with backups: `bench/run.sh`, `bench/servers.sh`, `analysis/run.sh`, `run.ps1`, `run-order.ps1`;
  - new: `bench/e6_trigger.py`, `bench/make_order_e6.py`, `bench/e6_extract.py`, `analysis/e6.py`, `diag/test-e6.ps1`, `diag/check-e6-test.py`.
- **`diag/test-e6.ps1`** was started detached at 03:42:39 (pid 23900): 6 `-Test` cells, M2 W1, into data/test. Log `runs-win/test-e6-20261210T034240.log`. These are not results.
- The repo's working tree gets the E6 bench files through `bench/sync.sh` at the first run. Uncommitted; the v1.5 commit needs the user's OK.

### 2026-12-10 03:42-05:02: E6 plumbing tests (node and torch), E7 harness installed, E7 plumbing tests

**E6** (`runs-win/test-e6-20261210T034240.log`; 6 `-Test` runs in data/test, not results):
- All 6 were VALID, and every capture ran end to end on both stacks:
  - the trigger fired at 25 % of the point's requests;
  - each stack's "capture ended" line appeared;
  - nsys stopped in 4 s, and the export and extractor exited 0;
  - the capture ended 16.7-81.5 s before the point's last request;
  - Dedicated Usage peaked 343-437 MiB under 7,800.
- The torch-profiler fallback works on both stacks.
- **The draft MARKER fails.** "Any DtoH copy <= 4 KiB" cuts 2,035-3,107 steps where the capture asked for 1,024. Per step, vLLM copies two (8 and 4 bytes per running request) and SGLang one to three. Finding the marker is what the test is for. Read-only analysis of the 6 traces:
  - The LM-head GEMM (category gemm_fp16) runs exactly 1,024 times in 5 runs.
  - The exception is vLLM at c = 1: 1,018 LM heads and 1,018 copy pairs, against 1,024 NVTX iterations. Six iterations launched no forward pass, about 2 at each of the 3 request boundaries in the window. The step and NVTX checks therefore fail at vLLM c = 1 for any GPU-side marker, while the c = 1 check (255 decode steps between prefills) passes. This needs a decision on the check, not on the marker.
  - At c = 1, SGLang's LM head runs inside its CUDA graph (graph id 1). The graph-level traces would hide it, so a marker anchored on the LM head can't be used there.
  - SGLang's sampled-token copy runs on its own stream, which runs no kernels (stream 33). It occurs exactly 1,024 times in all 3 SGLang runs. vLLM's two copies run on a stream with no kernels either (13).
  - **Candidate E**, the last DtoH <= 4 KiB in each cluster (5 ms gap) on a stream that runs no kernels, passes every check in 5 of 6 runs; vLLM c = 1 fails as above.
    - Candidate C (the last small DtoH before the next LM head) passes the same runs. On SGLang c = 16 it puts the boundary after SGLang's two bookkeeping copies, so the gap before a step reads about 120 us instead of about 0. But it needs the LM head, so it can't work at graph level for SGLang c = 1.
  - Scripts: scratchpad `priv/mk1.py`-`mk6.py`.
- **Not yet tested:** graph level, which wasn't in test-e6.ps1's cells. Started 05:02:37 (pid 28384; scratchpad `priv/test-e6-graph.ps1`, the same rest and checks as test-e6.ps1; log `runs-win/test-e6-graph-*.log`): 4 `-Test` runs, each stack at c = 1 and c = 16.

**E7 harness installed** at 04:16:10 (dry run first; the live files matched BASE.sha256: E6 installed, common.py unchanged).
- Backups: `e7\harness\backup-20261210T041610`.
- 10 files: `bench/run.sh`, `bench/servers.sh`, `bench/make_order_e7.py`, `analysis/e7.py`, `analysis/run.sh`, `analysis/common.py`, `run.ps1`, `run-order.ps1`, `diag/test-e7.ps1`, `diag/check-e7-test.py`.
- **Note for the re-run commit:** the workspace's `analysis/run.sh` and `common.py` are now the E6/E7 versions. The re-run's outputs must be rebuilt with HEAD's analysis code (as the 03:40 preview was), not the workspace's.

**E7 plumbing tests** (`runs-win/test-e7-*.log`; 6 `-Test` runs, not results). Every flag reached the server, confirmed in its args lines:
- The defaults failed to start with the memory errors the fit rule reads:
  - vLLM: "No available memory for the cache blocks";
  - SGLang: "Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.504".
- kv-trim and kv-nograph logged 4,224 KV tokens on both stacks, with SGLang at F = 0.94.
- The vLLM `cudagraph_mode` NONE pattern that was a guess is a HIT, and no graph capture ran.
- SGLang's prefill and decode graph switches are recognised.
- Fit-rule outcomes in the tests (plumbing only, not findings): SGLang kv-trim and kv-nograph VALID; vLLM kv-trim and kv-nograph INVALID on condition 7 (Shared Usage 340 and 850 MiB at warm-up end).
- No pattern or flag needed fixing.

### 2026-12-10 05:02-05:45: E6 graph-level plumbing runs, marker and kernel patterns fixed, two check changes proposed

- **Graph-level -Test runs** (`runs-win/test-e6-graph-20261210T050238.log`; scratchpad `priv/test-e6-graph.ps1`): 4 runs, each stack at c = 1 and 16, all VALID. Each one triggered, nsys stopped in 3-4 s, and the export and extractor exited 0. Dedicated Usage peaked at 7,387-7,453 MiB while measuring. Not results.
- **Marker fixed (plumbing):** the sampled-token DtoH copies (<= 4 KiB) on a stream that runs no kernels or graphs, clustered at 1 ms, with the cluster's last copy's end as the boundary.
  - vLLM: 2 copies per step, 1.1-29 us apart. SGLang: 1 per step. Different steps' copies were >= 4.9 ms apart.
  - The 05:02 candidate E (clustered at 5 ms) merged two SGLang steps whose copies were 4.88 ms apart. That is why the cluster gap is now 1 ms.
  - The LM-head anchor was rejected: SGLang c = 1 runs the LM head inside its decode graph (only 4 visible LM heads in the graph trace).
- **Kernel patterns completed (plumbing):** vLLM's torch.compile rotary kernels (`triton_poi_fused_add_cat_index_select_mul_split_..._sub_...`) moved from other to norm/act/rotary. vLLM's "other" share went from 1.4-1.6 % to 0.3-0.9 %. Every other name in the 6 node and torch traces was checked against its category.
- **Files:** `e6/e6.py` = `analysis/e6.py` (sha256 dd0523fa...). `e6/test_e6.py` was updated (marker copies on their own stream, vLLM's pair, a compute-stream copy that mustn't count, the traces' real kernel names, a mid-step doubled marker): 123 ok, 0 failures. `e6/PROTOCOL-v1.4-draft.md` records the marker, patterns and runs. Backups in scratchpad `priv/*.bak`.
- **The 10 traces through the fixed e6.py:** 7 pass every check. The 3 failures need check changes, which the test may not make, so they're written up for the user in `e6/decisions-2026-12-10.md`:
  - **A.** vLLM c = 1 (node and graph): 6 iterations labelled `execute_context_0(0)_generation_0(0)` launch no GPU work, giving 1,017 steps against 1,024. Proposed: leave zero-token labels out of the step and NVTX checks. Both traces then pass.
  - **B.** SGLang c = 1 graph: 1 copy in 1,024 was ~10 ms late (CPU-issued), so one step read 1.76 x the median and the c = 1 check failed (runs [174, 255]). Proposed: the c = 1 check finds prefill steps at > 4 x the median (they were 9.4-10.0 x) and requires them 256 apart. All 4 c = 1 traces then pass.
- **Waiting on the user:** A and B, then the v1.5 commit, then the E6 dataset (8 runs). The chunk-4096 re-run commit and the v1.6 commit also need the user's OK. E7's plumbing test needed no fixes.

### 2026-12-10 13:05-13:16: E6 check changes A and B built (the user: "Apply both")

- **A (vLLM zero-token iterations):** `nvtx_steps` now returns the labels without zero-token ones (`execute_context_0(0)_generation_0(0)`, tokens 0 + 0) and their count z. The step check expects 1,024 - z steps (within 2); the NVTX check leaves them out of both label counts. New column `n_zero_token` in `e6-steps.csv`.
- **B (c = 1 check):** prefill steps for this check are those with busy time > `PREFILL_BUSY_X` = 4 x the median, and consecutive ones must be exactly 256 apart (`prefill_spacing`). The decode-only rule for the measures stays at 1.5 x. New column `n_mid_busy` (c = 1 only): steps between 1.5 x and 4 x, also in the check's text in `e6.md`.
- **Tests:** `e6/test_e6.py` 139 ok, 0 failures. New cases: 6 zero-token labels with 1,018 GPU steps pass, and with 1,024 GPU steps fail (leaving them out mustn't hide extra steps); a 10 ms late SGLang copy passes with 1 step between 1.5 x and 4 x. The synthetic prefill step is now 9.2 x a decode step (it was 3.3 x, below the new bar; the plumbing traces' were 9.4-10.0 x).
- **The 10 plumbing traces** (scratchpad `priv/mk15.py`, read-only): all 10 pass every check. vLLM c = 1 node and graph: 1,017 steps against 1,018 (z = 6), NVTX 1,016 / 1,017 and 1,013 / 1,014. SGLang c = 1 graph: 4 prefill steps 256 apart, 1 step between 1.5 x and 4 x. The other c = 1 traces: 0 such steps.
- **Files:** `e6/e6.py` = `analysis/e6.py` (sha256 0d80b50e...). `e6/PROTOCOL-v1.4-draft.md`: a 2026-12-10 decisions section (A and B, with what wasn't chosen), the check rules, the plumbing test's outcome, the test row, and the header's state (the re-run done, the harness installed). Backups in scratchpad `priv/*.pre-AB`.
- **Next:** the v1.5 commit (needs the user's OK), then the E6 dataset (8 runs). The chunk-4096 re-run commit and the v1.6 commit also need the user's OK.

### 2026-12-10 13:17-13:33: v1.5 and v1.6 commit scripts drafted and dry-run (nothing committed)

- **Why both before the E6 dataset:** the live `bench/run.sh`, `bench/servers.sh`, `run.ps1`, `run-order.ps1` and `analysis/run.sh` are E7's drafts (E6's plus E7's lines, installed at 04:16 for E7's plumbing test), and `run.json` hashes every bench file. Committing v1.5 (E6's drafts) and then v1.6 (E7's) leaves the repo equal to the live files, so every dataset run starts from a clean tree, and each version's commit holds only its own changes. The datasets still run E6 first, then E7 (the user's decision 5).
- **Prepared for the commits:** E6 files back to LF (an earlier edit had made `e6/e6.py`, `test_e6.py` and the E6 draft CRLF); the DRAFT labels dropped from `e6/e6.py` (= `analysis/e6.py`), `e6/extract.py` (= `bench/e6_extract.py`) and `check-e7-test.py`; `test_e6` still 139/0 and all 10 traces pass. The E6 draft's entry no longer speaks to "you" and its time note uses the plumbing runs (2.4-4.1 min per run, ~0.4 h for 8). The E7 draft's header is current, and its entry now holds the user's five decisions, the harness (installed 04:16) and the plumbing test's outcome.
- **Orders written:** `runs/order-e6.txt` (8 runs, sha256 2265486...) and `runs/order-e7-fit.txt` (14 probes).
- **`diag/commit-e6-prereg.sh` (v1.5):** HEAD must be a4a189d. Checks: E6's drafts were made from HEAD's files and are E7's base; 88 M1/M2 server-command cases equal HEAD's; analysis/ changes only by run.sh +3 lines and the new e6.py; the order reproduces; no CRLF or DRAFT label. PROTOCOL.md: status, section 6's E6 row, the v1.5 entry, and step 0's nsys-in-WSL2 item marked settled; README status. 16 files.
- **`diag/commit-e7-prereg.sh` (v1.6):** HEAD must be v1.5's commit (with its tag on the real repo). Checks: E7's drafts were made from v1.5's files; the live files equal the drafts; 220 M1/M2 server-command cases (with every E6 tracing level) equal v1.5's; all 14 M4 probes build a command; the fit order reproduces; E0-E5's 24 tables byte-identical before and after (49 s). PROTOCOL.md: status, section 2's M4 note, section 6's E7 row, the v1.6 entry; README status. 14 files.
- **Dry run** (scratchpad `priv/dry16.sh`, a fresh clone, dummy identity, no tags): both commit; afterwards the clone's bench/, win/ and analysis/ files equal the workspace's. The first dry run stopped on a check artefact (unset TRACE_DIR under `set -u` made both versions fail with different line numbers); the check now sets TRACE_DIR as run.sh does.
- **Waiting on the user:** OK for both commits (then the E6 dataset, 8 runs). The chunk-4096 re-run's data commit is still separate and also waits.

### 2026-12-10 19:39: the user approved both pre-registration commits ("Yes, commit both")

- `diag/commit-e6-prereg.sh` (v1.5, tag protocol-v1.5), then `diag/commit-e7-prereg.sh` (v1.6, tag protocol-v1.6), on the real repo, with the usual git identity (the e-mail rewrite still comes after E7). Then the E6 dataset (`runs/order-e6.txt`, 8 runs) after the pre-dataset checks.
- **Committed** 19:40: `78df918` PROTOCOL v1.5 (E6; tag protocol-v1.5; 16 files) and `015eb89` PROTOCOL v1.6 (E7; tag protocol-v1.6; 14 files). Every check in both scripts passed on the real repo (88 and 220 server-command cases, 14 M4 probes, both orders reproduced, E0-E5's 24 tables byte-identical). Afterwards bench/, win/ and analysis/ equal the workspace's, the tree is clean apart from the 5 untracked chunk-4096 re-run folders, no remote, no attribution lines.
### 2026-12-10 19:40-19:43: E6 dataset queued behind the idle watcher

- **New launchers** (diag/, not bench, so run.json's harness hashes are unaffected): `diag/start-e6.ps1` (a copy of start-e4e5.ps1 with runs\order-e6.txt and no contingent step) and `diag/wait-idle-e6.ps1` (a copy of wait-idle-e4e5.ps1 that starts start-e6.ps1). Dry runs: the launcher's run-order.ps1 -DryRun lists the 8 runs in order with -Experiment E6 -Knob node/graph; the watcher's one poll said idle and would start the launcher.
- **Pre-dataset checks** 19:41: C: 264.4 GB free; WSearch Stopped/Disabled; Steam closed; AC; GPU 48 C, 0 %, 0 MiB, no compute apps; WSL just restarted (load 0.1); no launcher or run-order running.
- **Watcher** started 19:43:13, pid 3388 (`-IdleMin 0 -HoldMin 10 -MaxRelaunch 10`, as for the re-run): it starts `start-e6.ps1` after 10 min in a row with CPU < 15 %, GPU <= 50 C and idle, AC, no Steam, C: >= 10 GB, WSearch stopped. Log `runs-win\wait-idle-20261210T194313.log`; status `runs-win\wait-idle-status.txt`. Then: verify, preview the analysis, ask before the data commit.
### 2026-12-10 19:46-19:51: the chunk-4096 re-run's data commit (the user: "Go ahead and commit the re-run data too")

- **E6 watcher paused first:** the stop file ended pid 3388 at 19:47:27, before any run (it had not yet held 10 idle minutes). It is restarted after the commits.
- **Preview again, on 015eb89's analysis code** (v1.6 changed `analysis/run.sh` and `common.py`; scratchpad `priv/preview2.sh`, outputs to `/tmp/e4e5r2-preview`): every step exited 0, data/raw and data/e0 unchanged, and all 36 outputs are byte-identical to the 03:40 preview on a4a189d's code. Against the committed outputs, only `e4.md` (the chunk-4096 row: 7 (1 / 6) -> 11 (1 / 10) attempts, still incomplete), `e4-runs.csv` (+4 runs), `points.csv` (+28 points) and `runs.csv` (+5 folders, the gate stop as STOPPED) differ. Hashes in `diag/e4e5-rerun-preview.sha256`.
- **`diag/commit-e4e5-rerun.sh`** (three commits, like `commit-e4e5.sh --with-analysis`). Checks: HEAD is 015eb89; only the 5 expected folders are new; the gate-stop folder holds only win.json and win-gpu-mem.csv; each run's run.json matches its folder, is a closed-loop dataset run, INVALID on `7_no_spill` alone, with every `harness_sha256` equal to a4a189d's file; the re-run order's lines are runs/order-e4e5.txt's r1 and r3 chunk-4096 lines verbatim; the launcher and contingent order are HEAD's; the workspace's bench, win and analysis files are HEAD's. Then: 1. the raw data; 2. `runs/order-e4e5-rerun.txt`, `diag/wait-idle-e4e5.ps1`, the preview hashes and the script; 3. `analysis/run.sh` on the clean tree, every output = the preview's hash, only those 4 outputs and MANIFEST.json changed, MANIFEST clean at HEAD; with this log.
- **Dry run** (scratchpad `priv/dry-rr.sh`: a clone under a fake HOME, venvs and ~/models symlinked, dummy identity; 34 s): all three commits, clean tree after. It needed two dry-run-only allowances (`DRY_PREVIEW`), both for `model-bytes.json`, which records the ~/models path and so differs under another HOME. It also found that **a fresh clone can't rebuild `runs.csv` and `e0.md` exactly**: two empty run folders, `data/raw/20261205T180228Z-sglang-M1-W1-r1` (a cooldown-gate stop) and `data/e0/20261206T134612Z-sglang-M1-E0` (the attempt stopped at the free-memory dip), are in the real repo and in the committed outputs, but git can't hold empty folders. data/raw is never edited, so this is for the write-up's "Reproduce it" section to state (or for a later analysis change, with the user's OK).
- **Committed** 19:55: `291eeef` raw data (5 folders, 34 files), `37fbc08` tooling (order, watcher, preview hashes, script), `0589c36` outputs (`e4.md`, `e4-runs.csv`, `points.csv`, `runs.csv`, MANIFEST.json, this log). Every check passed on the real repo; all 36 outputs equal the preview's hashes; MANIFEST clean at 37fbc08. Afterwards the tree is fully clean, bench/, win/ and analysis/ equal the workspace's, no remote, no attribution lines. The E4 row for vLLM chunk-4096: 11 attempts (1 / 10), 1 used repeat, incomplete.
- **Next:** restart the E6 watcher (same settings), then the E6 dataset; `writeup/wording.md` item 6 (the RERUN markers: a = 4, v = 0) can now be applied (the user's "Apply all").
- **E6 watcher restarted** 19:55:43, pid 3504, same settings (`-IdleMin 0 -HoldMin 10 -MaxRelaunch 10`); log `runs-win\wait-idle-20261210T195544.log`. C: 263.3 GB free, WSearch stopped.
### 2026-12-10 19:58-20:00: write-up wording item 6 applied (the user: "Yes, apply wording item 6")

- **Values** from the committed data at 0589c36 (`writeup/checks/e4e5.py`, `e4-runs.csv`, `git ls-tree`): a = 4, v = 0, g = 0. So 125 runs, 103 VALID, 22 INVALID (E4 18 = 8 + 10); 10 folders with no `run.json` (8 gate refusals: 7 in E1-E3, and `20261208T162458Z`, whose win.json has `run_sh_exit` 4), 9 in a clone; dates 2026-12-03 to 12-09 (UTC run ids), so the post says "seven days". E4's tallies (56 / 7 / 13 / 8) are unchanged, as the preview showed (`e4-compare.csv` unchanged).
- **README draft:** header source note, status line, E4 table row ("Fits only sometimes"), the chunk-4096 bullet (11 attempts, 1 under the limit at 7,653 MiB; 10 at 7,877-7,931 MiB over the 7,800 MiB limit, r1 6 over three sessions, r3 4 over two; Shared Usage 84 MiB, the default's), the INVALID counts and the no-`run.json` paragraph. **Post draft:** header, intro (125 runs, seven days), Result 4's bullet, the honest-runs sub-bullet ("All four re-run attempts went over the memory limit again, so the setting is reported as incomplete after all.") and the invalid count (22 of 125; the other 18, chunk-4096 ten times).
- **One change from the template:** item 6's bullet said "spilled {min}-{max} MiB into system RAM". For this cell that would be wrong: 7,877-7,931 MiB are Dedicated Usage peaks, and Shared Usage didn't grow. The bullet says "peaked at ... over the 7,800 MiB limit". Noted in wording.md.
- **notes.md:** RERUN notice marked resolved; the source rows for the counts, dates, gate refusals and chunk-4096 updated; the checklist item ticked. `numcheck.py` flags only derived counts and `e4-runs.csv` peaks, each traced in notes.md. No RERUN marker is left in either draft. Nothing committed or published (the write-up is workspace-only).
### 2026-12-10 20:09: E6 paused until the user says the laptop is idle

- The user: "pause e6 for now I'll tell you once the laptop is idle". The watcher (pid 3504) exited on its stop file at 20:08:25 without starting any run (the laptop wasn't idle: CPU 23 %). No harness process is running. To resume: start `diag/wait-idle-e6.ps1 -IdleMin 0 -HoldMin 10 -MaxRelaunch 10` detached again (or start `diag/start-e6.ps1` directly if the user says to run now).
### 2026-12-10 20:10-20:27: "Reproduce it" drafted: the live scripts without this laptop's paths (staged in repro/, not installed)

- **The user chose it** ("Reproduce-it draft") to do while E6 waits. A separate session works on the tinygrad shortlist (the user started it).
- **What names this laptop:** `analysis/run.sh`, `bench/sync.sh` and `bench/make_order_e7.py` carry the workspace path; `run.ps1` and `run-order.ps1` carry `C:\Users\akksh\...` and `/home/akksh/...`. Everything else finds the repo and models as `~/serving-worklog` and `~/models`, which works for any user. `diag/`, `env/`, `step0/`, `logs/` and `e0/run-e0.sh` are records and stay as they are.
- **Drafts** in `repro/harness/` (written by `repro/make-drafts.py` from the live files, exact replacements; `BASE.sha256` = the live files): each script works out its layout. Run from the workspace (run.ps1 next to `bench\`; `analysis/run.sh` outside the repo), every path comes out as before. In a clone, `run.sh` uses the repo's own `analysis/` and copies nothing in or out, `sync.sh` does nothing, `run.ps1` skips the sync, and Windows-side files go to `$env:WORKLOG_WIN_DIR` (default `~\serving-worklog-win`); `$env:WORKLOG_DISTRO` names another distro. `run.sh` refuses (exit 2) a clone that isn't `~/serving-worklog`.
- **Tests, all pass.** `repro/test-repro.sh` (a clone under a fake HOME): the author's layout mirrors and copies out, and every output equals HEAD's; a clone copies nothing, and every output equals HEAD's; a clone elsewhere is refused; `sync.sh` copies from the workspace and does nothing from the repo; `make_order_e7.py --stage fit` reproduces `runs/order-e7-fit.txt` from either place. (Under the fake HOME, `model-bytes.json` differs in its 2 "dir" lines alone, and MANIFEST.json always changes.) `repro/test-repro.ps1`: both drafts parse; `run-order.ps1 -DryRun` on `runs/order-e4e5.txt` lists the same 6 runs as the live script from the author's layout, from a clone's `win\` in a Windows folder, and straight from `\\wsl.localhost` (RemoteSigned allowed it); `run.ps1` gets through its header in both layouts and stops at an argument check. The real repo stayed at 0589c36, clean.
- **`repro/install.ps1`** (like E6's installer): refuses while anything runs, until E7's run folders are committed and the repo is clean (or `-Force`), and if a live file changed since the drafts; backs up, then copies. `-DryRun` now: refused (0 E7 folders); with `-Force -DryRun`, the live files match BASE and it would copy the 5 files.
- **README draft's "Reproduce it"** rewritten for the installed scripts: rebuild the tables (clone to `~/serving-worklog`, the three models, the venvs, `mkdir` the two empty run folders, `bash analysis/run.sh`, then only MANIFEST.json should change), and re-run the benchmark (env/ scripts run as copies from outside the repo, since each copies itself into env/; this laptop's limits; `-Test` or an emptied `data/raw`, since run-order.ps1 skips VALID cells; `win\` straight from the clone). Sources in `writeup/notes.md`.
- **Left:** install after E7's data commit, then a commit (the 5 scripts plus a run.sh rebuild, whose MANIFEST.json records the new run.sh) with the user's OK.
### 2026-12-10 21:37: E6 and E7 write-up shells drafted (README and post; no numbers until their data)

- **The user's choice:** "Yes, E6/E7 shells". The tinygrad-shortlist session (started by the user) finished: ROADMAP #2 now records "no fit", the AI-policy warning and a starter-PR idea, uncommitted.
- **README draft:** "Still to come" replaced by `## E6: where the time goes` and `## E7: does an 8B model fit?`. The fixed text is PROTOCOL v1.5's and v1.6's design (cells, window, steps and checks, descriptive-only; grid, fit rule, choice rule, KV left over, points, limits). Results are `{{FILL: <e6.md/e7.md table and row>}}` markers. Now-true updates elsewhere: the method's version list gains v1.4-v1.6; M4 in the setup table; W1 and W3 list E6/E7. FILL comments mark what changes after the data: the status line, headline choice, driver, the INVALID counts, the repo layout's e0-e7.
- **Post draft:** Results 6 and 7 as shells; "three so far" -> "six so far" (v1.1-v1.6). The "What's next" bullet promised traces "including why capping running requests closes the per-token gap", but v1.5 traces only `default` at c = 1 and 16, so it now reads "with 1 client and with 16".
- **Found:** three README sentences hand E6 a hypothesis its pre-registered design can't fully test: E1's AWQ/SM-clock dependence (E6 doesn't vary the clock), E2's TPOT/TTFT trade (several c; E6 has 1 and 16), E4's `maxseqs-15` (c = 32 and 64, not traced). Each has a FILL comment to reword once E6 is in. No protocol change proposed.
- **Checks:** `writeup/checks/fills.py` (new) lists 39 FILL lines (README 28, post 11) and exits 1 until none are left. The number check with the repo's PROTOCOL.md (v1.6) flags no new number in either draft; the workspace's PROTOCOL.md is a stale v1.3 copy (449 lines against the repo's 1,308), so `checks/numcheck.py` now reads the repo's copy (W / "PROTOCOL.md" -> R / "PROTOCOL.md", 21:38). Before-copies of both drafts are in the session scratchpad.
- Nothing committed or published; E6 still paused.
### 2026-12-10 21:40: E6 dataset un-paused: idle watcher restarted

- The user: "You might be able to start it I think the gpu is at 52 degrees right now". Taken as the idle signal; the watcher still requires 10 quiet minutes and the GPU at <= 50 C before it starts `diag/start-e6.ps1`, and the frozen cooldown gate is unchanged.
- Pre-flight 21:39: C: 260.5 GB free; WSearch Stopped/Disabled; AC; Steam closed; no process on the GPU (52.25 C, 0 MiB, P0); no harness process; no stop file; repo 0589c36, 0 status lines. Last boot 19:11 (no reboot since the pause). CPU 23 % (Dia, vmmemWSL).
- **Watcher** started 21:40:01 via Win32_Process.Create, pid 27732 (`-IdleMin 0 -HoldMin 10 -MaxRelaunch 10`); log `runs-win\wait-idle-20261210T214002.log`. First poll 21:41:06: CPU 17.5 %, GPU 50.09 C, not idle (cpu, gpu-temp).
- A read-only waiter (session scratchpad `priv/wait-e6.ps1`) reports when the launcher logs done. Then: verify the 8 runs (VALID, E6 checks), preview the analysis, ask before the data commit.
### 2026-12-10 21:57: E6 paused again

- The user: "Never mind just wait for my say so on the laptop being free". Stop file written 21:56:38; the watcher (pid 27732) exited at 21:56:56 without starting any run (it never held 10 idle minutes: CPU 17-26 %). The background waiter was stopped. No harness process; no start-e6 log. Resume the same way when the user says the laptop is free.
### 2026-12-10 22:02-22:10: E6 watcher restarted; publishing decisions; E7 queued to follow E6

- **The user:** "Let's do the publishing decisions while the e6,e7 watcher waits until the gpu drops below 50 degrees because I have turned the room ac on".
- **E6 watcher** restarted 22:02:17, pid 22788, same flags (`-IdleMin 0 -HoldMin 10 -MaxRelaunch 10`), after the same pre-flight (C: 261.3 GB, WSearch Stopped/Disabled, AC, no Steam, GPU 43.97 C 0 MiB, no stop file). Waiting on CPU (16-24 %, mostly Dia); GPU 43-47 C. Waiter in the background.
- **Publishing decisions** (the user, AskUserQuestion, all the recommended options): repo `github.com/Akkshar/serving-worklog` (branch master; the account and the public gpu-qsim repo read from the local remotes and `gh`); the post is `docs/index.md`, served by GitHub Pages from `docs/` at akkshar.github.io/serving-worklog, like webla and jitterboard; voice kept (post first person, README impersonal); the e-mail rewrite will use `57217402+Akkshar@users.noreply.github.com` (account id from `gh api user`). Applied: the post's repo links and chart paths (`img/...`), the README's gpu-qsim link (BENCH.md), a link to the post, the clone command, `docs/index.md` in the repo layout; `writeup/site/_config.yml` staged for `docs/` (excludes step0-log.md from Jekyll); `checks/fills.py` also flags Liquid `{{`/`{%` in the post; no TODO left; notes.md and privacy-decisions.md updated. Nothing created on GitHub, nothing pushed.
- **E7 follows E6** (new, not in the repo yet): `diag/start-e7.ps1` (from start-e6.ps1: the fit order, then `make_order_e7.py --stage points` writes `runs/order-e7-points.txt`, then that order; stops if the points order can't be written or a relaunch would change it) and `diag/wait-idle-e7.ps1` (from wait-idle-e6.ps1: own stop and status files, `wait-idle-e7.stop`, `wait-idle-e7-status.txt`; waits until a start-e6 log since -E6Since ends `done` with all 8 E6 cells VALID, then the same idle rule). Checked: both parse; `start-e7.ps1 -DryRun` lists the 14 probes and make_order_e7 refuses the points stage ("not yet"); against stubs, the points file is written once, a relaunch with the same output carries on, and a changed output stops it (exit 10) before any points run; the watcher's dry poll says `e6-not-done`.
- **E7 watcher** started 22:09:42, pid 29324 (`-E6Since "2026-12-10 22:02:00" -IdleMin 0 -HoldMin 10 -MaxRelaunch 10`). A second background waiter reports when start-e7 logs done. If an E6 cell ends INVALID or needs the torch fallback, E7 waits and the user decides.
### 2026-12-10 22:15: E6 started now, with Dia open; E7 watcher's CPU bar raised to 35 %

- **The user:** "I can't really close dia right now is it safe to run the runs now, I closed whatsapp?"
- **Checked 22:14:** 20 logical CPUs; total CPU 0-43 % over 6 samples. The main users were this Claude app (~50 % of one core over its processes), Windows Defender (MsMpEng, 48 % of one core), my own command (pwsh) and bun; Dia 10 % of one core (0.5 % of the machine). No process on the dGPU, 0 MiB used. The watcher's CPU < 15 % rule is a launch policy, not a validity condition: section 7's seven conditions, checked by every run, don't include CPU load. Background load during E6 is recorded here as context for its host-side gap numbers.
- **E6 launcher started directly** 22:15:50, pid 26932 (`diag/start-e6.ps1 -MaxRelaunch 10`; AC, no Steam, C: 261.5 GB, WSearch stopped); log `runs-win\start-e6-20261210T221551.log`. The E6 watcher (22788) then exited on its stop file. The E6 waiter (since 22:02) follows the new launcher log.
- **E7 watcher** 29324 stopped on `wait-idle-e7.stop` (22:17:05) and restarted 22:17:12, pid 29868, with `-CpuMax 35` (it ignores desktop load like this but still waits out a job like the 8-core one seen on 2026-12-10 01:55); otherwise unchanged (`-E6Since "2026-12-10 22:02:00" -IdleMin 0 -HoldMin 10 -MaxRelaunch 10`). E7 waiter re-armed for it.
### 2026-12-10 23:14: E7 held so E6 can be committed first

- **The user:** "Hold E7, commit E6". A commit of E6 after E7's runs land would rebuild E7's tables into E6's outputs commit, so E6 is checked and committed before E7 starts.
- **E7 watcher** 29868 stopped on `wait-idle-e7.stop` at 23:14:40, without starting the runs. It restarts (same flags: `-E6Since "2026-12-10 22:02:00" -IdleMin 0 -HoldMin 10 -CpuMax 35 -MaxRelaunch 10`) once E6 is committed.
- **E6 commit script** drafted at 23:10: `diag/commit-e6.sh` (raw data, tooling, outputs; it stops on any non-E6 folder in data/raw). It runs after the 8 runs are checked, the analysis preview, and a dry run on a clone, with the user's OK.
### 2026-12-11 00:35: E6 ended 7 of 8; resume key fixed; the eighth cell started

- **E6 session 1** (22:15): 5 VALID, then sglang c = 1 graph (17:32:41Z folder) stopped at the cooldown gate: it did not reach 50 C within its 30 minutes, so run.ps1 refused (exit 4) at 23:32 and nothing was measured (win.json and win-gpu-mem.csv only).
- **Session 2** (23:32 to 00:18): sglang c = 1 and c = 16 graph VALID, then it logged "already VALID: 1 vllm M2 W1 c E6:graph" and skipped vLLM c = 16 graph. Cause: run-order.ps1's resume key was (repeat, stack, model, workload, pattern, tag), without the concurrency list, so the VALID c = 1 run counted for c = 16. Session 1 didn't hit it because it reads the VALID list once, at its start.
- **Fix (plumbing; the user: "Alright continue with e6")**: the key now ends in the line's list, from run.json's sweep_args. The lookup runs valid_cells.py's rules inline in run-order.ps1, so no bench file changes (run.json hashes every bench file). Dry runs: order-e6 picks only vLLM c = 16 graph; order-e1e2, order-e3 and order-e4e5 pick the same lines as the old runner (0, 0, 6). repro/make-drafts.py updated and re-run; repro tests ALL PASS (sh and ps). E7's points order has lines that differ only in concurrency, so this fix was needed before E7 anyway.
- **Eighth cell**: start-e6.ps1 -MaxRelaunch 10 started directly at 00:35:46 (launcher pid 28780; C: 255 GB free, WSearch disabled, Steam closed, AC, CPU 4 %, GPU 44 C). diag/commit-e6.sh now also commits win/run-order.ps1 (sync.sh copied it into the repo) and refuses any other change outside data/raw.
### 2026-12-11 00:59: E6 committed; E7 watcher restarted

- **E6 8/8 VALID**: the eighth cell (vLLM c = 16 graph, folder 20261210T190548Z) VALID at 00:38, all seven conditions. The commit script's checks passed on all 9 folders (8 VALID, 1 gate stop); preview: runs.csv and points.csv only gain the 9 rows, 4 new E6 tables, every other output and chart identical; dry run on a clone OK.
- **Committed** (the user: "Yes, commit and restart E7"), local only: 7745fd5 raw data (114 files), 1398b0a tooling (start-e6, wait-idle-e6, preview hashes, commit-e6.sh, run-order.ps1 resume key fix), 36856a3 outputs (run.sh on the clean tree, 40 files = preview, MANIFEST clean at 1398b0a). Tree clean.
- **E6 headline (one run per cell, no ranges)**: decode-only GEMM 81.4 to 91.7 % of kernel time (AWQ 64.2 to 71.8 %, LM head 17.2 to 19.9 %), attention 4.6 to 14.0 %; c = 1 decode step 14.41 ms (vLLM) / 14.37 ms (SGLang), GPU idle 0.8 %; SGLang c = 16 graph ratio 1.396 > 1.10, so its step timing and gaps are reported as inflated by tracing.
- **E7 watcher** restarted with the 23:14 entry's flags: pid 32176 at 00:58:44, log runs-win/wait-idle-e7-20261211T005844.log; it sees E6 done and was idle at 00:59 (CPU 14 %, GPU 47 C), so E7's fit probes start after its 10-minute hold. (A first launch at 00:55, pid 31588, exited at once: Start-Process split the -E6Since date at its space; nothing ran.)
### 2026-12-11 04:21: E7 ended (21 cells VALID); checked and previewed; collect.py skips runs that never served

- **E7 ran**: the watcher (pid 32176) started diag/start-e7.ps1 at 01:13:31 after a 10.5-minute idle hold. Fit order 01:13 to 02:42 (14 lines, 22 runs, an INVALID probe re-run once); bench/make_order_e7.py --stage points then wrote runs/order-e7-points.txt at 02:42 (sha256 f74f0507...); points order 02:42 to 04:13 (2 confirming probes and 12 timed runs, 15 runs). 37 folders, 21 VALID (8 fit probes, SGLang's confirming probe, the 12 timed runs), 16 INVALID, no cooldown-gate stops. The launcher logged "E7 cells VALID after: 21".
- **Checks** (diag/commit-e7.sh's first block, read-only): every folder is an E7 run on HEAD 36856a3's harness (bench = 015eb89's, v1.6); each order line's attempts follow run-order.ps1's rule; every timed line has one VALID run. The points order regenerated from data/raw is byte-identical to the one that ran.
- **collect.py stopped** on the four fit-default probes: their servers never became ready, so there is no requests.jsonl (FileNotFoundError in bench/points.py). These are the first such runs in data/raw. **Fix** (analysis plumbing; no rule or number changes): a run without requests.jsonl gets no points.csv rows, and runs.csv still lists it with its failed conditions. Backup of the old copy in the session scratchpad; the fix goes in the E7 tooling commit.
- **Preview** (/tmp/e7-preview): runs.csv gains 37 rows, points.csv 33 (the 4 never-served runs have none), 0 existing lines changed; 4 new tables (e7-attempts.csv, e7-configs.csv, e7-points.csv, e7.md); every other output and chart identical; 44 hashes in diag/e7-preview.sha256.
- **e7.md**: default doesn't start on either stack (memory errors, as at step 0); kv and kv-chunk spill on both; kv-trim fits on both and is chosen (vLLM --max-cudagraph-capture-size 8, peak 7,467 MiB; SGLang --disable-prefill-cuda-graph, 7,573 MiB). vLLM's confirming probe at 6,592 tokens peaked at 7,801 MiB in both attempts, 1 MiB over the limit, so 4,224 is the measured figure; SGLang's at 5,824 fit (7,789 MiB). vLLM kv-chunk-trim and kv-chunk-nograph are marginal (one spill, then one fit; the first kv-chunk-trim attempt had Dedicated 7,208 MiB but 340 MiB Shared at warm-up end). The points show no clear vLLM-SGLang difference (all gaps under 10 %).
### 2026-12-11 09:41: E7 committed; every part-1 dataset is in

- **Committed** (the user: "Yes, commit E7"), local only: e6c2516 raw data (37 folders, 284 files), e97cdee tooling (runs/order-e7-points.txt, start-e7.ps1, wait-idle-e7.ps1, e7-preview.sha256, commit-e7.sh, collect.py's no-points guard), 2770dba outputs (run.sh on the clean tree; all 44 files = the preview; MANIFEST clean at e97cdee). Tree clean, no remote.
- **E0 to E7 are all committed.** No dataset is queued and no watcher runs, so the laptop and GPU are free. Next, each commit with the user's OK: repro install (repro/install.ps1 waited for this commit), the E6/E7 write-up fills, then the e-mail rewrite and the publish steps.

### 2026-12-11 23:50: write-up filled for E6 and E7; a fourth bugcheck found (2026-12-10)

- **Filled** (the user: "Fill the write-up"), workspace only: writeup/README-draft.md and writeup/post-draft.md now cover E0-E7 from the committed e6.md, e7.md and e7-attempts.csv. `checks/fills.py` prints "none left" (no FILL, no Liquid braces). Counts: 170 runs with run.json, 132 VALID, 38 INVALID (E7 16: 4 never started, 10 spilled, 2 confirming probes at 7,801 MiB), 11 STOPPED (10 in a clone; 9 gate refusals, one in E6), 2026-12-03 to 12-10 UTC, eight days.
- **Reworded** the three sentences that handed E6 a hypothesis it can't test (E1's SM clock, E2's TTFT/TPOT trade, E4's `maxseqs-15`), and the post's three matching ones: E6 traces only the default at c = 1 and 16, and E2 shows no TTFT/TPOT difference at M2 x W1 c = 1 or 16.
- **Defaults taken, confirmed 23:5x by the user ("Keep all three"):** the headline keeps its four numbers, with one E6/E7 paragraph under it; E6 is reported as tables, no chart (v1.5 plans no plot); the post's "What's next" keeps only the datacenter GPU.
- **Checks:** numcheck.py now reads e6.md, e7.md and e7-attempts.csv (CSV commas split as fields); new writeup/checks/e6e7.py recomputes the counts, the KV estimates (6,592; 5,838 -> 5,824), the 1 MiB overshoot, E1's per-token times and the bytes ratio (1.0833). derived.py, deltas.py, rates.py, e4e5.py unchanged and passing. notes.md has E6/E7 source rows; checklist items ticked.
- **Fourth bugcheck, not recorded before:** System log event 1001, "The bugcheck was: 0x0000010e (0x2d, ...)" = VIDEO_MEMORY_MANAGEMENT_INTERNAL, dump C:\WINDOWS\Minidump\121026-22750-01.dmp (admin-only, not read); event 6008, unexpected shutdown at 18:01 IST 2026-12-10; back up 19:11 IST (events 41, 6005, 6009). No run or test folder from 10:00 to 14:59 UTC, so between sessions, about 4.5 h before E6 began; no other 1001/41/6008 since 2026-12-07 02:00. The README limitation now says four bugchecks, 2026-12-05 to 12-10; two named the NVIDIA driver (0x116, 0x50).
- **Nothing committed or published.** Backups of the drafts before the fill: scratchpad 929876114922/e6c/*.before-fill.md.

### 2026-12-12 00:05: reproduce-it scripts installed in the workspace; their commit is ready
- **User:** "Yes, install them".
- **Tests first:** repro/install.ps1 -DryRun passed its checks (37 committed E7 folders, clean tree, the live files match repro/harness/BASE.sha256); repro/test-repro.sh ALL PASS (A1-A6: outputs equal HEAD's the author's way and from a clone, a clone elsewhere refused, sync.sh both ways, make_order_e7 reproduces the 14 fit probes); repro/test-repro.ps1 ALL PASS (B1-B5: both parse, run-order.ps1 -DryRun lists the same 6 runs in both layouts and from \\wsl.localhost, run.ps1 stops at its argument check in both layouts).
- **Installed 23:59 Dec 11:** analysis\run.sh, bench\sync.sh, bench\make_order_e7.py, run.ps1, run-order.ps1; the old copies are in repro\harness\backup-20261211T235959.
- **diag/commit-repro.sh** makes two local commits: the five scripts (pinned by sha256, old and new) and itself; then analysis/run.sh on the clean tree, where every output must equal HEAD's except data/derived/MANIFEST.json, with this log. Dry run on a clone (scratchpad 929876114922/e6c/dry-repro.sh): both commits made, only MANIFEST.json changed (the clone's model-bytes.json differs only in the model folder path, as before), 129 s. Waits for the user's OK.

### 2026-12-12 00:08: reproduce-it scripts committed
- **User:** "Yes, commit". diag/commit-repro.sh made two local commits: b589905 (analysis/run.sh, bench/sync.sh, bench/make_order_e7.py, win/run.ps1, win/run-order.ps1 and the script itself) and 40d9a17 (analysis/run.sh rebuilt the outputs on the clean tree: only data/derived/MANIFEST.json changed; with this log up to 00:05). Tree clean, no remote; the five files' sha256 equal the installed drafts'.
- writeup/notes.md: the "Reproduce it" item is ticked and the repo line says 40d9a17; the README draft's comment on that section names b589905.

### 2026-12-12 00:15: commit e-mail rewritten; the write-up goes into the repo
- **User:** "Yes go ahead with all three" (the write-up commit, the e-mail rewrite, then create the repo, push and turn on Pages).
- **Checks first:** writeup/checks/privacy.sh: 31 commits, all with the Gmail address as author and committer; no annotated tags; no commit message names the user; the only address in a tracked file is the GitHub no-reply in this log (a second match is random bytes inside a compressed gpu.csv.gz; decompressed it holds none). The teardown-offer contact details and the account e-mail are in no file or commit message in the history. The rewrite dry run (checks/rewrite-email-dryrun.sh, scratch clone): 31 commits kept tree, dates and message, the 7 tags moved, 0 old addresses in what a push sends, fsck ok.
- **Rewrite (writeup/rewrite-email.sh), 00:12:** the 31 commits now carry Akkshar <57217402+Akkshar@users.noreply.github.com>; every ID changed (HEAD 40d9a17 -> 96ba23a; protocol-v1 d8aea58 -> 17f0221 ... protocol-v1.6 015eb89 -> da2d350); the repo's own user.name / user.email are set, so later commits use the no-reply address. Backup of the old history: mirror ~/serving-worklog-backup-20261211T184245Z.git (filter-branch's refs/original also stay in the repo; neither is pushed). docs/commit-ids.md maps old to new IDs, with trees.
- **Next:** diag/commit-writeup.sh commits docs/commit-ids.md, then README.md and docs/index.md from the drafts (internal comments stripped) with docs/_config.yml and this log; then the public repo Akkshar/serving-worklog, push master and the tags, Pages from master /docs.
