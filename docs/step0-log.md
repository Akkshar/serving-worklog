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
