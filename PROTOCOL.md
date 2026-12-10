# #7 serving worklog: measurement protocol

**Status: v1.6, 2026-12-10** (v1 frozen 2026-12-03). v1.1 changes only the client's connection pool, v1.2 only how E1's roofline counts weight bytes, and v1.3 fixes E4's and E5's design before any of their data. v1.4 fixes part 2, the same study on one MI300X (section 10), before any of its data; v1.5 fixes E6's design (capture, window, steps, categories and measures) before any of its data; v1.6 fixes E7 (the 8B fit question) before its data; see section 13. E1 and E2 were measured with the v1 client, and E3 onwards uses v1.1's.
- Step 0 is complete. Its last *(verify)* item, nsys in WSL2, was settled by E6's plumbing test on 2026-12-10 (v1.5, section 13). Both stacks serve both models at the frozen KV size N without spill, at startup and under load.
- The harness (`bench/`, `win/`) is tested: end to end, the native-client cross-check within 2 %, and the M2 load check. Test runs are in `data/test/`, not committed.
- **Before the first real run:** close Steam (it occupies the dGPU), and save a screenshot of Armoury Crate (GPU mode, Operating Mode, fan setting) to `env/`.
- **v1 is frozen by committing this file, `bench/`, `win/`, `env/` and the step-0 logs to `~/serving-worklog` and creating `FROZEN-v1`.** From then on, runs without `-Test` go to `data/raw/` and count.
- Any later change to this file is a new version, with the change and its reason listed at the bottom.

**Working title:** *Serving on 8 GB: vLLM vs SGLang on an RTX 3070 Ti Laptop.*
**Question:** on one 8 GB consumer GPU, which stack gives more useful throughput at a stated latency target, and why?
**Rule:** never invent a number. Every number in the write-up traces to `data/raw` through a script, and `data/raw` is never edited. This is the same rule as the paper.

---

## 1. Hardware and environment (frozen for the whole study)

| Item | Value | How it's recorded |
|---|---|---|
| GPU | RTX 3070 Ti Laptop, 8 GB, sm_86 | `nvidia-smi -q` → `env.json` |
| Memory bandwidth ceiling | 358 GB/s, measured on AC with gpu-qsim | cited from gpu-qsim's data, not re-assumed |
| Driver / CUDA | driver 592.00 (CUDA 13.1 cap). torch 2.14.x wheels bring their own **CUDA 13.0.3** runtime, so no toolkit install is needed *(confirmed at step 0)*. **v1.3: driver 621.47 (CUDA 13.5 cap) from E4 on; E0–E3 ran on 592.00 (section 13)** | `nvidia-smi`, wheel metadata; from v1.3 also `run.json` per run |
| OS | WSL2 Ubuntu-24.04 (24.04.4 LTS), kernel 6.18.33.2-microsoft-standard-WSL2, Python 3.12.3. Never switch mid-study. Windows 11 build 26200 at step 0 and through E1+E2; **26300 (26H2) from 2026-12-05, so E3 onwards** (Windows Update; found 2026-12-07, section 13) | `uname -r`, `/etc/os-release` |
| WSL resources | 20 threads, 7 GB RAM (default; no `.wslconfig`), 2 GB swap. Raise them only if a stack runs out of host memory, and record the change. **Changed outside the study (found 2026-12-07, section 13):** `memory=9GB`, `swap=8GB` from 2026-12-05 23:51 (most of E3, and E0); `memory=6GB`, `swap=8GB`, `autoMemoryReclaim=dropcache` from 2026-12-07 00:07 (the user's fix for Windows lag), so E4 onwards. Recorded per run from v1.3 | `free -g`, `nproc` |
| Power and GPU mode | AC only. **Armoury Crate GPU Mode = Standard** (MSHybrid/Optimus) for every benchmark session, so the display isn't on the dGPU and no monitor is on the dGPU port. In Ultimate mode Windows apps held ~2.0 GB and only 6030 MiB was free. **Armoury Crate Operating Mode = Manual** (Max TGP 120 W), with the **fan setting recorded and unchanged for the whole study**. Under sustained load the GPU sits at 87 °C with SW thermal slowdown (section 5), so the fan setting directly affects results | `nvidia-smi --query-gpu=display_active,memory.free` at the start of every run; a screenshot of the Armoury Crate settings goes in `env/` |
| **WSL2 GPU memory (measured at step 0, Standard mode)** | `nvidia-smi` shows **8014 MiB free**. CUDA's own budget (`cudaMemGetInfo`) shows **7097 MiB**, and vLLM after its setup sees **6.87 GiB**. **The working ceiling is a Windows `Dedicated Usage` of 7,867 MiB on this card. It is neither `cudaMemGetInfo` nor the physical 8 GiB.** Measured with `ramp-with-spill.ps1` / `vram-ramp.py` on 2026-12-03 at 01:34 IST (zero-filled 64 MiB steps up to 9 GiB):
- `cudaMemGetInfo` reports 7,097 MiB free at start and reaches 0 at ~7,100 MiB allocated. Allocations still land in VRAM after that, until Windows `Dedicated Usage` plateaus at **7,867 MiB** (~7,600 MiB of tensors plus ~250 MiB of CUDA context).
- **Past the plateau, allocations never fail; each new block goes to shared (system) memory.** Shared went 81 → 1,617 MiB while dedicated stayed at 7,867–7,870. `vram-probe.py` allocated 14,912 MiB this way, and `nvidia-smi` showed none of it.
- **Spilled memory is ~10× slower.** Re-touching all 9 GiB ran at 29.8 GB/s effective, against 346 GB/s for a 1 GiB block resident in VRAM. Any spill invalidates a run.
- **Detection** uses the Windows counters `\GPU Adapter Memory(<NVIDIA LUID>)\Dedicated Usage` and `Shared Usage` (logged by `gpu-shared-mem.ps1`). Normal shared levels:
  - 5 MiB idle;
  - ~81–85 MiB with any CUDA process (pinned host buffers);
  - SGLang adds a fixed +34 MiB step at the end of startup (117 → 151). The step appeared at 5,967 and at 7,389 MiB dedicated alike, so it is not a spill.
- The stacks size memory from `cudaMemGetInfo`, so their defaults leave ~770 MiB of real VRAM unused. That's their behaviour, and the protocol keeps it except where a stack can't load a model. Qwen3-8B on SGLang at 0.93 peaked at 8,013 MiB, above the plateau, and shared rose 117 → 231: a real spill | `vram-probe.py`; `gpu-shared-mem.ps1` at 1 Hz in every run |
| Stacks | vLLM **0.34.0** (torch 2.14.0, flashinfer 0.7.3) and SGLang **1.0.0** (torch 2.14.1, sglang-kernel 0.4.11, flashinfer 0.7.4), in **separate venvs** (`.venv-vllm`, `.venv-sglang`) because their torch pins differ. Installed 2026-12-02; frozen at v1 | `uv pip freeze` per venv → `env/freeze-*.txt` |
| JIT toolchain | SGLang 1.0.0 compiles its own kernels (RoPE, QK-norm) and FlashInfer's at startup, so it **needs nvcc**. Each venv pins pip `nvidia-cuda-nvcc`, `nvidia-cuda-crt` and `nvidia-nvvm` to **13.0.88**; the install had brought 13.5.37, which is over the driver's 13.1 limit. Each server runs with `CUDA_HOME=~/serving-worklog/toolchain/cuda-<venv>` (a standard-layout symlink shim from `make-cuda-shim.sh`), `PATH=<venv>/bin:$CUDA_HOME/bin:$PATH` (for ninja) and `MAX_JOBS=4`. JIT builds are cached in `~/.cache/sglang/.cache/flashinfer` and `~/.cache/vllm`. The first start of each is slower, so runs only start after a warm start | `fix-nvcc-13.0.sh`, `make-cuda-shim.sh` → `env/` |
| Models | pinned by Hugging Face revision hash | `run.json` |

The repo lives on WSL ext4 (`~/serving-worklog`), never under `/mnt/c` or OneDrive.

**Downloads need your OK first:** both stacks, the models and Nsight Systems if missing. Step 0 lists each with its size before fetching.

## 2. Models

Weights, KV cache, activations and CUDA graphs must all fit. The stacks plan against `cudaMemGetInfo` (~6.9 GiB), and the hard limit is a Windows `Dedicated Usage` of 7,800 MiB with no spill (section 1; section 7, condition 7).

| ID | Class | Pick (step 0, 2026-12-02) | Why |
|---|---|---|---|
| M1 | ~1.5–2B dense, BF16 | **Qwen/Qwen3-1.7B** @ `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, 3.78 GB. 28 layers, 8 KV heads × 128, tied embeddings | Unquantized baseline with room for KV cache. A 4B model in BF16 is ~8 GB and does not fit |
| M2 | 7–8B dense, 4-bit AWQ | **Qwen/Qwen2.5-7B-Instruct-AWQ** @ `b25037543e9394b818fdfca67ab2a00ecc7dd641` (chosen 2026-12-03). 5.58 GB download, 5.19 GiB weights. 28 layers, **4 KV heads × 128**, untied embeddings. FP16, so its KV cache is FP16 at **57,344 B per token**. AWQ 4-bit | The realistic "big model on 8 GB" case. Needs Standard GPU mode |

**Why not Qwen3-8B-AWQ (the original M2 pick)?** At step 0 it **didn't start on either stack's defaults under WSL2**. Its 5.7 GiB of weights plus vLLM's 0.53 GiB of activations and 0.6 GiB of CUDA graphs already exceed the 6.87 GiB budget, and SGLang's automatic fraction left no KV at all. Trimmed (KV = 4096 tokens), SGLang served it with 0.00 GB to spare and **spilled ~114 MiB** into shared memory. It's kept on disk (`@ 4da05a8edb55c6046cce958586c33b61da07bb79`), and "what it takes to fit an 8B model on 8 GB under WSL2" becomes a write-up section (E7), not a sweep model. E7 (v1.6, section 13) answers it on the study's harness: model **M4** = Qwen/Qwen3-8B-AWQ @ `4da05a8edb55c6046cce958586c33b61da07bb79`, used by E7 only.

Not used: Qwen3.5 models are hybrid (3 linear-attention layers per full-attention layer) and multimodal. That changes the KV-cache math, so Qwen3.5-2B is a possible later experiment (not scheduled), not M1. Llama checkpoints are gated (they need a Hugging Face login), so they're out.

Both stacks must load the **same checkpoint**. Record which quantized-matmul kernel each one picks (for example awq_marlin) from the server log.

## 3. Server configuration

The same limits apply on both sides. Use defaults everywhere else, and record them.

| Setting | vLLM | SGLang |
|---|---|---|
| Launch | `vllm serve <model>` | `python -m sglang.launch_server --model-path <model>` |
| Context length | `--max-model-len 4096` | `--context-length 4096` |
| Memory fraction | Set per model at step 0 and recorded. 0.90 is **not** usable under WSL2: 0.90 × 8 GiB = 7.2 GiB is more than the 6.87 GiB budget. The default (unset) is 1.0 with the extensible KV cache, otherwise 0.92, which also exceeds the budget once the KV size is fixed. So when `--kv-cache-memory-bytes` is set, `--gpu-memory-utilization` must be ≤ 0.85 | `--mem-fraction-static`. Its automatic value (0.504 on this GPU) is too low for M2, and it's a fraction of the **pre-load available memory** (~6.9 GB), not of 8 GiB. Set it explicitly |
| **KV-cache size (fixed)** | `--kv-cache-memory-bytes N × bytes per token` (M1 114,688; M2 57,344). This turns the extensible KV cache off | `--max-total-tokens N` |
| Max concurrent sequences | `--max-num-seqs` (default, recorded) | `--max-running-requests` (default, recorded) |
| Prefix caching | default (on) | default (RadixAttention on) |
| Seed | `--seed 0` | `--random-seed 0` |

- **KV-cache capacity is fixed to the same N tokens on both stacks.** At step 0, with each stack's own memory setting (vLLM 0.65, SGLang 0.60), the two reported **6,656** and **7,967** tokens, 18% apart. That gap would decide results on its own. Both stacks have a flag that sets the size exactly (rows above), so we use those flags rather than tuning fractions until the sizes are close.
  - KV bytes per token = 2 (K, V) × KV heads × 128 × 2 bytes × layers. M1 (Qwen3-1.7B: 8 heads, 28 layers) = **114,688 B**; M2 (Qwen2.5-7B-AWQ: 4 heads, 28 layers) = **57,344 B**. Qwen3-8B-AWQ (8 heads, 36 layers) would be 147,456 B.
  - vLLM's step-0 log matches this: 104 blocks = 6,656 tokens in 0.71 GiB. SGLang's log matches too: 4096 tokens of Qwen3-8B = K 0.28 GB + V 0.28 GB.
  - N is chosen in Standard mode, once per model:
    1. **Each stack's spill-free capacity.**
       - vLLM: its automatic (extensible) KV size at defaults. vLLM gets it by profiling peak activation and CUDA-graph memory against `cudaMemGetInfo`. If vLLM can't start at defaults (M2), it contributes no capacity.
       - SGLang: the KV tokens at the largest `--mem-fraction-static`, in 0.01 steps, whose startup peak Windows `Dedicated Usage` is ≤ 7,700 MiB. That leaves 100 MiB under the validity limit for runtime activations.
       - SGLang's automatic fraction (0.504 here) is a static heuristic, not a profile. With Qwen3-8B-AWQ it left no KV at all ("Raise --mem-fraction-static above 0.832"), so it isn't used.
    2. **N** = 90% of the smaller capacity, rounded down to a multiple of 64. Both stacks get the same N.
    3. **Flags.**
       - vLLM: `--kv-cache-memory-bytes` (N × bytes per token) with `--gpu-memory-utilization 0.85`.
       - SGLang: `--max-total-tokens N` with a fixed `--mem-fraction-static` that holds it.
       - Both live in `bench/servers.sh`.
    4. **Verify** both stacks at exactly N with `check-with-spill.ps1` before freezing.

    **Frozen at step 0 (2026-12-03, Standard mode):**

    | | vLLM capacity | SGLang capacity | **N** | vLLM flags | SGLang flags |
    |---|---|---|---|---|---|
    | M1 | 12,800 (automatic) | ≥ 24,124 (0.85, peak 7,389 MiB) | **11,520** | `--kv-cache-memory-bytes 1321205760 --gpu-memory-utilization 0.85` | `--max-total-tokens 11520 --mem-fraction-static 0.75` (1.33 GB left after graphs) |
    | M2 | none (defaults fail: "No available memory for the cache blocks") | 8,862 (0.85, peak 7,689 MiB; 0.86 peaked at 7,781) | **7,936** | `--kv-cache-memory-bytes 455081984 --gpu-memory-utilization 0.85` | `--max-total-tokens 7936 --mem-fraction-static 0.85` (0.00 GB by `cudaMemGetInfo`; real peak 7,639 MiB, 228 MiB under the ceiling) |

    Verified at exactly N, with exact log lines:
    - M1: vLLM `GPU KV cache size: 11,520 tokens`, peak 5,975 MiB; SGLang `#tokens: 11520`, peak 5,967 MiB.
    - M2: vLLM `GPU KV cache size: 7,936 tokens`, serving at ~7,351 MiB; SGLang `#tokens: 7936`, peak 7,639 MiB.

    **vLLM M2 load-time spill.** vLLM's AWQ→Marlin weight repack on M2 briefly needs ~3.4 GB beyond the loaded weights. Dedicated hit 7,998 MiB and shared 1,825 MiB for ~4 s at load, then shared went back to its normal 85 MiB before serving. That's why condition 7 judges the measured window, not startup.
- **Startup log lines to parse:**
  - vLLM: `GPU KV cache size: 6,656 tokens`, `Using FLASH_ATTN attention backend`, `Model loading took 3.22 GiB`, `torch.compile took …`;
  - SGLang: `KV Cache is allocated. dtype: torch.bfloat16, #tokens: 7967`, `Attention backend not specified. Use flashinfer backend by default.`, and the `server_args={…}` dump, which lists every resolved default.
- **Free-memory readings disagree under WSL.** In Ultimate mode vLLM read `6.87/8.0 GiB` free while `nvidia-smi` showed 5,659 MiB free; in Standard mode, 6.87 GiB vs 8014 MiB. Validity condition 6 uses `nvidia-smi` for the floor and the Windows shared-usage counter for spill (section 1).
- **Defaults resolved on this GPU at step 0 (M1).** They're recorded per run, because they can change with the model and the free memory:

  | | vLLM 0.34.0 | SGLang 1.0.0 |
  |---|---|---|
  | Attention backend | **FLASH_ATTN** (prebuilt, no JIT) | **flashinfer** (JIT) |
  | Sampling | — | flashinfer |
  | CUDA graphs | 51 piecewise + 35 full sizes, torch.compile | decode batches **1, 2, 4, 8 only**; prefill "breakable" up to 2048 tokens |
  | Scheduler | chunked prefill on, **`max_num_batched_tokens 2048`, `max_num_seqs 256`** (vLLM's `vllm serve` defaults for GPUs under 70 GiB, from `engine/arg_utils.py`), prefix caching on | `fcfs`, `chunked_prefill_size 2048`, `max_prefill_tokens 16384`, `max_running_requests 2048`, `page_size 1` |
  | AWQ kernel (M2) | `MarlinLinearKernel for AutoAWQMarlinLinearMethod` | `awq_marlin` ("convertible to awq_marlin during runtime") |
  | Sampling defaults | from `generation_config.json` (`--generation-config auto`) | from `generation_config.json` (`--sampling-defaults model`) |
  | Startup to ready (first / JIT) | 86 s | 122 s (prefill graph capture with JIT took 76.8 s) |

  SGLang captures decode CUDA graphs only up to batch 8 here, so at concurrency above 8 it decodes without graphs. E4's "CUDA-graph max batch" knob targets exactly this.
- **Attention backend control (E4):** the two defaults differ (FLASH_ATTN vs flashinfer). The shared options are FLASHINFER (vLLM `--attention-backend FLASHINFER`, SGLang default) and Triton (vLLM `TRITON_ATTN`, SGLang `--attention-backend triton`). The control runs both stacks on FlashInfer.
- **Warm-up:** wait for "ready" (`/v1/models` answers), then send 20 warm-up requests. They use the workload's input length, an output capped at 64 tokens, and concurrency min(8, the sweep's largest c). They're logged with `phase=warmup` and excluded from every metric. torch.compile and CUDA-graph capture happen at startup. Startup time is recorded in `run.json` but is not part of the performance results.

## 4. Load generator

**The primary client is our own `bench/client.py`.** It's an async streaming client that hits the OpenAI-compatible `/v1/completions` endpoint, so the same code measures both stacks. Per request, it logs:
- the send time and the time of every streamed chunk;
- prompt and completion token counts, from the final `usage` chunk that `stream_options: {"include_usage": true}` adds. Both stacks were confirmed at step 0: `prompt_tokens 7, completion_tokens 32` for a 32-token `ignore_eos` request. SGLang doesn't send it unless asked (`stream_response_default_include_usage False`), so the client always asks;
- the status.

**Connections (v1.1):** one aiohttp session per run. Pooled connections expire after 2 s idle (`POOL_KEEPALIVE_S`), under both servers' 5 s keep-alive, so a request never picks up a connection the server is closing (section 13). `summary.json` records `client_version`.

**Prompts** are random token IDs from a fixed seed, drawn uniformly from the tokenizer's regular vocabulary (no special tokens). They're **sent as token-ID arrays**, which both stacks' `/v1/completions` accept, so no decode/re-encode round trip can change their length. Each request's `usage.prompt_tokens` is checked against the intended length (condition 4). Prompts depend on (seed, workload, point), so both stacks get identical prompts and no two points share any. W4's shared prefix depends on the seed only.

**Output length:** every request uses `max_tokens = output length` and `ignore_eos = true`, so each one generates exactly that many tokens.

**Sampling: greedy and neutral, sent explicitly in every request.** The values are temperature 0, top_p 1, top_k −1, min_p 0, repetition, frequency and presence penalties off. Without them both stacks fill the missing fields from the model's `generation_config.json`. For Qwen2.5-7B that adds repetition_penalty 1.05, top_k 20 and top_p 0.8, and SGLang logs "Using default chat sampling params from model generation config". Penalties cost compute and change outputs. The native cross-check clients are given the same values.

**The native clients (`vllm bench serve`, and `python -m sglang.benchmark.serving`, which replaced `sglang.bench_serving` in SGLang 1.0.0) are a cross-check only.** Their random-length flags work in opposite directions. This was confirmed from the help text and the source at step 0:

| | vLLM 0.34.0 `bench serve` | SGLang 1.0.0 `benchmark.serving` |
|---|---|---|
| `--random-range-ratio r` samples lengths from | [L·(1−r), L·(1+r)] | [L·r, L] (`compute_random_lens`) |
| Default r | 0.0, which gives a **fixed** length L | 0.0, which gives a **uniform 1…L** length |
| Fixed length L needs | `--random-range-ratio 0` | `--random-range-ratio 1` |
| Ignore EOS | off by default; pass `--ignore-eos` | on by default (`--disable-ignore-eos` turns it off) |

That's why they aren't used for results.

**Cross-check:** for each stack version, run one operating point (W1, c=8, 64 requests) with both clients, using the fixed-length settings above, via `run.ps1 -Crosscheck`.
- Order on one server: our client (after warm-up), then the native client, then ours again, so drift is bracketed.
- **Pass rule:** the native output throughput and median TPOT must each be within 5% of the mean of our two runs, or our client is wrong and gets fixed. `bench/crosscheck.py` writes `crosscheck.json`.
- SGLang uses `--dataset-name random-ids`, because its `random` dataset downloads ShareGPT for prompt text.
- The native clients send text, not token IDs, so their prompt lengths can differ slightly after re-tokenization. That's why TTFT is shown but not gated.

### Workloads

| ID | Shape | Input tokens | Output tokens | Notes |
|---|---|---|---|---|
| W1 | Chat | 256 | 256 | Main workload |
| W2 | RAG | 2048 | 128 | Prefill-heavy |
| W3 | Single-user decode | 128 | 512 | Concurrency 1 only; the roofline check |
| W4 | Shared prefix | 1024 shared + 128 unique | 128 | Tests prefix caching |

### Load patterns

- **Closed-loop concurrency sweep:** c = 1, 2, 4, 8, 16, 32, 64, always run in full. Requests per point = clamp(8 × c, 32, 256).
  - The server's sequence limits (vLLM 256, SGLang 2048) are never reached here. **The fixed KV cache is the limit.** A point where c × (input + output) > N is **KV-limited**: the server must queue or preempt, and the write-up marks it as such.
  - KV-limited points: M1 (N = 11,520) for W1 at c ≥ 32 and for W2 at c ≥ 8; M2 (N = 7,936) for W1 at c ≥ 16 and for W2 at c ≥ 4.
  - This replaces v0's "stop at the server's sequence limit". In the step-0 load check, M2 W2 at c=16 queued for a ~25 s median TTFT.
- **Open-loop Poisson sweep** (for goodput only): rates picked after E2 so they bracket the point where latency starts to blow up. Use 6 rates, 200 requests each, with a fixed arrival seed.

## 5. Metrics

| Metric | Definition |
|---|---|
| TTFT | From the request being sent to the first content chunk. Report p50 and p99 |
| ITL | The gap between consecutive content chunks. Report p50 and p99 |
| TPOT | (end-to-end latency − TTFT) ÷ (output tokens − 1), per request. Report p50 and p99 |
| Throughput | Output tokens per second over the measured window (first send to last finish) |
| Goodput | Completed requests per second that meet **both** SLOs |
| SLOs | Chat (W1, W4): TTFT p99 ≤ 1000 ms **and** TPOT ≤ 50 ms (≈20 tok/s per user). RAG (W2): TTFT ≤ 2000 ms, TPOT ≤ 50 ms. These are fixed now, before seeing any data |
| Chunks per request | Reported next to ITL. ITL is measured per streamed chunk, and vLLM sometimes packs several tokens into one chunk under load: 246.5 chunks per 256-token request at c=8 in the harness test, against 256.0 for SGLang. So TPOT, not ITL, is the per-token latency used for SLOs and comparisons |
| Thermal context | Per point, from `telemetry.csv` (`bench/points.py`):<ul><li>**throttle share:** the fraction of samples whose `clocks_event_reasons` include SW thermal `0x20`, HW slowdown `0x8`, HW thermal `0x40` or power brake `0x80`;</li><li>mean SM clock and peak temperature.</li></ul>In the step-0 harness tests, every point reached **87 °C** within ~30 s and **79–86 % of samples were thermally throttled**, even at c=1. Mean SM clock fell from ~1,540 to ~1,300 MHz between back-to-back passes, and throughput fell 7–8 %, while the memory clock held at 6,150 MHz. **Results on this laptop are thermally limited steady states**, and the write-up says so |
| Roofline fraction (W3) | Measured batch-1 decode tok/s ÷ (358 GB/s ÷ bytes read per decode step). **Bytes per step (v1.2)** = the weight bytes one decode step reads, taken from the safetensors headers by script (`analysis/weights.py`): every tensor except the input-embedding table, of which a step reads one row, with the LM head counted once whether tied or untied; plus the KV-cache bytes read at the current context. Report it as a range from the start to the end of decode (context = input length → input + output length). v1's figure, which counted every tensor on disk, is reported next to it (section 13) |
| Telemetry | `nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu,clocks_event_reasons.active --format=csv -lms 1000`. Field names confirmed on driver 592 at step 0; `0x1` = idle. **Plus, on Windows:** `gpu-shared-mem.ps1` logs every adapter's `\GPU Adapter Memory(*)\Dedicated Usage` and `Shared Usage` at 1 Hz. The NVIDIA adapter is the one whose dedicated usage tracks `memory.used` |

## 6. Experiments

| ID | What | Models × workloads | Output |
|---|---|---|---|
| E0 | Sanity: each stack answers, the chat template is applied, and greedy outputs are coherent. Report the share of 20 prompts whose first 32 greedy tokens match between stacks. A low match rate means a config problem, not a result. Qwen3 chat thinks by default (`<think>…</think>`); E0 sends `chat_template_kwargs: {"enable_thinking": false}`. At step 0, with thinking on, both stacks gave identical greedy chat output on M1 Not a performance run: nothing is timed, and section 7's validity conditions don't apply (v1.3) | M1, M2 | pass/fail plus the match rate |
| E1 | Batch-1 decode vs roofline | M1, M2 × W3 | tok/s and % of ceiling |
| E2 | Throughput vs latency curves | M1, M2 × W1, W2, concurrency sweep | Curves plus a table |
| E3 | Goodput at the SLO | M1, M2 × W1, W2, Poisson sweep | Max goodput per stack |
| E4 | Knobs, one at a time from the default, on M2 × W1 (v1.3, section 13): KV cache 4,224 tokens (about N/2), at most 15 running sequences, chunked-prefill budget 1,024 / 4,096, CUDA-graph max batch (vLLM down to 8, SGLang up to 64), vLLM on FlashInfer (the same-attention-backend control), and an FP8 KV cache. Memory fraction is replaced by the KV-size knob. The four pairs that spilled in their plumbing test (vLLM FlashInfer and FP8, SGLang chunk 4,096 and graphs to 64) get one formal repeat | M2 × W1, concurrency sweep | Change vs an in-session default |
| E5 | Prefix caching on (both defaults) vs off (v1.3, section 13) | M2 × W4, concurrency sweep | TTFT and throughput change |
| E6 | Where time goes (v1.5, section 13): M2 × W1 at `default`, c = 1 and c = 16, both stacks. Each is traced twice with Nsight Systems: at CUDA-graph node level (kernel time shares) and at graph level (step timing). A capture is 1,024 forward steps, cut into steps at a per-step marker. The fallback is each server's torch profiler | M2 × W1, c = 1 and 16 | Kernel time share for attention, GEMM, sampling and other; step time; GPU busy and idle; the gap between decode steps; tracing's cost |
| E7 | Does an 8B model fit? Qwen3-8B-AWQ (M4) under WSL2 (v1.6, section 13): a fixed grid of 7 server configurations per stack, each probed with one W1 c = 4 run; the smallest that fits with no spill, by a pre-registered preference order; the KV tokens left over (estimated, then probed once); and W3 (c = 1) and W1 (c = 4) at that configuration, 3 repeats. Step 0's five tries are included as data (section 2) | M4 × W1 (probes); M4 × W3, W1 (points) | Fit table, the choice, KV left over, two points per stack beside M2's |

## 7. Run order, repeats and validity

- **One run** = start the server → warm up → one sweep (one workload, one pattern) → stop the server. The server is restarted for every run.
- **Repeats:** 3 per cell. The stack order alternates across repeats (r1: vLLM→SGLang, r2: SGLang→vLLM, r3: vLLM→SGLang).
  - **The sweep direction also alternates:** concurrency (or rate) ascending in r1 and r3, descending in r2. The GPU heats through a run (see thermal context, section 5), so a fixed ascending order would always measure the high-concurrency points hottest.
  - Cells are run in a fixed, pre-written order (`runs/order.txt`), so no choice is made after seeing data.
- **Cooldown gate:** a run starts only when GPU temperature ≤ T_start. T_start = the idle temperature measured at step 0 + 5 °C = 45.0 + 5 = **50 °C** (Standard mode; mean of 293 samples at P8, 2026-12-03). The idle temperature itself wanders between 41 and 48 °C with CPU heat on the shared heat pipes, so the gate is checked as the mean of the last 10 one-second samples.
- **A run is VALID only if all of these hold:**
  1. AC power at the start and the end;
  2. no other compute process on the GPU and no campaign process, checked at start and end, and no Windows app on the dGPU.
     - Compute processes: WSL `nvidia-smi --query-compute-apps`.
     - Windows apps: the Windows `nvidia-smi` process table, recorded in `win.json`. The Steam client sits on the dGPU as a C+G process even with no game running (seen in the first harness test), so **Steam is closed for benchmark sessions**.
  3. the cooldown gate was met;
  4. every request completed with exactly the expected output tokens;
  5. zero client errors or timeouts;
  6. Standard GPU mode (`display_active = Disabled`), with free VRAM at start ≥ **7914 MiB** (the step-0 value of 8014 − 100, from WSL `nvidia-smi`);
  7. **no spill while measuring**, judged on the NVIDIA adapter's Windows counters, logged at 1 Hz. The measured window runs from the end of warm-up to the end of the client. In it:
     - `Dedicated Usage` stays below **7,800 MiB**, 64 MiB under the measured 7,867 MiB plateau;
     - `Shared Usage` stays within 16 MiB of its value at the end of warm-up;
     - that warm-up-end value is ≤ 160 MiB, the stacks' normal resident level (vLLM ~85, SGLang ~151). So nothing that spilled during startup is still spilled.

     Startup peaks are recorded in `run.json` but don't decide validity (see vLLM's M2 load-time spill in section 3). `bench/validate.py` applies all seven conditions.

  Otherwise the run is INVALID. It is kept and listed in the write-up, never deleted, and re-run.
- **Never during a paper campaign.** Before each session, check:

  ```powershell
  Get-CimInstance Win32_Process | ? CommandLine -match 'chain\.py|campaign\.py'
  ```

  If anything shows up, don't start.

### Data layout

```
<run_id>                 <UTC time>-<stack>-<model>-<workload>[-<experiment>-<knob>]-r<repeat>; the knob part only
                         in E4/E5 runs (v1.3)
data/raw/<run_id>/       run.json (config, preflight, harness sha256s, validity), win.json (AC, campaign check,
                         Windows GPU apps), server.log, requests.jsonl (one line per request, warm-up included and
                         marked), summary.json + client.log (the client's own check), telemetry.csv (nvidia-smi 1 Hz),
                         win-gpu-mem.csv (Windows Dedicated/Shared Usage 1 Hz); cross-check runs add native.json,
                         native.log, after/, crosscheck.json
data/test/<run_id>/      same layout: every run made before the FROZEN-v1 marker exists, and every -Test run.
                         Never used for results
data/e0/<run_id>/        E0 (section 6): run.json, server.log, responses.jsonl (the 20 chat replies, with logprobs),
                         client.log. Written by e0/run-e0.sh; not performance runs, so no telemetry or validity
data/derived/            produced only by analysis/*.py
docs/img/                produced only by analysis/plot_*.py
runs/order-*.txt         the pre-registered run orders: order-e1e2.txt, order-e3.txt, order-e4e5.txt (v1.3)
bench/                   client.py, run.sh, servers.sh (frozen server flags and N), validate.py, crosscheck.py,
                         env_snapshot.py, sync.sh. Edited in OneDrive\Desktop\GPU\bench and mirrored before every run
win/                     run.ps1, gpu-shared-mem.ps1, check-with-spill.ps1, ramp-with-spill.ps1 (run from Windows)
```

**Running one cell:** `pwsh -File run.ps1 -Stack vllm -Model M2 -Workload W1 -Concurrency 1,2,4,8,16,32,64 -Repeat 1`. `run.ps1` does the campaign and AC checks and starts the Windows memory logger. `bench/run.sh` does the GPU preflight, the cooldown gate, server, client and stop. `bench/validate.py` writes the verdict into `run.json`.

## 8. Analysis rules

- Each cell reports the **median of the 3 repeats plus the min–max range**.
- **A difference counts only if it exceeds 10% and the ranges don't overlap.** The laptop drifts about 10% between back-to-back runs (gpu-qsim measurement). Anything smaller is reported as "no clear difference".
- No cherry-picking. Every experiment in section 6 is reported, including the ones where a stack loses or a knob does nothing.
- Each number in the README links to the script and raw run that produced it.

## 9. Budget

This is a rough guess, to be replaced by step-0 timings. One run takes 10–20 min, and E1–E5 come to about 40–50 runs, so roughly **10–15 h of GPU time** plus about 10 h of scripting and writing. Runs can go unattended overnight if no game or chain is running.

## 10. Part 2: one MI300X (v1.4)

**Scope.** Part 2 is the same study on one AMD Instinct MI300X, paid for with AMD Developer Cloud credit. Sections 1–9
describe the laptop and stay as they are. This section gives only what part 2 changes; anything it doesn't mention
follows part 1's rule. Section 13 (v1.4) lists each change with its reason.

**Question.** Part 1's question, on a datacenter GPU: which stack gives more useful throughput at the stated SLOs, and
why?

### 10.1 Platform

| Item | Value | How it's recorded |
|---|---|---|
| GPU | 1 × MI300X (192 GB) on a single-GPU VM of AMD Developer Cloud, which runs on DigitalOcean with ROCm installed | `bootstrap.sh`: `env.txt`, `amd-smi static` → `data/mi300x-step0/` |
| ROCm, amdgpu driver | The VM's, read at step 0 and pinned. `run-linux.sh` refuses any other (exit 3). Both images support amdgpu 30.30.0–31.50.0 (10.2) | `step0.json`, `pins.json`, every run.json |
| NUMA balancing | `kernel.numa_balancing` = 0, pinned in this version, as AMD's MI300X system-optimization guide recommends for most applications. Step 0 sets it and keeps it across a reboot; a run on any other value is refused (exit 3) | `numa.txt`, every run.json |
| Bandwidth ceiling (E1) | Measured at step 0 by `harness/bandwidth.py` in the vLLM image. Method: device copies of 2 and 8 GiB, 11 each; the first is dropped and the median of the other 10 is taken; GB/s = 2 × bytes ÷ time. E1 uses the 8 GiB figure. This is gpu-qsim's method, which gave the laptop's 358 GB/s. The spec sheet's figure isn't used | `bandwidth.json` |
| Servers | Docker, each image pinned by digest. AMD's ROCm container flags: `--ipc host --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined --device /dev/kfd --device /dev/dri`. `--network host`, with the server bound to 127.0.0.1, so no port mapping sits in the measured path and the port isn't public | run.json `image` |
| Client | `bench/client.py` v1.1, unchanged, in a venv on the VM: aiohttp, numpy and tokenizers, at the laptop's versions | `client-venv-freeze.txt` |

### 10.2 Stacks

- **Images,** pinned by digest in this version (looked up 2026-12-08). Step 0 reads each image's stack, torch and
  HIP versions (`images.json`).
  - vLLM: `rocm/vllm@sha256:380efeed0d5fa65fc044253adc1ce53a04907d1202b30fb36e175370ee39a003`
    (tag `rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0`): vLLM 0.32.0, ROCm 10.2.0, torch 2.14.0.
  - SGLang: `lmsysorg/sglang-rocm@sha256:ef2b3c755c3cb398d161a5f75663daca56fc54f41f46881b879d33c283f2205d`
    (tag `v1.0.0-rocm10-mi30x-20261208`): SGLang from `main` at `994642f`, ROCm SDK 10.0.0, torch 2.11.0.
    SGLang's MI300 images are nightly builds; this is the ROCm 10 build of 2026-12-08, so both stacks run on ROCm 10.
- **Driver.** Both images' ROCm releases support amdgpu drivers 30.30.0–31.50.0 (AMD's compatibility matrices:
  ROCm 10.0.0 lists 30.10.0–31.50.0, and ROCm 10.2.0 lists 30.30.0–31.70.0). If the VM's driver is outside that
  range, or an image can't serve either model in step 0's KV probe, part 2 stops before the pilot: another image
  is a new version.
- **Versions:** they aren't part 1's (vLLM 0.34.0, SGLang 1.0.0). So part 2 compares the two stacks with each other
  on MI300X. One flag is spelled differently because of it: E5's vLLM switch (10.4).
- **Laptop against MI300X:** a comparison across platforms is descriptive. It names the versions and the hardware,
  and section 8's rule isn't applied to it.

### 10.3 Models

| ID | Pick | Why |
|---|---|---|
| M2 | Qwen2.5-7B-Instruct, the laptop's M2. It runs as the AWQ checkpoint (part 1's revision `b25037543e9394b818fdfca67ab2a00ecc7dd641`) if both stacks start on it in step 0's KV probe, and otherwise as the BF16 checkpoint `Qwen/Qwen2.5-7B-Instruct` on both (revision `a09a35458c702b33eeacc393d103063234e8bc28`). The write-up says which. KV 57,344 B per token either way | Continuity: each stack's MI300X numbers sit beside its laptop numbers |
| M3 | Qwen/Qwen3.8-27B, BF16. 27.8B parameters, 55.6 GB; Apache 2.0; released 2026-08-05. Revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, `main`'s head on 2026-12-07 and 2026-12-08 | A model that startups serve and that fits one MI300X. On 2026-12-07 it led Hugging Face downloads among such models (4.3M in 30 days, plus 5.8M for its FP8 repo) and had 7 live inference providers there. OpenRouter's most-used open models (the 30 days to 2026-12-06) need 4 or more GPUs |

- **M1 isn't run.** The models decided on 2026-12-07 are M2 and M3.
- **M3 is a hybrid-attention model.** It has 64 layers: 16 full-attention (every 4th) and 48 linear-attention (Gated
  DeltaNet).
  - Full-attention KV: **65,536 B per token** (16 layers × K and V × 4 KV heads × 256 × 2 B).
  - Linear-attention state: **153,944,064 B per sequence**, whatever its length (48 layers × (fp32 SSM 48 × 128 × 128
    × 4 B + conv window 10,240 × 3 × 2 B)).
  - `bootstrap.sh` recomputes both from the pinned revision's `config.json` and stops if they differ from the pins.
- **M3 is also a vision-language model.** Part 2 sends text only.
- **Thinking.** M3 thinks by default, as M1 does. E0 sends `enable_thinking: false` (section 6). The orders send
  token-ID prompts to `/v1/completions`, with no chat template.
- **Same checkpoint:** both stacks load the same one (section 2).

### 10.4 Server configuration

- **Section 3's command:** context 4,096, seed 0, the KV size fixed equal on both stacks, and defaults everywhere else
  (`harness/servers-mi300x.sh`).
  - vLLM's `--gpu-memory-utilization` is left unset, vLLM's default, so the KV probe reads vLLM's own default pool
    (the user's decision, 2026-12-08).
  - SGLang's `--mem-fraction-static` is passed only if the KV probe shows it's needed. The laptop needed it to fit
    8 GB.
- **M2's KV size: section 3's rule, measured on the VM at step 0.**
  - Each stack starts on M2 with no KV flags and logs its capacity.
  - N = 90 % of the smaller capacity, rounded down to a multiple of 64.
  - vLLM gets `--kv-cache-memory-bytes N × 57,344`, and SGLang `--max-total-tokens N`.
- **M3's KV size: the same pool bytes on both stacks** (`mi300x/hybrid-kv-rule.md`). Part 1's rule can't carry over:
  vLLM keeps tokens and sequence states in one shared pool, with no count for either, so "the same N tokens" can't be
  set.
  1. **Probe.** Each stack starts on M3 at its defaults: context 4,096, prefix caching on, no KV flags.
     - vLLM: P_v = its "Available KV cache memory".
     - SGLang: P_s = N_s × 65,536 + (S_s + 1) × 153,944,064, where N_s is its token pool and S_s its state slots (the
       + 1 is SGLang's padding slot). P_s must agree within 1 % with the pool sizes SGLang logs.
  2. **Budget.** B = ⌊0.9 × min(P_v, P_s)⌋.
  3. **SGLang keeps its own default split** (the user's decision, 2026-12-07: "Keep SGLang's split").
     - S = ⌊B × state_s ÷ P_s ÷ 153,944,064⌋ − 1, where state_s = (S_s + 1) × 153,944,064.
     - N = ⌊(B − (S + 1) × 153,944,064) ÷ 65,536⌋, rounded down to a multiple of 64.
  4. **Flags.** vLLM gets `--kv-cache-memory-bytes B`, and SGLang `--max-total-tokens N --max-mamba-cache-size S`.
  - **The bytes are equal; what they hold isn't.** vLLM's pool holds any mix of tokens and states. SGLang's two pools
    are fixed, and with the radix cache on, at most S // 3 requests run at once. Where that cap binds, the cells are
    reported as slot-limited, and the split isn't tuned.
  - **Checks.** `bootstrap.sh` stops if `config.json` lacks a field the arithmetic needs, or if a capacity line is
    missing from either log. The pilot's run.json `kv_logged` must show SGLang's N and S exactly, and vLLM's pool
    within 1 % of B.
  - **Fallback**, chosen before the chain and only if a check fails:
    - if a flag is missing, use the nearest memory flag, set so the logged pool is within 2 % of B;
    - otherwise, run both stacks at their defaults and label every M3 comparison "unequal memory".
- **Running cap:** each stack's default, recorded.
  - vLLM doesn't log one; its default in 0.32.0's source, as in 0.34.0's, is 1,024 on a GPU with at least 160 GiB.
  - SGLang logs `max_running_requests`.
- **E5's knob `prefix-off`:** it switches off what v1.3's flags switch off. SGLang gets v1.3's `--disable-radix-cache`.
  vLLM gets `--no-enable-prefix-caching`, because vLLM 0.32.0 has no `--disable-prefix-caching` (that spelling
  arrived in 0.33.0). M3's B, N and S stay as they are.
- **Warm-up and readiness:** as section 3. The server gets up to 3,600 s to become ready, because M3 loads about
  56 GB at every start.

### 10.5 Load

- **Unchanged from sections 4 and 5:** the client, prompts, sampling, workloads W1–W4, warm-up and SLOs.
- **Closed loop:** c = 1, 2, 4, 8, 16, 32, 64 at the client's own request counts, clamp(8c, 32, 256), as in part 1, so
  every point lines up with part 1's.
- **High-concurrency run (new):** one more run per E2 cell at c = 128 and 256.
  - Each point gets 1,024 requests (`--num-requests 1024`), at least 4 waves at c = 256.
  - It finds where MI300X saturates, and gives E3 a higher ceiling.
  - Order lines write it as `128,256/n1024`. `run_order.py` keys its resume on the count, so a cell's two runs resume
    separately.
- **Limited points**, marked per run from what the server logged (`kv_logged`):
  - **KV-limited:** the tokens held exceed the logged token capacity. For M3 on vLLM the test is
    c × (tokens × 65,536 + one state slot) > B, an estimate, since vLLM pages both kinds of state in blocks.
  - **Slot-limited:** c is above the logged running cap (SGLang only).
  - With prefix caching on, W4's shared prefix is counted once, as in v1.3.
- **Open loop (E3): part 1's rule** (`bench/make_order_e3.py`, v1.2 sections 4, 6 and 7).
  - **The rule.** Per (model, workload), G* is the best E2 goodput (median of 3) and X* the best E2 request
    throughput, over every c and both stacks. There are 6 rates, geometric from 0.5 G* to 1.1 X* and rounded to
    2 significant figures, the same for both stacks; seed 0.
  - **"Every c" includes the high-c runs** when every high-c cell has its 3 runs. With none (the budget cut), it is
    c = 1..64. Anything in between stops the script, unless `--without-high-c` is given; that uses c = 1..64 for every
    model and says so in the header.
  - **Requests per rate (changed):** N = max(200, ⌈120 s × the top rate⌉) per (model, workload). The same N applies to
    every rate, stack and repeat, because the client takes one request count per run. Lines with N above 200 end in
    `/n<N>`.
  - **The order is written on the VM.** `harness/make_order_e3_mi300x.py` runs in the chain between the high-c file
    and E3, from E2's results there, with no human choice.
    - It refuses to replace an existing order that differs.
    - Its header records the anchors, N, `e2.csv`'s sha256 and a time estimate.
    - The order is committed with the data.

### 10.6 Metrics and telemetry

- **Metrics and SLOs:** section 5's, unchanged.
- **Telemetry:** `amd-smi metric` at 1 Hz.
  - Fields: power, GFX and memory clocks, hotspot, edge and memory temperatures, VRAM used and total, GFX activity,
    and violation status.
  - Each sample is kept as printed (`telemetry-amd.jsonl`) and also written in nvidia-smi's CSV layout
    (`telemetry.csv`), so `bench/points.py` runs unchanged.
  - `bootstrap.sh` checks the field paths against the VM's real `amd-smi` before anything else, and stops if one
    doesn't resolve.
- **Throttle share:** AMD's violations are mapped onto the bits `points.py` counts:
  - any thermal violation → 0x40, counted;
  - PROCHOT → 0x08, counted;
  - PPT (power limit) → 0x04, recorded but not counted, like the laptop's power cap.
- **Roofline (E1):** v1.2's rule (section 5), with the VM's measured bandwidth. The bytes per decode step are:
  - the weight bytes a step reads, by `analysis/weights.py` on the VM's checkpoints, leaving out M3's vision tower
    (`visual.`) and multi-token-prediction head (`mtp.`);
  - plus the KV read at the current context;
  - plus, for M3, the linear-attention state, read and written once per step: 2 × 153,944,064 B, about 0.31 GB at
    every context.

### 10.7 Experiments, in priority order

| ID | What | Cells | Runs |
|---|---|---|---|
| E0 | Section 6's sanity check, unchanged: the 20 prompts and part 1's `e0/chat_client.py`; greedy, 32 tokens, top-2 logprobs, thinking off; the match rate and near ties (0.5 nats) | M2, M3 × both stacks, in the order M2 vLLM, M2 SGLang, M3 SGLang, M3 vLLM | 4 configurations, no repeats |
| E1 | Batch-1 decode against the measured ceiling | M2, M3 × W3, c = 1 | 12 |
| E2 | Throughput against latency | M2, M3 × W1, W2, c = 1…64 | 24 |
| E2, high-c | c = 128, 256 at 1,024 requests per point | E2's cells | 24 |
| E3 | Goodput at the SLO | M2, M3 × W1, W2, 6 rates | 24 |
| E5 | Prefix caching at the default (on) against `prefix-off` | M3 × W4, c = 1…64 | 12 |

- **Total:** 96 runs plus E0. E4, E6 and E7 are laptop questions, so they aren't run here.
- **E0's template lengths are computed on the VM** by `harness/e0_template.py`. It makes the same `apply_chat_template`
  call that part 1 made on the laptop, in a CPU-only container of the pinned vLLM image with no network, because M3
  isn't on the laptop.
  - The two stacks' runs of a model must agree on the lengths.
  - On M2 it gives part 1's committed lengths (CPU test).
- **E5 runs on M3, where switching prefix caching off also changes capacity.** SGLang's running cap goes from S // 3 to
  S, and vLLM's mamba cache mode from "align" to "none". So M3's E5 result isn't the cost of prefix caching alone, and
  the write-up says so.

### 10.8 Run order, repeats, gate and validity

- **Section 7's structure:**
  - one run = server start → warm-up → one sweep → stop;
  - 3 repeats, repeat-major;
  - stack order r1 vLLM → SGLang, r2 SGLang → vLLM, r3 vLLM → SGLang;
  - sweeps ascending in r1 and r3, descending in r2, the high-c runs included;
  - E5's r2 also reverses the cell order, as in v1.3;
  - M2 then M3 in every repeat.
- **Orders**, written by `harness/make_order_mi300x.py` and pre-registered in `runs/`:
  - `order-mi300x-pilot.txt` (6 runs, with `--test`; 10.11);
  - `order-mi300x-e1e2.txt` (36 runs);
  - `order-mi300x-e2hc.txt` (24);
  - E3's order (24), written on the VM;
  - `order-mi300x-e5.txt` (12).

  One chain, `harness/chain-mi300x.sh`, runs E0 and then the orders in that sequence, never two at once, with the
  budget checks between them (10.11).
- **`run_order.py` follows section 7's rules.**
  - On resume, it skips lines that already have a VALID run.
  - An INVALID run is kept and re-run once, straight away. A second INVALID is logged, and the order moves on.
  - It stops if `run-linux.sh` refuses to start.
- **Cooldown gate:** section 7's rule, on the GPU's hotspot (junction) temperature.
  - A run starts when the mean of the last 10 one-second samples is ≤ idle + 5 °C.
  - Idle is the mean of the last 60 s of a 120 s window at step 0 with nothing on the GPU.
  - If the gate isn't met within 1,800 s, the session stops.
  - The laptop's rest step, a workaround for its P0 latch, isn't ported.
- **A run is VALID only if all of these hold** (`harness/validate_linux.py`):
  1. n/a on a datacenter VM; recorded as such;
  2. no other process on the GPU (`amd-smi process`) and no other container, before the server starts and after it
     stops. A process list that can't be read counts as not clean;
  3. the cooldown gate was met;
  4. as section 7;
  5. as section 7;
  6. free VRAM at the start ≥ the step-0 value − 1,024. The unit is amd-smi's, labelled MB; only readings of the same
     unit are compared;
  7. VRAM used stays below total − 1,024 in every sample of the measured window, which runs from the end of warm-up to
     the end of the client, and at least one sample has a reading. This replaces the laptop's WSL2 spill check: native
     Linux doesn't spill silently, so the risk is running out of VRAM.

  - Reported, but not used to decide validity:
    - the stack's out-of-memory and preemption lines;
    - the samples with a counted throttle bit;
    - the samples with a PPT bit.
  - INVALID runs are kept, listed and re-run, as in section 7.
- **Not ported:**
  - Windows-side checks, and the campaign check;
  - knobs other than `prefix-off`.

  The native-client cross-check is ported, with section 4's flags and 5 % rule (`harness/crosscheck-mi300x.sh`), and
  runs once per stack in the pilot (10.11).

### 10.9 Data layout

```
data/raw-mi300x/<run_id>/   run.json (config, pins and their sha256, image, kv_logged, preflight, post, harness
                            sha256s, VM uptime, validity), server.log, requests.jsonl, summary.json, client.log,
                            telemetry-amd.jsonl, telemetry.csv, preflight-amd.json, post-amd.json
data/test-mi300x/<run_id>/  the pilot's --test runs and the cross-check runs (with native.json, native.log, after/,
                            crosscheck.json); never used for results
data/e0-mi300x/<run_id>/    E0: run.json, server.log, responses.jsonl, client.log, template.json (and template.err)
data/mi300x-step0/          bootstrap.sh's step 0: env.txt, amd-smi output, images.json, models.json, model-bytes.json,
                            step0.json, bandwidth.json, kv-probe.json, pins-suggest.json, pins-filled.json
data/mi300x-logs/           the VM's logs: chain.log, budget.json (the budget checks' numbers and decisions), the
                            credit meter, run_order.py's logs
data/derived-mi300x/        produced only by analysis/*.py with PLATFORM=mi300x (analysis/run-mi300x.sh)
runs/order-mi300x-*.txt     the orders; order-mi300x-e3.txt as written on the VM
mi300x/harness/             the VM's harness: run-linux.sh, servers-mi300x.sh, validate_linux.py, run_order.py,
                            amd_telemetry.py, kv_rule.py, pins.json, pins.py, bootstrap.sh, run-e0-mi300x.sh,
                            chain-mi300x.sh, budget_check.py, crosscheck-mi300x.sh, ...
```

Run ids follow section 7: `<UTC time>-<stack>-<model>-<workload>[-<experiment>-<knob>]-r<repeat>`; E0's are
`<UTC time>-<stack>-<model>-E0`.

### 10.10 Analysis

- **Section 8's rule, within part 2.** Every `analysis/*.py` run with `PLATFORM=mi300x` reads `data/raw-mi300x` and
  writes to `data/derived-mi300x`, with "on MI300X" in each title.
- **Part 1's outputs don't change:** with `PLATFORM` unset they come out byte-identical (checked 2026-12-07 and
  2026-12-08).
- **Per experiment:**
  - **E2:** c = 128 and 256 come from the high-c runs. E2 counts as complete with its 24 main runs plus either all 24
    high-c runs or none.
  - **E3:** each cell's N comes from the order, and a run whose request count isn't its cell's stops the analysis.
  - **E0:** the template lengths come from each run's `template.json`. The `<think>` check covers M3. A model with no
    run is named, and the script exits 1.
  - **E5:** knob evidence as in v1.3: a run counts only if `server.log` shows the setting in effect and the logged KV
    sizes are the pinned ones. ROCm's log lines are fixed from the pilot, as plumbing, before E5 runs.
- **Short cells** (the user's decision, 2026-12-08): a cell the uptime limit leaves with fewer than 3 VALID repeats is
  reported with the median of what it has and its n, marked short, and isn't compared by section 8's rule, which rests
  on 3 repeats a side. In E1, E2 and E3 the comparison reads "short" and the tallies count such points apart
  (`common.short()`); E5's analysis already needs 3 a side (v1.3).
- **Across platforms:** comparisons with the laptop are descriptive (10.2).

### 10.11 Budget

- **The credit:** $100.
  - At DigitalOcean's list price of $2.59/h for one MI300X, that is 38 h, the figure planned to until the portal shows
    the rate. At the $1.99/h others report, it is about 50 h.
  - The clock starts at activation, not approval, and the credit expires 30 days after activation.
- **Estimate**, replaced by measured times:
  - setup and step 0, 2–3 h;
  - the 72 main runs, about 18 h at 15 min each;
  - the high-c runs, 2–3 h.
  - With E3's 120 s rule, E3 is about 8–12 h of measurement where N is above 200, so the total is about 26–32 h. That
    assumes about 5 min of load per run, a guess.
- **Pilot**, about 1 h, before the chain. It runs with `--test` into `data/test-mi300x/`:
  - `run-e0-mi300x.sh --test`: M2 on both stacks, 2 prompts each;
  - `order-mi300x-pilot.txt`: M2 and M3 × both stacks at W1, c = 1…64 (4 runs), plus M3 × W4 at c = 64 with
    `prefix-off` on both stacks (2 runs);
  - the native-client cross-check (`crosscheck-mi300x.sh`, the user's decision, 2026-12-08): per stack, M2 × W1 at c = 8
    on one server, our client, then the stack's native client inside the server's container, then ours again, 64
    requests each; section 4's pass rule (native output throughput and median TPOT within 5 % of the mean of ours) by
    part 1's `bench/crosscheck.py`. It checks our client and doesn't gate the data: a FAIL, or a native client that
    can't run in the pinned image, is reported and the pilot goes on;
  - `budget_check.py pilot`.

  It checks the flags (M3's `kv_logged`), E5's evidence lines and the chat endpoint. It also measures each stack and
  model's overhead: a run's wall time (start to stop, plus the gate's wait) minus its measured time. `budget_check.py
  pilot` projects E1 + E2 as 9 runs per stack and model at the pilot's W1 wall time. If that passes the budget line, the
  chain doesn't start, and the user decides.
- **The chain** (`harness/chain-mi300x.sh`, started with the credit's hours as `CREDIT_H`) then runs unattended.
- **Budget checks** (the user's decision, 2026-12-08), by `budget_check.py` inside the chain, with no human choice. The
  budget line is the credit's hours − 6 h, which is 32 h at 38 h. Each check compares the hours used (the VM's uptime,
  plus any hours used before a reboot) plus a projection of the rest with that line. Overheads are per stack and model:
  the median, over E1 and E2's VALID runs, of wall time minus measured time.
  1. **After E1 + E2**, from those 36 runs, the remaining work is projected as follows:
     - each high-c run: its stack and model's overhead + 2 × (1,024 ÷ its E2 request throughput at c = 64 + 2 s);
     - E3: `make_order_e3_mi300x.py`'s estimate from these E2 results (c = 1…64), plus overheads;
     - each E5 run: M3's overhead + its W2 sweep's measured time. W4 has 1,152 input tokens, fewer than W2's 2,048,
       with the same output.

     If the total doesn't fit, the high-c file is cut.
  2. **Before E3's order is written**, after the high-c file (run or cut): E3's estimate from the plan
     `make_order_e3_mi300x.py` will write (the same E2 results and high-c rule), plus overheads, and E5 as above. If
     E3 and E5 don't fit, the E5 file is cut; if E3 alone still doesn't fit, M3's E3 lines are cut
     (`make_order_e3_mi300x.py --models M2`).

  Never part of a cell or a repeat. E1 and E2 are never cut. Each check writes its numbers and decisions to
  `budget.json`, and a decision once written stands: a resumed chain follows it.
- **Uptime limit** (the user's decision, 2026-12-08): every order runs with `--stop-after-uptime-h H`, H = the credit's
  hours − 2 h − the hours used before the last reboot (`HOURS_BEFORE_BOOT`, given when the chain is restarted, and
  logged). No run starts once the uptime reaches H; the run in progress finishes. The 2 h leave time to pull the data
  back.
- **Credit meter:** the VM's uptime, logged before and after every run, and every 10 min by `watchdog.sh`.
- **Watchdog:** `watchdog.sh` acts when an order ended 30 min ago, when nothing has run for 30 min, or when a container
  has been idle for 60 min.
  - By default it only logs. Powering off is the user's choice, because a powered-off droplet may still bill.
  - Nothing destroys the VM.
- **Getting data back:** after each experiment, `pull-from-vm.sh` copies the data back with sha256 checks. A destroyed
  VM loses its disk.

### 10.12 Step 0 on the VM (`harness/bootstrap.sh`, before the pilot)

1. Environment snapshot, then the `amd-smi` field check, which stops the script if a field doesn't resolve.
2. NUMA balancing set to the pin (0) and written to `/etc/sysctl.d`, so a reboot keeps it (`numa.txt`: the NUMA
   nodes, and the value before and after).
3. Both images pulled by the pinned digests; the stack versions recorded.
4. The client venv.
5. The models, by revision, with `SHA256SUMS`, and their weight bytes (`weights.py`).
6. Idle temperature and free VRAM: 120 s at 1 Hz with nothing on the GPU.
7. Bandwidth.
8. The KV probe, applying both rules (10.4), into `kv-probe.json`.
9. `pins-suggest.json`. Then `pins.py fill` writes the measured pins into `pins.json` by the rules, with a copy in
   `pins-filled.json`. It refuses, writing nothing, if step 0 used another image digest or model revision, read
   another gate sensor, or found a pin already set to another value. `run-linux.sh` refuses any run while a pin is
   TBD.

Before the pilot, the amdgpu driver that step 0 recorded (`env.txt`, `amd-version.json`) is compared with the
images' range in 10.2. Outside it, part 2 stops there.

### 10.13 Pre-registration (the user's decision, 2026-12-08)

- **Committed and tagged before the credit is activated:**
  - this version;
  - `mi300x/harness/`;
  - `runs/order-mi300x-pilot.txt`, `-e1e2.txt`, `-e2hc.txt` and `-e5.txt`;
  - the analysis changes (in the repo since `49469fa`, doing nothing while `PLATFORM` is unset), and `e3.py`'s
    goodput-check fix;
  - the pins that need no GPU (image digests, model revisions).
- **Filled at step 0 by the rules above, with no other choice:** the measured pins (`pins.py fill`). Every run
  records them and their sha256. The step-0 files, `budget.json` and E3's order come back with the data, and are
  committed with it.
- `sync-to-vm.sh` copies only committed, clean files from the repo, and every run.json records the sha256 of each
  harness file it ran.

## 11. Step 0: environment check (first session with no chain running)

Progress is logged in `step0-log.md`.

1. ✅ 2026-12-02: no chain running, AC power.
2. ✅ 2026-12-02 (Ultimate mode): driver 592.00, 6030 MiB free, idle 57.0 °C. Redone in Standard mode on 2026-12-03 (item 6), which set T_start and the free-VRAM floor.
3. ✅ 2026-12-02: stacks plus M1 installed on the hotspot (`setup-step0.sh`; vLLM venv 53 min, SGLang 6 min, M1 27 min).
4. ✅ 2026-12-02: both servers answered on M1 (`smoke-step0.sh`). vLLM passed first time. SGLang needed two toolchain fixes: nvcc 13.0.88 and the CUDA_HOME shim. See section 1 and `step0-log.md`.
5. ✅ 2026-12-02: *(verify)* items settled, except nsys in WSL2. ✅ 2026-12-10: nsys 2026.6.1 (downloaded 2026-12-09 with the user's OK) traced both stacks in WSL2 in E6's plumbing test (v1.5, section 13).
6. ✅ 2026-12-03 (Standard mode):
   - Idle reference temperature 45.0 °C, so T_start is 50 °C; free-VRAM floor 7914 MiB.
   - WSL2 spill ceiling measured at 7,867 MiB (section 1).
   - M2 switched to Qwen2.5-7B-Instruct-AWQ.
   - Both models load on both stacks at the frozen N: M1 11,520 and M2 7,936 (section 3).
7. ✅ 2026-12-03: harness written (`bench/`, `win/`) and tested with non-measurement runs in `data/test/`.
   - End to end on M1: all requests returned exact tokens, and `points.py` matches the client's summary.
   - Native-client cross-check passes on both stacks within 2 % (throughput and median TPOT).
   - M2 load check: no spill under W2 c=16 or W1 c=64 on either stack.
   - All tests failed condition 2 only, because the Steam client was on the dGPU.
8. Freeze: commit `env.json`, the lock files, the harness, the step-0 logs and this protocol as v1, then create `FROZEN-v1`. Results start only after v1.

## 12. Write-up outline (README = the worklog)

1. The headline in three numbers
2. Setup and why it matters (8 GB, consumer card)
3. Method: link to this protocol, and E0's sanity check (both stacks answer, and the greedy match rate)
4. E1 roofline
5. E2/E3 curves and goodput
6. E6 where time goes
7. E4 knobs that matter
8. E5 prefix caching
9. INVALID runs and limitations
10. Reproduce it: exact commands

## 13. Changes after v1

Each change is a new version, with its reason. `run.json` records every harness file's sha256, so each run says which version produced it.

### v1.1 (2026-12-04): the client's pooled connections expire after 2 s idle

- **Change.** `bench/client.py` builds its session in `make_session()` with `TCPConnector(limit=0, keepalive_timeout=2.0)`. v1 used `TCPConnector(limit=0)`, which keeps idle connections for aiohttp's default of 15 s. `summary.json` gains `client_version`. Nothing else changes: prompts, sampling, timing, metrics, SLOs and the validity conditions are as in v1.
- **Why.** Two E1+E2 runs, r1 and r3 of vLLM M1 W2, each lost one of 820 requests to `ServerDisconnectedError` before any bytes arrived. That made them INVALID (conditions 4 and 5), and both were re-run VALID.
  - Both servers close a keep-alive connection after 5 s idle: `VLLM_HTTP_TIMEOUT_KEEP_ALIVE` and `SGLANG_TIMEOUT_KEEP_ALIVE` both default to 5, on uvicorn 0.55.0.
  - aiohttp 3.14.5 hands out the **oldest** idle pooled connection first (`conns.popleft()` in `BaseConnector._get`). After the c=8 warm-up, a point at lower concurrency rotates through the pooled connections, so their idle time grows to several request lengths.
  - In both runs an earlier request had finished 5.0 s before the failed one was sent:
    - r1: 4.999 and 5.027 s, both warm-up requests; the failed one was the c=1 point's 4th;
    - r3: 5.004 s, a c=16 request; the failed one was the first of c=32.

    `diag/keepalive-evidence.sh` prints this from `data/raw`.
  - At low rates, E3's Poisson arrivals leave gaps of several seconds, so the race would recur there.
- **Tested without the GPU**, against a stand-in server running the same uvicorn with a 5 s keep-alive (`diag/keepalive/`, results in `results-20261204*.txt`):
  - **Race:** warm up, stay idle 4.95–5.05 s, then send one request, 42 trials per client. **v1 failed 2** (`ServerDisconnectedError`, and `ClientOSError 104 Connection reset by peer`); **v1.1 failed none**.
  - **r1's rotation pattern:** c=1 after the warm-up, with requests sized so the oldest pooled connection is ~5 s idle. Neither client failed in 120 requests, so this test didn't reproduce the race.
  - **Busy points are unchanged:** closed loop c=8, 256 requests, 4 runs. TTFT p50 was 0.474–0.506 ms for v1 and 0.469–0.512 ms for v1.1, with 8–13 connections for both.
  - **End to end:** `client.py` v1.1 on W1, open loop at 0.2 and 0.25 req/s, 15 requests each. Exit 0, every request exact, no errors.
- **What v1.1 can change in a measurement.** A request that v1 would have sent on a connection idle 2–5 s now opens a new one.
  - On the stand-in server, a new connection's median TTFT was 0.25–1.4 ms above a reused one's. For scale, the smallest TTFT p50 in E1+E2 is 30.0 ms (vLLM M1 W3, c=1).
  - Sequential requests with ~0 idle (300 per run) opened 1–5 connections with v1 and 2–19 with v1.1 across `repro.py` runs.
  - Instrumented with `why-new.py` (4 runs), both clients opened 1–2. Every extra connection came from the client stopping at `[DONE]` before the end of the HTTP body, which v1 also does, and the 2 s sweep closed nothing. The wider v1.1 spread in the uninstrumented runs isn't explained.
- **Rejected alternatives.**
  - `force_close`, a new connection per request, also removes the race. But it raised TTFT p50 at c=8 on every request, to 0.81–0.91 ms against v1.1's 0.47–0.51 ms.
  - Retrying a request that failed before any bytes would hide other failures and break the never-retried rule behind condition 5.
- **E1 and E2 stay v1 data and aren't re-run.** Their 36 VALID runs had no client errors, and v1.1 differs only in which connection a request gets after 2 s idle. The write-up names the client version for each experiment.

### v1.2 (2026-12-05): E1's roofline counts the weight bytes a decode step reads, not the bytes on disk

- **Change.** Section 5's roofline fraction now divides by the bytes one batch-1 decode step reads:
  - every weight tensor except the input-embedding table, of which a step reads one row;
  - the LM head once, whether tied or untied;
  - plus the KV cache at the current context, as before.

  v1 used "the model's on-disk weight bytes". This is an analysis rule only. No harness file, run, prompt, metric or validity condition changes, and no run needs repeating.
- **Why.** The on-disk count includes bytes a decode step never reads, so it understates the ceiling.
  - Qwen3-1.7B (M1) ties its embedding and LM head, but the checkpoint stores both copies (0.622 GB each). A serving step reads one of them, as the LM head.
  - Qwen2.5-7B-Instruct-AWQ (M2) has an untied input embedding (1.090 GB), and a decode step reads one row of it.
  - On disk: M1 4.063 GB, M2 5.571 GB. Read per step: M1 3.441 GB, M2 4.481 GB (`data/derived/model-bytes.json`, from `analysis/weights.py`).
- **Found after seeing E1 data, and said so here.** Computed the v1 way, E1 put M1 at 98.9–102.6 % of the 358 GB/s ceiling, which a bandwidth-bound decode can't exceed. That's what led to reading the safetensors headers.
  - The change uses the same bytes for both stacks, so it lowers every E1 fraction of a model by the same factor (about 15 % for M1 and 20 % for M2). It changes no comparison between the stacks.
  - Under v1.2, E1 puts M1 at 83.8–87.2 % and M2 at 72.9–75.8 % across both stacks, from start to end of decode.
- **v1's figure stays visible.** `e1.md` reports both, and the write-up shows the v1 number next to v1.2's, with this reason. The 358 GB/s ceiling itself is unchanged.

### v1.3 (2026-12-06; environment record, plumbing-test results and one-repeat cells added 2026-12-07): E4 and E5 fixed before their data: knob values, cells, order and analysis rules

- **Change.** Section 6's E4 and E5 rows become a design fixed before any E4 or E5 data exists: the knob values below, the cells, the run order (`runs/order-e4e5.txt`) and the analysis rules. The harness can now run a named knob. No frozen default, prompt, client, metric, SLO, validity condition or gate changes, and E0–E3's data and outputs stay as they are.
- **Knobs.** Each changes one setting from section 3's frozen command. The flags are in `bench/servers.sh` (`server_cmd`'s fourth argument), and `default` gives exactly v1.2's command. M2's N is 7,936 tokens.

  | Knob | vLLM | SGLang | Value and why |
  |---|---|---|---|
  | `default` | section 3 | section 3 | E4's and E5's own baseline, run in the same sessions as the knobs |
  | `kv-4224` | `--kv-cache-memory-bytes 242221056` (4,224 tokens) | `--max-total-tokens 4224` | About N/2. Replaces v1's memory fraction (below). Planned as N/2 = 3,968 tokens (`kv-half`), but vLLM refuses a KV cache smaller than one request at the full context (below), so it is 4,224. N can't be doubled: it is already 90 % of SGLang's spill-free capacity for M2 |
  | `maxseqs-15` | `--max-num-seqs 15` | `--max-running-requests 15` | 15 = floor(7,936 / (256 + 256)), the most W1 requests N holds at full length, so the server never has to preempt. The defaults (256 and 2,048) are never reached (section 4) |
  | `chunk-1024`, `chunk-4096` | `--max-num-batched-tokens 1024` / `4096` | `--chunked-prefill-size 1024` / `4096` | Half and double the per-step prefill budget both stacks default to, 2,048 (section 3) |
  | `graphs-8` | `--max-cudagraph-capture-size 8` | (not run) | vLLM's CUDA graphs cut to SGLang's default range, decode batch ≤ 8. vLLM's default captures up to min(2 × max_num_seqs, 512) = 512 |
  | `graphs-64` | (not run) | `--cuda-graph-max-bs-decode 64` | SGLang's decode graphs extended to the sweep's top; its default stops at batch 8 here (section 3) |
  | `attn-flashinfer` | `--attention-backend FLASHINFER` | (not run: its default) | The same-attention-backend control (section 3). Triton is not run |
  | `fp8-kv` | `--kv-cache-dtype fp8_e4m3 --attention-backend FLASHINFER`, and `--kv-cache-memory-bytes 227540992` (7,936 tokens at 28,672 B) | `--kv-cache-dtype fp8_e4m3` | FP8 (e4m3) KV cache at the same N tokens, so half the bytes: the comparison changes the data type, not the capacity. Both stacks offer `fp8_e4m3` and `fp8_e5m2`; e4m3 keeps more mantissa. Neither command asks for calibrated scales |
  | `prefix-off` (E5) | `--disable-prefix-caching` | `--disable-radix-cache` | Both defaults have prefix caching on (section 3) |

- **Why `kv-4224` replaces the memory fraction (v1: 0.80 / 0.90).** Section 3 fixes the KV cache in tokens on both stacks, so a memory fraction no longer sets it the same way on both:
  - vLLM takes its KV size from `--kv-cache-memory-bytes`. `--gpu-memory-utilization` only has to stay ≤ 0.85 for the server to start (section 3), so 0.90 doesn't start and 0.80 leaves the KV size at N.
  - On SGLang, `--mem-fraction-static` sizes the memory pool that `--max-total-tokens` caps. 0.85 is M2's capacity-setting fraction, and 0.86 already peaked at 7,781 MiB at step 0, 19 MiB under the 7,800 MiB limit, so 0.90 would spill (condition 7). A fraction low enough to matter shrinks the pool below N, so only SGLang's KV size would change.

  What a fraction can change here is the KV size, and on one stack at a time. `kv-4224` changes the KV size on both stacks to the same value, which is the question the fraction knob was asking: what more or less KV memory buys.
- **FP8 KV cache on sm_86.** v1 would run it "only if both stacks support it on sm_86". Both accept `--kv-cache-dtype fp8_e4m3` (help text). vLLM's default attention backend, FLASH_ATTN, can't use an FP8 KV cache on sm_86: `flash_attn_supports_kv_cache_dtype` allows it only with FA3/FA4, on sm90/sm100. FLASHINFER and TRITON_ATTN can. So vLLM's `fp8-kv` also runs on FlashInfer, and its effect is read against `attn-flashinfer` (FP8 alone) as well as against `default`. `fp8-kv` holds 7,936 FP8 tokens in 227,540,992 B, and `kv-4224` holds 4,224 FP16 tokens in 242,221,056 B (6 % more), so comparing those two shows roughly what the same KV bytes buy as FP8.
- **Why 4,224 tokens and not N/2 (changed 2026-12-07, before any E4 data).** vLLM's plumbing test of `kv-half` didn't start: "To serve at least one request with the model's max seq len (4096), (0.22 GiB KV cache is needed, which is larger than the available KV cache memory (0.21 GiB). Based on the available memory, the estimated maximum model length is 3904." vLLM won't run with less KV than one request at the full context, and from its estimate (3,904 tokens fit in 3,968) it needs about 64 tokens on top, so about 4,160. 4,224 is the next multiple of 64 above that with a 64-token margin. W1 then holds 8 full requests, against 15 at N. SGLang started and served `kv-half` (3,968 tokens) in its own test, so the limit is vLLM's. The test only showed that the planned value can't run on one stack; **the user chose the new value** (over keeping 3,968 and reporting vLLM as "doesn't start"). This is the only value changed after a plumbing test.
- **E4.** M2 × W1, closed loop c = 1…64 (section 4), 3 repeats, except for the four cells with one formal repeat (below).
  - Cells: `default`, `kv-4224`, `maxseqs-15`, `chunk-1024`, `chunk-4096` and `fp8-kv` on both stacks; `graphs-8` and `attn-flashinfer` on vLLM; `graphs-64` on SGLang. That makes 15 runs in r1 and 11 in each of r2 and r3, 37 in all.
  - M2 because it is the memory-tight model (W1 is KV-limited from c = 16), so memory and scheduling knobs can matter. W1 because it is E2's main shape.
  - The default is re-run inside E4 (`E4:default`), so each knob is compared with a default measured in the same sessions. E2's M2 W1 runs are compared with `E4:default` only as a reproducibility check, not as a baseline.
- **E5.** M2 × W4 (a 1,024-token shared prefix plus 128 unique input tokens, 128 output), closed loop c = 1…64, 3 repeats. `default` (prefix caching on) and `prefix-off`, both stacks: 4 runs per repeat, 12 in all.
  - W4's shared prefix depends on the seed only (section 4), so every request in a run shares the same 1,024 tokens, warm-up included.
  - KV-limited points: with caching off, c × 1,280 > 7,936 from c = 8. With caching on, the prefix is held once, and 1,024 + c × 256 > 7,936 from c = 32.
  - W4 uses the chat SLO (section 5).
- **Order.** `runs/order-e4e5.txt`, written by `bench/make_order_e4e5.py`. 3 repeats, repeat-major. Within a repeat come E4's cells, then E5's. Each cell's two stacks run back to back, so a knob's pair is close in time. r2 reverses the stack order, the cell order and the sweep direction (section 7). Lines carry a sixth field, `<experiment>:<knob>`.
  - 49 runs, estimated at 12.6–16.2 h of wall time. Add 1.0 h if the four one-repeat runs are INVALID again (`run-order.ps1` re-runs each once), and up to 2.1 h for contingent runs (below). The estimate comes from the medians of E2's M2 runs in `data/raw`, and the file's header shows how. W4 has never run, so its time is bracketed by M2 W1 and M2 W2.
  - The plan as first drafted had 57 runs (14.7–18.3 h). The 8 runs dropped are the one-repeat cells' r2 and r3.
- **Four cells get one formal repeat (the user's decision, 2026-12-07, after the plumbing tests and before any E4 data).** In their `-Test` runs (c = 64), four (knob, stack) pairs started, served every request exactly, and failed condition 7:

  | Pair | Dedicated Usage peak, measured window (limit 7,800 MiB) | Shared Usage at warm-up end (bar 160 MiB) |
  |---|---|---|
  | vLLM `attn-flashinfer` | 7,998 MiB | 560 MiB |
  | vLLM `fp8-kv` (on FlashInfer) | 7,954 MiB | 388 MiB |
  | SGLang `chunk-4096` | 7,568 MiB (8,014 at startup) | 422 MiB |
  | SGLang `graphs-64` | 7,568 MiB (7,653 at startup) | 212 MiB |
  | for comparison: vLLM `default` / SGLang `default` | 7,351 / 7,467 MiB | 84 / 148 MiB |

  - On vLLM, FlashInfer used about 600 MiB more than FLASH_ATTN in the measured window. That is more than the whole KV cache at N (434 MiB), so no KV size that vLLM accepts brings it under the limit. FP8's halved KV still spills.
  - SGLang `graphs-64` never filled Dedicated Usage. But 212 MiB stayed in shared memory, above the 160 MiB bar, so condition 7 counts it as a spill. The bar is unchanged.
  - The rule kept them in the order with 3 repeats, which would have spent up to 24 runs (about 6.2 h) on runs expected to be INVALID. **The user chose one formal repeat each instead**, over keeping 3 repeats or dropping the cells. A real, pre-registered run then settles each pair, not the `-Test`. This changes repeats only, not a knob's value. The plumbing test didn't make the change; the user did, as with `kv-4224`.
  - So these pairs run in r1 only, at their places in the order, with `run-order.ps1`'s usual re-run of an INVALID run.
  - If a pair's r1 run is VALID (either attempt), its r2 and r3 run after the main order. `python3 bench/make_order_e4e5.py --contingent > runs/order-e4e5-contingent.txt` lists them. It reads `data/raw` and prints only the pairs with a VALID r1 run, in r2-then-r3 order, with r2's sweep reversed. The file is then run with `run-order.ps1`. If no pair has a VALID r1 run, the file has no runs.
  - In r2 and r3, `chunk-4096` therefore runs on vLLM only and `fp8-kv` on SGLang only, unless their contingent runs are added.
- **Analysis rules (E4, E5).**
  - Per cell and point: the median of the 3 repeats and the min–max range (section 8) for output throughput, TTFT p50/p99, TPOT p50/p99 and goodput.
  - **Baseline.** Each knob is compared with the same stack's `E4:default` (in E5, `E5:default`) at each c, by section 8's rule. Every knob and stack is reported, including "no clear difference".
  - **Further comparisons, fixed now:**
    - vLLM `fp8-kv` vs vLLM `attn-flashinfer` (the FP8 effect alone);
    - `fp8-kv` vs `kv-4224` on each stack (KV bytes within 6 %);
    - across stacks at matched settings: vLLM `attn-flashinfer` vs SGLang `default` (both on FlashInfer), vLLM `graphs-8` vs SGLang `default` (decode graphs up to 8 on both), and vLLM `default` vs SGLang `graphs-64` (decode graphs that cover c = 64 on both);
    - for each knob on both stacks, the vLLM–SGLang gap against the gap at `default`.
    - A comparison that uses a one-repeat pair is made only if that pair ends with 3 VALID repeats (r1 plus its contingent r2 and r3). Otherwise it is reported as not possible, with the reason.
  - **KV-limited points** are marked as in section 4, from the run's own KV size: `kv-4224` from c = 16 (c × 512 > 4,224), as at N, but with room for 8 full W1 requests instead of 15. With `maxseqs-15`, points from c = 16 queue at the server by design and are marked that way.
  - **Knob evidence.** A knob run counts only if its `server.log` shows the setting in effect and the KV tokens it logs equal the knob's (7,936, or 4,224 for `kv-4224`).
    - The setting shows up in the resolved arguments: vLLM's `non-default args`, SGLang's `server_args`.
    - For `attn-flashinfer` and vLLM's `fp8-kv`, vLLM also logs `Using AttentionBackendEnum.FLASHINFER backend.` (the default logs `Using FLASH_ATTN attention backend …`; the wording was corrected by the plumbing test). For `fp8-kv`, the KV cache's logged dtype is FP8 (vLLM: FlashInfer's `kv_cache_dtype=torch.float8_e4m3fn`; SGLang: `KV Cache is allocated. dtype: torch.float8_e4m3fn`).
    - `run.json` records `experiment`, `knob` and that `kv_tokens`.
    - A run that fails this check is reported and not used.
  - **Failure rule.** No value is re-tuned after data. A knob whose 3 repeats all end INVALID for the same reason (2 attempts each, `run-order.ps1`), for example no start or a spill (condition 7), is reported as "doesn't fit / doesn't work on this GPU" with the evidence. It is not retried in later sessions.
    - For a one-repeat pair, r1 decides. If both its attempts are INVALID for the same reason, it is reported the same way, with r1's evidence and the plumbing test's as context.
    - If r1 is VALID, the pair gets its contingent r2 and r3, and the 3-repeat rule above applies.
  - **Separation.** E4's and E5's runs, `E4:default` and `E5:default` included, are not E1, E2 or E3 data. `analysis/e1.py`, `e2.py` and `e3.py` skip any run whose `run.json` has a knob.
- **Plumbing test before this version is committed.** There is one `-Test` run per knob and stack at M2 W1, c = 64 only (the point with the most sequences in flight), plus W4 `default` and `prefix-off` on both stacks: 17 server starts (`diag/test-e4e5.ps1`). `diag/check-e4e5-test.py` checks the knob evidence, the KV tokens and validity.
  - The runs go to `data/test/` and aren't results.
  - They can fix plumbing only (a flag's spelling, a log pattern). They can't change a knob's value, a cell or the order.
  - A knob that can't start in its test is reported to the user before the commit.
  - **Results (2026-12-07, driver 621.47; `step0-log.md`).**
    - With `kv-4224` re-tested, 13 of the 17 cells pass every check: the setting is in effect, the KV tokens are the knob's, VALID, and every request is exact with no errors.
    - The 4 cells above fail condition 7 only.
    - vLLM `kv-half` didn't start, which led to `kv-4224` (above).
    - One log pattern was corrected: vLLM 0.34.0 prints an explicitly chosen backend as `Using AttentionBackendEnum.FLASHINFER backend.`
    - Prefix caching was seen in effect in W4 `default` on both stacks, and absent with `prefix-off`.
    - Swap in use stayed at or below 138 MiB with WSL at 6 GB.
- **Environment changes found on 2026-12-07.** None of these was made by the study, and run.json didn't record any of them, so they surfaced only when the environment snapshot was compared with `env/env.json` (`env/env-20261207-driver-621.47.json`).
  - **NVIDIA driver 592.00 → 621.47** (CUDA cap 13.1 → 13.5), on 2026-12-07 at 01:06–01:09, with NVIDIA's installer rather than Windows Update. This came after a bugcheck 0x50 at about 00:32 that names `nvlddmkm.sys`, while the plumbing-test launcher was only reading the temperature every 30 s, with no test started. 592.00 is no longer in the driver store.
    - **The user's decision (2026-12-07): keep 621.47 and record it.** So E4 onwards runs on 621.47, and E0–E3 ran on 592.00.
    - Checked on 621.47: `cudaMemGetInfo` 7,097 MiB free (step 0: 7,097). `nvidia-smi` free 8,017 MiB (step 0: 8,014), so the 7,914 MiB floor holds. torch sees the GPU in both venvs. The telemetry columns are unchanged, except that the temperature now has two decimals ("50.00"); `bench/points.py`, `analysis/e1.py` and the gate parse it as a number.
  - **Windows 11 build 26200 → 26300 (26H2)**, by Windows Update on 2026-12-04 at 16:08, first booted 2026-12-05 at 04:15 (System event 6009). E1+E2 ran on 26200; E3, E0 and onwards on 26300.
  - **WSL memory** (`%USERPROFILE%\.wslconfig`):
    - from 2026-12-05 23:51 (the file's time), `memory=9GB` and `swap=8GB`. That took effect at the next WSL start, so it covers E3's runs after the 01:08 boot on 2026-12-06, and E0. E3's first VALID run came before that file existed in this form, and no earlier `.wslconfig` is recorded.
    - from 2026-12-07 00:07, `memory=6GB`, `swap=8GB` and `autoMemoryReclaim=dropcache`, the user's fix for Windows lag; the 9 GB "starved Windows". WSL now sees 5,922 MiB of RAM and 8,192 MiB of swap. Step 0 saw 7,784 and 2,048.
  - **What this means.** E4's and E5's comparisons are within E4/E5: in-session defaults, all on 621.47, 26300 and 6 GB. Any comparison across experiments, such as E4's default against E2's M2 W1 runs, now spans a driver, a Windows build and a WSL memory change as well as time. The write-up says so wherever it makes one. A swap-in-use check per run (below) shows whether 6 GB is enough. If a stack runs out of host memory, the change is recorded (section 1).
  - **Recorded per run from v1.3.** `run.json` preflight gains `driver_version`, `host_mem_total_mib`, `swap_total_mib` and `swap_used_mib`, and `post` gains `swap_used_mib`. `win.json` gains `windows_build` and `wslconfig` (the file's text). `bench/run.sh` refuses to start (exit 3) unless the driver is 621.47, so the driver can't change unnoticed mid-dataset again.
- **E0 and section 7.** This records what E0, pre-registered in `ee11d85`, already did. E0 isn't a performance run: nothing is timed, so section 7's cooldown gate, telemetry and validity conditions don't apply. `e0/run-e0.sh` runs bench/run.sh's preflight (no compute app, display off, free memory ≥ 7,914 MiB) and the frozen server command. Its raw output is in `data/e0/` (section 7's data layout). Its pass rule is section 6's.
- **Harness changes.** None of them changes a run made without a knob, and `run.json`'s sha256s mark each run's version.
  - `bench/servers.sh`: `server_cmd` takes an optional fourth argument, the knob. With none, or `default`, the command is v1.2's, checked for all four stack × model pairs. It also sets `SERVER_KV_TOKENS`.
  - `bench/run.sh`: new env vars `EXPERIMENT` and `KNOB`, both or neither. `run.json` gains `experiment` and `knob`, and its `kv_tokens` is the knob's KV size.
  - `bench/run.sh` and `run.ps1` (environment, added 2026-12-07): the driver check and the per-run environment fields above.
  - `run.ps1`: `-Experiment E4|E5 -Knob <id>`, not combined with `-ServerExtra`. The run id gains `-<experiment>-<knob>` before `-r<repeat>`.
  - `run-order.ps1` and `bench/valid_cells.py`: the optional sixth field is part of the resume key, so E2's VALID runs don't mark E4 cells as done.
  - `analysis/e1.py`, `e2.py`, `e3.py`: skip knob runs. Their outputs on the current data are byte-identical (checked).
  - New files: `bench/make_order_e4e5.py` (with `--contingent`), `runs/order-e4e5.txt`, `diag/test-e4e5.ps1` and `diag/check-e4e5-test.py`. `runs/order-e4e5-contingent.txt` is written only after the main order. The E4 and E5 analysis scripts are written once the data exists, and they apply the rules above. `analysis/collect.py` then gains `experiment` and `knob` columns.

### v1.4 (2026-12-09): part 2 on one MI300X, fixed before any of its data

- **Change.** Section 10 now holds part 2's whole design. v1's section 10 was a paragraph. Part 1's sections 1–9, its
  data and its outputs don't change. The analysis scripts give part 1's tables byte-identical with `PLATFORM` unset
  (checked 2026-12-07 and 2026-12-08).
- **What changes from part 1, and why:**
  - **Platform.** The VM runs native Linux with ROCm, and the stacks run in Docker images pinned by digest, not in local
    venvs. That follows from the hardware: AMD's cloud provides ROCm builds as images. v1's section 10 asked for this.
  - **Models.** M2 stays, so each stack can be read across both machines. It runs as BF16 if either ROCm image can't
    serve the AWQ checkpoint, and the write-up says so. M3 (Qwen3.8-27B) is the "larger model that startups actually
    serve" that v1 asked for (10.3). M1 isn't run.
  - **KV size for a hybrid model.** M3 gets equal pool bytes on both stacks, with SGLang keeping its own split (10.4).
    Part 1's equal-tokens rule can't be set on vLLM for this model: one pool holds tokens and sequence states, with no
    count for either. Equal tokens and equal slots would mean choosing SGLang's split for it. The user chose to keep
    SGLang's split (2026-12-07). Cells where SGLang's running cap binds are reported as slot-limited.
  - **High-concurrency runs.** One more run per E2 cell, at c = 128 and 256 (the user's decision, 2026-12-07).
    - Why: to find where MI300X saturates, and to give E3 a higher ceiling to work from (`mi300x/PLAN.md`).
    - The main sweep stays at part 1's c = 1…64 and request counts, so every point lines up with part 1.
    - `bench/client.py` stays v1.1, because the laptop's pre-registered E4/E5 order uses the same file. So the high-c
      counts come from `--num-requests 1024`, not from a client change.
  - **E3's ceiling counts the high-c runs.** That follows from the line above, and is what they are for.
  - **E3's requests per rate: N = max(200, ⌈120 s × the top rate⌉)** (the user's decision, 2026-12-08).
    - **The problem.** Goodput counts from first send to last finish, and after the last arrival the final requests
      drain for about one request lifetime.
      - In part 1 that tail was 0.4–6.8 % of each best-goodput point, computed from part 1's raw E3 data (read-only).
      - At MI300X's rates, 200 requests would be seconds of arrivals, and the tail a large share of the point. At
        20 req/s, arrivals span 10 s and the tail adds about 5 s, so goodput can't exceed about 13 req/s even if every
        request meets the SLO.
      - In part 1's data, 20 of 48 (model, workload, stack, rate) cells differ by at least 0.10 in SLO share between
        a point's first and last quarter: 14 with the first quarter better, 6 with the last. So a point's length
        changes what it measures.
    - **What 120 s does.** It keeps the tail near part 1's: about 2–4 % with part 1's measured tails (2.5–5.4 s at
      its best points), and under 11 % even for the longest request that meets W1's SLOs (1 s + 255 × 50 ms =
      13.75 s).
    - **The count is one per run.** The client takes one request count per run, so N is set from the top rate, and the
      lower rates last longer.
    - **Where it changes nothing.** Where 200 requests already last 120 s at the top rate, part 1's 200 stays.
    - **The cost.** About 20–31 min of measurement per E3 run where N is above 200: 8–12 h for E3, against the ~6 h
      first assumed (10.11).
  - **Validity conditions 1, 2, 6 and 7, and the gate's sensor** (10.8). The laptop's conditions test the laptop's
    risks: battery, Windows apps on the dGPU, the WSL2 budget, and silent spill to shared memory. A VM's risks are
    another process or container on the GPU and running out of VRAM. The thresholds keep part 1's form: step 0's value
    minus a margin, and the idle temperature plus 5 °C. The hotspot sensor is used because MI300X may not report an
    edge temperature.
  - **NUMA balancing is pinned at 0** and checked before every run (10.1), as AMD's MI300X system-optimization guide
    recommends for most applications. Pinning it means a reboot or the VM's image can't change it between runs.
  - **E5's vLLM flag is spelled `--no-enable-prefix-caching`** (10.4). The pinned vLLM 0.32.0 has no
    `--disable-prefix-caching`; both spellings switch off the same feature.
  - **E3's goodput check allows exactly `points.py`'s rounding** (`analysis/e3.py`, which part 1 uses too).
    - `points.py` rounds a point's duration and goodput to 3 decimals. The check that the SLO count reproduces
      the goodput allowed a fixed 6e-4 req/s.
    - A correct 4 s CPU-test run exceeded it (7.0e-4 against the 1.4e-3 the rounding allows), and at part 2's E3
      rates it could stop real points.
    - The bound is now the rounding's own. A count off by one is still caught on any point shorter than about
      30 min, as before.
    - Part 1's tables don't change (checked when committed).
  - **Telemetry** comes from `amd-smi`, with AMD's violations mapped onto the bits `points.py` counts, so that file
    runs unchanged on both platforms (10.6).
  - **E1's ceiling is measured on the VM**, with gpu-qsim's method, as v1 asked. M3's bytes per step add its
    linear-attention state and leave out its vision tower and MTP head, which a text decode step doesn't read (10.6).
  - **E0's template lengths are computed on the VM**, in the vLLM image, because M3 isn't on the laptop. On M2 the
    method reproduces part 1's committed lengths.
  - **E5 runs on M3 only**, as `mi300x/PLAN.md` set it: last in priority, on the larger model only, and the second
    block to be cut. On M3, `prefix-off` changes capacity as well as caching work, and the write-up says so.
  - **Not ported:**
    - the laptop's rest step, which was a workaround for the 3070 Ti's P0 latch;
    - the Windows-side and campaign checks;
    - E4, E6 and E7, which are laptop questions.
  - **The native-client cross-check** runs once per stack in the pilot, because the stack versions differ (the user's
    decision, 2026-12-08). Section 4's flags, point and 5 % rule are kept; the native client runs inside the server's
    own container. It checks our client and doesn't gate the data.
  - **vLLM's memory fraction is left at its default**, as section 3 asks (the user's decision, 2026-12-08). Part 1 set
    0.85 only because of WSL2's budget, and the 0.9 the harness first had was never measured.
  - **Budget rules (new, for paid hours):** the pilot, two scripted budget checks, the cut order (high-c, then E5, then
    M3's E3), the uptime limit, the credit meter and the watchdog (10.11; the user's decisions, 2026-12-08). No cell or
    repeat is cut partway, and E1 and E2 are never cut. The cuts are decided by a script at fixed points, so no cut is
    chosen after seeing data.
  - **Short cells** (the user's decision, 2026-12-08): a cell the uptime limit leaves short of 3 VALID repeats is
    reported and marked short, and section 8's rule isn't applied to it, because the rule rests on 3 repeats a side
    (10.10).
  - **Comparisons across platforms are descriptive** (10.2). The hardware and the stack versions both differ, so
    section 8's rule, which is built on one machine's run-to-run drift, doesn't apply across them.
- **Tested without a GPU.** `mi300x/harness/test/run-cpu-test.sh` runs the harness end to end on the laptop's CPU,
  against a fake amd-smi, a fake docker and a stand-in server, and then the part 2 analysis: 145 ok, 0 FAIL on
  2026-12-09, run from a throwaway clone with this commit made in it. That includes the pins fill, the native-client
  cross-check on both stacks and dry runs of the chain. `test_analysis_part2.py` gives 56 ok, with the budget checks
  and short cells. These are test values, not measurements.
- **Not tested until the VM:**
  - the real `amd-smi` layout, Docker images and ROCm;
  - both stacks' log lines on ROCm (`kv_rule.py`'s patterns match log lines in the pinned versions' source, vLLM
    0.32.0 and SGLang `994642f`, checked 2026-12-08);
  - the VM's amdgpu driver against the images' supported range (10.2);
  - M3's real `config.json` and chat template;
  - the chat endpoints;
  - `sync-to-vm.sh` and `pull-from-vm.sh`;
  - the native clients in the pinned images.
- **Files.** The harness is new, in `mi300x/harness/`, so the laptop's `bench/` files and their recorded sha256s are
  untouched.
  - `analysis/`, already committed in `49469fa`: `common.py`, `collect.py`, `e0.py`, `e1.py`, `e2.py`, `e3.py` and
    `weights.py` gain part 2 (with `PLATFORM=mi300x`), and `run-mi300x.sh` is new. This version changes
    `e3.py`'s goodput check (above) and the part-2 labels.
  - `runs/`: the four pre-registered orders (pilot, E1 + E2, high-c, E5).

### v1.5 (2026-12-10): E6 fixed before its data: capture, window, steps, categories and measures

- **Change.** Section 6's E6 row becomes a design fixed before any E6 data. E0–E5, their data and their outputs
  don't change.
- **Cells.** M2 × W1 at `default`, closed loop at c = 1 and c = 16, both stacks, each traced twice:
  - `node`: `--cuda-graph-trace=node` records every kernel inside the CUDA graphs. It gives the kernel time shares.
  - `graph`: `--cuda-graph-trace=graph` (nsys's default) records a graph replay as one activity. It gives the step
    timing and the gaps, because node tracing "may cause significant runtime overhead" (Nsight user guide), and
    overhead lands on the host side, where the gaps are.
  - 8 runs, one per cell (the user's decision, 2026-12-09). The order is `runs/order-e6.txt`:
    - node c = 1, vLLM then SGLang;
    - node c = 16, SGLang then vLLM;
    - graph c = 1, vLLM then SGLang;
    - graph c = 16, SGLang then vLLM.

    Order lines carry `E6:node` or `E6:graph`, and run ids end `-E6-node-r1` or `-E6-graph-r1`.
  - **Why c = 1 and 16.** c = 1 is E1's and E2's batch-1 decode. At c = 16, vLLM still replays a CUDA graph (it
    captures up to 512), but SGLang's default decode graphs stop at batch 8 (section 3), so SGLang runs c = 16
    without one. c = 16 is also KV-limited at N (16 × 512 > 7,936), as in E2 and E4.
  - **Why `default`.** E6 explains E2's and E4's default numbers. No knob is traced.
- **Tool.** Nsight Systems CLI 2026.6.1.251, extracted into the WSL home from NVIDIA's `.deb` (sha256 checked), with
  its version recorded
  per run:

  ```
  nsys profile --trace=cuda,nvtx --cuda-graph-trace=<node|graph> --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --trace-fork-before-exec=true \
    --output ~/serving-worklog-traces/<run_id>/trace <section 3 server command>
  ```

  - **`osrt` (in v1's row) is dropped.** OS-runtime tracing intercepts the host-side calls whose gaps E6 measures,
    and the gaps come from GPU timestamps without it.
  - **`--trace=cuda` lets nsys pick hardware or software CUDA trace.** The report says which, and all of E6's traces
    must use the same one.
  - **CPU sampling and context-switch tracing are off:** not needed, and they add overhead.
  - **The report is written when the server stops after the point**, so writing it doesn't load the CPU during the
    window. The runner stops nsys with SIGINT and waits up to 10 minutes for the report before the usual stop.
- **Server changes for tracing, and only these.**
  - **vLLM:** `--profiler-config '{"profiler": "cuda"}'`. It adds `/start_profile` and `/stop_profile`. Until a
    profile starts, each step only updates a counter. During the capture, each step gets an NVTX label with its
    prefill and decode request counts.
  - **SGLang:** nothing on the command line. `SGLANG_ADMIN_API_KEY` is set in the server's environment to a random
    per-run value, because SGLang refuses `/start_profile` without an admin key.
- **Window.** The client runs the harness's single point: clamp(8c, 32, 256) requests, so 32 at c = 1 and 128 at
  c = 16, after the usual warm-up.
  - **Start.** Once 25 % of the point's requests have completed (8 or 32, counted in `requests.jsonl`), the runner
    starts the capture:
    - vLLM: `POST /start_profile {"max_iterations": 1024}`;
    - SGLang: `POST /start_profile {"activities": ["CUDA_PROFILER"], "num_steps": 1024}`.
  - **Stop.** Each stack stops the capture itself after 1,024 forward steps: 4 W1 requests at c = 1, and about four
    rounds of 16 at c = 16.
  - The capture must end before the point's last request completes; the plumbing test checks the margin.
- **Steps.** Step boundaries are the ends of a **marker** activity that occurs exactly once per forward step on both
  stacks. Step i runs from the end of marker i − 1 to the end of marker i.
  - **The marker** (fixed by the plumbing test, 2026-12-10): the device-to-host copies of the sampled token ids
    (≤ 4 KiB) on a stream that runs no kernels or graphs. Copies less than 1 ms apart form one cluster, and the
    step boundary is the end of the cluster's last copy.
    - vLLM makes two such copies per step, 1.1–29 µs apart (8 and 4 bytes per running request), and SGLang one.
      Different steps' copies were at least 4.9 ms apart in all 10 plumbing traces.
    - The draft's "every device-to-host copy ≤ 4 KiB" cut 2,035–3,107 steps where the capture asked for 1,024.
      SGLang also copies small tensors on its compute stream.
    - The LM-head GEMM also runs once per step, but SGLang runs it inside its decode CUDA graph at c = 1, so a graph
      trace doesn't show it.
  - **Checks** (if one fails, that run's step measures aren't used):
    - the marker cuts 1,024 − z steps, within 2. The capture asked for 1,024; the first step is partial, and vLLM may
      let one more through. z is the number of vLLM's zero-token iterations in the window (label
      `execute_context_0(0)_generation_0(0)`), which its limit counts but which launch no GPU work (the user's
      decision, 2026-12-10); z = 0 on SGLang;
    - at c = 1, each request is 1 prefill step and 255 decode steps. Prefill steps here are those with busy time
      above 4 × the median, and consecutive ones must be exactly 256 steps apart (the user's decision, 2026-12-10).
      `e6.md` reports how many steps fall between 1.5 × and 4 ×;
    - on vLLM, the step count and the decode-only count match its NVTX labels (`execute_context_0(0)` = no prefill),
      each within 2, with zero-token labels left out of both counts.
- **Decode-only steps.** A step whose GPU busy time is ≤ 1.5 × the median step's busy time in the window. A step that
  also prefills a 256-token W1 prompt runs the linear layers on hundreds of tokens instead of 1–16, so its busy time
  stands out. The rule needs no kernel names; vLLM's labels check it.
- **Kernel categories** (node traces). Each kernel is classified by its name, first match in this order:
  1. sampling: logits processing, argmax, top-k/top-p, the sampler;
  2. norm, activation and rotary;
  3. attention, including writing the new tokens' K and V into the cache;
  4. GEMM, quantized linear layers (the AWQ kernels);
  5. GEMM, FP16. For this AWQ model, that is the LM head, the only FP16 weight matrix used per step. The plumbing test
     checks for one such kernel per step;
  6. other kernels (the embedding lookup, elementwise, …).

  v1's four groups are attention, GEMM (4 + 5), sampling, and other (2 + 6). Copies and memsets aren't kernels, so
  their share is reported as a share of GPU busy time. A kernel's time counts in the step where it starts.

  The name patterns are `analysis/e6.py`'s `CATEGORIES`, completed from the plumbing test's traces (2026-12-10).
  vLLM's torch.compile rotary kernels (`triton_poi_fused_add_cat_index_select_mul_split_…_sub_…`) counted as
  "other" and now count as norm/activation/rotary: 0.7–1.1 % of vLLM's kernel time in its 3 node and torch traces
  ("other" went from 1.4–1.6 % to 0.3–0.9 %).
  A kernel name in a real trace that no pattern matches counts as "other", and `e6.md` lists it by name.
- **Measures, per stack and c.**
  - **Node trace:** each category's share of kernel time, over decode-only steps and over all steps in the window,
    plus the top kernels by time with their calls per step.
  - **Graph trace, over decode-only steps:**
    - step time (median, p10, p90);
    - GPU busy time per step;
    - the gap before a step: from the previous marker's end to the step's first GPU activity, which is the time the
      GPU waited on the host.

    Over the whole window: the GPU's idle share, and copies' share of busy time.
  - **Tracing's cost, per trace** (the user's decision, 2026-12-09): the median decode-only step ÷ the ITL p50 of
    the same run's point requests that completed before the capture was triggered.
    - Those requests are untraced, in the same session and the same server process. `run.json` records the
      trigger's time on the client's clock, and a request counts if `send_wall + e2e` is at or before it.
    - Each running request gets one token per decode step. With one token per streamed chunk (at least 255.5
      chunks per request on average), ITL p50 is the median time between a request's tokens. Otherwise the run has
      no per-token reference and shows "–".
    - The measure uses ITL, not TPOT, because at c = 16 TPOT also absorbs other requests' prefill steps.
    - A graph-level ratio above 1.10 marks that run's gaps as inflated by tracing.
    - Shown as context, not as the reference: `E4:default`'s ITL p50 (the median of its repeats, with their range),
      the step ÷ that median, and the pre-capture ITL ÷ E4's slowest repeat. E4's repeats differ by up to 13.5 %,
      so the in-run reference is the one that measures tracing rather than drift.
- **Analysis rules.** E6 is descriptive. With one trace per cell there are no ranges, so section 8's rule can't
  apply, and no difference between stacks is called clear. The write-up gives the numbers, with the spread over
  ~1,000 steps (p10–p90). *(With 3 repeats: section 8's rule on step time and on each headline share.)* `e6.py` reads
  only VALID runs that pass the step checks; the others are listed with the reason.
- **Validity.** Section 7's conditions apply unchanged, condition 7 included. nsys's CUDA trace needs some GPU memory
  (Nsight release notes), and the headroom is the ~449 MiB (vLLM) and ~383 MiB (SGLang) above, from `E4:default`'s
  VALID runs.
  - A trace run that spills is INVALID and re-run once, as usual.
  - **Failure rule.** If both attempts of a cell fail the same way, that stack's E6 falls back to the torch profiler,
    with the same window, steps, categories and measures:
    - vLLM: `--profiler-config '{"profiler": "torch", "torch_profiler_dir": "<traces>/torch",
      "torch_profiler_with_stack": false, "ignore_frontend": true}'`, started with `{"max_iterations": 1024}`;
    - SGLang: `{"activities": ["GPU"], "num_steps": 1024, "output_dir": "<traces>/torch", "with_stack": false}`.

    `<traces>` is the run's folder outside git, `~/serving-worklog-traces/<run_id>/`, as for nsys (decision 3).
    The torch profiler has no graph-level mode, so that stack's step timing comes from the same trace, labelled as
    such: `e6.md` marks those values ‡, and the cost ratio is flagged as on a graph trace. If the fallback also fails,
    the stack is reported as "can't be traced at default on this GPU", with the evidence. Fallback runs are order
    lines `E6:torch`.
- **Data.**
  - Run folders go in `data/raw` as usual. `run.json` gains `profile`: tool and version, level, the launched command,
    steps asked for, the trigger request count (`trigger_after`, and how many had completed when it fired), the
    trigger's time on the client's clock (`trigger_wall`), `/start_profile`'s body and reply, when the "capture ended"
    line appeared and when the point's last request completed, nsys's stop wait, the export's and extractor's exit
    codes, and the report's path, size and sha256. The run folder also gets `trigger.json`, `trigger.log` and
    `extract.log`.
  - `bench/e6_extract.py` (draft: `e6/extract.py`) adds, per run, from the report's SQLite export:
    - `gpu.csv.gz`: one row per GPU activity: kind, start, end, stream, name, bytes, and whether it ran in a graph;
    - `nvtx.csv.gz`: vLLM's step labels;
    - `trace.json`: counts, the time span and the source file's sha256.
  - The `.nsys-rep` and its SQLite export stay outside git, in `~/serving-worklog-traces/<run_id>/` (the user's
    decision, 2026-12-09).
- **Plumbing test before this version is committed.** 6 `-Test` runs in `data/test/` (all 6 VALID, 2026-12-10;
  4 graph-level runs were added the same day, also VALID, to check the marker on graph traces):
  - each stack at `node` level, c = 1 and c = 16. These name the marker, complete the kernel patterns, and run the
    255-step check and vLLM's NVTX check. They also report the pre-capture ITL against `E4:default`'s slowest
    repeat;
  - each stack's torch-profiler fallback at c = 16. This shows the fallback works, and whether Kineto shows the
    kernels inside graphs.

  The test can fix plumbing only: the marker, the kernel name patterns, the trigger's request count, the stop
  timeout, and the extractor's table and column names. It can't change a cell, c, the 1,024-step window, a category,
  a measure or a rule. A stack that can't be traced in its test is reported to the user before the commit.

  Outcome (2026-12-10): both stacks traced at node and graph level, and both fallbacks worked. The test fixed the
  marker and the kernel patterns. Two checks still failed on 3 traces, and the user changed both (the checks above):
  vLLM's zero-token iterations, and SGLang's late copy at c = 1. With both, all 10 traces pass every check. These
  are plumbing runs, not E6 data.
- **Harness changes** (drafted 2026-12-09 in `e6/harness/`, mirroring the live paths; installed 2026-12-10 at 03:42
  with `-Force`, after the re-run).
  - **The path.** An E6 run is an order line `E6:<level>` (node, graph or torch), as E4's `E4:<knob>`. `run-order.ps1`
    passes it to `run.ps1` as `-Experiment E6 -Knob <level>`, which refuses any other level or more than one
    `-Concurrency` value. Run ids end `-E6-<level>-r<n>`, and `valid_cells.py`'s resume key needs no change.
  - **`bench/run.sh`:** `EXPERIMENT=E6` sets `E6_PROFILE` from the knob and runs the server's `default` settings.
    It refuses (exit 2, before the GPU preflight) another level, more than one point, an open-loop point, extra
    server flags, an existing trace folder, or an nsys that doesn't run. Then:
    - node and graph: it runs the server under nsys, with the command above. It goes through
      `env --default-signal=INT`, because bash starts a background command with SIGINT ignored and an ignored signal
      stays ignored across `exec`;
    - it starts `bench/e6_trigger.py` once the server is ready. That follows `requests.jsonl` (the client writes each
      line as its request completes), sends `/start_profile` once 25 % of the point's requests are in, and watches
      `server.log` for the "capture ended" line;
    - after the point: SIGINT to nsys alone (it ends the server and writes the report), a wait of up to 600 s, then
      the usual stop. Then `nsys export --type sqlite` and `bench/e6_extract.py` (or, on the fallback, the extractor on
      the largest torch trace file), and `profile` in `run.json`.

    Without `EXPERIMENT=E6`, `E6_PROFILE` is empty and nothing changes. Checked with stubs, below.
  - **`bench/servers.sh`:** vLLM's `--profiler-config` (cuda, or the fallback's torch) only when `E6_PROFILE` is set;
    a level it doesn't know is refused. SGLang's command never changes: `run.sh` sets `SGLANG_ADMIN_API_KEY`, a random
    value per run, not recorded. Setting only the admin key leaves SGLang's normal endpoints open: `/v1/models` and
    `/v1/completions` are "normal" in `auth_levels.json`, and `decide_request_auth` allows those without a key unless
    `--api-key` is set.
  - **`run.ps1` and `run-order.ps1`:** `E6` added to the experiments they accept, with the checks above.
  - **`analysis/run.sh`:** runs `e6.py` once an E6 run is in `data/raw`, after `e4.py` (it reads `e4.csv`).
    `collect.py` lists E6 runs in `runs.csv` and `points.csv` as it does E4's, tagged `E6`; E1–E3's scripts leave out
    every run with a knob, and E4's and E5's read only their own experiment.
  - **New files:** `bench/e6_trigger.py`, `bench/e6_extract.py` (= `e6/extract.py`), `bench/make_order_e6.py`
    (writes `runs/order-e6.txt`, with a time estimate from the plumbing test's runs), `diag/test-e6.ps1` (the 6
    plumbing runs, with the C: and Windows Search checks), `diag/check-e6-test.py` (prints what the plumbing test
    decides: marker candidates, step checks, kernel names by category, the capture's margin, memory against condition
    7, the cost check), and `analysis/e6.py` (= `e6/e6.py`).
  - **Install:** `e6/install-harness.ps1`, once the re-run is over. It refuses while a launcher, order, run, test or
    the idle watcher runs; lists the re-run's cells and refuses unless all are VALID (or `-Force`); refuses if a live
    file changed since the drafts were made from it (`e6/harness/BASE.sha256`); backs up each file it replaces; and
    prints the installed files' sha256. `-DryRun` shows the plan.
  - **Checked without a GPU, 2026-12-09:**
    - all 40 stack × model × knob combinations (2 × 2 × 10) give byte for byte the same command, or the same
      refusal for a knob a stack doesn't have, from the drafted `servers.sh` as from the live one, with `E6_PROFILE`
      unset and empty;
    - vLLM 0.34.0's `ProfilerConfig` accepts both profiler configs, and its `StartProfileRequest` the start body;
    - the drafted `run.sh` end to end against stubs (a fake SGLang-like server, a stub nsys and a stub nvidia-smi;
      the real client, trigger and extractor, synthetic traces): a plain run, an nsys node-level run and a torch run
      all finish; the trigger fires after 8 of 32 requests and sees the capture end; the stub nsys starts with SIGINT
      not ignored, gets it, and writes its report; `profile` is complete. A plain run's log lines and `run.json` keys
      and values match the live `run.sh`'s. Five bad invocations exit 2 before the GPU preflight;
    - `check-e6-test.py` and `make_order_e6.py` on those stub runs, and `install-harness.ps1 -DryRun` (refused while
      the watcher runs; with that check removed in a scratch copy: the re-run cells not VALID yet, the live files
      matching `BASE.sha256`, the copy plan).
- **Time.** Each run is a single point (server start, warm-up, one point, the report written), so it is shorter than
  an E2 sweep run. The plumbing test's 8 nsys runs give the estimate in `runs/order-e6.txt`'s header, as in v1.3:
  2.4–4.1 min per run (medians per stack and c), about 0.4 h for the 8 runs, plus the rest step before each.

### v1.6 (2026-12-10): E7 fixed before its data: configurations, fit rule, choice rule, KV left over, points

**The user's decisions** (2026-12-10, "Accept all five"): the full grid, run whatever the results; the KV left over as
an estimate plus one confirming probe per stack, SGLang's capped at 7,168 tokens; 3 repeats of each timed point; FP8
KV left out; E6's dataset before E7's.

**What E7 asks** (v1, section 6): does Qwen3-8B-AWQ fit on this GPU under WSL2; what are the smallest changes from
default that make each stack start and serve with no spill; how many KV tokens are left over; and what a W3 (c = 1)
and a W1 (c = 4) point look like at that configuration.

**Model M4:** Qwen/Qwen3-8B-AWQ @ `4da05a8edb55c6046cce958586c33b61da07bb79`, `~/models/Qwen3-8B-AWQ` (step 0's
original M2 pick). 36 layers, 8 KV heads × 128, FP16, AWQ 4-bit; 147,456 B of KV per token. E7 is its only use; M3 is
part 2's model, so it is M4.

**Settings every configuration shares:** section 3's, unchanged: context 4,096 (`--max-model-len`,
`--context-length`), seed 0, served name `m`, and the stacks' defaults for everything not named below.

**KV size N = 4,224 tokens** in every configuration but `default`, on both stacks. vLLM needs KV for one full
4,096-token request plus about 64 tokens (v1.3); 4,224 is E4's `kv-4224`. Neither point is KV-limited at it: W3 at
c = 1 holds 640 tokens, W1 at c = 4 holds 2,048.
- vLLM: `--kv-cache-memory-bytes 622854144 --gpu-memory-utilization 0.85` (section 3's form).
- SGLang: `--max-total-tokens 4224 --mem-fraction-static F(4224)`. F(n) is the smallest multiple of 0.01 with
  A × F ≥ W + n × 147,456 B + R, where A = 6.89 GB is the memory SGLang finds free before loading (its log; step 0
  for this model, and E4's M2 logs give the same 6.89 on driver 621.47), W = 5.73 GB is this model's weights (step 0),
  and R = 0.10 GB is the rest of SGLang's pool step at step 0 (1.16 − 0.50 − 0.5625 GB). SGLang's "GB" is GiB (its
  K and V sizes for 4,096 tokens are logged as 0.28 GB each, i.e. 0.28125 GiB). F(4,224) = 0.94. With
  `--max-total-tokens` set, the fraction only caps the pool: SGLang allocates N tokens, and the evidence rule checks
  that it logs exactly N.

**The grid.** Seven configurations per stack. "Trim" keeps CUDA graphs for small decode batches and drops the large
prefill graphs; "no graphs" drops them all.

| Config | vLLM adds | SGLang adds |
|---|---|---|
| `default` | nothing (KV sized by vLLM: the extensible cache, util 1.0) | nothing (automatic fraction) |
| `kv` | the fixed KV size N | the fixed KV size N |
| `kv-chunk` | + `--max-num-batched-tokens 1024` (E4's `chunk-1024`) | + `--chunked-prefill-size 1024` (E4's `chunk-1024`) |
| `kv-trim` | + `--max-cudagraph-capture-size 8` (E4's `graphs-8`) | + `--disable-prefill-cuda-graph` (decode graphs stay, up to batch 8) |
| `kv-chunk-trim` | both of the above | both of the above |
| `kv-nograph` | + `--compilation-config '{"cudagraph_mode": "NONE"}'` | + `--disable-prefill-cuda-graph --disable-decode-cuda-graph` |
| `kv-chunk-nograph` | + chunk 1,024 and no graphs | + chunk 1,024 and no graphs |

**Fit probes.** One run (section 7) per configuration and stack: W1 at c = 4, 32 requests (section 4's clamp), run ID
`<time>-<stack>-M4-W1-E7-fit-<config>-r1`, stored in `data/raw` like every run. All 14 run, whatever the results, in
this order, which alternates the stack that goes first: `default` vLLM, SGLang; `kv` SGLang, vLLM; `kv-chunk` vLLM,
SGLang; and so on. `run-order.ps1` re-runs an INVALID probe once, as it does every INVALID run.

**Fit rule, per attempt.**
- **Fits:** the server became ready; it logged exactly N KV tokens (vLLM "GPU KV cache size: 4,224 tokens", SGLang
  "#tokens: 4224"; for `default`, at least 4,096); the configuration's settings are in `server.log` (the evidence
  patterns in `analysis/e7.py`, checked against real logs by the plumbing test); and section 7's conditions 2, 5, 6
  and 7 hold. Conditions 1, 3 and 4 (AC power, the cooldown gate, exact token counts) don't bear on memory, so they
  are reported but don't decide a fit.
- **Doesn't fit:** the server stopped before it was ready, with a memory error in its log (the patterns in `e7.py`,
  taken from step 0's own lines: "No available memory for the cache blocks", "KV cache is needed, which is larger
  than the available KV cache memory", "less than desired GPU memory utilization", "leave no GPU memory for the KV
  cache", and CUDA's "out of memory"); or it served and condition 7 failed (a spill); or condition 5 failed with an
  out-of-memory error in its log.
- **Inconclusive:** anything else: conditions 2 or 6 failed (something else held the GPU), a crash without a memory
  error, a setting not in evidence, or a KV size other than N.

**Per configuration:** *fits* if every conclusive attempt fits; *doesn't fit* if every conclusive attempt doesn't;
*marginal* if both happened (it doesn't count as fitting); *inconclusive* if no attempt was conclusive.

**The smallest change that fits (the choice rule).** Per stack, the first configuration that fits, in this order:
`default`, `kv`, `kv-chunk`, `kv-trim`, `kv-chunk-trim`, `kv-nograph`, `kv-chunk-nograph`.
- Why this order: fewer changes first. Of the single changes, the 1,024-token prefill budget comes first: E4 found it
  no different from the default at c ≤ 4 on M2, on both stacks. Trimmed graphs come next (E4 found vLLM's `graphs-8`
  no different at every c; SGLang's prefill-graph switch has no E4 data). Turning CUDA graphs off comes last, after
  every configuration that keeps them, as the change expected to cost the most decode speed.
- The other configurations are reported, not chosen. If none fits on a stack, E7 says so, with the evidence, and that
  stack has no timed points.
- If an earlier configuration is inconclusive, the choice is still the first that fits, and the report marks the
  inconclusive one before it.

**KV tokens left over.** For each stack's chosen configuration: the headroom is 7,800 MiB minus P, the measured
Dedicated Usage peak of its fitting attempt (condition 7's own number, from the end of warm-up to the end of the
client). As tokens: floor(headroom × 1,048,576 / 147,456). The capacity estimate is C = 4,224 + that.
- One confirming probe per stack at N′ = C rounded down to a multiple of 64 (run ID
  `…-M4-W1-E7-fit-<config>-n<N′>-r1`; vLLM gets N′ × 147,456 bytes, SGLang `--max-total-tokens N′` and F(N′)). It is
  judged by the fit rule with N′ in place of N. The report says "N′ tokens fit (measured)", or "the probe at N′
  didn't fit; 4,224 is measured", with the estimate C beside it.
- SGLang's N′ is at most 7,168, the largest multiple of 64 with F(N′) ≤ 0.99 (F(7,232) = 1.00). A fraction of 1.00
  would let the weights and the KV pool take all of the 6.89 GB SGLang finds free. If C is larger, SGLang's probe runs
  at 7,168, and the report says it was capped.
- No probe if N′ is less than 4,224 + 64. Every fitting configuration's headroom is shown in the fit table, as an
  estimate.

**The two timed points.** Per stack, at its chosen configuration with N = 4,224: W3 at c = 1 and W1 at c = 4, 3
repeats each (section 7), run IDs `…-M4-W3-E7-<config>-r<n>` and `…-M4-W1-E7-<config>-r<n>`. 12 runs: r1 vLLM then
SGLang, r2 SGLang then vLLM, r3 vLLM then SGLang; within a stack, W3 then W1. A run is used if it is VALID and passes
the fit rule's evidence test (KV = N, the settings in its log). Probes are never timing data.
- The second order file (confirming probes, then the timed runs) is written by `bench/make_order_e7.py --stage points`
  from the fit probes' data by these rules, after all 14 probes are done. No choice is made by hand.

**Analysis** (`analysis/e7.py` → `analysis/out/e7.md`, `data/derived/e7-*.csv`):
- Step 0's five tries, read from the committed logs and classified by the same memory-error patterns, with their
  logged numbers (driver 592.00).
- The fit grid per stack: per configuration, its attempts, the outcome, the KV size logged, the measured and startup
  Dedicated Usage peaks, Shared Usage at the end of warm-up and its maximum, and the headroom estimate.
- Each stack's choice, its flags, and the KV left over.
- The points, as the median and min-max range of 3 repeats (section 8):
  - W3 at c = 1: decode tok/s (1,000 / TPOT p50, E1's definition), its fraction of the roofline at the start and end
    of decode (E1's v1.2 ceiling: 358 GB/s ÷ (M4's weight bytes read per step, from `weights.py`, + the KV bytes at
    128 and 640 tokens)), and TTFT p50;
  - W1 at c = 4: output tok/s, TTFT p50, TPOT p50.
- vLLM against SGLang on M4 by section 8's rule (their configurations may differ; the table says how).
- M2's E1 (W3, c = 1) and E2 (W1, c = 4) medians beside them, as context: a different model, so a ratio only, no
  section-8 call.
- E0-E6's outputs don't change: E1-E3 skip knob runs already, and `collect.py` lists E7's runs like any other.

**Why:** v1 asked for the smallest changes that make the 8B fit, which needs a rule for "smallest" fixed before the
data, and the same changes tried on both stacks. The grid reuses E4's settings where E4 measured them on M2, adds the
graph switches the 8B needs, and runs everything, so the choice is mechanical. The KV size is fixed at E4's 4,224 so
both stacks hold the same KV, as section 3 requires of every comparison. FP8 KV is left out because it changes the
model's numbers, not only its memory.

**Harness** (drafted 2026-12-09 in `e7/harness/`, on top of E6's; installed 2026-12-10 at 04:16 for the plumbing
test):

- `bench/servers.sh`: model M4 (`Qwen3-8B-AWQ`, N = 4,224, 147,456 B per token, SGLang fraction 0.94). For M4,
  `server_cmd` reads the knob as E7's: an optional `fit-` prefix (the probes), a configuration, an optional `-n<N>`
  suffix (the confirming probe), and builds the grid's flags. M4 takes only E7 knobs, and SGLang refuses an N above
  7,168. M1 and M2 commands are unchanged.
- `bench/run.sh`: E7 runs need model M4 (and M4 needs E7), one closed-loop point, no `SERVER_EXTRA`.
- `run.ps1`: `-Model M4` and `-Experiment E7`, with the same refusals before sync. `run-order.ps1`: the tag pattern
  takes `E7:`.
- `bench/make_order_e7.py`: `--stage fit` writes the 14 probes; `--stage points` writes the confirming probes and the
  12 timed runs from the probes' data, and refuses while any configuration is undecided.
- `analysis/e7.py` (from `e7/e7.py`), `analysis/run.sh` runs it when E7 runs exist, and `analysis/common.py` gains
  M4's N and KV bytes per token (so `collect.py` can mark KV-limited points for E7's runs).
- `diag/test-e7.ps1` and `diag/check-e7-test.py`: the plumbing test (below).
- `e7/install-harness.ps1` refuses while runs or the watcher are active. It also refuses unless E6's harness is
  installed: the live files must match `e7/harness/BASE.sha256`, which holds the hashes of E6's drafts and of the
  current `analysis/common.py`. It backs up what it replaces. `e7/harness/e7.patch` holds E7's lines alone, as a diff
  against E6's drafts. If a live file changes first (say, a fix from E6's plumbing test), E7's lines are re-applied
  from it.

**Plumbing test (GPU, `-Test`, before the pre-registration commit):** 6 runs: vLLM and SGLang `fit-default`, vLLM and
SGLang `fit-kv-trim`, vLLM and SGLang `fit-kv-nograph`. It checks that each command parses, the KV size and the
settings appear in the log as the evidence patterns expect (the vLLM `cudagraph_mode` pattern is a guess until then),
a failed start is recorded with its error line, and the client builds exact-length Qwen3 prompts. It can change only
how a setting is passed or recognised, not the grid, the order or the rules. Its numbers are tests, not findings.

Outcome (2026-12-10, `data/test`): every flag reached the server, as its logged arguments show.
- Both defaults failed to start with memory errors the fit rule reads: vLLM "No available memory for the cache
  blocks", SGLang "Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.504".
- `kv-trim` and `kv-nograph` logged 4,224 KV tokens on both stacks, SGLang at F = 0.94.
- The vLLM `cudagraph_mode` NONE pattern, a guess until then, matched, and no graph capture ran. SGLang's prefill
  and decode graph switches were recognised.
- No pattern or flag needed fixing.
- As tests only: SGLang's `kv-trim` and `kv-nograph` runs were VALID; vLLM's spilled (condition 7, Shared Usage 340
  and 850 MiB at the end of warm-up).

**Checked offline (2026-12-10, no GPU).**

`e7/test_e7.py`: 152 checks, 0 failures. It runs in the frozen vLLM venv and writes only under `~/.cache/e7test`.
- **The fit rule on step 0's committed logs.** It reads 5 tries. Four didn't start, each with its own memory-error
  line. SGLang's trimmed try served at up to 8,013 MiB Dedicated, with 231 MiB Shared: a spill.
- **A synthetic E7 dataset of 38 runs.** Each is a real M2 run folder with `run.json` and `server.log` edited to
  look like E7 runs (model M4, the knob, E7's KV size and flags). The requests and Windows memory logs are left
  untouched. The sources: a failed vLLM start from `data/test`, E4's spilled and VALID W1 runs, and E1's W3 and E2's
  W1 runs.
  - Every per-configuration outcome comes out as built: fits, doesn't fit, marginal (an INVALID spill, then a
    VALID run), inconclusive (condition 6 failed twice, or vLLM still captured graphs).
  - Both choices come out right. SGLang's is marked "kv-chunk, kv-trim before it are not decided".
  - The headroom arithmetic: 449 MiB → 3,192 tokens → N′ = 7,360. 383 MiB → N′ = 6,912.
  - Both `make_order_e7.py` stages, and the refusal while a probe is undone.
  - A VALID timed run with the wrong KV size isn't used.
  - The roofline per run, to 10⁻⁹.
  - The points equal E1's and E2's committed medians, M4 / M2 = 1.00, since the runs are M2's own. For example,
    W3 decode is 58.2 (57.3–59.6) on vLLM and 60.1 on SGLang; W1 c = 4 output is 201.1 and 205.7 tok/s.
- **Server commands.** For M1 and M2, E7's `servers.sh` gives exactly E6's 192 results: every E4/E5 knob, with and
  without each E6 tracing level, commands and refusals alike. Every M4 knob (all 7 configurations, with and without
  `fit-` and `-n<N>`) gives the command `e7.flags()` describes. Bad knobs are refused, and so is SGLang above 7,168
  tokens. F(N) in bash equals Python's for N = 4,096 to 12,288.
- **`run.sh` refusals.** The E7 refusals all fire before preflight: M4 without E7, E7 on M2, a sweep, a rate,
  `SERVER_EXTRA`, a bad knob.
- **The analysis on the real data** (0 E7 runs): e7.md shows step 0, an empty grid ("awaiting"), and M2's context.
- **The PowerShell files** parse.
- **The installer:** `e7/install-harness.ps1 -DryRun` refuses while the idle watcher runs (pid 29292). The hashes in
  `BASE.sha256` match E6's drafts and the live `analysis/common.py`.

Found and fixed by the test: SGLang's fraction for N above 7,168 would be 1.00. The cap is now in `e7.py` and
`servers.sh` (the user's decision on the confirming probe).
