# #7 serving worklog: measurement protocol

**Status: v1.2, 2026-12-05** (v1 frozen 2026-12-03). v1.1 changes only the client's connection pool, and v1.2 only how E1's roofline counts weight bytes; see section 13. E1 and E2 were measured with the v1 client, and E3 onwards uses v1.1's.
- Step 0 is complete except nsys in WSL2 (E6, the one item still marked *(verify)*). Both stacks serve both models at the frozen KV size N without spill, at startup and under load.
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
| Driver / CUDA | driver 592.00 (CUDA 13.1 cap). torch 2.14.x wheels bring their own **CUDA 13.0.3** runtime, so no toolkit install is needed *(confirmed at step 0)* | `nvidia-smi`, wheel metadata |
| OS | WSL2 Ubuntu-24.04 (24.04.4 LTS), kernel 6.18.33.2-microsoft-standard-WSL2, Python 3.12.3. Never switch mid-study | `uname -r`, `/etc/os-release` |
| WSL resources | 20 threads, 7 GB RAM (default; no `.wslconfig`), 2 GB swap. Raise them only if a stack runs out of host memory, and record the change | `free -g`, `nproc` |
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

**Why not Qwen3-8B-AWQ (the original M2 pick)?** At step 0 it **didn't start on either stack's defaults under WSL2**. Its 5.7 GiB of weights plus vLLM's 0.53 GiB of activations and 0.6 GiB of CUDA graphs already exceed the 6.87 GiB budget, and SGLang's automatic fraction left no KV at all. Trimmed (KV = 4096 tokens), SGLang served it with 0.00 GB to spare and **spilled ~114 MiB** into shared memory. It's kept on disk (`@ 4da05a8edb55c6046cce958586c33b61da07bb79`), and "what it takes to fit an 8B model on 8 GB under WSL2" becomes a write-up section (E7), not a sweep model.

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
| E0 | Sanity: each stack answers, the chat template is applied, and greedy outputs are coherent. Report the share of 20 prompts whose first 32 greedy tokens match between stacks. A low match rate means a config problem, not a result. Qwen3 chat thinks by default (`<think>…</think>`); E0 sends `chat_template_kwargs: {"enable_thinking": false}`. At step 0, with thinking on, both stacks gave identical greedy chat output on M1 | M1, M2 | pass/fail plus the match rate |
| E1 | Batch-1 decode vs roofline | M1, M2 × W3 | tok/s and % of ceiling |
| E2 | Throughput vs latency curves | M1, M2 × W1, W2, concurrency sweep | Curves plus a table |
| E3 | Goodput at the SLO | M1, M2 × W1, W2, Poisson sweep | Max goodput per stack |
| E4 | Knobs, one at a time from the default, on M2 × W1 | Memory fraction (0.80 / 0.90), max sequences, chunked-prefill size, FP8 KV cache (only if both stacks support it on sm_86), CUDA-graph max batch, and the same-attention-backend control | Change vs default |
| E5 | Prefix caching on vs off | M2 × W4 | TTFT and throughput change |
| E6 | Where time goes: one trace per stack at c=1 and c=16, M2 × W1. Primary tool is `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node` *(verify it works in WSL2)*. Fallback is each server's `/start_profile` torch profiler | — | Time share for attention, GEMM, sampling and other kernels, plus CPU gaps between decode steps |
| E7 | Does an 8B model fit? Qwen3-8B-AWQ under WSL2: the smallest changes from default that make each stack start **with no spill**, the KV tokens left over, and a single W3 (c=1) and W1 (c=4) point. Step-0 failures are included as data (section 2) | Qwen3-8B-AWQ × W3, W1 | Fit table plus two points per stack |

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
data/raw/<run_id>/       run.json (config, preflight, harness sha256s, validity), win.json (AC, campaign check,
                         Windows GPU apps), server.log, requests.jsonl (one line per request, warm-up included and
                         marked), summary.json + client.log (the client's own check), telemetry.csv (nvidia-smi 1 Hz),
                         win-gpu-mem.csv (Windows Dedicated/Shared Usage 1 Hz); cross-check runs add native.json,
                         native.log, after/, crosscheck.json
data/test/<run_id>/      same layout: every run made before the FROZEN-v1 marker exists, and every -Test run.
                         Never used for results
data/derived/            produced only by analysis/*.py
docs/img/                produced only by analysis/plot_*.py
runs/order.txt           the pre-registered run order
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

## 10. Part 2: MI300X (free AMD credit)

Use the same client, workloads, SLOs and analysis code. Use a ROCm build of each stack (the images AMD's cloud provides; record digests). Choose a larger model that startups actually serve. It fits easily in 192 GB.

Measure the bandwidth ceiling on the VM with a simple copy kernel. Don't take it from the spec sheet. Run E0–E3 and E5 on a single-GPU VM. Write `runs/order-mi300x.txt` before activating the credit, so no credit hours go to setup.

## 11. Step 0: environment check (first session with no chain running)

Progress is logged in `step0-log.md`.

1. ✅ 2026-12-02: no chain running, AC power.
2. ✅ 2026-12-02 (Ultimate mode): driver 592.00, 6030 MiB free, idle 57.0 °C. Redone in Standard mode on 2026-12-03 (item 6), which set T_start and the free-VRAM floor.
3. ✅ 2026-12-02: stacks plus M1 installed on the hotspot (`setup-step0.sh`; vLLM venv 53 min, SGLang 6 min, M1 27 min).
4. ✅ 2026-12-02: both servers answered on M1 (`smoke-step0.sh`). vLLM passed first time. SGLang needed two toolchain fixes: nvcc 13.0.88 and the CUDA_HOME shim. See section 1 and `step0-log.md`.
5. ✅ 2026-12-02: *(verify)* items settled, except nsys in WSL2. Settling that needs the Nsight Systems Linux CLI installed in WSL, a download that needs an OK before E6.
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
3. Method: link to this protocol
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
