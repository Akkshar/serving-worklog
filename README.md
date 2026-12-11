# Serving on 8 GB: vLLM vs SGLang on an RTX 3070 Ti Laptop

**Status:** E0–E7 are done: 170 runs, 132 VALID, 2026-12-03 to 12-10. One E4 cell, vLLM `chunk-4096`, has 1 of
its 3 repeats; a re-run of the other two went over the memory limit again, so it's reported as incomplete. Every number
below is produced by a script from `data/raw`, which is never edited.

The same results as a blog post: [akkshar.github.io/serving-worklog](https://akkshar.github.io/serving-worklog/).

**Question:** on one 8 GB consumer GPU, which serving stack gives more useful throughput at a stated latency target, and
why?

## The headline in four numbers

- **84–87 %.** At batch 1, decode on Qwen3-1.7B (BF16) runs at 84–87 % of the card's memory-bandwidth ceiling on
  both stacks. Qwen2.5-7B-Instruct-AWQ runs at 73–76 %. Neither stack is clearly faster. ([E1](#e1-batch-1-decode-against-the-roofline))
- **25 of 28.** A closed-loop concurrency sweep covers 2 models × 2 workloads × 7 concurrencies. Output throughput
  shows no clear difference at 25 of those 28 points. vLLM leads at the other 3: chat on the small model at c = 16–64,
  by up to 1.23×. ([E2](#e2-throughput-and-latency-under-a-concurrency-sweep))
- **1.30×.** This is the one clear gap in peak goodput at the latency target. Small-model chat runs under Poisson
  arrivals, and the goodput counts requests that meet the SLO. vLLM peaks at 2.97 req/s and SGLang at 2.29. The other
  three model × workload pairs peak within noise of each other. ([E3](#e3-goodput-at-the-slo-under-poisson-arrivals))
- **3.98–4.79×.** With a 1,024-token prefix shared by every request, turning prefix caching off cuts output
  throughput 3.98–4.79× at c = 16–64, on both stacks. No other setting changed comes close, and the two stacks
  tie on it. ([E5](#e5-prefix-caching-on-vs-off))

On this card, the fixed KV cache sets the limit more than the choice of stack does. From the first KV-limited
concurrency on, output throughput stops rising for every model and workload, on both stacks: it never gains more than
2 %. Time-to-first-token keeps climbing. At c = 64 the median TTFT is 7.7–12.6 s for small-model chat and 127–137 s for 7B RAG.

The server knobs say the same from the other side ([E4](#e4-which-server-knobs-matter-on-8-gb)). The ones that clearly
change results set how many requests run at once, or how much prefill goes into a step: half the KV cache, a cap of 15
running requests, a smaller prefill budget. Four of the 13 knob and stack pairs don't fit in 8 GB at all.

Memory also decides whether a model runs at all. Qwen3-8B-AWQ didn't start on either stack's defaults. It served
without a spill once its KV cache was fixed at 4,224 tokens and its CUDA graphs were trimmed; the fixed KV cache
alone, or with a smaller prefill budget, still spilled ([E7](#e7-does-an-8b-model-fit)). Profiler traces of the 7B
model at batch 1 put about 90 % of a decode step's GPU time in matrix multiplies, with the GPU idle under 1 % of the
time ([E6](#e6-where-the-time-goes)).

## Setup, and why 8 GB

An 8 GB laptop GPU is the realistic "serve it locally" machine. Weights, KV cache, activations and CUDA graphs all
have to fit, and they don't fit by much.

| | |
|---|---|
| GPU | RTX 3070 Ti Laptop, 8 GB, sm_86. Memory-bandwidth ceiling 358 GB/s, measured on AC power with [gpu-qsim](https://github.com/Akkshar/gpu-qsim/blob/main/BENCH.md). Armoury Crate Standard GPU mode, so the display runs on the iGPU; Manual operating mode, 120 W max TGP |
| OS | Windows 11 + WSL2 Ubuntu 24.04. NVIDIA driver 592.00 for E0–E3, 621.47 for E4–E7 |
| Stacks | **vLLM 0.34.0** (torch 2.14.0) and **SGLang 1.0.0** (torch 2.14.1), in separate venvs |
| M1 | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), BF16, KV cache fixed at **11,520 tokens** |
| M2 | [Qwen/Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ), 4-bit AWQ, KV cache fixed at **7,936 tokens** |
| M4 | [Qwen/Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ), 4-bit AWQ, E7 only. KV cache **4,224 tokens** where E7 fixes it ([E7](#e7-does-an-8b-model-fit)) |
| Server flags | Each stack's defaults, except a KV cache of the same size on both (vLLM `--kv-cache-memory-bytes`, SGLang `--max-total-tokens`), a 4,096-token context and seed 0. Full commands in [PROTOCOL section 3](PROTOCOL.md) |

Both models are pinned by Hugging Face revision. Qwen3-8B-AWQ was the first pick for M2. It didn't start on either
stack's defaults under WSL2, and when trimmed to fit it spilled. What it takes to fit an 8B model is E7.

**The real memory ceiling is not 8 GB.** Under WSL2, `nvidia-smi` shows 8,014 MiB free and CUDA reports 7,097 MiB. The
working limit is the Windows `Dedicated Usage` counter, which plateaus at 7,867 MiB on this card. Past that point,
allocations don't fail. They land in system RAM, where `nvidia-smi` can't see them, and they run at about a tenth of
the speed: re-touching 9 GiB ran at 29.8 GB/s effective, against 346 GB/s for a block resident in VRAM. So every run
here logs the Windows counters at 1 Hz, and any spill makes the run INVALID ([PROTOCOL section 1](PROTOCOL.md)).

**The card runs hot.** Under sustained load the GPU sits at 85–87 °C with software thermal slowdown active. In E1 that
was every sample of every run. The SM clock falls 23–38 % between the first 4 and the last 8 requests of a 32-request
run, while the memory clock holds at 6,150 MHz. That's why every run starts from a cooldown gate, and why the protocol
runs repeats in alternating order.

### Workloads

| ID | Shape | Input | Output | Used in |
|---|---|---|---|---|
| W1 | Chat | 256 | 256 | E2, E3, E4, E6, E7 |
| W2 | RAG (prefill-heavy) | 2,048 | 128 | E2, E3 |
| W3 | Single-user decode | 128 | 512 | E1, E7 (c = 1) |
| W4 | Shared prefix | 1,024 shared + 128 unique | 128 | E5 (chat SLO) |

**SLOs, fixed before any data:** chat TTFT ≤ 1,000 ms; RAG TTFT ≤ 2,000 ms; TPOT ≤ 50 ms for both, about 20 tokens/s
per user. **Goodput** is the number of completed requests per second that meet both SLOs.

## Method

The full method is in [PROTOCOL.md](PROTOCOL.md). In short:

- **Frozen before data.** v1 was committed and tagged before the first measured run. Every change since is a numbered
  version with its reason in section 13:
  - v1.1: client connections expire after 2 s idle;
  - v1.2: E1's roofline counts the bytes a decode step actually reads;
  - v1.3: E4 and E5 fixed before their data;
  - v1.4: a part 2 on one datacenter GPU (an MI300X), fixed before its data;
  - v1.5: E6's tracing, fixed before its data;
  - v1.6: E7's configurations and rules, fixed before its data.
- **Pre-registered run orders** (`runs/`). There are 3 repeats per cell. The stack order alternates between repeats,
  and so does the direction of the concurrency or rate sweep, so neither stack always gets the cool GPU.
- **Cooldown gate.** A run starts only when the GPU temperature is ≤ 50 °C, averaged over 10 s: the idle temperature
  plus 5 °C. The server restarts for every run.
- **Seven validity conditions**, checked by `bench/validate.py`:
  1. AC power;
  2. nothing else on the GPU (Steam's client counts);
  3. the cooldown gate was met;
  4. every request returned exactly the expected tokens;
  5. no client errors;
  6. Standard GPU mode with ≥ 7,914 MiB free;
  7. no spill while measuring.

  An INVALID run is kept, listed below, and re-run.
- **One client for both stacks**: the same request generator, fixed seeds and streaming. It agrees with each stack's
  own benchmark client to within 2 %.
- **What counts as a difference.** Two stacks differ only if their medians are more than 10 % apart *and* their
  min–max ranges over the 3 repeats don't overlap. The laptop drifts about 10 % between back-to-back runs. Anything
  smaller is reported as "no clear difference" (≈ in the tables).

### E0: do both stacks serve the same model?

Each stack got 20 chat prompts per model, greedy, 32 tokens, thinking off ([e0.md](data/derived/e0.md)).
- Both stacks answered 20/20 on both models, with the chat template applied, and every reply reads coherently.
- The first 32 tokens are identical on both stacks for **19 of 20 prompts on M1 and 17 of 20 on M2**.
- All 4 mismatches are near ties. At the first differing token, each stack picked the other's runner-up, and both
  log-probability gaps were at most 0.5 nats (7 of the 8 at or under 0.11). That fits two implementations of the same
  model whose floating-point rounding differs, not a configuration error.

## E1: batch-1 decode against the roofline

W3 (128 in, 512 out), one request at a time, 32 requests per run. Decode tokens/s = 1000 / median TPOT. The ceiling is
358 GB/s ÷ the bytes one decode step reads: the weights plus the KV cache at the current context. The context grows
during decode, so the ceiling is a range ([e1.md](data/derived/e1.md)).

![E1 decode vs ceiling](docs/img/e1-decode.png)

| Model | Stack | Decode tok/s | % of ceiling | TTFT p50 |
|---|---|---|---|---|
| M1 (3.441 GB read per step) | vLLM | 86.9 [86.1–88.0] | 83.8–85.3 % | 30.7 ms |
| | SGLang | 88.8 [88.7–89.3] | 85.7–87.2 % | 32.6 ms |
| M2 (4.481 GB read per step) | vLLM | 58.2 [57.3–59.6] | 72.9–73.4 % | 96.8 ms |
| | SGLang | 60.1 [60.1–61.0] | 75.3–75.8 % | 99.0 ms |

Median of 3 runs, with the min–max range in brackets.

- **No clear difference between the stacks** on either model, in decode speed or TTFT. The ratios of medians are
  1.02–1.06.
- **The 4-bit model is further from the ceiling.** M1 reaches 84–87 % and M2 73–76 %.
- **Clocks fall through a run** ([e1-thermal](docs/img/e1-thermal.png)).
  - On M1, decode slows 5–6 % between the first 4 and the last 8 requests: vLLM 91.0 → 85.7 tok/s, SGLang
    92.7 → 87.9. The SM clock falls 23–24 %.
  - On M2, decode slows 17–20 %: vLLM 69.9 → 56.0, SGLang 69.3 → 57.4. Its SM clock falls 36–38 %.
  - The memory clock never moves, so M1 behaves as a memory-bound decode should. M2's AWQ dequantisation seems to
    lean on the SM clock as well. That's a hypothesis. E6 doesn't vary the clock, so it can't test it, but its
    batch-1 traces show where M2's step goes: 70.6–71.8 % of kernel time in the 4-bit (AWQ) matrix multiplies, with
    the GPU idle 0.8 % of the time ([E6](#e6-where-the-time-goes)).
- **Why v1.2 changed the ceiling.** The ceiling first counted every tensor on disk, which put M1 at 98.9–102.6 %, above a
  ceiling it can't exceed. v1.2 counts the bytes a step reads: the input-embedding table contributes one row, and the
  LM head is read once. Both figures are in `e1.md`, and the reason is in PROTOCOL section 13.

## E2: throughput and latency under a concurrency sweep

Closed loop at c = 1, 2, 4, 8, 16, 32, 64, on W1 (chat) and W2 (RAG). Each point is the median of 3 runs. Points are
**KV-limited** (shaded in the charts) when c × (input + output) exceeds the fixed KV cache, so the server has to queue
or preempt ([e2.md](data/derived/e2.md)).

![E2 output throughput](docs/img/e2-throughput.png)

| Metric, over all 28 points | vLLM better | SGLang better | No clear difference |
|---|---|---|---|
| Output tokens/s | 3 | 0 | 25 |
| TTFT p50 | 6 | 2 | 20 |
| TPOT p50 | 1 | 8 | 19 |
| Goodput | 5 | 0 | 23 |

- **Small-model chat at c ≥ 16 is the one place vLLM clearly does more work.** Its output throughput is 1.13–1.23×
  SGLang's at c = 16, 32 and 64, and its goodput 1.23–1.59×. vLLM's other two goodput wins are 7B chat at c = 16
  (0.25 vs 0.07 req/s), where both stacks' median TTFT is over the 1 s SLO, and 7B RAG at c = 2 (0.40 vs 0.20), where
  SGLang's median TTFT, 1,983 ms, sits just under the 2 s SLO.
- **SGLang has the lower time per output token in 8 places, by 1.15–1.36×.** These are small-model RAG from c = 2
  (except c = 4), 7B chat at c = 32 and 64, and 7B RAG at c = 2. TTFT mostly goes the other way: vLLM is lower at 6
  points, by 1.10–1.66×. Where both happen at once, it looks like a trade between admitting new prefills and keeping
  running decodes fast. Why each scheduler lands where it does, E6 doesn't show: it traces only 7B chat at the
  default, at c = 1 and 16, where E2 finds no clear difference in TTFT or TPOT. None of the points above is traced.
- **Past the KV limit, throughput stops rising** on every model and workload: it gains 2 % at most beyond the first
  KV-limited point. Meanwhile the median TTFT keeps climbing:
  7.7 s (vLLM) and 12.6 s (SGLang) for small-model chat at c = 64, and 127 s and 137 s for 7B RAG. More concurrency
  buys queueing, not tokens.

TTFT and TPOT charts: [e2-ttft.png](docs/img/e2-ttft.png), [e2-tpot-vs-throughput.png](docs/img/e2-tpot-vs-throughput.png).
Every comparison, including p99s, is in `e2-compare.csv`.

## E3: goodput at the SLO under Poisson arrivals

Open loop, with 6 rates per model × workload chosen from E2 before any E3 run. Each rate sends 200 requests with
Poisson arrivals from one fixed seed, so both stacks get exactly the same arrival times. Rates are labelled nominal;
the plots use the realised rate, which is −9 % to +18 % off nominal for this seed. The client kept to the schedule:
the latest send was 22.8 ms behind, over all 144 points ([e3.md](data/derived/e3.md)).

![E3 goodput](docs/img/e3-goodput.png)

| Model × workload | Peak goodput, vLLM | Peak goodput, SGLang | |
|---|---|---|---|
| M1 × chat | 2.97 req/s [2.72–3.75] | 2.29 [2.27–2.31] | **vLLM 1.30×** |
| M1 × RAG | 0.91 [0.79–0.91] | 0.91 [0.91–0.97] | ≈ |
| M2 × chat | 1.14 [1.14–1.19] | 1.08 [1.07–1.08] | ≈ |
| M2 × RAG | 0.23 [0.23–0.24] | 0.22 [0.21–0.23] | ≈ |

Each cell is the median over 3 runs of each run's best rate, with the min–max range in brackets.

- **Small-model chat: SGLang's tail breaks first.** At a nominal 2.5 req/s, SGLang's p99 TTFT is 950 ms against
  vLLM's 151 ms. At nominal 3 and 3.7 req/s, SGLang's goodput falls to 1.68 and then 0.47 req/s, while vLLM's is 2.72
  and 2.97. At 4.4 req/s both fall: 1.49 and 0.34.
- **Small-model RAG: SGLang holds on longer past the peak.** It has 1.103× and 1.24× the goodput at nominal 1.1 and
  1.3 req/s, though the peaks themselves tie.
- **7B chat: the peaks tie.** At 1.4 req/s vLLM's goodput is 1.12× SGLang's (1.14 vs 1.02), but SGLang's own peak,
  1.08 at 1 req/s, is within noise of vLLM's. Near and past the peak, SGLang's p99 TPOT is lower: 1.24× at 1.4 req/s
  and 1.91× at 2 req/s.
- **Over all 24 rates,** goodput shows no clear difference at 17. vLLM is better at 5 and SGLang at 2. On p99 TTFT,
  vLLM is better at 10 rates and SGLang at 4.

Tail-latency charts: [e3-ttft-p99.png](docs/img/e3-ttft-p99.png), [e3-tpot-p99.png](docs/img/e3-tpot-p99.png).

## E4: which server knobs matter on 8 GB

7B chat (M2 × W1), closed loop at c = 1–64, as in E2. Each knob changes one setting of the frozen default command
([PROTOCOL v1.3, section 13](PROTOCOL.md)). Each stack's default is re-run in the same sessions, and every knob is
compared with it at each c, by the same rule as above ([e4.md](data/derived/e4.md)). A knob run counts only if its
`server.log` shows the setting in effect, at the knob's KV size.

![E4 TPOT, each knob ÷ the default](docs/img/e4-tpot.png)

| Knob | Change from the default | vLLM | SGLang |
|---|---|---|---|
| `kv-4224` | KV cache 4,224 tokens, about half of 7,936. vLLM won't start with less than one full-context request plus a margin | From c = 16: TTFT higher (1.62–2.50×), throughput lower at c = 16 and 32 (1.46×, 1.28×), TPOT lower at c = 32 and 64 (1.48×, 1.39×) | From c = 16: TTFT higher (1.43–3.93×), throughput lower (1.18–1.21×), TPOT lower (1.55–1.58×) |
| `maxseqs-15` | At most 15 running requests: as many as 7,936 tokens hold at full W1 length, so the server never has to preempt. The defaults, 256 and 2,048, are never reached | Throughput higher at c = 32 and 64 (1.18×, 1.12×), TPOT lower there (1.53×, 1.47×). TTFT lower at c = 16 (1.102×), higher at c = 32 (1.43×) | No clear difference at any point |
| `chunk-1024` | Prefill budget per step 1,024 tokens instead of 2,048 | TTFT lower at c = 8, 16 and 32 (1.31×, 1.24×, 1.14×) | TTFT lower at c = 8 and 16 (1.36×, 1.13×); TPOT higher at c = 8 (1.100×) |
| `chunk-4096` | Prefill budget 4,096 tokens | Fits only sometimes: 1 used repeat of 3, so not compared (below) | Doesn't fit (below) |
| `graphs-8` | vLLM's CUDA graphs cut to decode batch 8, SGLang's default range (vLLM's default goes to 512) | No clear difference at any point | (not run) |
| `graphs-64` | SGLang's decode graphs extended to batch 64 (its default stops at 8 here) | (not run) | Doesn't fit |
| `attn-flashinfer` | vLLM on FlashInfer, SGLang's attention backend | Doesn't fit | (its default) |
| `fp8-kv` | FP8 (e4m3) KV cache, still 7,936 tokens, so half the bytes. vLLM's default attention backend can't use it on sm_86, so vLLM's runs use FlashInfer | Doesn't fit | No clear difference at any point |

Per metric, 56 knob × c points have 3 used repeats on both sides. Output throughput differs clearly at 7 of them (2
better, 5 worse), TTFT p50 at 13 (6 better, 7 worse) and TPOT p50 at 8 (7 better, 1 worse). Every knob is KV-limited
from c = 16 at its own KV size; `kv-4224` holds 8 full W1 requests, against 15 at the default. Throughput and TTFT
charts: [e4-throughput.png](docs/img/e4-throughput.png), [e4-ttft.png](docs/img/e4-ttft.png).

- **A smaller KV cache trades throughput and first-token time for faster tokens.** With `kv-4224`, TTFT p50 rises from
  c = 16 on both stacks, by up to 2.50× (vLLM) and 3.93× (SGLang), and throughput falls, while TPOT drops. That fits
  fewer requests sharing each decode step while the rest wait.
- **A smaller prefill budget gets the first token out sooner at mid load.** With `chunk-1024`, the median TTFT at c = 8
  falls under the 1 s chat SLO on both stacks: vLLM 1,210 → 924 ms, SGLang 1,264 → 927 ms. So goodput at c = 8 rises
  from 0.17 to 0.72 req/s (vLLM) and from 0.34 to 0.88 (SGLang), and at c = 16 from 0.26 to 0.63 and from 0.12 to
  0.44. The cost is small: SGLang's TPOT at c = 8 is 1.100× higher, and throughput shows no clear difference anywhere.
- **Capping running requests closes the TPOT gap between the stacks.** At the default, SGLang has the lower TPOT at
  c = 32 and 64 (1.41×, 1.35×), as in E2. With both stacks at `maxseqs-15`, TPOT shows no clear difference at any c,
  and vLLM's output throughput is 1.11× SGLang's at c = 32 and 64. vLLM's own TPOT at c = 32 falls from 37.0 to
  24.1 ms; SGLang's doesn't change clearly. That fits vLLM's default admitting more requests than its KV cache holds
  and paying for it at every step, where SGLang's doesn't. It's a hypothesis that E6 doesn't test: E6 traces only
  the default, at c = 1 and 16, and this gap is at c = 32 and 64.
- **Matching the CUDA-graph range doesn't close it.** With vLLM's graphs cut to batch 8, like SGLang's default,
  SGLang's TPOT lead at c = 32 and 64 stays (1.41×, 1.38×), and vLLM's own TPOT shows no clear difference. The other
  direction, SGLang with graphs up to batch 64, didn't fit.
- **FP8 KV on SGLang: half the bytes, no clear difference.** At the same 7,936 tokens, SGLang's FP8 cache shows no
  clear difference from FP16 at any point. Against `kv-4224`, which holds 4,224 FP16 tokens in 6 % more bytes, FP8 has
  1.16–1.19× the throughput and 1.43–4.13× lower TTFT p50 at c = 16–64, while `kv-4224` has the lower TPOT
  (1.55–1.59×). E4 measures speed only: FP8's effect on output quality wasn't tested.
- **Four knob and stack pairs don't fit on this card.** Each started and served every request exactly, twice. Each
  time, memory was still in system RAM when measuring began: Shared Usage at the end of warm-up was 212–560 MiB, over
  the 160 MiB bar (condition 7). Under v1.3's failure rule they're reported as "doesn't fit on this GPU" and aren't
  retried. They had spilled in their plumbing tests too, so they got one formal repeat instead of three, and their r1
  decided.

  | Pair | Dedicated Usage peak while measuring (limit 7,800 MiB) | Shared Usage at warm-up end (bar 160 MiB) |
  |---|---|---|
  | vLLM `attn-flashinfer` | 7,998 MiB | 560 MiB |
  | vLLM `fp8-kv` (on FlashInfer) | 7,954 MiB | 388 MiB |
  | SGLang `chunk-4096` | 7,620 MiB | 422 MiB |
  | SGLang `graphs-64` | 7,568–7,580 MiB | 212 MiB |
  | for comparison: `default` | vLLM 7,351, SGLang 7,417 MiB | vLLM 84, SGLang 148 MiB |

  On vLLM, FlashInfer alone peaks 647 MiB above the default, more than the whole default KV cache (434 MiB), and an
  FP8 KV cache's halved bytes don't make up for it.
- **vLLM `chunk-4096` fits only sometimes.** Of its 11 attempts, 1 stayed under the limit while measuring: r2, at a
  Dedicated Usage peak of 7,653 MiB. The other 10 (r1 six times over three sessions, r3 four times over two) peaked
  at 7,877–7,931 MiB, over the 7,800 MiB limit (condition 7), with every other condition met; Shared Usage stayed at
  the default's 84 MiB. Four of the 10 came from re-running r1 and r3 in a later session, as section 7 re-runs an
  INVALID run. With fewer than three VALID repeats it isn't compared with the default. A setting this close to the
  8 GB limit can't be relied on to fit.
- **E4's default reproduces E2.** E4's default runs show no clear difference from E2's 7B chat runs at any c, on either
  stack, in output throughput, TPOT p50 or TTFT p50. That holds across the driver, Windows and WSL changes listed under
  limitations, days later.

## E5: prefix caching on vs off

7B (M2) on W4: every request in a run starts with the same 1,024 tokens, then 128 unique input tokens, and gets 128
out. Closed loop at c = 1–64, with the chat SLO. Both stacks cache prefixes by default; `prefix-off` turns it off
(vLLM `--disable-prefix-caching`, SGLang `--disable-radix-cache`). All 12 runs were VALID
([e5.md](data/derived/e5.md)).

![E5 prefix caching off ÷ on](docs/img/e5-prefix.png)

| | vLLM | SGLang |
|---|---|---|
| Output tok/s at c = 64, caching on → off | 482.7 → 121.4 (3.98× lower) | 561.5 → 117.3 (4.79× lower) |
| TTFT p50 at c = 1, on → off | 82 → 606 ms | 83 → 739 ms |
| Highest median goodput, on → off | 2.83 req/s at c = 8 → 0.41 at c = 1 | 2.96 at c = 8 → 0.39 at c = 1 |
| Cache use with caching on (`server.log`) | logged hit rate up to 88.8 % | 157–170 of 160–173 prefill batches hit |

Medians of 3 runs. With caching off, SGLang's runs hit the cache in 0 of 574–575 prefill batches, and vLLM's log no
hit rate.

- **Caching off is worse at 31 of 42 points** (2 stacks × 7 concurrencies × output throughput, TTFT p50 and TPOT p50),
  better at 4, and not clearly different at 7.
- **Throughput** is lower with caching off from c = 2 on vLLM and from c = 1 on SGLang, and 3.98–4.79× lower at
  c = 16–64. With caching on it still rises up to c = 32 (vLLM, 523.2 tok/s) and c = 64 (SGLang, 561.5). The prefix is
  held once, so the cache is KV-limited only from c = 32, against c = 8 without it.
- **TTFT p50 is 5.29–17.46× higher with caching off,** at every c on both stacks. With it on, about 1,024 of each
  request's 1,152 input tokens come from the cache: vLLM's logged hit rate of up to 88.8 % is close to
  1,024 / 1,152 = 88.9 %.
- **TPOT goes both ways.** With caching off it's higher at c = 4–16 on vLLM (1.33–2.14×) and at c = 8 on SGLang
  (1.30×), and lower at c = 32 and 64 on both (vLLM 1.16×, 1.38×; SGLang 1.42×, 1.44×). At high c that looks like
  E4's `kv-4224`: without the cache each request holds 1,280 tokens of KV, fewer fit at once, and the rest wait for
  their first token.
- **Between the stacks, with caching on,** throughput shows no clear difference except at c = 64 (SGLang 1.16×). TTFT
  p50 is lower on vLLM at c = 8–32 (1.17–1.29×) and on SGLang at c = 64 (1.20×). TPOT is lower on SGLang at c = 32 and
  64 (1.36×, 1.48×), much as in E2. Goodput shows no clear difference at any c.

## E6: where the time goes

7B (M2) on W1 at the default settings, closed loop at c = 1 and c = 16, both stacks. Each run captures 1,024 forward
steps with Nsight Systems 2026.6.1.251. The capture starts once a quarter of the point's requests have completed, so
the server is warm and busy. Each stack and c is traced twice, so E6 has 8 runs ([e6.md](data/derived/e6.md)):
- **node level** records every kernel inside the CUDA graphs. It gives where the GPU's time goes;
- **graph level** records each CUDA-graph replay as one activity. It gives the step timing and the gaps, because
  tracing every node adds overhead on the host side, where the gaps are.

**Why c = 1 and 16.** c = 1 is E1's batch-1 decode. At c = 16 the KV cache is full (16 × 512 tokens > 7,936), as in
E2 and E4. vLLM still replays a CUDA graph there, but SGLang's default graphs stop at batch 8, so it runs without one.

**Steps.** A step ends when the sampled token ids are copied back to the host, which each stack does once per step. A
decode-only step is one whose GPU busy time is at most 1.5× the window's median. A step that also prefills a 256-token
prompt stands out. Each trace is checked before it's used:
- the marker must cut 1,024 steps, within 2, less any of vLLM's zero-token iterations;
- at c = 1, prefills must come exactly 256 steps apart (1 prefill and 255 decode steps per request);
- on vLLM, the step counts must match its own step labels.

E6 is descriptive. With one trace per cell there are no ranges, so section 8's rule can't apply, and no difference
between the stacks is called clear. The spread shown is over the ~1,000 steps of each window (p10–p90).

All 8 runs were VALID and passed the checks, and both stacks were traced with Nsight Systems (no torch-profiler
fallback). One launch stopped at the cooldown gate before measuring. vLLM's c = 16 graph-level run came last: the order
runner had first skipped it as already done, because its resume step didn't tell concurrencies apart. That was fixed
in `win/run-order.ps1` before the run.

**Step timing**, decode-only steps, from the graph-level traces:

| | vLLM c = 1 | SGLang c = 1 | vLLM c = 16 | SGLang c = 16 |
|---|---|---|---|---|
| Step, median (p10–p90), ms | 14.41 (14.26–14.59) | 14.37 (14.21–14.47) | 17.02 (16.68–17.77) | 32.26 (24.07–35.07) † |
| GPU busy per step, ms | 14.31 | 14.27 | 16.91 | 15.53 |
| Gap before a step, median, µs | 0 | 0 | 0 | 1 |
| GPU idle, share of the window | 0.8 % | 0.8 % | 0.5 % | 40.4 % † |

† Inflated by tracing: this trace's median step is 1.396× the ITL p50 of the same run's untraced requests before the
capture, over the 1.10 bar (see "Tracing's cost" below).

**Where the GPU's time goes**, share of kernel time in decode-only steps, from the node-level traces:

| | vLLM c = 1 | SGLang c = 1 | vLLM c = 16 | SGLang c = 16 |
|---|---|---|---|---|
| Attention | 6.0 % | 4.6 % | 14.0 % | 8.5 % |
| GEMM: AWQ linear layers | 70.6 % | 71.8 % | 64.2 % | 68.0 % |
| GEMM: FP16 (the LM head) | 19.7 % | 19.9 % | 17.2 % | 18.5 % |
| Sampling | 0.0 % | 0.1 % | 0.1 % | 0.2 % |
| Other: norm, activation, rotary, the rest | 3.6 % | 3.6 % | 4.4 % | 4.8 % |

[e6.md](data/derived/e6.md) also gives the shares over all steps, prefills included, the top kernels of each trace,
and every kernel counted as "other".

- **Batch 1.** A decode step is almost all matrix multiplies: 90.3 % of kernel time on vLLM and 91.7 % on SGLang. The
  4-bit (AWQ) layers take 70.6 % and 71.8 %, the FP16 LM head 19.7 % and 19.9 %, attention 6.0 % and 4.6 %, and
  sampling 0.1 % at most. The GPU is idle 0.8 % of the window on both stacks, so almost none of a batch-1 step is spent
  waiting between kernels: how far M2 sits from the bandwidth ceiling is decided inside the kernels, where the 4-bit
  GEMMs take most of the time. A step takes 14.41 ms (vLLM) and 14.37 ms (SGLang). That's close to the per-token time of the first 4
  requests in E1's M2 runs (69.9 and 69.3 tok/s, about 14.3 and 14.4 ms), and shorter than at E1's medians (58.2 and
  60.1 tok/s, about 17.2 and 16.6 ms), which give the 73–76 %. E6 ran W1 on driver 621.47 and E1 ran W3 on 592.00,
  and E6 neither varies nor reports the SM clock, so it can't say whether the falling clock is why E1's runs slow
  down.
- **At c = 16.** The GEMM share falls to 81.4 % (vLLM) and 86.5 % (SGLang), and attention's rises to 14.0 % and 8.5 %:
  the weights are read once per step for all 16 requests, while attention's work grows with them. vLLM replays a CUDA
  graph: a decode-only step takes 17.02 ms, the GPU is busy for 16.91 ms of it, and it's idle 0.5 % of the window.
  SGLang runs without one at batch 16: its GPU is busy for 15.53 ms per step, while the traced step takes 32.26 ms and
  the GPU is idle 40.4 % of the window. The median gap before a step is 1 µs, so that idle time falls between kernels
  inside each step. The trace inflates it (†): the same run's untraced requests before the capture had an ITL p50 of
  23.11 ms. With one trace per cell, none of this is called a difference between the stacks.
- **Tracing's cost.** Each graph-level trace's median decode-only step ÷ the ITL p50 of the same run's requests that
  completed before the capture: 1.020 (vLLM, c = 1), 1.016 (SGLang, c = 1), 1.048 (vLLM, c = 16) and 1.396 (SGLang,
  c = 16). Only the last is over 1.10, so SGLang's c = 16 gaps and idle share are reported as inflated by tracing. It
  is also the one graph-level trace with no CUDA graph to replay. Nsight Systems didn't slow the servers before it
  started capturing: every run's pre-capture ITL p50 is 0.701–0.929× E4's slowest default repeat at the same c.
- **What E6 doesn't cover.** It traces only the default settings at c = 1 and 16. E4's `maxseqs-15` result is at
  c = 32 and 64, and E2's TPOT and TTFT trade-off appears at several c, so E6 describes neither directly.

The `.nsys-rep` reports stay outside git. Each run folder keeps what `analysis/e6.py` reads, extracted from the
report: `gpu.csv.gz` (one row per GPU activity), `nvtx.csv.gz` (vLLM's step labels) and `trace.json`, with the
report's sha256 in `run.json`.

## E7: does an 8B model fit?

Qwen3-8B-AWQ (M4) was the first pick for M2. At step 0 it didn't start on either stack's defaults, and when trimmed
to fit, it spilled. E7 asks, per stack:
- what is the smallest change from the defaults that starts and serves with no spill;
- how many KV tokens are left over;
- what a batch-1 decode (W3, c = 1) and a light chat load (W1, c = 4) look like there.

See [e7.md](data/derived/e7.md).

**The grid, fixed before the data.** Seven configurations per stack, in order of preference, fewest changes first.
Every one but `default` fixes the KV cache at 4,224 tokens on both stacks: one full 4,096-token request plus vLLM's
margin, E4's `kv-4224`.

| Config | vLLM | SGLang |
|---|---|---|
| `default` | nothing | nothing |
| `kv` | KV 4,224 tokens | KV 4,224 tokens |
| `kv-chunk` | + 1,024-token prefill budget | + 1,024-token prefill budget |
| `kv-trim` | + CUDA graphs up to batch 8 | + no prefill CUDA graphs (decode graphs kept) |
| `kv-chunk-trim` | both | both |
| `kv-nograph` | + no CUDA graphs | + no CUDA graphs |
| `kv-chunk-nograph` | + 1,024-token budget, no CUDA graphs | + 1,024-token budget, no CUDA graphs |

- **One fit probe per configuration and stack**: W1 at c = 4, 32 requests. All 14 run, whatever the results.
  - A configuration **fits** if the server started, logged exactly 4,224 KV tokens and its settings, and served with
    nothing else on the GPU, no errors and no spill.
  - It **doesn't fit** if the server stopped with a memory error, or served and spilled.
- **The choice:** the first configuration that fits. A script writes the next run order from the probes' data
  (`bench/make_order_e7.py`), so no choice is made by hand.
- **KV left over:** 7,800 MiB minus the chosen probe's measured Dedicated Usage peak, at 147,456 bytes per token. One
  confirming probe per stack at that size checks the estimate. SGLang's is capped at 7,168 tokens, the most its
  memory fraction allows.
- **The points:** W3 at c = 1 and W1 at c = 4, 3 repeats each, at the chosen configuration with 4,224 KV tokens. M2's
  E1 and E2 numbers are shown beside them as context, a different model, so a ratio only.

At step 0, on driver 592.00, all five tries failed: four didn't start, each with a memory error (vLLM `util090`,
`default` and `trimN4096`, and SGLang `default`), and SGLang `trimN4096` served but spilled, with Dedicated Usage up to
8,013 MiB and Shared Usage up to 231 MiB.

| | vLLM | SGLang |
|---|---|---|
| Smallest change that fits | `kv-trim`: KV 4,224 tokens, CUDA graphs up to batch 8 | `kv-trim`: KV 4,224 tokens, no prefill CUDA graphs |
| Configurations before it | `default` didn't start (twice); `kv` and `kv-chunk` spilled (twice each) | `default` didn't start (twice); `kv` and `kv-chunk` spilled (twice each) |
| KV tokens that fit | 4,224 is measured: the probe at the estimate, 6,592, went 1 MiB over the limit | 5,824 fit (measured; the estimate was 5,838) |
| W3 c = 1 decode tok/s (% of roofline) | 61.5 [61.0–61.7] (83.7–85.0 %) | 64.1 [63.8–64.2] (87.3–88.6 %) |
| W1 c = 4 output tok/s, TTFT p50, TPOT p50 | 217.2 [216.9–219.1], 506 ms [499–508], 16.6 ms [16.5–16.7] | 227.0 [226.6–227.1], 474 ms [471–497], 15.8 ms [15.8–15.9] |

Points are the median of 3 runs, with the min–max range in brackets.

- **vLLM:** `default` didn't start (no memory left for the cache blocks), and `kv` and `kv-chunk` spilled, twice
  each, at Dedicated Usage peaks of 8,001 and 7,997 MiB. `kv-trim` fit at 7,467 MiB. Of the configurations after it,
  `kv-nograph` fit, and `kv-chunk-trim` and `kv-chunk-nograph` were marginal: each spilled once and fit on its second
  attempt.
- **SGLang:** `default` didn't start (the weights left no memory for a KV cache at its memory fraction, 0.504), and
  `kv` and `kv-chunk` spilled, twice each, at 7,876 and 7,821 MiB. `kv-trim` fit at 7,573 MiB, and so did all three
  configurations after it.
- **The points.** Both stacks ended on `kv-trim`, but their trims differ: vLLM keeps CUDA graphs up to batch 8, and
  SGLang drops only its prefill graphs. Every metric at both points shows no clear difference between them. Against M2
  as context, M4's batch-1 decode rate is 1.06× (vLLM) and 1.07× (SGLang) M2's, and its c = 4 output 1.08× and 1.10×,
  though it reads 8 % more bytes per step (4,853,819,392 against 4,480,752,640). M2's numbers come from E1 and E2, on
  driver 592.00 and Windows build 26200, so these ratios mix the model with those changes.
- **What "fits" means here.** It means this laptop under WSL2: CUDA's 7,097 MiB budget and the 7,800 MiB Dedicated
  Usage limit. E7 ran on driver 621.47, step 0 on 592.00. FP8 KV is left out, because it changes the model's numbers,
  not only its memory.

## INVALID runs and limitations

**38 of the 170 runs in `data/raw` are INVALID**. They are kept as written and were re-run.

| Run | Failed | Why |
|---|---|---|
| `20261203T075008Z-vllm-M1-W3-r1`, `20261203T075732Z-vllm-M1-W3-r1` | 2 (GPU exclusive) | Steam had auto-started at login, and its client sits on the dGPU even with no game open. Steam was shut down for the rest of the study |
| `20261203T150934Z-vllm-M1-W2-r1`, `20261204T012542Z-vllm-M1-W2-r3` | 4, 5 (exact tokens, no errors) | In each, 1 of 820 requests got `ServerDisconnectedError` with no bytes back. The likely cause is a race between the client's pooled connections (15 s idle) and the server closing idle keep-alives (5 s). The v1.1 client expires idle connections after 2 s: on a stand-in server it failed 0 of 42 trials, where v1 failed 2. E3 onwards uses v1.1 |

E3's 24 runs were all VALID. E1's 12 VALID runs and E2's 24 used the v1 client.

E4 has 18 INVALID runs, all on condition 7 (no spill) alone. The four pairs that don't fit account for 8: two
attempts each at r1. As v1.3 fixes, their r2 and r3 would only have followed a VALID r1. vLLM `chunk-4096` accounts
for 10: r1 in 6 attempts over three sessions, r3 in 4 over two, the last 4 in the re-run. Every one is listed, with its memory peaks,
in [e4.md](data/derived/e4.md) and `e4-runs.csv`. E5's 12 runs and E6's 8 were all VALID.

E7 has 16 INVALID runs, and they are its result: a configuration that doesn't fit fails a validity condition by
definition, and v1.6 re-runs such a probe once. 14 are fit probes. The two stacks' `default` didn't start, twice each
(conditions 4, 5 and 7), and 10 attempts spilled (condition 7); [e7.md](data/derived/e7.md) lists each one. The other 2
are vLLM's confirming probe at 6,592 KV tokens, which peaked at 7,801 MiB both times, 1 MiB over the limit
(`e7-attempts.csv`).

`data/raw` also holds 11 folders with no `run.json`, in which nothing was measured (`runs.csv` lists them as STOPPED).
9 are cooldown-gate refusals (`run.sh` exit 4): 7 in E1–E3, one at the E4 re-run's first launch, on 2026-12-08, and
one in E6, on 2026-12-10. One is the empty folder E3's bugcheck left (below); git doesn't keep empty folders, so a
clone has 10. The last, `20261208T034529Z-sglang-M2-W4-E5-default-r1`, stopped when
WSL's kernel panicked after its swap disk went offline on a full drive C:. The next attempt was VALID.

**Limitations:**
- **One laptop and one GPU, under WSL2.** Native Linux could differ, especially in memory headroom.
- **Thermals.** The card runs throttled at 85–87 °C. Results describe this laptop's cooling, at an unchanged fan
  setting, not the chip at its rated clocks.
- **The environment changed between experiments, outside the study.**
  - Windows went from build 26200 (E1, E2) to 26300 (E3 on).
  - WSL's memory limit changed during E3, and was 6 GB from E4 on. Swap in use at an E4 or E5 run's start or end was
    29 MiB at most.
  - The NVIDIA driver went from 592.00 to 621.47 from E4 on.

  Comparisons within an experiment aren't affected. Across experiments, these changes are confounds, though E4's
  default reproduced E2's 7B chat runs within noise at every c. All are recorded in PROTOCOL section 13.
- **The KV cache is fixed at the same size on both stacks.** That's fair, but it's not each stack's out-of-the-box
  behaviour. Both stacks size their memory from CUDA's 7,097 MiB budget, so their defaults leave about 770 MiB of real
  VRAM unused.
- **One model per class, two workloads, fixed input and output lengths,** and SLOs set by me.
- **Chunking differences.** vLLM sometimes streams several tokens in one chunk under load, so inter-token latency
  isn't comparable across stacks. TPOT is used instead.
- **The laptop is not perfectly stable.**
  - Windows bugchecked four times during the study, between 2026-12-05 and 12-10. Two of them named the NVIDIA
    driver, and the fourth, on 2026-12-10, was 0x10E (VIDEO_MEMORY_MANAGEMENT_INTERNAL).
  - None came while a run was measuring. One cut short a cooldown wait and left an empty run folder; the others came
    between sessions.
  - The crashes didn't start with the study. The machine's crash records go back to 2026-08-12, the day after Windows
    was installed, and hold 14 bugchecks of 11 kinds before the study began. Codes that varied that much usually
    point to hardware or firmware rather than one program, but that's an inference. A standard Windows memory test
    on 2026-12-06 found no errors.
  - During E4 and E5, drive C: filled up twice. The first time stopped one E5 attempt before it measured (above). The
    second time WSL couldn't start, which ended a session between runs. Windows Search's indexer was later caught
    filling the drive and was turned off; it's the likely cause of both, but it wasn't checked at the time
    ([docs/step0-log.md](docs/step0-log.md)).

## Reproduce it

Everything runs in WSL2 Ubuntu 24.04 from a clone at `~/serving-worklog`. The scripts find the repo, venvs and models
relative to your home folder (`~/serving-worklog`, `~/models`), so no paths need editing.

**Rebuild every table and chart from the raw data** (CPU only):
1. Clone the repo to `~/serving-worklog`:
   `git clone https://github.com/Akkshar/serving-worklog ~/serving-worklog`. Put the three pinned models in
   `~/models`: Qwen3-1.7B (3.8 GB), Qwen2.5-7B-Instruct-AWQ (5.2 GB) and Qwen3-8B-AWQ (5.7 GB), at the revisions in
   `env/env.json` (`env/download-model.sh <repo> <revision prefix> <folder>`; see the note on `env/` below). The
   analysis reads them for the bytes read per decode step, E0's prompt lengths and E7's KV estimate.
2. The table steps run with `.venv-vllm/bin/python` and import only numpy and, for E0's tokenizers, transformers (the
   frozen venv has numpy 2.3.5 and transformers 5.22.2). The charts use `.venv-analysis`: `bash analysis/make-venv.sh`
   installs matplotlib 3.11.2 and numpy 2.3.5.
3. Two run folders here are empty, and git doesn't keep empty folders. Create them, or `runs.csv` lists one stopped
   folder fewer and `e0.md` one incomplete attempt fewer:
   `mkdir data/raw/20261205T180228Z-sglang-M1-W1-r1 data/e0/20261206T134612Z-sglang-M1-E0`.
4. `bash ~/serving-worklog/analysis/run.sh` rebuilds `data/derived/` and `docs/img/` from `data/raw` and `data/e0`.
   It checks that neither changed, and writes `MANIFEST.json` with every script and output hash.
5. `git status` should show only `data/derived/MANIFEST.json` changed (its time, commit and hashes).
   `model-bytes.json` records each model's folder, so it also differs in those two lines if your home folder isn't
   `/home/akksh`.

**Re-run the benchmark** (Windows 11, WSL2 Ubuntu 24.04 and an NVIDIA GPU; the numbers above are this laptop's):
1. **Environment**, as `env/` records it:
   - `setup-step0.sh` makes the two stacks' venvs at their pinned versions;
   - `fix-nvcc-13.0.sh` and `make-cuda-shim.sh` give SGLang its CUDA 13.0 toolchain;
   - `download-model.sh` fetches the models.

   Each script copies itself into `env/` as it runs (that's how `env/` was filled), so run a copy from outside the
   repo: `cp env/setup-step0.sh /tmp/ && bash /tmp/setup-step0.sh`. E6 also needs Nsight Systems 2026.6.1.251,
   extracted from NVIDIA's `.deb` into `~/nsys-2026.6.1.251`. On this laptop: Armoury Crate's Standard GPU mode, AC
   power, Steam closed.
2. **The limits are this laptop's.** The cooldown gate (a 50 °C start), the 7,800 MiB Dedicated Usage limit and the
   160 MiB Shared Usage bar were set from step-0 measurements here (`bench/validate.py`, PROTOCOL.md). Check them
   against your card before trusting a VALID verdict.
3. **Keep your runs apart.** `data/raw` holds this study's runs, and `run-order.ps1` skips every cell that already has a
   VALID run there, so an order starts nothing in a fresh clone. Use `-Test` for single runs (they go to
   `data/test`), or work on a branch with `data/raw` emptied.
4. **One run** (PowerShell; `win\` runs straight from the clone):
   `pwsh -File \\wsl.localhost\Ubuntu-24.04\home\<you>\serving-worklog\win\run.ps1 -Stack vllm -Model M1 -Workload W1 -Concurrency 1,2,4,8,16,32,64 -Repeat 1 -Test`.

   It:
   - checks AC power and the GPU, and waits for the cooldown gate;
   - starts the server, warms up, sweeps and stops it;
   - writes `data/test/<run_id>/` (or `data/raw/` without `-Test`) with `run.json`, the validity verdict, telemetry
     and per-request records.

   The Windows-side files (the 1 Hz GPU-memory log, `win.json`, session logs) go to `~\serving-worklog-win`, or
   `$env:WORKLOG_WIN_DIR`. For a distro with another name, set `$env:WORKLOG_DISTRO`.
5. **A whole experiment:** `pwsh -File <...>\win\run-order.ps1 -Order <...>\runs\order-e3.txt` (the orders are
   `runs/order-*.txt`). It rests the GPU before each run, re-runs an INVALID run once, and resumes where it stopped.
6. Rebuild the tables as above.

`diag/`, `env/`, `step0/` and `logs/` are records of what ran on this laptop; their comments name the author's folders.

## Repo layout

| Path | What |
|---|---|
| `PROTOCOL.md` | The measurement protocol: frozen at v1 before any result, then changed only by numbered versions (section 13) |
| `docs/step0-log.md` | Environment check and run log: every step-0 number in the protocol comes from here |
| `docs/commit-ids.md` | Before the first push, the commit e-mail was changed, so every commit ID changed. Text written earlier cites the old IDs; this table maps them to the new ones |
| `bench/` | Benchmark harness: shared client, one-run script, frozen server flags, validity checker, native-client cross-check, order helpers |
| `win/` | Windows-side scripts (run wrapper, order runner with rest step, GPU memory logger, spill probes, ASUS settings snapshot) |
| `env/` | Frozen environment: `env.json`, package lists, help dumps, Armoury Crate / ASUS settings snapshots, analysis venv freeze |
| `diag/` | Diagnostics: the v1.1 keep-alive investigation, cooldown-gate and P-state checks, plumbing tests, commit scripts |
| `runs/` | Pre-registered run orders |
| `data/raw/` | Benchmark runs. Never edited |
| `data/e0/` | E0's raw replies |
| `analysis/` | Scripts that build `data/derived/` and `docs/img/` from `data/raw/` (`run.sh` runs them all) |
| `data/derived/` | Tables per point, run and cell; `e0.md`–`e7.md` summaries; `MANIFEST.json` (commit and hashes) |
| `docs/img/` | Charts, drawn from `data/derived/` only |
| `docs/index.md` | The blog post, served by GitHub Pages from `docs/` at [akkshar.github.io/serving-worklog](https://akkshar.github.io/serving-worklog/) |
