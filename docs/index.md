# vLLM vs SGLang on an 8 GB laptop GPU: mostly a tie, and the wall is the KV cache

If you want to serve an LLM on the GPU you already own, an 8 GB laptop card is the realistic case. I wanted a careful
answer to one question: **on that card, which serving stack gives more useful throughput at a stated latency target,
vLLM or SGLang?**

So I wrote a measurement protocol, froze it before taking any data, and ran 170 benchmark runs over eight days on an
RTX 3070 Ti Laptop. vLLM 0.34.0 and SGLang 1.0.0 served three models:
- Qwen3-1.7B in BF16;
- Qwen2.5-7B-Instruct in 4-bit AWQ;
- Qwen3-8B in 4-bit AWQ, to see what it takes to fit.

Everything ran under WSL2. Raw data, scripts and the protocol are in [the repo](https://github.com/Akkshar/serving-worklog).

The short version:
- At batch 1, both stacks decode at **84–87 %** of the card's memory-bandwidth ceiling on the small model, and
  **73–76 %** on the 7B. That's a tie.
- Under a concurrency sweep, output throughput shows **no clear difference at 25 of 28 points**.
- At the latency target, the one clear gap is **small-model chat, where vLLM sustains 1.30× SGLang's peak goodput**:
  2.97 vs 2.29 requests/s.
- On every workload, the limit you hit first isn't the stack. It's the KV cache.
- Of the server settings I changed one at a time, the ones that clearly matter set how many requests run at once, or
  how much prefill goes into a step. Four setting-and-stack combinations didn't fit in 8 GB at all.
- With a 1,024-token prompt prefix shared by every request, turning prefix caching off cuts throughput
  **3.98–4.79×** at 16–64 clients, on both stacks.
- Profiler traces of the 7B put **about 90 %** of a batch-1 decode step's GPU time in matrix multiplies, with the GPU
  idle under 1 % of the time.
- An 8B model in 4-bit doesn't start on either stack's defaults. It fits once its KV cache is fixed and its CUDA
  graphs are trimmed, and then decodes at 61.5 and 64.1 tokens/s at batch 1: a tie again.

## Surprise 1: the card doesn't have 8 GB

Under WSL2, `nvidia-smi` said 8,014 MiB free, and CUDA said 7,097 MiB. Neither is the real limit. I allocated memory in
64 MiB steps and watched the Windows `Dedicated Usage` counter. It plateaued at **7,867 MiB**, and then something worse
happened: **allocations kept succeeding.**

Past the plateau, every new block landed in system RAM, invisible to `nvidia-smi`, and ran at about a tenth of the
speed: 29.8 GB/s effective, against 346 GB/s for memory in VRAM. A server that spills like that doesn't crash. It just
gets slow, and you might benchmark the slowness without knowing.

So every run logged the Windows counters once a second, and any spill made the run invalid. If you serve under WSL2 on
a small card, watch `Dedicated Usage` and `Shared Usage` in Windows, not `nvidia-smi`.

## Surprise 2: it runs at 87 °C, and the clocks fall as it goes

Under sustained load, this laptop's GPU sits at 85–87 °C with thermal slowdown active. In the single-user runs, that
was every sample. Within one 32-request run, the SM clock fell 23–38 % from the first requests to the last, while the
memory clock didn't move.

For a benchmark, that means order matters. Whatever runs second runs hotter. So:
- every run waits for the GPU to cool to 50 °C first;
- the server restarts for every run;
- each configuration runs 3 times, alternating which stack goes first and which direction the sweep goes.

A difference only counts if the medians are more than 10 % apart *and* the min–max ranges of the 3 runs don't overlap.
The laptop drifts about 10 % between back-to-back runs, so anything smaller is noise.

## Result 1: single-user decode is close to the hardware limit, on both stacks

Generating one token at batch 1 means reading every weight once, so the ceiling is bandwidth ÷ bytes read per step.
On the small model, vLLM decodes at 86.9 tokens/s and SGLang at 88.8, which is 84–87 % of the ceiling. On the 7B AWQ
model, they run at 58.2 and 60.1 tokens/s, 73–76 % of the ceiling. Neither difference clears the 10 % bar.

![E1: decode vs the bandwidth ceiling](img/e1-decode.png)

The 7B model loses more speed as the card heats up: 17–20 % from the first requests to the last, against 5–6 % for the
small model. My guess is that 4-bit dequantisation makes it partly compute-bound, so it feels the falling SM clock. The
profiler traces (Result 6) can't settle that, since they don't change the clock, but they do show the 4-bit matrix
multiplies taking over 70 % of a step.

My first ceiling counted every tensor on disk, which put the small model at 98.9–102.6 % of it, faster than physics
allows. That's how I found that a decode step doesn't read the whole input-embedding table, only one row. The fix is
documented as a protocol version, with the old figure kept for reference.

## Result 2: under load it's mostly a tie, until the KV cache runs out

The concurrency sweep runs 1 to 64 clients in a closed loop, on two shapes: chat (256 in, 256 out) and RAG (2,048 in,
128 out). Both stacks get the **same fixed KV cache**: 11,520 tokens for the small model and 7,936 for the 7B.

![E2: output throughput vs concurrency](img/e2-throughput.png)

- **Throughput:** no clear difference at 25 of 28 points. vLLM does more work on small-model chat at 16–64 clients,
  1.13–1.23×.
- **Latency per token:** SGLang is lower at 8 points, by 1.15–1.36×, mostly on small-model RAG.
- **Time to first token:** vLLM is lower at 6 points. The two schedulers seem to trade admitting new requests
  against keeping running ones fast. That's a guess. The profiler traces don't test it: they cover 7B chat at 1 and
  16 clients, where the sweep shows no such trade.
- **The wall.** Once the clients' requests need more KV cache than exists, adding clients doesn't add throughput.
  Past that point it never rose more than 2 %, on any model or workload. It only adds queueing. At 64 clients, the
  median time-to-first-token is 7.7–12.6 s for small-model chat, and 127–137 s for 7B RAG.

The practical rule for an 8 GB card: **keep clients × (input + output tokens) under your KV cache size.** Past it, you
buy queueing, not tokens.

## Result 3: at a latency target, vLLM's one clear win is small-model chat

Throughput isn't what users feel. **Goodput** counts the requests per second that meet the SLO:
- chat: first token within 1 s;
- RAG: first token within 2 s;
- both: at most 50 ms per output token.

For this test I used Poisson arrivals at 6 rates per workload, picked before the run. Both stacks got the exact same
arrival times.

![E3: goodput vs offered rate](img/e3-goodput.png)

- **Small-model chat:** vLLM peaks at 2.97 requests/s and SGLang at 2.29 (1.30×). SGLang's tail breaks first: at
  2.5 requests/s its p99 time-to-first-token is 950 ms, against vLLM's 151 ms. At 3 and 3.7 requests/s, SGLang's
  goodput falls to 1.68 and then 0.47, while vLLM's is 2.72 and 2.97.
- **Small-model RAG:** the peaks tie (0.91 each). Past the peak, SGLang holds on a bit longer.
- **7B chat and RAG:** the peaks tie (1.14 vs 1.08; 0.23 vs 0.22). Near the peak, SGLang has the lower p99 per-token
  latency on chat.

Over all 24 rates, goodput shows no clear difference at 17. vLLM is better at 5 and SGLang at 2.

## Result 4: the settings that matter change how many requests run at once

Next I changed one server setting at a time on the 7B chat sweep, and re-ran each stack's defaults in the same
sessions as the baseline. The defaults reproduced the earlier sweep within noise at every point, days later and on a
newer GPU driver.

![E4: time per output token, each setting vs the default](img/e4-tpot.png)

- **Half the KV cache** (4,224 tokens instead of 7,936): from 16 clients on, time to first token rises 1.43–3.93×,
  and throughput falls at most of those points, by up to 1.46× on vLLM and 1.21× on SGLang. Time per output token
  improves. My reading:
  fewer requests fit, so each decode step carries fewer of them, and the rest queue.
- **At most 15 running requests**, which is what the KV cache holds at full length. On vLLM, throughput at 32 and 64
  clients rises 1.18× and 1.12×, and time per output token falls 1.53× and 1.47×. On SGLang it changes nothing
  clearly. With both stacks capped, SGLang's per-token lead from the sweep disappears. My guess is that vLLM's default
  admits more requests than its KV cache holds and pays for it at every step. The profiler traces can't tell: they
  cover only the defaults, at 1 and 16 clients.
- **A smaller prefill budget** (1,024 tokens per step instead of 2,048). At 8 clients, the median first token moves
  under the 1 s target on both stacks: 1,210 → 924 ms on vLLM, 1,264 → 927 ms on SGLang. Goodput there rises from
  0.17 to 0.72 requests/s on vLLM and from 0.34 to 0.88 on SGLang, with no clear change in throughput.
- **No clear difference anywhere:** vLLM's CUDA graphs cut to batch 8 (SGLang's default range), and SGLang's FP8 KV
  cache at the same token count. Cutting vLLM's graph range also left SGLang's per-token lead in place, so the graphs
  don't explain it. I measured speed only, not FP8's effect on output quality.
- **Four combinations didn't fit.** vLLM on FlashInfer, vLLM with an FP8 KV cache (its default attention can't use one on this GPU, so it ran on FlashInfer),
  SGLang with a 4,096-token prefill budget, and SGLang with CUDA graphs up to batch 64. Each started and served every
  request, twice, and each time 212–560 MiB was still sitting in system RAM when measuring began. On 8 GB, "does it
  fit?" comes before "is it faster?".
- **vLLM with a 4,096-token prefill budget fits only sometimes.** One of its 11 attempts stayed under the memory
  limit; the other 10 went just over it (7,877–7,931 MiB against 7,800), including all four in a re-run, so it isn't
  compared.

## Result 5: prefix caching is worth about 4× on a shared prompt

When every request starts with the same 1,024 tokens, both stacks reuse that prefix's KV cache by default. Turning that
off:
- cuts throughput 3.98–4.79× at 16–64 clients;
- raises the median time to first token 5.29–17.46× at every load; at 1 client it goes from 82–83 ms to 606 ms
  (vLLM) and 739 ms (SGLang);
- drops the best goodput from 2.83–2.96 requests/s to 0.39–0.41.

![E5: prefix caching off vs on](img/e5-prefix.png)

The cache did what it should: vLLM logged a hit rate of up to 88.8 %, close to the 1,024 of 1,152 input tokens that
are shared. With caching on, the two stacks tie on goodput at every load. Of everything I changed, this had the
biggest effect on throughput and first-token time by far.

## Result 6: where a decode step's time goes

To see inside a step, I traced each stack with Nsight Systems on the 7B chat workload at its default settings, with 1
client and with 16. Each trace covers 1,024 steps, started once the server was warm. Each case was traced twice: once
recording every kernel inside the CUDA graphs, for where the time goes, and once with each graph as a single block, for
step timing without the extra overhead of the detailed trace.

At 1 client, about 90 % of the GPU's time in a decode step goes to matrix multiplies, on both stacks: 70.6 % (vLLM)
and 71.8 % (SGLang) in the 4-bit layers, and 19.7 % and 19.9 % in the FP16 output layer. Attention takes 6.0 % and
4.6 %, and picking the next token 0.1 % at most. The GPU sat idle for 0.8 % of the time, so at batch 1 there's almost
nothing to win between kernels: the distance from the bandwidth ceiling in Result 1 is inside them. The traces can't
say whether the falling SM clock is why the 7B slowed down through a run, because they don't change the clock. But a
step took 14.41 ms on vLLM and 14.37 ms on SGLang, about what the 7B managed at the very start of Result 1's runs
(69.9 and 69.3 tokens/s), before it slowed down.

At 16 clients, vLLM replays a CUDA graph, and SGLang, whose default graphs stop at batch 8, runs without one. vLLM's
step took 17.02 ms, with the GPU busy for 16.91 ms of it. SGLang's GPU was busy for 15.53 ms per step, but its step
stretched to 32.26 ms, with the GPU idle 40.4 % of the time, in gaps between kernels. Part of that is the trace itself
(below): before tracing started, the same server produced a token every 23.11 ms (median). With one trace per case,
I don't call any of this a difference between the stacks.

Tracing has a cost, so I measured it: each trace's median step against the median time between tokens of the same
run's untraced requests, before the capture started. Three of the four step-timing traces are within 5 %
(1.016–1.048). SGLang at 16 clients is 1.396×, over the 1.10 bar I'd set beforehand, so its idle time is flagged as
inflated by tracing.

The full tables, with the top kernels of each trace, are in
[e6.md](https://github.com/Akkshar/serving-worklog/blob/master/data/derived/e6.md).

## Result 7: fitting an 8B model takes a fixed KV cache and fewer CUDA graphs

My first pick for the 7B slot was Qwen3-8B in 4-bit AWQ. It didn't start on either stack's defaults, and when I
trimmed it to fit, it spilled. So I wrote down, before running anything, seven configurations per stack in order of
preference, fewest changes first. Apart from the defaults, each fixes the KV cache at 4,224 tokens, and adds a
smaller prefill budget, fewer CUDA graphs or none, alone or together. All 14 were probed, whatever the results. A script picked the first one that fit,
so I didn't choose by hand.

Both stacks landed on the same rung: fix the KV cache at 4,224 tokens and trim the CUDA graphs. vLLM keeps its graphs
only up to batch 8, and SGLang drops its prefill graphs but keeps the decode ones. Before that rung, the defaults
didn't start on either stack, with a memory error, and the KV cache fixed alone, or with a smaller prefill budget,
started but spilled into system RAM, twice each. The fitting configurations peaked at 7,467 MiB on vLLM and 7,573 MiB
on SGLang, against my 7,800 MiB limit.

How much room is left? From those peaks, vLLM had room for an estimated 6,592 KV tokens in all and SGLang for 5,838. A
confirming probe at that size fit on SGLang (5,824 tokens, rounded down to a multiple of 64) and went 1 MiB over the
limit on vLLM, twice, so vLLM's measured figure stays at 4,224: one full 4,096-token request and a margin. At batch 1 the 8B model
decodes at 61.5 tokens/s on vLLM and 64.1 on SGLang, and with 4 chat clients it puts out 217.2 and 227.0 tokens/s,
with no clear difference on any metric. That's a little faster than the 7B managed in the earlier experiments, but
those ran on the older driver and Windows build, so I wouldn't read the ratio as the models' difference.

## Did both stacks serve the same model?

Before trusting any of this, I checked that the stacks agree. I sent 20 chat prompts per model, greedy, 32 tokens.
Both answered all 20 with the chat template applied, and the first 32 tokens matched on **19 of 20** prompts for the
small model and **17 of 20** for the 7B.

Every mismatch was a near tie. At the first differing token, each stack's choice was the other's runner-up, with
log-probability gaps of at most 0.5 nats. That's what different floating-point rounding looks like, not a
configuration error.

## How I kept myself honest

- **The protocol was frozen and tagged before the first run.** Every later change is a numbered version with its
  reason. There are six so far, including the ceiling fix above.
- **Run orders were written before the data.**
  - The orders for E0, E3, E4 with E5, E6 and E7's fit probes were committed to git before their first run. E7's
    timed runs depend on which configuration fits, so their order was written from the probes' results by a script
    committed beforehand, and committed with the data. The E1 and E2 order was generated before those runs and
    committed later, with their data.
  - E3's request rates were picked from E2's results, as the frozen protocol said they would be.
  - One choice did come after a result. vLLM with a 4,096-token prefill budget fit in its second repeat, but its
    first and third spilled out of GPU memory on all six attempts. I chose to run those two again rather than report
    the setting as incomplete. The re-run uses the pre-registered lines unchanged, and every attempt is listed. All
    four re-run attempts went over the memory limit again, so the setting is reported as incomplete after all.
- **Seven validity conditions are checked on every run:**
  1. AC power;
  2. nothing else on the GPU;
  3. the cooldown gate;
  4. exact token counts;
  5. no errors;
  6. GPU mode and free memory;
  7. no spill.
- **Invalid runs are kept and listed: 38 of 170.**
  - Two had the Steam client sitting on the GPU after it auto-started at login.
  - Two each lost 1 request in 820 to a connection race between my client's keep-alive pool and the server's.
    Fixing that race became protocol v1.1.
  - 18 are settings that spilled out of GPU memory: the four combinations that didn't fit, twice each, and vLLM's
    4,096-token prefill budget, ten times.
  - The other 16 are Result 7 itself: 8B configurations that didn't start (4) or spilled (10), and vLLM's
    confirming probe, twice.

Caveats: this is one laptop, under WSL2, running hot, with one model per size class and fixed request shapes. Windows
updated itself and the GPU driver changed between experiments, and that's recorded too. Treat the results as "what happened on this machine,
measured carefully", not a universal ranking.

## What's next

**The same harness on a datacenter GPU.**

## The data

Everything is in [the repo](https://github.com/Akkshar/serving-worklog):
- [the protocol](https://github.com/Akkshar/serving-worklog/blob/master/PROTOCOL.md), with every version and the reason for it;
- the raw data for every run, invalid ones included;
- [the tables](https://github.com/Akkshar/serving-worklog/tree/master/data/derived) that every number here comes from.

`bash analysis/run.sh` rebuilds the tables and charts from the raw data.

If you run the harness on another card, or think I've measured something wrong, open an issue. I'd like to know.
