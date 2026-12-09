# #7 part 2: the same harness on one MI300X (plan, draft 2026-12-07)

Nothing is requested, claimed or bought. Items marked **[you]** are your decisions. PROTOCOL section 10 is the
frame: same client, workloads, SLOs and analysis code; a ROCm build of each stack with image digests recorded; a larger
model that startups serve; the bandwidth ceiling measured on the VM; E0–E3 and E5 on a single-GPU VM;
the run orders (`runs/order-mi300x-*.txt`) written before the credit is activated, so no credit hours go to setup.

## What the credit is (checked 2026-12-07)

| | | Source |
|---|---|---|
| Amount | $100 of AMD Developer Cloud credit for AMD AI Developer Program members | [AMD Developer Cloud](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html) |
| Expiry | **30 days after activation**, not after approval | [AMD, "How to claim", 2026-06-22](https://www.amd.com/en/developer/resources/technical-articles/2026/how-to-claim-amd-cloud-credits.html) |
| Request | Portal → Member Perks → Request Cloud Credits. The form asks for affiliation, job function, intended use and a public profile (GitHub or LinkedIn). Approval takes 2–3 business days | same article |
| Allowed use | The article names "benchmarking AMD Instinct hardware" as a fit. A third-party summary says the credits are for testing and development, not production | same article; [Spheron](https://www.spheron.network/amd-gpu-cloud/) |
| Platform | Runs on DigitalOcean, bare-metal access, ROCm installed. Activation is at `amd.digitalocean.com` | same article |
| Price of 1 × MI300X | $1.99/h ([Phoronix](https://www.phoronix.com/review/amd-developer-cloud); a bill from 2026-09-17 cited by Spheron), so $100 ≈ 50 h. DigitalOcean's own on-demand list price is [$2.59/h](https://www.digitalocean.com/pricing/gpu-droplets), ≈ 38 h. **Plan to 38 h** until the portal shows the rate | as linked |

**Requesting the credit is free and starts no clock.** Only activation does, so you can request it early, wait for
approval, and activate once the port is tested and the order is pre-registered. **[you]** Request it; the form needs
your own details, so it's yours to fill in.

## Stacks

- vLLM: `rocm/vllm` images. ROCm's docs list vLLM 0.32 for ROCm 10.2 ([ROCm docs](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/vllm.html)).
- SGLang: `lmsysorg/sglang-rocm` (24.6 GB on [Docker Hub](https://hub.docker.com/r/lmsysorg/sglang-rocm)).
- Pin both by digest at pre-registration, and record them in `run.json`.
- Their versions won't match part 1's (vLLM 0.34.0, SGLang 1.0.0). Part 2 compares the stacks on MI300X. Any laptop-vs-MI300X
  comparison carries that caveat, plus the hardware.

## Design, pre-registered as PROTOCOL v1.4

**Unchanged:**
- `bench/client.py` (v1.1) and `bench/points.py`'s metrics;
- W1–W4 and the SLOs;
- 3 repeats with alternating stack order and sweep direction;
- a server restart per run;
- section 8's rule;
- `analysis/*.py`, run on a separate `data/raw-mi300x/`.

**Models (decided 2026-12-07, user):**
- **M2, for continuity: Qwen2.5-7B-Instruct, the laptop's M2.** It is the same model on both machines, so each stack's
  MI300X numbers sit next to its laptop numbers. Use AWQ if both ROCm images serve it; otherwise BF16, and say so.
  That gets settled in the VM's first hour.
- **M3, what startups serve: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), BF16.**
  - **Size:** 27.8B parameters, 55.6 GB.
  - **Licence:** Apache 2.0.
  - **Release:** 2026-08-05.
  - **Usage, checked 2026-12-07:**
    - 4.3M downloads in 30 days, plus 5.8M for the FP8 repo;
    - 7 live inference providers on Hugging Face (Cerebras, CoreWeave, DeepInfra, Nebius, Parasail, Prime Intellect,
      Reka).
  - **Revision:** pinned at pre-registration. Today's head is `37561816e66b5b9153b1b64c10968c18c1e6f4a0`.
  - **Why this one:**
    - OpenRouter's most-used open models in the 30 days to 2026-12-06 don't fit one MI300X: DeepSeek V4.1 Flash,
      GLM-5.3-Flash (320B / 18B active), Hy4 Flash, MiniMax M3.1 Flash. Their own recipes use 4 or more GPUs.
    - Among models that do fit, Qwen3.8-27B leads current Hugging Face downloads and is the most widely served.
    - Rejected:
      - Qwen3-32B: plain attention, but April 2025 and 1 provider;
      - Llama 3.3 70B: the usual MI300X reference, but 141 GB per restart and December 2024.
  - **AMD support:** AMD announced day-0 support for the Qwen 3.5 architecture (`qwen3_5`, which this model uses) on
    MI300X, in both vLLM and SGLang ([AMD, 2026-02-16](https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-support-for-qwen-3-5-on-amd-instinct-gpus.html)).
    Both pinned images must serve it; that gets checked in the VM's first hour.
  - **Hybrid attention.** From `config.json`: 64 layers, of which 16 are full attention (every 4th) and 48 are linear
    attention (Gated DeltaNet).
    - The full-attention KV is 16 layers × 4 KV heads × 256 × 2 × 2 B = **65,536 B per token**.
    - Each linear layer keeps a fixed state per sequence: an fp32 SSM state (48 value heads × 128 × 128 × 4 B =
      3,145,728 B) plus a conv window (61,440 B). Across 48 layers that is **153,944,064 B (≈ 154 MB) per sequence**.
      An earlier draft said ≈ 151 MB, which counted the SSM state only.
    - So part 1's rule, the same N KV tokens on both stacks, isn't enough on its own. See "KV cache" below.

**KV cache:**
- **M2:** fixed at the same size on both stacks, as in part 1. Size it at step 0 on the VM: the largest N both stacks
  start with at their default memory settings, using part 1's rule (90 % of the smaller, rounded down to a multiple
  of 64).
- **M3 (hybrid): equal pool bytes, drafted 2026-12-07 in [`hybrid-kv-rule.md`](hybrid-kv-rule.md).**
  - Equal tokens and slots can't be set: vLLM keeps tokens and sequence states in one shared pool with no count for
    either. SGLang keeps two fixed pools.
  - So both stacks get the same bytes, B = 90 % of the smaller default pool:
    - vLLM: `--kv-cache-memory-bytes B`;
    - SGLang: `--max-total-tokens N --max-mamba-cache-size S`, with the split kept at SGLang's own default share.
  - Consequence: with the radix cache on, SGLang runs at most S // 3 requests at once, which may bind at c = 128 and
    256. Each run records the capacities the server logged, and the analysis flags those cells as slot-limited.
  - **Decided 2026-12-07 (user: "Keep SGLang's split"):** SGLang's split is not tuned, even where that cap binds.

**Concurrency (decided 2026-12-07, user):** c = 1…64 exactly as part 1, plus a high-concurrency run per E2 cell.
- Each E2 cell's main run is c = 1, 2, 4, 8, 16, 32, 64, with the client's own request counts, so every point lines up
  with part 1.
- A second run per cell does c = 128 and 256 with `--num-requests 1024`, which is at least 4 waves at c = 256. It finds
  where MI300X saturates and gives E3 a higher ceiling to work from.
- `bench/client.py` stays at v1.1. The laptop's pre-registered E4/E5 order uses the same file, so its own default
  (`clamp(8c, 32, 256)`) is left alone. That rules out the earlier `clamp(8c, 32, 512)` idea, which needed a client
  change.
- Order lines write the second run as `128,256/n1024`. `run_order.py` passes `--num-requests 1024` and keys its
  resume on the request count, so the two runs of a cell are told apart.

**Experiments, in priority order:**
1. **E0:** sanity check, first in the chain (`harness/run-e0-mi300x.sh`; not an order file).
2. **E1:** batch-1 decode against the measured copy-kernel bandwidth.
3. **E2:** concurrency sweep.
4. **E3:** goodput at the SLO. The rates come from E2 by `make_order_e3.py`'s pre-registered formula (geometric, from
   0.5 × the best goodput to 1.1 × the best throughput). The script writes the order with no human choice, so the run
   needn't pause between E2 and E3 (`harness/make_order_e3_mi300x.py`, in the same chain as the orders). Each rate
   gets max(200, 120 s × the top rate) requests (v1.4, decided 2026-12-08; see the budget section).
5. **E5:** prefix caching, on the larger model only.

E4, E6 and E7 are laptop questions and are not run here.

**Validity conditions on a native-Linux VM:**

| # | Laptop | MI300X |
|---|---|---|
| 1 | AC power | n/a (a datacenter VM); recorded as such |
| 2 | No other GPU process; no Windows app on the dGPU | No other process on the GPU (`amd-smi process`), and no other container |
| 3 | Cooldown gate ≤ idle + 5 °C | The same rule on the GPU's edge or junction temperature, with idle measured at step 0 on the VM. A datacenter GPU should pass quickly; the gate is kept so the method stays the same |
| 4, 5 | Exact tokens, no errors | Unchanged |
| 6 | Standard GPU mode, free VRAM ≥ floor | Free VRAM at start ≥ the step-0 value − 1 GiB |
| 7 | No spill to shared memory (WSL2) | WSL2's silent spill doesn't exist here. Replaced by: VRAM used during the measured window stays under total − 1 GiB, and the stack's own OOM or preemption log lines are reported |

**Telemetry:** `amd-smi metric` at 1 Hz, logging power, gfx and memory clocks, temperatures, VRAM used and throttle or
violation status. Field names get checked in the VM's first 15 minutes. `points.py` gets an AMD throttle mapping next
to the NVIDIA one.

## Credit budget (an estimate, replaced by the pilot's timings)

| Experiment | Runs |
|---|---|
| E0 | 4 short configs (no repeats) |
| E1 | 2 models × 2 stacks × 3 = 12 |
| E2 | 2 models × 2 workloads × 2 stacks × 3 = 24 |
| E2 high-c (c = 128, 256) | 24 more: one per E2 cell, short (2 points), mostly model load |
| E3 | 24 |
| E5 | 1 model × 2 settings × 2 stacks × 3 = 12 |
| **Total** | **96 runs + E0** |

- On the laptop, an M2 run was on the server for 13 min (W1) to 30–32 min (W2). MI300X decodes much faster, so a run
  there is mostly model load, graph capture and warm-up.
- M3 (Qwen3.8-27B, BF16) loads about 56 GB on every restart, far less than the 140 GB a 70B model would. Load time
  is still unknown until measured.
- At an average of 15 min per main run, the 72 main runs take about 18 h. The 24 high-c runs, at a guessed 5–8 min
  each, add 2–3 h. Setup and step 0 add about 2–3 h:
  - pulling two 25 GB images;
  - downloading about 70 GB of models;
  - checks, bandwidth and idle temperature.
- Against 38 h, it fits if the main runs average under about 25 min.
- **E3's request count (v1.4, decided 2026-12-08):** each rate gets max(200, 120 s × the top rate) requests (see
  below). Where 200 is too few, an E3 run measures for about 20–31 min: six rates spread 2.4–4.9× from bottom to top,
  part 1's range, the top one lasting 120 s and the lower ones longer, at the same count. If that holds in every cell,
  E3 is about 8–12 h of measurement plus each run's load, instead of the ~6 h the 15-min average gives it. With a
  guessed 5 min of load per run, the total estimate moves from about 22–24 h to about 26–32 h. That is still under
  38 h, but its top end reaches the 32 h cut line. The pilot's run lengths decide, and the pre-registered cuts apply.

**Budget rules to pre-register** (as built 2026-12-08 after the user's "Take all six"; PROTOCOL v1.4, 10.11):
- A **pilot of about 1 h** with `--test`: `run-e0-mi300x.sh --test`, `order-mi300x-pilot.txt` (W1 at c = 1..64 per
  model and stack, and M3 × W4 at c = 64 with `prefix-off`), the native-client cross-check, then
  `budget_check.py pilot`, which projects E1 + E2 from the W1 runs' wall times. If E1 + E2 alone pass the line (credit
  hours − 6 h, 32 h at 38 h), the chain doesn't start.
- **Two scripted budget checks** in `chain-mi300x.sh`, after E1 + E2 and before E3's order is written, cut by rule in
  the pre-registered order: first the high-c runs, then E5, then the larger model's E3. Never cut a cell partway or
  drop repeats. Decisions go to `budget.json` and stand once written.
- An **uptime limit**: no run starts past credit hours − 2 h (less hours used before a reboot). A cell it leaves short
  of 3 VALID repeats is reported, marked short, and not compared by section 8's rule.
- A **credit meter** logs elapsed VM hours to the run log.
- A **watchdog** powers the VM off 30 min after the order ends or the GPU goes idle, so an overnight stall can't burn
  credit.

## What can be done now, before any credit (no GPU)

**Items 1–3 and 5 are drafted in `mi300x/harness/` (2026-12-07; see its README). Two decisions differ from the list
below:**
- **Location.** The port lives in `mi300x/harness/`, not `bench/`, so the laptop's `bench/` hashes stay unchanged.
- **Throttle mapping.** It is written into `telemetry.csv`, in nvidia-smi's layout. So `points.py` needs no change: it
  runs unchanged on both platforms.

Item 4: the orders are drafted (below), and the PROTOCOL v1.4 text was drafted in the workspace on 2026-12-08; at
the commit it becomes `PROTOCOL.md`'s section 10 and its section 13 entry. Its six decisions were taken the same day (the
user: "Take all six") and are built in `harness/` (see its README).

1. **Port the harness to native Linux.** Add `bench/run-linux.sh`, or make `run.sh` platform-aware:
   - `amd-smi` instead of `nvidia-smi` for preflight, the gate and telemetry;
   - servers in Docker by digest instead of local venvs;
   - no `win.json` or `win-gpu-mem.csv`;
   - `validate.py` gains the native conditions above;
   - `points.py` gains the AMD throttle mapping.
2. **Test the port end to end on this laptop's CPU, not the GPU**, against a stand-in OpenAI server like the one from
   the v1.1 keep-alive investigation (`diag/keepalive/`), with a stub `amd-smi`. That shows the runner, client, validator
   and analysis agree before a paid hour.
3. **`mi300x/bootstrap.sh`**, one script for the VM's first hour:
   - an environment snapshot (ROCm, kernel, `amd-smi static`, image digests);
   - `numa_balancing=0`, which MI300X setup guides set (checked 2026-12-08: AMD's MI300X system-optimization guide
     recommends 0 for most applications; PROTOCOL v1.4 pins it, and every run checks it);
   - model downloads with sha256 checks;
   - the step-0 idle temperature and free VRAM;
   - a copy-kernel bandwidth measurement, using torch tensor copies in the ROCm image, so nothing needs compiling.
4. **PROTOCOL v1.4 and the run orders (`runs/order-mi300x-*.txt`)**, committed and tagged before activation, like
   v1.3.
5. **Getting data back:** rsync `data/raw-mi300x/` to the laptop after each experiment. A destroyed VM loses its disk.

## Timeline

| When | What |
|---|---|
| Now → mid-December | Port and CPU-only test (items 1–3). Request the credit **[you]** |
| Before activation | Models and concurrency picked and M3's KV rule drafted (2026-12-07); pre-register v1.4 and the order |
| About Dec 28 (roadmap) | Activate; run bootstrap, the pilot, then the order, unattended where possible |
| About Jan 10 (roadmap) | Part 2 write-up |

This overlaps the 49 E4/E5 laptop runs only in calendar time: part 2 runs on AMD's GPU, not this laptop.

## Decisions for you

1. Request the credit now (approval only; the clock starts at activation)? The form needs your own details.
2. ~~The larger model~~: **Qwen3.8-27B (BF16)**, decided 2026-12-07. Whether M2 runs as AWQ or BF16 is settled by the
   rule above in the VM's first hour.
3. ~~Concurrency~~: **c = 1…64 as part 1, plus a c = 128, 256 run per E2 cell** (1,024 requests), decided 2026-12-07.

**Still to draft for v1.4 (no decision needed unless a choice comes up):**
- ~~M3's hybrid KV rule and the probe extension~~: drafted 2026-12-07 ([`hybrid-kv-rule.md`](hybrid-kv-rule.md)),
  wired into the harness and the CPU test; SGLang's own split kept (user, 2026-12-07);
- ~~the run order~~: drafted 2026-12-07 as three files in `mi300x/runs/`, written by `harness/make_order_mi300x.py`.
  They go into the repo's `runs/` at pre-registration.

  | Order | File | Runs |
  |---|---|---|
  | 1 | `order-mi300x-e1e2.txt` | 36 |
  | 2 | `order-mi300x-e2hc.txt` | 24 |
  | 3 | E3, written on the VM from E2 | 24 |
  | 4 | `order-mi300x-e5.txt` | 12 |

  - Same repeat, stack and sweep alternation as part 1.
  - Separate files, so a budget cut skips whole blocks.
- ~~the analysis changes~~: drafted 2026-12-07 (`harness/README.md`, "Analysis (part 2)"):
  - `PLATFORM=mi300x` in `analysis/`, plus `run-mi300x.sh`;
  - `harness/make_order_e3_mi300x.py` writes E3's order on the VM;
  - part 1's tables unchanged.

  Still to do:
  - E5's part 2 evidence lines, after the pilot shows ROCm's log lines;
  - part 2's plots;
- ~~a choice: E3's requests per rate~~: decided 2026-12-08 (user: "120 s minimum"). Each rate gets
  N = max(200, ⌈120 s × the top rate⌉) requests, per model × workload; the client takes one count per run.
  - Why: goodput counts from first send to last finish, and the last requests drain for about one request lifetime
    after the final arrival. At part 1's best-goodput points that tail was 0.4–6.8 % of the point (computed from
    part 1's raw E3 data). At 200 requests and 20 req/s, arrivals span 10 s, the tail is a third of the point, and
    goodput can't exceed about 13 req/s even if every request meets the SLO.
  - 120 s keeps the tail near part 1's: about 2–4 % with part 1's measured tails (2.5–5.4 s at its best points),
    and under 11 % even for the longest request that meets W1's SLOs (1 s + 255 × 50 ms = 13.75 s).
  - Where 200 requests already last 120 s at the top rate, part 1's 200 stays.
  - `make_order_e3_mi300x.py` writes N into the order (`rate:…/n<N>`), `run_order.py` passes it as
    `--num-requests`, and `e3.py` checks every run against its cell's N.
  - A protocol change from part 1, recorded in v1.4 with this reason;
- ~~the PROTOCOL v1.4 text~~: drafted 2026-12-08 in the workspace (at the commit, `PROTOCOL.md`'s section 10 and
  section 13 entry): a new
  section 10 with part 2's whole design and a section 13 entry listing each change from part 1 with its reason.
  Six decisions are open there (version number, what is fixed before activation, how the budget cuts are decided,
  the native-client cross-check, vLLM's memory fraction, the uptime limit). Writing it turned up two gaps: the
  pilot's contents and how its projection is made were never defined, and the harness pins vLLM's
  `--gpu-memory-utilization` at 0.9 with no measurement behind it. All six decided 2026-12-08 (the user: "Take all
  six") and built the same day: `pins.py fill`, `budget_check.py`, `chain-mi300x.sh`, the pilot order,
  `crosscheck-mi300x.sh`, the fraction unset, the uptime limit and short cells; CPU-tested;
- ~~E0 on the VM~~: drafted 2026-12-08 (`harness/README.md`, "E0 on the VM"):
  - `harness/run-e0-mi300x.sh`, the Docker port of `e0/run-e0.sh`, with part 1's client and prompts unchanged;
  - it runs first in the chain, before the orders;
  - the template lengths are computed on the VM (`harness/e0_template.py` in the vLLM image), since M3 isn't on the
    laptop;
  - `e0.py` reads part 2's E0 with `PLATFORM=mi300x`; part 1's E0 tables unchanged.
