# MI300X harness (#7 part 2, PROTOCOL v1.4)

This is the laptop's measurement harness ported to a native-Linux ROCm VM with one MI300X (see `mi300x/PLAN.md`). It
lives here, not in `bench/`, so the laptop's `bench/` files stay byte-identical: every laptop run.json records their
sha256.

Unchanged from the laptop, and copied to the VM from the repo:
- `bench/client.py` (v1.1);
- `bench/points.py`;
- `bench/crosscheck.py` (the native-client cross-check);
- `e0/chat_client.py` and `e0/prompts.json` (E0).

Status:
- Nothing here has run on an MI300X yet.
- The protocol text for all of it is `PROTOCOL.md`'s section 10 (drafted in the workspace). Its six decisions were
  taken on 2026-12-08 (the user: "Take all six") and are built here: pins in two stages (`pins.py fill`), scripted budget checks
  (`budget_check.py`, `chain-mi300x.sh`, the pilot order), the native-client cross-check (`crosscheck-mi300x.sh`),
  vLLM's memory fraction unset, and the uptime limit with short cells.
- `test/run-cpu-test.sh` runs all of it end to end on the laptop's CPU, against a fake amd-smi, a fake docker and a
  stand-in server, and then the part 2 analysis on what those runs wrote. Its test order has an E3 line with
  `/n30`, and `e3.py` runs on two small orders: one whose counts don't match the run (it must stop) and one whose do.

## Files

| File | Role | Laptop counterpart |
|---|---|---|
| `run-linux.sh` | One run: preflight → cooldown gate → server in Docker → warm-up + sweep → run.json; with `CROSSCHECK=1`, the native client inside the server's container and ours again (part 1's `-Crosscheck`) | `bench/run.sh` + `run.ps1` |
| `servers-mi300x.sh` | Server command per stack, model and knob; container flags | `bench/servers.sh` |
| `validate_linux.py` | VALID / INVALID, conditions 1–7 on the VM | `bench/validate.py` |
| `run_order.py` | Runs an order file, resumes, re-runs an INVALID run once; credit meter, uptime limit; `128,256/n1024` lists for the high-c E2 runs | `run-order.ps1` + `bench/valid_cells.py` |
| `run-e0-mi300x.sh`, `e0_template.py` | E0 (sanity), outside the orders: per model and stack, the expected prompt lengths (`e0_template.py` in the vLLM image, CPU only), preflight, server in Docker, part 1's `e0/chat_client.py` on the 20 prompts → run.json; resumes; `--test` | `e0/run-e0.sh` |
| `make_order_mi300x.py` | Writes the four orders that don't need data (`mi300x/runs/`): the pilot's, E1 + E2, E2's high-c runs, E5 | `bench/make_order.py`, `make_order_e4e5.py` |
| `make_order_e3_mi300x.py` | On the VM, after the high-c file: runs `analysis/e2.py` on the VM's data, then writes E3's order by part 1's rule (both E2 runs of a cell count; `--models M2`, `--without-high-c`), with max(200, 120 s × the top rate) requests per rate (v1.4) | `bench/make_order_e3.py` |
| `amd_telemetry.py` | `amd-smi` snapshot, 1 Hz log, cooldown gate, field check | `nvidia-smi` calls in `run.sh` |
| `pins.json`, `pins.py` | Every frozen value (versions, image digests, model revisions, idle temperature, KV sizes); runs refuse while any is TBD. `pins.py fill <step0>` fills the measured ones at step 0 by rule, after checking the images and revisions step 0 used are the pinned ones | constants in `run.sh` / `servers.sh` |
| `chain-mi300x.sh` | The unattended chain: E0, E1 + E2, budget check, high-c, budget check, E3's order, E3, E5, each order under the uptime limit (`CREDIT_H`, `HOURS_BEFORE_BOOT`) | the order runner's sequence |
| `budget_check.py` | The pre-registered cuts, decided by rule at two checkpoints (and the pilot's projection), recorded in `logs/budget.json` | none (the laptop had no paid hours) |
| `crosscheck-mi300x.sh` | The pilot's native-client cross-check on each stack, then part 1's `bench/crosscheck.py` | `run.ps1 -Crosscheck` |
| `kv_rule.py` | KV bytes per token and per sequence from `config.json`; parses both stacks' KV capacity lines; part 1's KV rule and the hybrid rule for M3 (`mi300x/hybrid-kv-rule.md`) | the KV probe, by hand |
| `bootstrap.sh` | The VM's first hour: environment, field check, NUMA balancing set to the pin (0, kept across a reboot), the pinned images and model revisions, venv, the models' weight bytes (`analysis/weights.py`), idle temperature, bandwidth, KV probe, pins suggestion | step 0 by hand |
| `bandwidth.py` | Copy bandwidth in the vLLM image (the E1 ceiling) | gpu-qsim's measurement |
| `watchdog.sh` | Credit meter; acts when the order ends or the GPU sits idle (log by default) | none |
| `sync-to-vm.sh`, `pull-from-vm.sh` | Laptop side: copy up, from the repo and only if committed and clean, the harness, the orders, the client files and three analysis scripts (never overwriting the VM's `pins.json` or orders); copy the data (E0's and the tests' too), step 0, the logs and the run orders back (E3's into `runs/`), with sha256 checks | none |
| `test/` | Fake amd-smi and fake docker (its exec runs the laptop's native clients), stand-in server (completions and chat), test pins and orders, `run-cpu-test.sh`, `test_analysis_part2.py` (unit tests of the part 2 analysis and `budget_check.py`) | `diag/keepalive/` |

## On the VM, in order

1. **Copy the harness up** from WSL on the laptop: `sync-to-vm.sh <ssh-host>`. The SSH host comes from your own
   `~/.ssh/config`. It copies from the repo, and refuses while `bench`, `analysis`, `e0`, `mi300x` or `runs` has
   uncommitted changes, so the VM runs the pre-registered files.
2. **Bootstrap.** `KV_PROBE=1 bash ~/mi300x/harness/bootstrap.sh`. The images and model revisions come from the
   pins (`M2_FALLBACK=1` downloads M2's BF16 fallback instead of AWQ, if a stack can't start on AWQ).
   - It stops at once if `amd-smi`'s JSON doesn't give the fields the harness needs. Then fix `FIELDS` in
     `amd_telemetry.py` from `step0/amd-metric.json`.
   - A gated model needs `HF_TOKEN`, set in your own shell.
   - It sets `kernel.numa_balancing` to the pin (0) and writes `/etc/sysctl.d/90-mi300x-numa.conf`, so a reboot
     keeps it; every run refuses another value (exit 3).
   - Before the pilot, compare the amdgpu driver it recorded (`step0/env.txt`, `amd-version.json`) with the images'
     supported range, 30.30.0–31.50.0 (PROTOCOL v1.4, 10.2). Outside it, stop there.
3. **Fill the pins:** `python3 ~/mi300x/harness/pins.py fill ~/mi300x/step0`. The measured pins go in by rule, with
   a copy in `step0/pins-filled.json`; it refuses, writing nothing, if step 0 used another image or revision, read
   another gate sensor, or found a pin already set to another value. Nothing else in `pins.json` changes: the rest
   was committed with v1.4.
4. **Pilot** (about 1 h; every run goes to `data/test-mi300x/`):
   - `bash run-e0-mi300x.sh --test` (M2 on both stacks, 2 prompts each: the chat endpoint, logprobs and the template
     lengths);
   - `python3 run_order.py ~/mi300x/order-mi300x-pilot.txt --test` (6 runs: W1 at c = 1..64 for each model on both
     stacks, and M3 × W4 at c = 64 with `prefix-off`): the flags, M3's `kv_logged`, E5's evidence lines;
   - `bash crosscheck-mi300x.sh`: the native-client cross-check on each stack. A FAIL (exit 1) or a native client
     that couldn't run (exit 3) is reported, and the pilot goes on; it doesn't gate the data;
   - `~/mi300x/client-venv/bin/python budget_check.py pilot --credit-h <C>`, with C the credit's hours at the
     portal's rate. Exit 3: E1 + E2 alone project past C − 6 h, and the chain doesn't start until you decide.
5. **The chain and the watchdog:**

   ```bash
   cd ~/mi300x/harness && CREDIT_H=<C> nohup bash chain-mi300x.sh > ~/mi300x/logs/chain.log 2>&1 &
   nohup bash watchdog.sh &
   ```

   | # | Step | Runs |
   |---|---|---|
   | 0 | E0, `run-e0-mi300x.sh` (not an order file) | 4 short configurations: M2 vLLM, M2 SGLang, M3 SGLang, M3 vLLM |
   | 1 | `order-mi300x-e1e2.txt` (never cut) | 36 |
   | 2 | `budget_check.py after-e2`: the high-c file runs or is cut | |
   | 3 | `order-mi300x-e2hc.txt`, unless cut | 24 |
   | 4 | `budget_check.py before-e3`: E5, and M3's E3 lines, run or are cut | |
   | 5 | `make_order_e3_mi300x.py` writes `order-mi300x-e3.txt` from E2 (`--models M2` if M3's lines are cut) | |
   | 6 | `order-mi300x-e3.txt` | 24 (12 with M2 only) |
   | 7 | `order-mi300x-e5.txt`, unless cut | 12 |

   - Every order runs with `--stop-after-uptime-h H`, H = `CREDIT_H` − 2 h − `HOURS_BEFORE_BOOT`. After a reboot,
     restart the same command with `HOURS_BEFORE_BOOT=<hours the VM had used before it>`; the chain logs it. Every
     step resumes on its own, and the budget decisions in `logs/budget.json` stand once written.
   - The chain stops when E0 doesn't complete, when an order ends with a refusal or the uptime limit, or when a budget
     or order script stops (an E2 cell short of its 3 runs, a partial high-c file). Then `make_order_e3_mi300x.py
     --without-high-c` (c = 1..64 for every model, recorded in the header) is the way past a partial high-c file.
   - Each budget check projects the rest from the VALID runs so far (overheads per stack and model; E3 from the plan
     `make_order_e3_mi300x.py` will write; E5 from M3's W2 runs) and compares hours used plus that with C − 6 h. Cut
     order: the high-c file, then E5, then M3's E3 lines. E0 can drop M3 too (`run-e0-mi300x.sh --models M2`); `e0.py`
     then names M3 as missing.
   - Requests per rate in E3 (v1.4, decided 2026-12-08): N = max(200, ⌈120 s × the top rate⌉) per model × workload,
     the same for every rate, stack and repeat, since the client takes one `--num-requests` per run. Lines where N is
     above 200 end in `/n<N>` (`rate:13,17,23,31,41,55/n6600`); `run_order.py` passes it as `--num-requests`. The
     reason (the drain tail after the last arrival, 0.4–6.8 % of part 1's best-goodput points) is in `../PLAN.md`'s
     budget section.
   - E0's results (match rate, template check) are read on the laptop after the pull; they don't hold up the orders,
     which use `/v1/completions` with token-id prompts and no chat template.
6. **Pull the data back** after each experiment: `pull-from-vm.sh <ssh-host>`. It also brings E3's order into the
   repo's `runs/`, to be committed with the data, and checks that the orders the VM ran are the committed ones.
7. **Analyse** on the laptop: `analysis/run-mi300x.sh` rebuilds `data/derived-mi300x/` (see below).

## How each laptop rule maps onto the VM

- **Telemetry.**
  - `amd-smi metric` is sampled at 1 Hz.
  - Every sample is kept as printed, in `telemetry-amd.jsonl`.
  - The same samples are also written in nvidia-smi's CSV layout as `telemetry.csv`, so `points.py` reads them
    unchanged.
- **Throttle mapping** (written into that CSV's clocks-event column):

  | AMD violation | NVIDIA bit | Counted by `points.py`? |
  |---|---|---|
  | Any thermal violation | 0x40 | Yes |
  | PROCHOT | 0x08 | Yes |
  | PPT (power limit) | 0x04 | No; recorded only, as on the laptop |

- **Cooldown gate.** The mean of the last 10 samples of the gate sensor must be ≤ the pinned `idle_c` + 5 °C. The
  sensor is hotspot (junction) by default; MI300X may not report edge.
- **KV size.**
  - M2: part 1's rule, the same N tokens on both stacks.
  - M3 (hybrid): the same pool bytes on both stacks (`mi300x/hybrid-kv-rule.md`):
    - vLLM: `--kv-cache-memory-bytes`;
    - SGLang: `--max-total-tokens` and `--max-mamba-cache-size`, in its own default split.
  - Every run.json records the capacity lines the server printed (`kv_logged`), beside the pinned sizes.
- **Validity.**
  - 1: n/a.
  - 2: no GPU process and no container, before the run and after it.
  - 3: the gate.
  - 4 and 5: unchanged.
  - 6: free VRAM at the start ≥ the step-0 value − 1 GiB.
  - 7: VRAM used while measuring stays < total − 1 GiB.
  - Reported, not decided on:
    - out-of-memory and preemption lines in `server.log`;
    - the samples with a counted throttle bit, and those with a PPT bit.
- **Not ported:**
  - the rest step (a workaround for the laptop's P0 latch);
  - Windows-side checks;
  - knobs other than E5's `prefix-off` (E4, E6 and E7 are laptop questions).

## Assumptions to confirm in the VM's first hour

- **`amd-smi`'s JSON layout.** The key paths in `FIELDS` come from AMD's documentation for ROCm 6.x, and two layouts
  are tested here. `bootstrap.sh` checks the real one before anything else.
- **VRAM units.** `amd-smi` labels VRAM "MB". The harness stores the numbers under `_mib` names, but it only compares
  them with each other (free vs the step-0 free, used vs total), so the unit cancels out. The 1 GiB margins are
  1,024 of whatever unit `amd-smi` uses.
- **Container flags.** The flags in `servers-mi300x.sh` are the ones AMD's ROCm Docker instructions give for vLLM and
  SGLang. Check them against the README of the image you pin.
- **The SGLang image** may ship vLLM too. Its stack version is read with `importlib.metadata.version("sglang")`.
- **Billing.** A powered-off VM may still bill (DigitalOcean droplets do until destroyed). So `watchdog.sh` logs by
  default; `WATCHDOG_ACTION=poweroff` is your choice, and nothing here destroys a VM.

## E0 on the VM: `run-e0-mi300x.sh`

Drafted 2026-12-08; workspace only. The same E0 as part 1 (PROTOCOL section 6): the 20 prompts of `e0/prompts.json`,
one at a time to `/v1/chat/completions` through part 1's `e0/chat_client.py`, unchanged (greedy, 32 tokens, top-2
logprobs, thinking off), on both stacks and both models, in part 1's order. What changes:
- **Servers in Docker:** the frozen commands of `servers-mi300x.sh` (default knob; M3 with the hybrid KV flags), image
  pinned by digest. `run.json` records the image, `kv_logged`, the pins and the harness hashes, as the orders' runs do.
- **Preflight:** `run-linux.sh`'s checks (pinned ROCm and driver, no GPU process, no container, free VRAM ≥ the floor),
  repeated every 30 s up to 7 times, as `run-e0.sh` does. No cooldown gate and no telemetry: nothing is timed.
- **Template lengths on the VM.** Part 1's `e0.py` worked out each prompt's chat-template length on the laptop with
  the vLLM venv's transformers. M3 isn't on the laptop, so `e0_template.py` runs that same call in a CPU-only
  container of the pinned vLLM image (no GPU devices, no network), on the model folder the servers load. Each run
  folder keeps the result (`template.json`) and any warning the tokenizer printed (`template.err`). On M2 it gives
  part 1's committed lengths, all 20 (CPU test).
- **The watchdog.** E0 writes `run_order.py`'s state file ("running", then "ended"), so `watchdog.sh` doesn't act on
  an order that ended earlier while E0 runs. E0 refuses to start while an order is running.
- **Data:** `data/e0-mi300x/<UTC>-<stack>-<model>-E0/`, and `--test` runs in `data/test-mi300x/`; `pull-from-vm.sh`
  brings both back.
- **`e0.py` with `PLATFORM=mi300x`:** reads `data/e0-mi300x`, writes `e0.csv` and `e0.md` ("E0 on MI300X") to
  `data/derived-mi300x`. The template lengths come from `template.json`, and the two stacks' runs of a model must agree
  on them. The `<think>` check covers M3 as it covered M1 (both think by default). A model with no run is named, and the
  script exits 1. The near-tie bar stays 0.5 nats (part 1's rule, used for M2 there too); M3 runs in BF16, as M1 did.
  With `PLATFORM` unset, part 1's `e0.csv` and `e0.md` come out byte-identical (checked 2026-12-08).

## Analysis (part 2): `PLATFORM=mi300x` in `analysis/`

Drafted 2026-12-07; workspace only, nothing committed. With `PLATFORM` unset, part 1 is unchanged: every table
`run.sh` builds comes out byte-identical to the committed `data/derived` (checked 2026-12-07; `points.csv` and
`runs.csv` differ only by the E4/E5 draft's two empty columns, which predate this change).

- **`common.py`:**
  - `PLATFORM=mi300x` reads `data/raw-mi300x` and writes `data/derived-mi300x` (`RAW_DIR` and `DERIVED_DIR` still
    override them);
  - models M2 and M3, and `CONCURRENCY` gains 128 and 256;
  - no frozen KV sizes or bandwidth: each run.json carries its own (its `pins` and `kv_logged`), and `bandwidth()`
    reads the VM's step 0 (`data/mi300x-step0/bandwidth.json`, the largest copy).
  - `limits(run, c)` gives each closed-loop point two flags (`mi300x/hybrid-kv-rule.md`):

    | Flag | Rule | Source | |---|---|---| | KV-limited | The tokens held exceed the token capacity | The capacity the
    server logged: vLLM's "GPU KV cache size", SGLang's `max_total_num_tokens`; the pinned N if none was logged | |
    KV-limited, M3 on vLLM | c × (tokens × KV bytes per token + one state slot) > the pool | The pinned
    `--kv-cache-memory-bytes`; an estimate, since vLLM pages both kinds of state in blocks | | Slot-limited | c is above
    the running cap | SGLang's logged `max_running_requests` (S // 3 on M3 with the radix cache on); none on vLLM, which
    doesn't log `max_num_seqs` (its default in 0.32.0's source, as in 0.34.0's, is 1,024 on a GPU with ≥ 160 GiB) |

    W4's shared prefix is held once with prefix caching on, as in v1.3.
- **`collect.py`:** flags from `limits()`; `points.csv` gains `slot_limited`.
- **`e2.py`:**
  - flags per stack; a "Limits (vLLM / SGLang)" column replaces "KV";
  - c = 128 and 256 come from the high-c runs. A cell's two runs share no c, and e2.py stops if any (model,
    workload, stack, c) has two points for one repeat;
  - cells with no runs read "–", and are kept out of the tally;
  - short cells (v1.4, 10.10): a cell the uptime limit left with 1 or 2 VALID runs shows the median of those with its
    n, its Δ reads "short" (section 8's rule isn't applied), and the tally counts it in its own column. `e1.py` and
    `e3.py` do the same (`common.short()`);
  - complete means the 24 main runs, plus all 24 high-c runs or none (a cut).
- **`e1.py`:**
  - the ceiling uses the VM's bandwidth;
  - the weight bytes come from `data/mi300x-step0/model-bytes.json`, which `bootstrap.sh` writes with `weights.py` on
    the VM;
  - KV bytes per token come from each run's pins;
  - M3 adds its linear-attention state, read and written once per step: 2 × 153,944,064 B, about 0.31 GB at every
    context;
  - labels read "GFX clock" and AMD's violation bits.
- **`weights.py`:**
  - two more tensor groups, `vision` (`visual.`) and `mtp` (`mtp.`), left out of the bytes a text decode step reads
    and kept in the on-disk figure. Part 1's models have neither group;
  - `weights.py <out> M2=<dir> M3=<dir>` for the VM; standard library only.
- **`e3.py`:** reads `runs/order-mi300x-e3.txt`, and analyses only the models in it (M2 alone after the third budget
  cut). It takes each cell's requests per rate from the order (`/n<N>`, else 200), stops if a run's `--num-requests`
  differs from its cell's, and names the counts in the table's text. `E3_ORDER` points it at another order file
  (the CPU test's). Part 1's E3 outputs are byte-identical.
- **`e0.py`:** see "E0 on the VM" above.
- **`run-mi300x.sh`:** part 2's `run.sh`. It runs collect and E1–E3 once `data/raw-mi300x` exists, and `e0.py` once
  `data/e0-mi300x` does (E0 runs first, so its data can arrive alone). It writes `data/derived-mi300x/MANIFEST.json`,
  which records:
  - each step's exit code;
  - the step-0 files' hashes;
  - whether the laptop's `e2.csv` has the hash in E3's order header. That is a reproducibility check, not a gate.
- **Separate part 2 tables:** every `.md` above goes to `data/derived-mi300x/` with "on MI300X" in its title, so part
  1's tables stay as they are.

**Not done yet:**
- **E5's analysis for part 2.** `knobs.py` checks each knob run's server log against the laptop's lines (CUDA
  attention backends, Windows-side columns). Part 2's lines, ROCm's backend lines among them, are first seen in the VM's
  pilot. So E5's evidence table for the VM is written after the pilot, before E5 runs.
- **Part 2's plots** (`plot_*.py` name M1 and M2).

## Not tested

- The native clients in the pinned images: their flags are part 1's, from vLLM 0.34.0 and SGLang 1.0.0, and the
  pinned versions' source (vLLM 0.32.0, SGLang 994642f) has the same flags (checked 2026-12-08). The CPU test runs
  the laptop's own native clients against the stand-in.
- `sync-to-vm.sh` and `pull-from-vm.sh` need a VM. `sync-to-vm.sh` also refuses until the repo's `analysis/` has
  the part 2 changes committed (v1.4's pre-registration).
- The part 2 analysis on real VM data: the CPU test checks it on stand-in runs and synthetic E2 results only.
- E0 on the real images:
  - `docker run --entrypoint python3` on the pinned vLLM image, and its transformers reading M3's chat template.
    Qwen3.8-27B is a vision-language model; if its tokenizer has no template of its own, `e0_template.py` uses the
    folder's `chat_template.jinja` or `chat_template.json`, and the template check shows whether the servers did the
    same;
  - both stacks' chat endpoints on ROCm (logprobs, `top_logprobs`, `usage`). The stand-in returns made-up tokens.
- `bootstrap.sh`'s image pulls, model downloads and client venv are skipped in the CPU test: no network use, and no
  writes to `~/models`.
- The real `amd-smi`, Docker, ROCm, and both stacks' real log lines on ROCm.
  - `kv_rule.py`'s patterns are the laptop's vLLM 0.34.0 and SGLang 1.0.0, read from their source, and match log lines
    in the pinned versions' source (checked 2026-12-08); the stand-in server prints lines in the same shape.
  - The fake M3 has only a config.json shaped like Qwen3.8-27B's. The pinned revision's real config is first read in
    the VM's first hour, and `bootstrap.sh` stops if its bytes differ from the pins.
