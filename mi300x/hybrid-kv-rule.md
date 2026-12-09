# Hybrid KV rule for M3 (#7 part 2, PROTOCOL v1.4)

Drafted 2026-12-07. Nothing here has been measured.

**Decided 2026-12-07 (user: "Keep SGLang's split"):** SGLang keeps its own default split between tokens and state
slots, even where its running cap binds in the high-c runs. Those cells are reported as slot-limited.
- It comes from reading the source of the laptop's vLLM 0.34.0 and SGLang 1.0.0.
- The pinned images are other versions (vLLM 0.32.0, SGLang `994642f`). Their source has the log lines `kv_rule.py`
  reads (checked 2026-12-08); the pool sizing described here wasn't re-read in it. `bootstrap.sh` checks what it can
  and stops if a check fails (see "Checks" below).

M2 keeps part 1's rule unchanged: the same N KV tokens on both stacks.

## Why part 1's rule doesn't carry over

Part 1's rule sets the same N tokens on both stacks:
- vLLM: `--kv-cache-memory-bytes` = N × bytes per token;
- SGLang: `--max-total-tokens N`.

That works because a full-attention model's cache holds only tokens, at the same bytes per token on both stacks.

M3 (Qwen3.8-27B) holds two kinds of memory. The numbers below come from its `config.json`, read 2026-12-07.
`bootstrap.sh` recomputes them from the pinned revision.

| Memory | Size | Grows with | Arithmetic |
|---|---|---|---|
| Full-attention KV | 65,536 B per token | the sequence's length | 16 layers × K and V × 4 KV heads × 256 × 2 B |
| Linear-attention state | 153,944,064 B (≈ 154 MB) per sequence | nothing: fixed per sequence | 48 layers × (SSM 48 × 128 × 128 × 4 B (fp32) + conv window 10,240 channels × 3 × 2 B) |

The earlier figure of ≈ 151 MB in PLAN.md counted the SSM state only; the conv windows add 2.9 MB.

Both stacks read the SSM dtype from the config (`mamba_ssm_dtype`), so a sequence's state is the same size on both.

The two stacks hold this memory differently by default:

| | vLLM 0.34.0 | SGLang 1.0.0 |
|---|---|---|
| Layout | One pool of equal-sized pages. A sequence takes pages for its state and pages for its tokens, and the mix shifts as requests come and go. | Two fixed pools: S state slots and N tokens. A unified pool exists, but it's opt-in (`--enable-unified-memory`, off by default). |
| Flag that sets the size | `--kv-cache-memory-bytes` (the whole pool, in bytes) | `--max-mamba-cache-size S` and `--max-total-tokens N` |
| Default split | none: the mix is decided at runtime | the state pool gets r / (1 + r) of the memory, with r = `--mamba-full-memory-ratio` (0.9, so 47 %) |
| With prefix caching on (the default) | mamba cache mode "align": states are also kept at block boundaries, so a sequence can hold more pages | each running request holds 3 state slots, so at most S // 3 requests run at once (S with the radix cache off) |

So "the same N tokens" can't be set on vLLM: it has no token count to set. Its tokens and its sequence states share
one budget.

## The rule: equal pool bytes, each stack keeping its own split

1. **Probe** (step 0, as in part 1). Start each stack on M3 at its defaults: context 4,096, prefix caching on, no KV
   flags, and no `--gpu-memory-utilization` for vLLM (left unset, the user's decision, 2026-12-08), so P_v is vLLM's
   own default pool. Read:
   - **vLLM:** P_v = "Available KV cache memory: X GiB" × 2³⁰.
   - **SGLang:**
     - its token pool N_s (`max_total_num_tokens`) and its state slots S_s (`max_mamba_cache_size`);
     - P_s = N_s × 65,536 + (S_s + 1) × 153,944,064. The + 1 is SGLang's padding slot.
     - Cross-check P_s against the sizes SGLang logs for both pools: they must agree within 1 %, or the probe stops.
2. **Budget:** B = ⌊0.9 × min(P_v, P_s)⌋, part 1's "90 % of the smaller".
3. **SGLang keeps its default state share.** With state_s = (S_s + 1) × 153,944,064:
   - S = ⌊B × state_s / P_s / 153,944,064⌋ − 1;
   - N = ⌊(B − (S + 1) × 153,944,064) / 65,536⌋, rounded down to a multiple of 64.
   - So SGLang's two pools add up to at most B.
4. **Flags.** Nothing else changes from the defaults.
   - vLLM: `--kv-cache-memory-bytes B`.
   - SGLang: `--max-total-tokens N --max-mamba-cache-size S`.
5. **E5's `prefix-off` knob** adds only the stack's prefix-cache flag; B, N and S stay as they are.

## What is equal, and what isn't

**Equal:** the bytes each stack has for KV and state.

**Not equal, by design:** what those bytes can hold at runtime.
- vLLM's shared pool can hold any mix of tokens and sequences that fits in B.
- SGLang's fixed split means one of its two pools can run out while the other has room.

That is a real difference between the two designs on hybrid models. So it is measured and reported, not tuned away.
Three consequences follow:
- **SGLang's running cap.** With the radix cache on, at most S // 3 requests run at once, and that cap may bind in the
  high-c runs.
  - For scale only (an assumption, not a prediction): if B were 100 GB, S would be about 306, a cap of about 102 below
    c = 128 and 256.
  - The probe gives the real number. Raising the cap would mean changing SGLang's default split, which this rule
    doesn't do.
- **E5 on M3 changes capacity too, not only caching work.** With prefix caching off:
  - SGLang's cap goes from S // 3 to S;
  - vLLM's mamba cache mode goes from "align" to "none".
  So M3's E5 result can't be read as the cost of prefix caching alone. The write-up says so.
- **Every run records what the server logged.** run.json's `kv_logged` holds:
  - vLLM: pool GiB, KV tokens, maximum concurrency, mamba cache mode;
  - SGLang: tokens, state slots, running cap, pool sizes.

  The analysis flags a cell as **slot-limited** when c is above the stack's logged running cap. That is the
  counterpart of part 1's KV-limited flag.

## Why not the alternatives

- **The same tokens and the same slots on both stacks.** vLLM has no flag for either. Its pool would have to be sized
  for both together, which is this rule with SGLang's split chosen by us rather than by SGLang.
- **SGLang's `--enable-unified-memory`.**
  - It is the closest to vLLM's design.
  - But it is off by default and needs particular attention, linear-attention and Mamba backends, which may not exist
    on ROCm.
  - Part 1 runs each stack at its defaults except the cache size.
- **Both stacks at their defaults.** Then the memory is unequal. That is the fallback below, not the plan.

## Checks (bootstrap.sh stops if one fails)

- **Model config.** `config.json` has the fields the arithmetic needs (layer types, KV heads, head size, linear-attention
  heads and sizes, conv kernel, dtypes). The bytes it gives match the pins.
- **Log lines.**
  - vLLM must print "Available KV cache memory";
  - SGLang must print `max_total_num_tokens=`, its KV pool line and its "Mamba Cache is allocated" line.
- **SGLang's cross-check:** within 1 %, as above.
- **Flags.** The pilot (`run_order.py --test`) runs M3 on both stacks with the pinned flags. run.json's `kv_logged` must
  show:
  - SGLang's N and S exactly;
  - vLLM's pool within 1 % of B.

## Fallback, chosen at pre-registration only if a check fails

- **A flag is missing** in a pinned image. Use the nearest memory flag instead:
  - vLLM `--gpu-memory-utilization`;
  - SGLang `--mem-fraction-static`.

  Set it at step 0 so the logged pool is within 2 % of B.
- **Otherwise,** run M3 at each stack's defaults. Record both pools, and label every M3 comparison "unequal memory".

## In the harness

| File | What it does for this rule |
|---|---|
| `harness/kv_rule.py` | Bytes per token and per sequence from `config.json`; parses both stacks' capacity lines; both rules |
| `harness/bootstrap.sh`, step 9 | Probes each model on both stacks and applies the rule; the result goes to `kv-probe.json` |
| `harness/pins.json` | M3 gets `hybrid`, `kv_pool_bytes` (B), `kv_tokens` (N), `state_slots` (S), and both byte sizes |
| `harness/servers-mi300x.sh` | The flags in step 4 |
| `harness/run-linux.sh` | Writes `kv_logged`, `kv_pool_bytes` and `state_slots` into run.json. vLLM's M3 runs record `kv_tokens` as null: vLLM gets no token count. |
| `harness/test/run-cpu-test.sh` | Tests the arithmetic, the probe, the flags and the run records on the CPU against a stand-in server. The numbers are test values. |
