#!/usr/bin/env bash
# #7 part 2 (MI300X), PROTOCOL v1.4: end-to-end test of the MI300X harness on the laptop's CPU (mi300x/PLAN.md,
# "What can be done now", item 2). No GPU, no Docker, no network: a fake amd-smi, a fake docker and a stand-in
# OpenAI server stand in for the VM. The client and points.py are the repo's own (~/serving-worklog/bench).
# Every number this produces is a test value, never a finding.
# What it covers:
#   1  amd-smi parsing on two JSON layouts, a broken layout refused, the throttle mapping, pins.py, kv_rule.py's bytes
#      from config.json (M2's real config; a fake M3-shaped one)
#   2  bootstrap.sh: environment, field check, images (the pinned digests), idle temperature, bandwidth on CPU, KV probe
#      with both rules (part 1's for M2, the hybrid rule for M3), pins suggestion, weight bytes (weights.py; a fake M3
#      weights file); pins.py fill on a copy of the test pins with step 0's values TBD: filled by rule, again with no
#      change, and refused (nothing written) when the pins name another image digest
#   3  run_order.py on a 5-line order: closed loop on both stacks, open loop with "/n<N>" (E3's request count on the
#      VM), an E5 knob, a high-c "/n<N>" line;
#      one run made to fail once and re-run; then the same order again, which must start nothing (resume)
#   3b the hybrid KV rule in runs: M3 on both stacks with the rule's flags, SGLang with its radix cache off, and the
#      capacities the servers logged in run.json (a separate data folder, so sections 4 and 7 see M2 only); then W3
#      runs and an SGLang run at c = 128 for section 7
#   4  points.py on the VALID runs (must match the client's summary)
#   5  thermal and PPT violations on the second layout: counted by points.py, reported by the validator, still VALID
#   6  refusals and INVALID runs: TBD pins, wrong ROCm, a foreign GPU process, a running container, the cooldown
#      gate timing out, VRAM headroom (with preemption lines reported)
#   6b the native-client cross-check (crosscheck-mi300x.sh, run-linux.sh CROSSCHECK=1): the laptop venvs' real vllm bench
#      serve and sglang.benchmark.serving inside the fake containers, then part 1's crosscheck.py, on both stacks; a
#      native client made to fail reported as not checked (exit 3)
#   7  the part 2 analysis (PLATFORM=mi300x; RAW_DIR, DERIVED_DIR, STEP0_DIR): collect.py on the M2 runs; collect.py,
#      e1.py and e2.py on the M3 runs (flags per point, M3's state in E1's ceiling, the limits column); e3.py on the
#      open-loop run against a test order (E3_ORDER), its request count per cell and the stop on a mismatch; then
#      test_analysis_part2.py (unit tests, including make_order_e3_mi300x.py's rule on synthetic E2 results)
#   7b E0 in Docker (run-e0-mi300x.sh): --test, then the full E0 on M2 and a fake M3 (M2's tokenizer), the stand-in
#      scripted to give one near tie and one investigate per model; template lengths against part 1's committed ones;
#      resume; refusals (an order running, another container); e0.py with PLATFORM=mi300x on it, on a copy with the
#      failures it must catch, and on M2 alone
#   7c chain-mi300x.sh with CHAIN_DRY=1 (the steps printed, not run): every block run, then every cut, from budget.json's
#      recorded decisions; the uptime limit from the credit and the hours used before a reboot
#   8  watchdog.sh in log mode (it never powers anything off here)
# Run in WSL:  bash /mnt/c/Users/<you>/OneDrive/Desktop/GPU/mi300x/harness/test/run-cpu-test.sh
# Writes only under ~/mi300x-cputest/<UTC time>/. Reads ~/serving-worklog (bench/, the venvs) and ~/models (M2's
# tokenizer and config, through a link), never writes to them.
set -uo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="$(cd "$SRC/../.." && pwd)"                 # the workspace (analysis/ lives there)
T="$HOME/mi300x-cputest/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$T"
cp -r "$SRC" "$T/harness"
find "$T/harness" -type f -exec sed -i 's/\r$//' {} +   # the VM gets LF files too (sync-to-vm.sh copies them as is)
chmod +x "$T/harness"/*.sh "$T/harness"/test/bin/*
HR="$T/harness"; TD="$HR/test"
export AMDSMI="$TD/bin/amd-smi" DOCKER="$TD/bin/docker"
export FAKE_GPU_STATE="$T/gpu" FAKE_DOCKER_STATE="$T/docker"
export FAKE_PY_VLLM="$HOME/serving-worklog/.venv-vllm/bin/python" FAKE_PY_SGLANG="$HOME/serving-worklog/.venv-sglang/bin/python"
export FAKE_LOAD_S=2 FAKE_TOKEN_DELAY=0.002 FAKE_TAU_S=4
export PINS="$TD/pins-test.json" MODELS="$T/models" BENCH="$HOME/serving-worklog/bench"
export NUMA_FILE="$T/numa_balancing"; echo 1 > "$NUMA_FILE"   # a fake kernel.numa_balancing, as an unset VM has it
# The models folder: a link to the laptop's M2, and a fake M3 holding only an M3-shaped config.json (the layer split,
# heads, head sizes and dtypes read from Qwen3.8-27B's config on 2026-12-07; no weights) and M2's tokenizer, which the
# client needs to draw prompts. Test values throughout.
mkdir -p "$MODELS/Qwen3.8-27B-fake"
ln -s "$HOME/models/Qwen2.5-7B-Instruct-AWQ" "$MODELS/Qwen2.5-7B-Instruct-AWQ"
ln -s "$HOME/models/Qwen2.5-7B-Instruct-AWQ/tokenizer.json" "$MODELS/Qwen3.8-27B-fake/tokenizer.json"
echo "Qwen/Qwen3.8-27B-fake test" > "$MODELS/Qwen3.8-27B-fake/REVISION"
python3 -I - "$MODELS/Qwen3.8-27B-fake/config.json" <<'EOF'
import json, sys
types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(64)]
json.dump({"architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": {
    "num_hidden_layers": 64, "layer_types": types, "num_key_value_heads": 4, "head_dim": 256,
    "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4, "mamba_ssm_dtype": "float32", "dtype": "bfloat16"}}, open(sys.argv[1], "w"))
EOF
# ... and a tiny M3-shaped model.safetensors (a few small tensors per group, vision and MTP among them; zeros), for
# weights.py; its group sizes are worked out by hand in test_analysis_part2.py
python3 -I "$TD/test_analysis_part2.py" --fake-safetensors "$MODELS/Qwen3.8-27B-fake"
export WEIGHTS_PY="$WS/analysis/weights.py"   # the workspace's (on the VM: the repo's, put there by sync-to-vm.sh)
export CLIENT_PY="$HOME/serving-worklog/.venv-vllm/bin/python"
export DATA_ROOT="$T/data" LOG_DIR="$T/logs" STATE_DIR="$T/state" MI300X_HOME="$T/home" GATE_TIMEOUT=120
ANALYSIS_PY="$HOME/serving-worklog/.venv-analysis/bin/python"
PASS=0; FAILS=()
ok() { echo "  ok   $1"; PASS=$((PASS + 1)); }
bad() { echo "  FAIL $1"; FAILS+=("$1"); }
check() { local n="$1"; shift; if "$@"; then ok "$n"; else bad "$n"; fi; }
# pyq <json file> <python expression over d>: print the expression's value
pyq() { python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"; }
is() { [ "$1" = "$2" ] || { echo "       got '$1', expected '$2'"; return 1; }; }
sec() { echo; echo "== $(date -u +%H:%M:%S) $*"; }
echo "CPU test of the MI300X harness -> $T"

sec "0 preconditions"
for p in "$FAKE_PY_VLLM" "$FAKE_PY_SGLANG" "$CLIENT_PY" "$ANALYSIS_PY"; do check "python exists: $p" test -x "$p"; done
check "M2 tokenizer present" test -f "$MODELS/Qwen2.5-7B-Instruct-AWQ/tokenizer.json"
for port in 8000 30000; do check "port $port free" bash -c "! curl -s -o /dev/null http://127.0.0.1:$port/"; done
[ ${#FAILS[@]} -eq 0 ] || { echo "preconditions failed; stopping"; exit 1; }

sec "1 amd-smi parsing, throttle mapping, pins"
for shape in 1 2; do
  FAKE_SHAPE=$shape "$AMDSMI" metric -g 0 --json > "$T/metric-$shape.json"
  check "check passes on layout $shape" python3 -I "$HR/amd_telemetry.py" check "$T/metric-$shape.json" > "$T/check-$shape.txt"
  FAKE_SHAPE=$shape python3 -I "$HR/amd_telemetry.py" snapshot > "$T/snap-$shape.json"
  check "snapshot layout $shape: versions, free VRAM, no processes" is \
    "$(pyq "$T/snap-$shape.json" '(d["rocm_version"], d["driver_version"], d["free_mib"], d["processes"])')" \
    "('6.0.0-fake', '0.0.0-fake-drv', 196302, [])"
done
FAKE_SHAPE=broken "$AMDSMI" metric -g 0 --json > "$T/metric-broken.json"
check "check refuses a layout with no temperature" bash -c "! python3 -I '$HR/amd_telemetry.py' check '$T/metric-broken.json' > /dev/null"
mkdir -p "$FAKE_GPU_STATE"; touch "$FAKE_GPU_STATE/busy-$$"    # pretend a server is loaded (this shell's pid)
for shape in 1 2; do
  FAKE_SHAPE=$shape FAKE_THERMAL=1 FAKE_PPT=1 "$AMDSMI" metric -g 0 --json > "$T/metric-thermal-$shape.json"
  check "layout $shape: thermal -> 0x40, PPT -> 0x04 (bits 0x44)" is "$(python3 -I -c "
import json, sys; sys.path.insert(0, '$HR'); import amd_telemetry as at
print(hex(at.resolve(at.gpu_entry(json.load(open('$T/metric-thermal-$shape.json'))))['throttle_bits']))")" 0x44
done
FAKE_SHAPE=1 FAKE_FOREIGN_PROC=1 python3 -I "$HR/amd_telemetry.py" snapshot > "$T/snap-busy.json"
check "snapshot lists the server and a foreign process" is "$(pyq "$T/snap-busy.json" 'len(d["processes"])')" 2
rm -f "$FAKE_GPU_STATE/busy-$$"
check "pins.py refuses the real pins.json (TBD)" bash -c "! PINS='$HR/pins.json' python3 -I '$HR/pins.py' check > /dev/null"
check "pins.py: test pins complete for M2" python3 -I "$HR/pins.py" check M2
check "pins.py: test pins complete for M3 (hybrid)" python3 -I "$HR/pins.py" check M3
# The E5 flag per stack, spelled as the pinned versions accept it (vLLM 0.32.0 has no --disable-prefix-caching; the
# test orders run E5 on SGLang only, so vLLM's flag is checked here, and the fake docker refuses the old spelling)
check "servers-mi300x.sh, E5 prefix-off: vLLM --no-enable-prefix-caching, SGLang --disable-radix-cache" is \
  "$(bash -c 'H="$1"; pin() { python3 -I "$H/pins.py" get "$1"; }; . "$H/servers-mi300x.sh"; out=()
for s in vllm sglang; do server_cmd "$s" M2 8000 prefix-off && out+=("$s:${CMD[-1]}"); done; echo "${out[*]}"' _ "$HR")" \
  "vllm:--no-enable-prefix-caching sglang:--disable-radix-cache"
python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); d["models"]["M3"]["state_slots"]="TBD"; json.dump(d,open(sys.argv[2],"w"))' "$PINS" "$T/pins-m3tbd.json"
check "pins.py refuses M3 while its state slots are TBD" bash -c "! PINS='$T/pins-m3tbd.json' python3 -I '$HR/pins.py' check M3 > /dev/null"
check "pins.py get prints JSON booleans" is "$(python3 -I "$HR/pins.py" get models.M3.hybrid) $(python3 -I "$HR/pins.py" get models.M2.hybrid)" "true false"
kvc() { python3 -I "$HR/kv_rule.py" config "$1" > "$T/kvc.json" && pyq "$T/kvc.json" "$2"; }
check "kv_rule.py config, M2's real config: 57,344 B per token, not hybrid (part 1's figure)" is \
  "$(kvc "$MODELS/Qwen2.5-7B-Instruct-AWQ" '(d["kv_bytes_per_token"], d["state_bytes_per_seq"], d["hybrid"])')" "(57344, 0, False)"
check "kv_rule.py config, fake M3: 16 + 48 layers, 65,536 B per token, 153,944,064 B per sequence (the pins)" is \
  "$(kvc "$MODELS/Qwen3.8-27B-fake" '(d["full_attention_layers"], d["linear_attention_layers"], d["kv_bytes_per_token"], d["state_bytes_per_seq"])')" \
  "(16, 48, 65536, 153944064)"
kvx() { python3 -I -c "import json,sys; sys.path.insert(0, sys.argv[1]); import kv_rule
c = json.load(open(sys.argv[2])); t = c['text_config']; $1
print(kv_rule.config_bytes(c)['state_bytes_per_seq'])" "$HR" "$MODELS/Qwen3.8-27B-fake/config.json" 2>&1; }
check "kv_rule.py: full_attention_interval = 4 gives the same as layer_types" is \
  "$(kvx 'del t["layer_types"]; t["full_attention_interval"] = 4')" 153944064
check "kv_rule.py refuses a layer type neither rule covers" is \
  "$(kvx 't["layer_types"][0] = "sliding_attention"' | grep -c 'not covered by either KV rule')" 1
check "kv_rule.py: the SGLang cross-check stops on state bytes the log doesn't match" is "$(python3 -I -c "
import sys; sys.path.insert(0, sys.argv[1]); import kv_rule
v = {'pool_gib': 100.0}
s = {'max_total_num_tokens': 700000, 'max_mamba_cache_size': 300, 'kv_gib': 42.72, 'conv_gib': 0.83, 'ssm_gib': 42.33}
print('error' in kv_rule.hybrid_rule(v, s, 65536, 153944064), 'error' in kv_rule.hybrid_rule(v, s, 65536, 2 * 153944064))" "$HR")" \
  "False True"

sec "2 bootstrap.sh (test mode: the test pins' fake image digests, no venv or model downloads, 12 s idle, CPU bandwidth)"
mkdir -p "$MI300X_HOME/step0"
echo '{"M2": {"repo": "Qwen/Qwen2.5-7B-Instruct-AWQ", "revision": "test", "dir": "Qwen2.5-7B-Instruct-AWQ"},
      "M3": {"repo": "Qwen/Qwen3.8-27B-fake", "revision": "test", "dir": "Qwen3.8-27B-fake"}}' > "$MI300X_HOME/step0/models.json"
SKIP_VENV=1 SKIP_MODELS=1 IDLE_S=12 BW_GIB=0.0625,0.125 \
  BW_DEVICE=cpu KV_PROBE=1 FAKE_LOAD_S=1 bash "$HR/bootstrap.sh" > "$T/bootstrap.log" 2>&1
check "bootstrap exit 0" is "$?" 0
S0="$MI300X_HOME/step0"
check "step 3 sets NUMA balancing to the pin: numa.txt before 1, after 0; the setting now 0" is \
  "$(grep -E '^(before|after):' "$S0/numa.txt" | tr '\n' ' ')$(cat "$NUMA_FILE")" "before: 1 after: 0 0"
check "step0: idle 38.0 C, free 196302 MiB" is "$(pyq "$S0/step0.json" '(d["idle_c"], d["free_mib"], d["gate_sensor"])')" "(38.0, 196302, 'hotspot')"
check "images.json: both stacks pulled by the pins' digests, versions read" is \
  "$(pyq "$S0/images.json" 'sorted((s, v["pinned_ref"] == v["ref"] and "@sha256:" in v["ref"], v["stack_version"] != "unknown") for s, v in d.items())')" \
  "[('sglang', True, True), ('vllm', True, True)]"
check "bandwidth.json: 2 sizes, positive GB/s" is "$(pyq "$S0/bandwidth.json" '[r["gb_per_s"] > 0 for r in d["results"]]')" "[True, True]"
check "kv-probe M2: both stacks parsed, part 1's rule = 90 % of the smaller, multiple of 64" is \
  "$(pyq "$S0/kv-probe.json" '(d["M2"]["vllm"]["kv_cache_tokens"], d["M2"]["sglang"]["max_total_num_tokens"], d["M2"]["result"]["rule"], d["M2"]["result"]["kv_tokens"])')" \
  "(1000000, 900000, 'full', 809984)"
# M3, by hand from the probe's test values (vLLM pool 100.00 GiB; SGLang 700,000 tokens and 300 state slots):
#   P_v = 107,374,182,400 B; P_s = 700,000 x 65,536 + 301 x 153,944,064 = 92,212,363,264 B (the smaller)
#   B = P_s x 9 // 10 = 82,991,126,937 B; SGLang's state share = 301 x 153,944,064 / P_s
#   S = B x state share // 153,944,064 - 1 = 270 - 1 = 269; N = (B - 270 x 153,944,064) // 65,536 = 632,114 -> 632,064
check "kv-probe M3: hybrid rule, B = 90 % of the smaller pool, SGLang's split kept (B, N, S by hand)" is \
  "$(pyq "$S0/kv-probe.json" '(d["M3"]["result"]["rule"], d["M3"]["result"]["kv_pool_bytes"], d["M3"]["result"]["kv_tokens"], d["M3"]["result"]["state_slots"])')" \
  "('hybrid', 82991126937, 632064, 269)"
check "kv-probe M3: SGLang's pools at the rule's flags fit in B" is \
  "$(pyq "$S0/kv-probe.json" 'd["M3"]["result"]["sglang_pool_bytes_at_rule"] <= d["M3"]["result"]["kv_pool_bytes"]')" True
check "pins-suggest carries step 0's values" is \
  "$(pyq "$S0/pins-suggest.json" '(d["idle_c"], d["models"]["M2"]["kv_tokens"], d["rocm_version"])')" "(38.0, 809984, '6.0.0-fake')"
check "pins-suggest M3: hybrid sizes, matching the pinned bytes per token and per sequence" is \
  "$(pyq "$S0/pins-suggest.json" '(d["models"]["M3"]["hybrid"], d["models"]["M3"]["kv_pool_bytes"], d["models"]["M3"]["state_slots"], "differs_from_pins" in d["models"]["M3"])')" \
  "(True, 82991126937, 269, False)"
check "no container left after bootstrap" is "$("$DOCKER" ps -q | wc -l)" 0
check "model-bytes.json, M2 (the laptop's model, through the link): read per step = part 1's committed figure" is \
  "$(pyq "$S0/model-bytes.json" 'd["M2"]["read_per_step_bytes"]')" \
  "$(pyq "$HOME/serving-worklog/data/derived/model-bytes.json" 'd["M2"]["read_per_step_bytes"]')"
check "model-bytes.json, fake M3: vision and MTP out of the bytes read (720 of 1,616 B, by hand)" is \
  "$(pyq "$S0/model-bytes.json" '(d["M3"]["groups"]["vision"], d["M3"]["groups"]["mtp"], d["M3"]["read_per_step_bytes"], d["M3"]["on_disk_bytes"])')" \
  "(256, 384, 720, 1616)"
# pins.py fill, PROTOCOL v1.4's second stage: a copy of the test pins with step 0's values TBD (the digests, revisions
# and rules stay, as committed), filled from this step 0; then the same again; then a copy naming another digest
python3 -I - "$TD/pins-test.json" "$T/pins-fill.json" "$T/pins-otherimg.json" <<'EOF'
import json, sys
p = json.load(open(sys.argv[1]))
for k in ("rocm_version", "amdgpu_driver_version", "idle_c", "free_vram_step0_mib"):
    p[k] = "TBD"
for m in p["models"].values():
    for k in ("dir", "kv_tokens", "kv_pool_bytes", "state_slots"):
        if k in m:
            m[k] = "TBD"
json.dump(p, open(sys.argv[2], "w"), indent=1)
p["images"]["vllm"] = "fake/vllm@sha256:" + "3" * 64
json.dump(p, open(sys.argv[3], "w"), indent=1)
EOF
check "pins.py fill: refused while step 0's values are TBD (pins.py check)" bash -c "! PINS='$T/pins-fill.json' python3 -I '$HR/pins.py' check > /dev/null"
PINS="$T/pins-fill.json" python3 -I "$HR/pins.py" fill "$S0" > "$T/fill1.log" 2>&1
check "pins.py fill: exit 0, then pins.py check passes" is "$? $(PINS="$T/pins-fill.json" python3 -I "$HR/pins.py" check; echo $?)" "0 0"
check "pins.py fill: step 0's values by rule (idle, free VRAM, ROCm, M2's KV tokens, M3's hybrid sizes and folder)" is \
  "$(pyq "$T/pins-fill.json" '(d["idle_c"], d["free_vram_step0_mib"], d["rocm_version"], d["models"]["M2"]["kv_tokens"], d["models"]["M3"]["kv_tokens"], d["models"]["M3"]["kv_pool_bytes"], d["models"]["M3"]["state_slots"], d["models"]["M3"]["dir"])')" \
  "(38.0, 196302, '6.0.0-fake', 809984, 632064, 82991126937, 269, 'Qwen3.8-27B-fake')"
same_pins() { python3 -I -c 'import json, sys; a, b = (json.load(open(x)) for x in sys.argv[1:])
rev = lambda p: [(m, v["repo"], v["revision"], v.get("fallback")) for m, v in sorted(p["models"].items())]
print(a["images"] == b["images"], rev(a) == rev(b))' "$1" "$2"; }
check "pins.py fill: the digests and revisions untouched; a copy in step0/pins-filled.json" is \
  "$(same_pins "$T/pins-fill.json" "$TD/pins-test.json") $(cmp -s "$T/pins-fill.json" "$S0/pins-filled.json" && echo same)" \
  "True True same"
SHA1=$(sha256sum < "$T/pins-fill.json")
PINS="$T/pins-fill.json" python3 -I "$HR/pins.py" fill "$S0" > "$T/fill2.log" 2>&1
check "pins.py fill again: exit 0, the file unchanged" is "$? $([ "$(sha256sum < "$T/pins-fill.json")" = "$SHA1" ] && echo same)" "0 same"
SHA2=$(sha256sum < "$T/pins-otherimg.json")
PINS="$T/pins-otherimg.json" python3 -I "$HR/pins.py" fill "$S0" > "$T/fill3.log" 2>&1
check "pins.py fill refuses pins naming another digest than step 0 used; nothing written" is \
  "$? $(grep -c 'images.vllm: step 0 used' "$T/fill3.log") $([ "$(sha256sum < "$T/pins-otherimg.json")" = "$SHA2" ] && echo same)" "1 1 same"

sec "3 run_order.py: 5 lines, the first run made to fail once"
FAKE_ERROR_ONCE="$T/error-once-marker" python3 -I "$HR/run_order.py" "$TD/order-test.txt" --warmup 8 > "$T/order1.out" 2>&1
check "order exit 0" is "$?" 0
RAW="$DATA_ROOT/raw-mi300x"
check "6 run folders (5 lines + 1 re-run)" is "$(ls -d "$RAW"/*/ | wc -l)" 6
python3 -I - "$RAW" "$PINS" > "$T/order1-check.txt" <<'EOF'
import hashlib, json, pathlib, sys
raw, pins = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
psha = hashlib.sha256(pins.read_bytes()).hexdigest()
runs = [json.loads(p.read_text()) for p in sorted(raw.glob("*/run.json"))]
valid = [r for r in runs if r["validity"]["valid"]]
inval = [r for r in runs if not r["validity"]["valid"]]
print("counts", len(valid), len(inval))
print("invalid_failed", [[k for k, v in r["validity"]["conditions"].items() if not v] for r in inval])
print("first_invalid_then_valid", runs[0]["run_id"].split("-", 1)[1] == runs[1]["run_id"].split("-", 1)[1]
      and not runs[0]["validity"]["valid"] and runs[1]["validity"]["valid"])
ok = all(r["platform"] == "mi300x" and r["pins_sha256"] == psha and r["kv_tokens"] == 7936
         and r["image"]["ref"] == json.loads(pins.read_text())["images"][r["stack"]]
         and {"client.py", "points.py", "run-linux.sh", "validate_linux.py", "amd_telemetry.py"} <= set(r["harness_sha256"])
         and r["stack_version"] != "unknown" and r["model_revision"] and r["validity"]["vram"]["samples_measured"] > 0
         and r["preflight"]["numa_balancing"] == "0"
         for r in valid)
print("run_json_fields", ok)
v = next(r for r in valid if r["stack"] == "vllm")
print("vllm_kv_bytes", v["server_cmd"][v["server_cmd"].index("--kv-cache-memory-bytes") + 1])
s = next(r for r in valid if r["stack"] == "sglang" and not r["knob"])
print("sglang_kv", s["server_cmd"][s["server_cmd"].index("--max-total-tokens") + 1])
k = next(r for r in valid if r["knob"])
print("knob", k["experiment"], k["knob"], "--disable-radix-cache" in k["server_cmd"], k["run_id"].endswith("-W4-E5-prefix-off-r1"))
o = [r for r in valid if "--rate" in r["sweep_args"]]
no = [json.loads(l)["point"] for l in open(raw / o[0]["run_id"] / "requests.jsonl") if json.loads(l)["phase"] == "measure"] if o else []
print("open_loop", len(o), o[0]["sweep_args"] if o else None, len(no), len(set(no)))
h = [r for r in valid if "--num-requests" in r["sweep_args"] and "--concurrency" in r["sweep_args"]]
n = [json.loads(l)["point"] for l in open(raw / h[0]["run_id"] / "requests.jsonl") if json.loads(l)["phase"] == "measure"] if h else []
print("high_c", len(h), h[0]["sweep_args"][:4] if h else None, n.count("c=4"), n.count("c=8"))
print("kv_logged", v["kv_logged"]["kv_cache_tokens"], s["kv_logged"]["max_total_num_tokens"], v["kv_hybrid"], v["state_slots"],
      v["kv_pool_bytes"])
EOF
cat "$T/order1-check.txt" | sed 's/^/       /'
line() { grep "^$1 " "$T/order1-check.txt" | cut -d' ' -f2-; }
check "5 VALID, 1 INVALID" is "$(line counts)" "5 1"
check "the INVALID run failed condition 5 only" is "$(line invalid_failed)" "[['5_no_errors']]"
check "the failed run was re-run at once and passed" is "$(line first_invalid_then_valid)" True
check "run.json: platform, pins sha256, image, harness hashes, versions, NUMA setting, VRAM samples" is "$(line run_json_fields)" True
check "vLLM KV bytes = 7936 x 57344" is "$(line vllm_kv_bytes)" 455081984
check "SGLang KV tokens = 7936" is "$(line sglang_kv)" 7936
check "E5 knob: recorded, flag passed, run id tagged" is "$(line knob)" "E5 prefix-off True True"
check "the open-loop line ran with --num-requests 30: 30 requests at its one rate (E3's /n<N> on the VM)" is \
  "$(line open_loop)" "1 ['--rate', '10', '--num-requests', '30', '--warmup', '8'] 30 1"
check "high-c line ran as its own cell: --num-requests 16 per point" is "$(line high_c)" \
  "1 ['--concurrency', '4,8', '--num-requests', '16'] 16 16"
check "run.json kv_logged: both servers' token counts, M2 not hybrid, pool = 7936 x 57344" is "$(line kv_logged)" \
  "7936 7936 False None 455081984"
check "telemetry.csv in points.py's layout" is "$(head -1 "$(ls "$RAW"/*/telemetry.csv | head -1)" | cut -d, -f1,5,8)" \
  "timestamp, temperature.gpu, clocks_event_reasons.active"
python3 -I "$HR/run_order.py" "$TD/order-test.txt" --warmup 8 > "$T/order2.out" 2>&1
check "resume: same order again, exit 0" is "$?" 0
check "resume: 5 lines already VALID, nothing started" is \
  "$(grep -c 'already VALID' "$T/order2.out") $(ls -d "$RAW"/*/ | wc -l)" "5 6"
check "order state file says ended" is "$(pyq "$STATE_DIR/order.json" 'd["status"]')" ended

sec "3b hybrid KV rule in runs: M3 (fake config) on both stacks, then SGLang with its radix cache off"
DATA_ROOT="$T/data-m3" python3 -I "$HR/run_order.py" "$TD/order-test-m3.txt" --warmup 4 > "$T/order-m3.out" 2>&1
check "M3 order exit 0" is "$?" 0
python3 -I - "$T/data-m3/raw-mi300x" > "$T/order-m3-check.txt" <<'EOF'
import json, pathlib, sys
runs = [json.loads(p.read_text()) for p in sorted(pathlib.Path(sys.argv[1]).glob("*/run.json"))]
print("counts", len(runs), sum(r["validity"]["valid"] for r in runs))
v = next(r for r in runs if r["stack"] == "vllm")
s = next(r for r in runs if r["stack"] == "sglang" and not r["knob"])
k = next(r for r in runs if r["knob"])
arg = lambda r, f: r["server_cmd"][r["server_cmd"].index(f) + 1] if f in r["server_cmd"] else None
print("vllm_cmd", arg(v, "--kv-cache-memory-bytes"), arg(v, "--max-total-tokens"), arg(v, "--max-mamba-cache-size"))
print("sglang_cmd", arg(s, "--max-total-tokens"), arg(s, "--max-mamba-cache-size"), arg(s, "--kv-cache-memory-bytes"))
print("vllm_run_json", v["kv_hybrid"], v["kv_tokens"], v["kv_pool_bytes"], v["state_slots"])
print("sglang_run_json", s["kv_hybrid"], s["kv_tokens"], s["kv_pool_bytes"], s["state_slots"])
print("vllm_logged", abs(v["kv_logged"]["pool_gib"] * 2 ** 30 - v["kv_pool_bytes"]) <= 0.01 * v["kv_pool_bytes"],
      v["kv_logged"]["mamba_cache_mode"])
print("sglang_logged", s["kv_logged"]["max_total_num_tokens"], s["kv_logged"]["max_mamba_cache_size"],
      s["kv_logged"]["max_running_requests"])
print("radix_off", k["knob"], "--disable-radix-cache" in k["server_cmd"], k["kv_logged"]["max_running_requests"])
EOF
cat "$T/order-m3-check.txt" | sed 's/^/       /'
lm3() { grep "^$1 " "$T/order-m3-check.txt" | cut -d' ' -f2-; }
check "3 M3 runs, all VALID" is "$(lm3 counts)" "3 3"
check "vLLM: --kv-cache-memory-bytes B only (no token or slot count)" is "$(lm3 vllm_cmd)" "82991126937 None None"
check "SGLang: --max-total-tokens N --max-mamba-cache-size S (no byte flag)" is "$(lm3 sglang_cmd)" "632064 269 None"
check "run.json, vLLM: hybrid, kv_tokens null, pool B, slots S" is "$(lm3 vllm_run_json)" "True None 82991126937 269"
check "run.json, SGLang: hybrid, kv_tokens N, pool B, slots S" is "$(lm3 sglang_run_json)" "True 632064 82991126937 269"
check "kv_logged, vLLM: logged pool within 1 % of B; mamba mode align (prefix caching on)" is "$(lm3 vllm_logged)" "True align"
check "kv_logged, SGLang: N, S and the running cap S // 3 (stand-in's test value)" is "$(lm3 sglang_logged)" "632064 269 89"
check "E5 prefix-off on M3: flag passed, running cap logged as S" is "$(lm3 radix_off)" "prefix-off True 269"
# more M3 runs for section 7's part 2 analysis: W3 for e1.py (slower tokens, so every request's window holds a 1 Hz
# telemetry sample), and SGLang at c = 128
DATA_ROOT="$T/data-m3" FAKE_TOKEN_DELAY=0.005 python3 -I "$HR/run_order.py" "$TD/order-test-m3-analysis.txt" --warmup 2 \
  > "$T/order-m3-analysis.out" 2>&1
check "M3 analysis order exit 0; 6 M3 runs now, all VALID" is "$? $(python3 -I -c 'import json,pathlib,sys
r = [json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob("*/run.json")]
print(len(r), sum(x["validity"]["valid"] for x in r))' "$T/data-m3/raw-mi300x")" "0 6 6"

sec "4 points.py on the VALID runs"
VALID_DIRS=$(python3 -I -c 'import json,pathlib,sys; print(" ".join(str(p.parent) for p in sorted(pathlib.Path(sys.argv[1]).glob("*/run.json")) if json.loads(p.read_text())["validity"]["valid"]))' "$RAW")
# shellcheck disable=SC2086
"$CLIENT_PY" -I "$BENCH/points.py" $VALID_DIRS > "$T/points.txt" 2>&1
check "points.py agrees with the client's summary on every point" is "$?" 0
check "points.py: telemetry samples in every point" bash -c "awk -F'\t' 'NR>1 && \$13==\"None\" {bad=1} END {exit bad}' '$T/points.txt'"

sec "5 thermal + PPT violations, second amd-smi layout"
TH="$DATA_ROOT/thermal/$(date -u +%Y%m%dT%H%M%SZ)-vllm-M2-W1-r1"
FAKE_SHAPE=2 FAKE_THERMAL=1 FAKE_PPT=1 bash "$HR/run-linux.sh" "$TH" vllm M2 W1 --concurrency 1 --warmup 4 > "$T/thermal.log" 2>&1
check "thermal run exit 0" is "$?" 0
python3 -I "$HR/validate_linux.py" "$TH" > "$T/thermal-validate.txt"
check "thermal run is still VALID (violations are reported, not decided on)" is "$?" 0
check "validator counted thermal and PPT samples" is \
  "$(pyq "$TH/run.json" '(d["validity"]["vram"]["samples_counted_throttle"] > 0, d["validity"]["vram"]["samples_power_limited"] > 0)')" "(True, True)"
"$CLIENT_PY" -I "$BENCH/points.py" "$TH" > "$T/thermal-points.txt" 2>&1
check "points.py throttle_share > 0 from the mapped bits" bash -c "awk -F'\t' 'NR==2 {exit !(\$12 > 0)}' '$T/thermal-points.txt'"

sec "6 refusals and INVALID runs"
NEG="$DATA_ROOT/neg"
PINS="$HR/pins.json" bash "$HR/run-linux.sh" "$NEG/tbd" vllm M2 W1 --concurrency 1 > "$T/neg-tbd.log" 2>&1
check "TBD pins -> exit 2" is "$?" 2
python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); d["rocm_version"]="6.9.9"; json.dump(d,open(sys.argv[2],"w"))' "$PINS" "$T/pins-badrocm.json"
PINS="$T/pins-badrocm.json" bash "$HR/run-linux.sh" "$NEG/rocm" vllm M2 W1 --concurrency 1 > "$T/neg-rocm.log" 2>&1
check "ROCm not the pinned one -> exit 3" is "$?" 3
echo 1 > "$NUMA_FILE"   # as after a reboot without step 3's sysctl.d file
bash "$HR/run-linux.sh" "$NEG/numa" vllm M2 W1 --concurrency 1 > "$T/neg-numa.log" 2>&1
check "NUMA balancing not the pinned 0 -> exit 3, said so, no run folder content" is \
  "$? $(grep -c 'ABORT: kernel.numa_balancing is 1, not the pinned 0' "$T/neg-numa.log") $(ls "$NEG/numa" 2>/dev/null | grep -c run.json)" "3 1 0"
echo 0 > "$NUMA_FILE"
FAKE_FOREIGN_PROC=1 bash "$HR/run-linux.sh" "$NEG/foreign" vllm M2 W1 --concurrency 1 > "$T/neg-foreign.log" 2>&1
check "foreign GPU process -> exit 3" is "$?" 3
"$DOCKER" run -d --name other fake/vllm:test sleep 300 > /dev/null
bash "$HR/run-linux.sh" "$NEG/container" vllm M2 W1 --concurrency 1 > "$T/neg-container.log" 2>&1
check "another container running -> exit 3" is "$?" 3
"$DOCKER" rm -f other > /dev/null
FAKE_IDLE_C=50 GATE_TIMEOUT=12 bash "$HR/run-linux.sh" "$NEG/gate" vllm M2 W1 --concurrency 1 > "$T/neg-gate.log" 2>&1
check "cooldown gate timeout -> exit 4" is "$?" 4
check "gate timeout leaves no run.json" test ! -e "$NEG/gate/run.json"
VR="$NEG/$(date -u +%Y%m%dT%H%M%SZ)-vllm-M2-W1-r1"
FAKE_VRAM_FREE_MIB=512 FAKE_PREEMPT=1 bash "$HR/run-linux.sh" "$VR" vllm M2 W1 --concurrency 1 --warmup 4 > "$T/neg-vram.log" 2>&1
check "VRAM run completes (client exit 0)" is "$?" 0
python3 -I "$HR/validate_linux.py" "$VR" > "$T/neg-vram-validate.txt"
check "VRAM within 1 GiB of total -> INVALID" is "$?" 1
check "... on condition 7 only" is "$(pyq "$VR/run.json" '[k for k, v in d["validity"]["conditions"].items() if not v]')" "['7_vram_headroom']"
check "preemption lines counted from server.log" is "$(pyq "$VR/run.json" 'd["validity"]["server_log"]["preempt"]["count"] > 0')" True

sec "6b native-client cross-check (crosscheck-mi300x.sh): the laptop's real vllm bench serve and sglang.benchmark.serving"
# The native clients are the laptop venvs' own (vLLM 0.34.0, SGLang 1.0.0), run by the fake docker's exec against the
# stand-in, with no GPU and no network. 20 ms per token, so the laptop's timing jitter stays well inside the 5 % rule:
# at 2 ms one run came out 20 % slow. Test values only; the stand-in counts a text prompt's characters as its tokens,
# so the native input-token totals mean nothing here (not gated, as in part 1).
XD="$T/data-xc"
DATA_ROOT="$XD" FAKE_TOKEN_DELAY=0.02 bash "$HR/crosscheck-mi300x.sh" > "$T/crosscheck.out" 2>&1
check "crosscheck-mi300x.sh: exit 0, PASS on both stacks" is \
  "$? $(grep -c '^PASS  cross-check' "$T/crosscheck.out") $(grep -c 'cross-check: PASS on vllm sglang' "$T/crosscheck.out")" "0 2 1"
for d in "$XD"/test-mi300x/*-crosscheck-*; do
  s=$(pyq "$d/run.json" 'd["stack"]')
  check "cross-check $s: crosscheck.json gated on throughput and TPOT, both within 5 %; run.json marks it" is \
    "$(pyq "$d/crosscheck.json" '(d["pass"], sorted(k for k, v in d["metrics"].items() if v["gated"]), all(abs(v["diff_vs_mean"]) <= 0.05 for v in d["metrics"].values() if v["gated"]))') $(pyq "$d/run.json" '(d["crosscheck"], d["sweep_args"], "crosscheck.py" in d["harness_sha256"])')" \
    "(True, ['output_tok_per_s', 'tpot_ms_p50'], True) (True, ['--concurrency', '8'], True)"
  check "cross-check $s: native 64 requests x 256 tokens; ours 64 before and after, every length exact" is \
    "$(pyq "$d/native.json" '(d["completed"], d["total_output_tokens"])') $(pyq "$d/summary.json" '(d["points"][0]["n"], d["points"][0]["n_exact_tokens"])') $(pyq "$d/after/summary.json" '(d["points"][0]["n"], d["points"][0]["n_exact_tokens"])')" \
    "(64, 16384) (64, 64) (64, 64)"
done
check "two cross-check runs, both in test-mi300x (never results)" is "$(ls -d "$XD"/test-mi300x/*-crosscheck-* | wc -l) $(ls "$XD" | tr '\n' ' ')" "2 test-mi300x "
check "no container left after the cross-check" is "$("$DOCKER" ps -q | wc -l)" 0
bash "$HR/crosscheck-mi300x.sh" tgi > /dev/null 2>&1
check "crosscheck-mi300x.sh refuses an unknown stack" is "$?" 2
DATA_ROOT="$T/data-xc-fail" FAKE_NATIVE_FAIL=1 bash "$HR/crosscheck-mi300x.sh" vllm > "$T/crosscheck-fail.out" 2>&1
check "a native client that can't run: exit 3, the stack reported as not checked (the pilot goes on), no crosscheck.json" is \
  "$? $(grep -c 'NOT CHECKED vllm: no native.json' "$T/crosscheck-fail.out") $(ls "$T"/data-xc-fail/test-mi300x/*/crosscheck.json 2>/dev/null | wc -l)" \
  "3 1 0"

sec "7 the part 2 analysis (PLATFORM=mi300x) on the test data"
export PLATFORM=mi300x STEP0_DIR="$S0"
RAW_DIR="$RAW" DERIVED_DIR="$T/derived" "$ANALYSIS_PY" "$WS/analysis/collect.py" > "$T/collect.txt" 2>&1
check "collect.py exit 0" is "$?" 0
cat "$T/collect.txt" | sed 's/^/       /'
check "runs.csv: 5 VALID, 1 INVALID" is \
  "$(python3 -I -c 'import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); print(sum(x["verdict"]=="VALID" for x in r), sum(x["verdict"]=="INVALID" for x in r))' "$T/derived/runs.csv")" "5 1"
check "points.csv: 9 points from VALID runs (c=1, c=2 x3 runs, rate=10, c=4, c=8)" is \
  "$(python3 -I -c 'import csv,sys; print(sum(x["valid"]=="True" for x in csv.DictReader(open(sys.argv[1]))))' "$T/derived/points.csv")" 9
D3="$T/derived-m3"
RAW_DIR="$T/data-m3/raw-mi300x" DERIVED_DIR="$D3" "$ANALYSIS_PY" "$WS/analysis/collect.py" > "$T/collect-m3.txt" 2>&1
check "collect.py on the M3 runs, exit 0" is "$?" 0
pc() { python3 -I -c 'import csv,sys
r = [x for x in csv.DictReader(open(sys.argv[1])) if x["valid"] == "True" and x["pattern"] == "c"]
r.sort(key=lambda x: (x["stack"], x["workload"], int(x["concurrency"]), x["knob"]))
print(" ".join(":".join([x["stack"], x["workload"], x["concurrency"], x["knob"] or "-", x["kv_limited"],
                         x["slot_limited"] or "none"]) for x in r))' "$D3/points.csv"; }
# by hand: SGLang's logged cap is 89 (S // 3, radix cache on) or 269 (prefix-off); N = 632,064 tokens is never reached;
# vLLM's pool B = 82,991,126,937 B holds about 400 W1 sequences (KV + state); vLLM logs no running cap (none)
check "points.csv flags per point: only SGLang at c = 128 is slot-limited" is "$(pc)" \
  "sglang:W1:1:-:False:False sglang:W1:1:prefix-off:False:False sglang:W1:2:-:False:False sglang:W1:128:-:False:True sglang:W3:1:-:False:False vllm:W1:1:-:False:none vllm:W1:2:-:False:none vllm:W3:1:-:False:none"
RAW_DIR="$T/data-m3/raw-mi300x" DERIVED_DIR="$D3" "$ANALYSIS_PY" "$WS/analysis/e1.py" > "$T/e1-m3.txt" 2>&1
check "e1.py on 2 of E1's 12 runs: exit 1 (incomplete), e1.md written" is "$? $(test -s "$D3/e1.md" && echo md)" "1 md"
check "e1.md: the MI300X title; M3's state per step 2 x 153,944,064 B = 0.308 GB; 720 B of weights read (by hand)" is \
  "$(grep -c '^# E1 on MI300X' "$D3/e1.md") $(grep -c '^| M3 | 0.000 GB | 65,536 B | 0.308 GB |' "$D3/e1.md")" "1 1"
check "e1.md: M2 has no run here, said so instead of a number" is \
  "$(grep -c 'no VALID W3 run or no model bytes yet\|M2 | vllm | no VALID run yet' "$D3/e1.md")" 3
check "e1.md: the bandwidth line names step 0's measurement" grep -q "^Bandwidth: .*harness/bandwidth.py" "$D3/e1.md"
check "e1, short cells (v1.4, 10.10): M3's one run a stack marked short with n, and not compared" is \
  "$(grep -c '^| M3 | [a-z]* (short, n = 1) |' "$D3/e1.md") $(grep -c '^- M3 .*: short (1 vLLM and 1 SGLang VALID runs): not compared' "$D3/e1.md")" \
  "2 2"
RAW_DIR="$T/data-m3/raw-mi300x" DERIVED_DIR="$D3" "$ANALYSIS_PY" "$WS/analysis/e2.py" > "$T/e2-m3.txt" 2>&1
check "e2.py on the M3 runs: exit 1 (incomplete), e2.md written" is "$? $(test -s "$D3/e2.md" && echo md)" "1 md"
check "e2.csv: M3 W1 SGLang c = 128 slot-limited; vLLM c = 128 no data" is "$(python3 -I -c 'import csv,sys
r = {(x["stack"], x["concurrency"]): x for x in csv.DictReader(open(sys.argv[1])) if (x["model"], x["workload"]) == ("M3", "W1")}
print(r[("sglang", "128")]["slot_limited"], r[("sglang", "128")]["n_runs"], r[("vllm", "128")]["n_runs"], r[("vllm", "1")]["slot_limited"] or "none")' "$D3/e2.csv")" \
  "True 1 0 none"
check "e2.md: the limits column in all 4 tables, and M3 W1's c = 128 row reads '– / slots'" is \
  "$(grep -c 'Limits (vLLM / SGLang)' "$D3/e2.md") $(grep -c '^| 128 | – / slots |' "$D3/e2.md")" "4 1"
check "e2, short cells (v1.4, 10.10): M3 W1 c = 1, 2 have 1 run a stack: not compared, n shown, tallied apart" is \
  "$(python3 -I -c 'import csv,sys
b = [(x["concurrency"], x["better"]) for x in csv.DictReader(open(sys.argv[1]))]
print(sorted({c for c, v in b if v == "short"}), sorted({v for _, v in b}))' "$D3/e2-compare.csv") $(grep -c '^| [12] |.*(n = 1).* short |' "$D3/e2.md") $(grep -c 'Short, not compared |$' "$D3/e2.md")" \
  "['1', '2'] ['no data', 'short'] 2 1"
# e3.py on section 3's open-loop run (M2 W1 vLLM, 30 requests at 10 req/s), against a two-line test order: first with
# that run's /n30, then with /n40, which the run doesn't match
printf '1 vllm M2 W1 rate:10/n30
1 vllm M2 W2 rate:5
' > "$T/order-e3-test.txt"
E3_ORDER="$T/order-e3-test.txt" RAW_DIR="$RAW" DERIVED_DIR="$T/derived-e3" "$ANALYSIS_PY" "$WS/analysis/e3.py" > "$T/e3.txt" 2>&1
check "e3.py, order with /n30: exit 1 (1 of its 2 runs), e3.md gives each cell's request count (30, and W2's 200)" is   "$? $(grep -c 'PROTOCOL v1.4: M2 W1 30, M2 W2 200)' "$T/derived-e3/e3.md")" "1 1"
printf '1 vllm M2 W1 rate:10/n40
1 vllm M2 W2 rate:5
' > "$T/order-e3-bad.txt"
E3_ORDER="$T/order-e3-bad.txt" RAW_DIR="$RAW" DERIVED_DIR="$T/derived-e3-bad" "$ANALYSIS_PY" "$WS/analysis/e3.py" > "$T/e3-bad.txt" 2>&1
check "e3.py stops on a run whose request count isn't its cell's in the order (30 against /n40)" is   "$? $(grep -c "30 requests per rate, but order-e3-bad.txt gives this cell 40; it isn't a run of this order" "$T/e3-bad.txt")" "1 1"
"$ANALYSIS_PY" "$TD/test_analysis_part2.py" "$WS/analysis" "$HR" > "$T/test-analysis-part2.txt" 2>&1
check "test_analysis_part2.py (limits, bandwidth, weights groups, the E3 order rule): all ok" is "$?" 0
tail -1 "$T/test-analysis-part2.txt" | sed 's/^/       /'
unset PLATFORM STEP0_DIR

sec "7b E0 in Docker (run-e0-mi300x.sh): --test, the full E0 on M2 and the fake M3, resume, refusals; e0.py on it"
# A models folder of its own, so sections 2-7 are unchanged: M2 through the link, and a fake M3 with the M3-shaped
# config and M2's tokenizer files (its chat template too), so e0_template.py and the stand-in can apply a template.
# The client and prompts are the repo's committed ones, as sync-to-vm.sh puts them on the VM. Test values throughout.
ME0="$T/models-e0"; mkdir -p "$ME0/Qwen3.8-27B-fake"
ln -s "$HOME/models/Qwen2.5-7B-Instruct-AWQ" "$ME0/Qwen2.5-7B-Instruct-AWQ"
cp "$MODELS/Qwen3.8-27B-fake/config.json" "$MODELS/Qwen3.8-27B-fake/REVISION" "$ME0/Qwen3.8-27B-fake/"
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt; do
  ln -s "$HOME/models/Qwen2.5-7B-Instruct-AWQ/$f" "$ME0/Qwen3.8-27B-fake/$f"
done
E0R="$HOME/serving-worklog/e0"
E0ENV=(MODELS="$ME0" E0_SRC="$E0R" SETTLE_S=1 FAKE_TOKEN_DELAY=0.001)
env "${E0ENV[@]}" bash "$HR/run-e0-mi300x.sh" --test > "$T/e0-test.log" 2>&1
check "E0 --test exit 0" is "$?" 0
E0T=("$DATA_ROOT"/test-mi300x/*-E0)
check "--test: M2 on vLLM then SGLang, 2 responses each, client exit 0, marked test" is \
  "$(for d in "${E0T[@]}"; do pyq "$d/run.json" '(d["stack"], d["model"], d["responses"], d["client_exit"], d["test"])'; done | tr '\n' ' ')" \
  "('vllm', 'M2', 2, 0, True) ('sglang', 'M2', 2, 0, True) "
check "template.json, M2: all 20 prompts, equal to part 1's committed template lengths (data/derived/e0.csv)" is \
  "$(python3 -I -c 'import csv, json, sys
t = json.load(open(sys.argv[1]))["tokens"]
p1 = {r["prompt_id"]: int(r["template_tokens"]) for r in csv.DictReader(open(sys.argv[2])) if r["model"] == "M2"}
print(len(t), t == p1)' "${E0T[0]}/template.json" "$HOME/serving-worklog/data/derived/e0.csv")" "20 True"
C0=$(sha256sum "$E0R/chat_client.py" | cut -d' ' -f1); P0=$(sha256sum "$E0R/prompts.json" | cut -d' ' -f1)
check "run.json: platform, E0, image by digest, template from the pinned vLLM image, the repo's client and prompts" is \
  "$(pyq "${E0T[1]}/run.json" '(d["platform"], d["experiment"], d["stack"], "@sha256:" in d["image"]["ref"], d["template"]["image"]["ref"] == d["pins"]["images"]["vllm"], d["e0_sha256"]["chat_client.py"], d["e0_sha256"]["prompts.json"])')" \
  "('mi300x', 'E0', 'sglang', True, True, '$C0', '$P0')"
check "run.json kv_logged: both servers' token counts (7936), as in the orders' runs" is \
  "$(pyq "${E0T[0]}/run.json" 'd["kv_logged"]["kv_cache_tokens"]') $(pyq "${E0T[1]}/run.json" 'd["kv_logged"]["max_total_num_tokens"]')" "7936 7936"
check "state file: E0 says ended, exit 0 (watchdog.sh reads it)" is \
  "$(pyq "$STATE_DIR/order.json" '(d["status"], d["exit"], d["order"][:2])')" "('ended', 0, 'E0')"
# the full E0, the stand-in scripted to differ on two prompts: a near tie at token 5 of e0-02, and SGLang taking a
# token at e0-03's first position that was nobody's alternative (investigate)
TXT() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["prompts"][int(sys.argv[2])]["text"][:30])' "$E0R/prompts.json" "$1"; }
env "${E0ENV[@]}" FAKE_E0_TIE="$(TXT 1)@@5" FAKE_E0_DIFF="$(TXT 2)@@0" bash "$HR/run-e0-mi300x.sh" > "$T/e0-full.log" 2>&1
check "E0 exit 0" is "$?" 0
E0D="$DATA_ROOT/e0-mi300x"
check "4 complete runs in part 1's order: M2 vLLM, M2 SGLang, M3 SGLang, M3 vLLM" is \
  "$(for d in "$E0D"/*-E0; do pyq "$d/run.json" '(d["stack"], d["model"], d["responses"], d["client_exit"])'; done | tr '\n' ' ')" \
  "('vllm', 'M2', 20, 0) ('sglang', 'M2', 20, 0) ('sglang', 'M3', 20, 0) ('vllm', 'M3', 20, 0) "
M3V=$(ls -d "$E0D"/*-vllm-M3-E0); M3S=$(ls -d "$E0D"/*-sglang-M3-E0)
check "template.err kept where e0_template.py warned (the fake M3's config), none for M2" is \
  "$(pyq "$M3V/run.json" 'd["template"]["stderr"]') $(pyq "${E0T[0]}/run.json" 'd["template"]["stderr"]')" "template.err None"
check "M3: the hybrid rule's flags, as in the orders (vLLM pool bytes; SGLang tokens and state slots)" is \
  "$(pyq "$M3V/run.json" '(d["kv_hybrid"], d["kv_pool_bytes"], "--kv-cache-memory-bytes" in d["server_cmd"])') $(pyq "$M3S/run.json" '(d["kv_tokens"], d["state_slots"], "--max-mamba-cache-size" in d["server_cmd"])')" \
  "(True, 82991126937, True) (632064, 269, True)"
env "${E0ENV[@]}" bash "$HR/run-e0-mi300x.sh" > "$T/e0-resume.log" 2>&1
check "resume: exit 0, 4 configurations skipped, no new folder" is \
  "$? $(grep -c 'skipping' "$T/e0-resume.log") $(ls -d "$E0D"/*-E0 | wc -l)" "0 4 4"
echo "{\"status\": \"running\", \"utc\": \"$(date -u +%FT%T+00:00)\", \"pid\": $$, \"order\": \"fake order\"}" > "$STATE_DIR/order.json"
env "${E0ENV[@]}" bash "$HR/run-e0-mi300x.sh" > "$T/e0-busy.log" 2>&1
check "refuses while an order is running (exit 3) and leaves the order's state file alone" is \
  "$? $(pyq "$STATE_DIR/order.json" 'd["order"]')" "3 fake order"
rm -f "$STATE_DIR/order.json"
"$DOCKER" run -d --name other fake/vllm:test sleep 300 > /dev/null
env "${E0ENV[@]}" SETTLE_TRIES=2 bash "$HR/run-e0-mi300x.sh" --test > "$T/e0-container.log" 2>&1
check "another container: 2 preflight checks, then exit 3, no run folder" is \
  "$? $(grep -c 'preflight (' "$T/e0-container.log") $(ls -d "$DATA_ROOT"/test-mi300x/*-E0 | wc -l)" "3 2 2"
"$DOCKER" rm -f other > /dev/null
PLATFORM=mi300x E0_DIR="$E0D" DERIVED_DIR="$T/derived-e0" "$ANALYSIS_PY" "$WS/analysis/e0.py" > "$T/e0-analysis.txt" 2>&1
check "e0.py (PLATFORM=mi300x; this venv has no transformers): exit 0" is "$?" 0
sed 's/^/       /' "$T/e0-analysis.txt"
E0MD="$T/derived-e0/e0.md"
check "e0.md: MI300X title; template lengths from the VM; 4 runs answer, apply the template, pick top-1 (20/20 each)" is \
  "$(grep -c '^# E0 on MI300X: sanity' "$E0MD") $(grep -c '^Template lengths: computed on the VM' "$E0MD") $(grep -c '| 20/20 | 20/20 | 20/20 |' "$E0MD") $(grep -c '^Answers and template: \*\*pass\*\*' "$E0MD")" "1 1 4 1"
check "e0.md: match 18/20 per model; e0-02 a near tie at token 5 (gaps 0.2), e0-03 investigate at token 0" is \
  "$(grep -c '^| M[23] | 18/20 | 1 | 1 |' "$E0MD") $(grep -c '^| M[23] | e0-02 | 5 | near tie | 0.2 | 0.2 |' "$E0MD") $(grep -c '^| M[23] | e0-03 | 0 | investigate | 1.5 | 1.5 |' "$E0MD")" "2 2 2"
# the failures e0.py must catch, on a copy: M2 vLLM's prompt count off by one at e0-04 (template not applied); "<think>"
# in an M3 SGLang reply (a thinking model) and in an M2 SGLang reply (not one: no effect); M3 vLLM's template.json
# off by one at e0-01 (the two stacks' runs disagree)
BAD="$T/e0-bad"; cp -r "$E0D" "$BAD"
python3 -I - "$BAD" <<'EOF'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
run = lambda s, m: next(p for p in sorted(root.iterdir()) if p.name.endswith(f"-{s}-{m}-E0"))
def edit(s, m, fn):
    d = run(s, m)
    recs = [json.loads(line) for line in open(d / "responses.jsonl")]
    fn(recs[3]["response"])
    (d / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
think = lambda r: r["choices"][0]["message"].update(content="<think>" + r["choices"][0]["message"]["content"])
edit("vllm", "M2", lambda r: r["usage"].update(prompt_tokens=r["usage"]["prompt_tokens"] + 1))
edit("sglang", "M3", think)
edit("sglang", "M2", think)
tp = run("vllm", "M3") / "template.json"
t = json.loads(tp.read_text()); t["tokens"]["e0-01"] += 1; tp.write_text(json.dumps(t))
EOF
PLATFORM=mi300x E0_DIR="$BAD" DERIVED_DIR="$T/derived-e0-bad" "$ANALYSIS_PY" "$WS/analysis/e0.py" > /dev/null 2>&1
BMD="$T/derived-e0-bad/e0.md"
check "e0.py catches them: template 19/20 on M2 vLLM, M3 SGLang, M3 vLLM; 20/20 on M2 SGLang; FAIL; disagreement named" is \
  "$(grep -o '^| M[23] | [a-z]* | 20/20 | [0-9]*/20 |' "$BMD" | tr '\n' ' ')$(grep -c '^Answers and template: \*\*FAIL\*\*' "$BMD") $(grep -c "disagree on the template length\*\* for: M3 e0-01$" "$BMD")" \
  "| M2 | vllm | 20/20 | 19/20 | | M2 | sglang | 20/20 | 20/20 | | M3 | vllm | 20/20 | 19/20 | | M3 | sglang | 20/20 | 19/20 | 1 1"
mkdir -p "$T/e0-m2only"; cp -r "$E0D"/*-M2-E0 "$T/e0-m2only/"
PLATFORM=mi300x E0_DIR="$T/e0-m2only" DERIVED_DIR="$T/derived-e0-m2" "$ANALYSIS_PY" "$WS/analysis/e0.py" > /dev/null 2>&1
check "M2 only (a budget cut): exit 1 (incomplete), M2 reported, M3 named as missing" is \
  "$? $(grep -c '^| M2 | 18/20 |' "$T/derived-e0-m2/e0.md") $(grep -c '^No E0 run yet for M3' "$T/derived-e0-m2/e0.md")" "1 1 1"

sec "7c chain-mi300x.sh, dry (CHAIN_DRY=1: the steps printed, not run), from recorded budget decisions"
# budget.json with both checkpoints already decided, so the chain's own budget_check.py calls print them and decide nothing
chain_dry() {  # <log dir> <high_c> <e5> <m3_e3> [env ...]: run the chain dry on a budget.json holding these decisions
  local L="$1"; mkdir -p "$L"
  printf '{"stages": {"after-e2": {"decisions": {"high_c": "%s"}, "at_utc": "test", "exit": 0},
  "before-e3": {"decisions": {"e5": "%s", "m3_e3": "%s"}, "at_utc": "test", "exit": 0}}}' "$2" "$3" "$4" > "$L/budget.json"
  shift 4
  env CHAIN_DRY=1 LOG_DIR="$L" "$@" bash "$HR/chain-mi300x.sh"
}
chain_dry "$T/chain-run" run run run CREDIT_H=38 > "$T/chain-run.out" 2>&1
check "chain, nothing cut: exit 0; E0, then e1e2, e2hc, E3's order (both models), e3, e5, each under the uptime limit 36 h" is \
  "$? $(grep -c 'run-e0-mi300x.sh$' "$T/chain-run.out") $(grep -o 'order-mi300x-[a-z0-9]*.txt --stop-after-uptime-h 36$' "$T/chain-run.out" | cut -d. -f1 | tr '\n' ' ')$(grep -c 'make_order_e3_mi300x.py [^ ]*order-mi300x-e3.txt *$' "$T/chain-run.out")" \
  "0 1 order-mi300x-e1e2 order-mi300x-e2hc order-mi300x-e3 order-mi300x-e5 1"
chain_dry "$T/chain-cut" cut cut cut CREDIT_H=38 HOURS_BEFORE_BOOT=5.5 > "$T/chain-cut.out" 2>&1
check "chain, every cut: e1e2 and e3 only, E3's order with --models M2, limit 38 - 2 - 5.5 = 30.5 h; each cut logged" is \
  "$? $(grep -o 'order-mi300x-[a-z0-9]*.txt --stop-after-uptime-h 30.5$' "$T/chain-cut.out" | cut -d. -f1 | tr '\n' ' ')$(grep -c 'order-mi300x-e3.txt --models M2$' "$T/chain-cut.out") $(grep -c 'cut by the budget check' "$T/chain-cut.out")" \
  "0 order-mi300x-e1e2 order-mi300x-e3 1 3"
chain_dry "$T/chain-mid" run cut run CREDIT_H=38 > "$T/chain-mid.out" 2>&1
check "chain, E5 cut only: e1e2, e2hc, e3; E3's order for both models" is \
  "$? $(grep -o 'order-mi300x-[a-z0-9]*.txt --stop-after-uptime-h 36$' "$T/chain-mid.out" | cut -d. -f1 | tr '\n' ' ')$(grep -c -- '--models' "$T/chain-mid.out")" \
  "0 order-mi300x-e1e2 order-mi300x-e2hc order-mi300x-e3 0"
env -u CREDIT_H CHAIN_DRY=1 LOG_DIR="$T/chain-run" bash "$HR/chain-mi300x.sh" > "$T/chain-nocredit.out" 2>&1
check "chain refuses to start without CREDIT_H" is "$? $(grep -c "set CREDIT_H to the credit's hours" "$T/chain-nocredit.out")" "2 1"
chain_dry "$T/chain-bad" run run run CREDIT_H=lots > "$T/chain-bad.out" 2>&1
check "chain refuses a CREDIT_H that isn't a number" is "$?" 2

sec "8 watchdog.sh (log mode)"
mkdir -p "$T/wd1" "$T/wd2"
echo "{\"status\": \"ended\", \"utc\": \"$(date -u +%FT%T+00:00)\"}" > "$T/wd1/order.json"
STATE_DIR="$T/wd1" LOG_DIR="$T/wd1" POLL_S=1 IDLE_AFTER_S=2 timeout 30 bash "$HR/watchdog.sh" > "$T/wd1.out" 2>&1
check "watchdog acts once the order has ended (log only)" grep -q "ACT (order ended" "$T/wd1.out"
STATE_DIR="$T/wd2" LOG_DIR="$T/wd2" POLL_S=1 IDLE_AFTER_S=2 timeout 30 bash "$HR/watchdog.sh" > "$T/wd2.out" 2>&1
check "watchdog acts on an idle GPU with no order and no container" grep -q "ACT (idle for" "$T/wd2.out"
check "watchdog wrote the credit meter" grep -q uptime_h "$T/wd2/credit-meter.log"
WATCHDOG_ACTION=bogus bash "$HR/watchdog.sh" > /dev/null 2>&1
check "watchdog refuses an unknown action" is "$?" 2

sec "9 nothing left running"
check "no fake container running" is "$("$DOCKER" ps -q | wc -l)" 0
python3 -I "$HR/amd_telemetry.py" snapshot > "$T/snap-end.json"
check "no stand-in server left on the fake GPU" is "$(pyq "$T/snap-end.json" 'd["processes"]')" "[]"
for port in 8000 30000; do check "port $port free again" bash -c "! curl -s -o /dev/null http://127.0.0.1:$port/"; done

echo
echo "RESULT: $PASS ok, ${#FAILS[@]} FAIL  (output in $T)"
for f in "${FAILS[@]}"; do echo "  FAIL: $f"; done
[ ${#FAILS[@]} -eq 0 ]
