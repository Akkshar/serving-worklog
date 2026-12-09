#!/usr/bin/env bash
# #7 part 2 (MI300X), PROTOCOL v1.4: the VM's first hour, as one script (mi300x/PLAN.md, "What can be done now",
# item 3). It measures and records, and changes one system setting: NUMA balancing, to the pinned value. Everything
# lands in $MI300X_HOME/step0/:
#   env.txt                 kernel, OS, CPU, memory, disk, Docker, ROCm, amdgpu module, kernel command line
#   amd-version.json, amd-static.json, amd-metric.json, amd-process.json   amd-smi as it prints them
#   (check)                 amd_telemetry.py check on amd-metric.json: STOPS here if a required field doesn't resolve
#   numa.txt                NUMA nodes, kernel.numa_balancing before and after it is set to the pin
#   images.json             per stack: the ref given, the digest it resolved to (pinned_ref), image id, the stack's,
#                           torch's and HIP's versions inside it
#   client-venv-freeze.txt  the client venv (client.py's three dependencies, pinned to the laptop's versions)
#   models.json             per model id: repo, the commit it resolved to, local dir; each model dir gets REVISION and
#                           SHA256SUMS
#   model-bytes.json        analysis/weights.py on every model in models.json: the weight bytes a decode step reads
#                           (E1's roofline; M3's vision tower and MTP head left out), from the safetensors headers
#   idle/                   amd-smi at 1 Hz for $IDLE_S s with nothing on the GPU
#   step0.json              ROCm, driver, the gate sensor's idle temperature, free and total VRAM
#   bandwidth.json          bandwidth.py in the vLLM image (the E1 ceiling)
#   kv-probe.json           (KV_PROBE=1) per model: each stack's own KV capacity lines at its default memory setting,
#                           the bytes per token and per sequence from config.json, and the rule's result (kv_rule.py):
#                           full attention, part 1's 90 % of the smaller token count, a multiple of 64; hybrid (M3),
#                           90 % of the smaller pool in bytes, SGLang's tokens and state slots in its own default split
#                           (mi300x/hybrid-kv-rule.md)
#   pins-suggest.json       pins.py suggest: the values above as a fragment
# Then `python3 pins.py fill ~/mi300x/step0` fills the pins step 0 measures, by rule (PROTOCOL v1.4, 10.13).
# Env:
#   IMAGES       "vllm=<ref> sglang=<ref>"   the images to pull. Default: the digests in the pins (pre-registered);
#                                            pins.py fill refuses any other
#   MODELS_SPEC  "M2=<org/name>@<rev> M3=<org/name>@<rev>"   models to download; dir = <name>. Default: the pins'
#                repos and revisions (pins.py models-spec); pins.py fill refuses any other
#   M2_FALLBACK=1  M2's BF16 fallback instead of AWQ: only if a stack couldn't start on AWQ in the KV probe (the rule
#                in pins.json); run bootstrap again with it, and the write-up says so
#   MI300X_HOME (~/mi300x), MODELS (~/models), IDLE_S (120), BW_GIB (2,8), BW_DEVICE (cuda), KV_PROBE (0)
#   WEIGHTS_PY (~/serving-worklog/analysis/weights.py, put there by sync-to-vm.sh)
#   NUMA_FILE    (/proc/sys/kernel/numa_balancing) the setting's file; the CPU test points it at a fake one
#   SKIP_PULL, SKIP_VENV, SKIP_MODELS, SKIP_BW =1 to skip a step (the CPU test uses them)
#   HF_TOKEN     only if a model is gated: set it in your own shell; this script never prints it
#   AMDSMI, DOCKER, PINS as run-linux.sh
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PINS="${PINS:-$H/pins.json}" AMDSMI="${AMDSMI:-amd-smi}"
DOCKER="${DOCKER:-docker}"; OUT="${MI300X_HOME:-$HOME/mi300x}"; S0="$OUT/step0"; MODELS="${MODELS:-$HOME/models}"
IMAGES="${IMAGES:-}"; MODELS_SPEC="${MODELS_SPEC:-}"; IDLE_S="${IDLE_S:-120}"; GPU="${AMDSMI_GPU:-0}"
NUMA_FILE="${NUMA_FILE:-/proc/sys/kernel/numa_balancing}"
TEL=(python3 -I "$H/amd_telemetry.py")
pin() { python3 -I "$H/pins.py" get "$1"; }
log() { echo "== $(date -u +%H:%M:%S) $*"; }
# shellcheck source=servers-mi300x.sh
source "$H/servers-mi300x.sh"   # CONTAINER_FLAGS
SENSOR=$(pin gate_sensor); CTX=$(pin context_length)
[ -n "$IMAGES" ] || IMAGES="vllm=$(pin images.vllm) sglang=$(pin images.sglang)"
case "$IMAGES" in *=TBD*) log "STOP: the image digests in $PINS are TBD (they are pinned at pre-registration)"; exit 1 ;; esac
if [ -z "$MODELS_SPEC" ] && [ "${SKIP_MODELS:-0}" != 1 ]; then
  MODELS_SPEC=$(python3 -I "$H/pins.py" models-spec ${M2_FALLBACK:+--m2-fallback}) || { log "STOP: the pins have no model revisions to download (above)"; exit 1; }
fi
mkdir -p "$S0" "$OUT/logs" "$OUT/state" "$MODELS"
declare -A IMG=()
for kv in $IMAGES; do IMG[${kv%%=*}]="${kv#*=}"; done
PROBE_CONTAINERS=()
trap 'for c in "${PROBE_CONTAINERS[@]}"; do $DOCKER rm -f "$c" >/dev/null 2>&1; done' EXIT
FAILED=()

# ---- 1. environment ----------------------------------------------------------------------------------------------
log "1/9 environment -> $S0/env.txt"
{
  echo "## date"; date -u
  echo "## uname"; uname -a
  echo "## os-release"; cat /etc/os-release
  echo "## cpu"; lscpu 2>/dev/null | head -25
  echo "## memory"; free -m
  echo "## disk"; df -h "$HOME" "$MODELS"
  echo "## kernel cmdline"; cat /proc/cmdline
  echo "## amdgpu module"; modinfo -F version amdgpu 2>/dev/null || echo "(modinfo amdgpu: not available)"
  echo "## rocm"; cat /opt/rocm/.info/version 2>/dev/null || echo "(no /opt/rocm/.info/version)"
  echo "## docker"; $DOCKER version 2>&1
} > "$S0/env.txt" 2>&1
for sub in version static metric process; do
  if [ "$sub" = version ]; then $AMDSMI version --json > "$S0/amd-$sub.json" 2> "$S0/amd-$sub.err"
  else $AMDSMI "$sub" -g "$GPU" --json > "$S0/amd-$sub.json" 2> "$S0/amd-$sub.err"; fi \
    || { log "amd-smi $sub failed: $(head -c 300 "$S0/amd-$sub.err")"; FAILED+=("amd-smi $sub"); }
done

# ---- 2. does amd_telemetry.py read this amd-smi? ------------------------------------------------------------------
log "2/9 amd-smi field check (gate sensor: $SENSOR)"
if ! "${TEL[@]}" check "$S0/amd-metric.json" --sensor "$SENSOR"; then
  log "STOP: fix FIELDS in amd_telemetry.py for this amd-smi (its output is in $S0/amd-metric.json), then re-run"
  exit 1
fi

# ---- 3. NUMA balancing: set to the pinned value, and kept across a reboot ------------------------------------------
# AMD's MI300X system-optimization guide: applications in general benefit from kernel.numa_balancing=0. The pin is
# fixed at pre-registration; run-linux.sh refuses a run if the VM's value differs. A kernel without the setting
# (no NUMA_FILE) records n/a, and there is nothing to set.
log "3/9 NUMA balancing"
WANT_NUMA=$(pin numa_balancing)
as_root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo "$@"; fi; }
{ echo "nodes: $(find /sys/devices/system/node -maxdepth 1 -name 'node[0-9]*' 2>/dev/null | wc -l)"
  echo "before: $(cat "$NUMA_FILE" 2>/dev/null || echo n/a)"
  if [ -f "$NUMA_FILE" ] && [ "$(cat "$NUMA_FILE")" != "$WANT_NUMA" ]; then
    if [ -w "$NUMA_FILE" ]; then echo "$WANT_NUMA" > "$NUMA_FILE"; else as_root sh -c "echo $WANT_NUMA > $NUMA_FILE"; fi
  fi
  if [ "$NUMA_FILE" = /proc/sys/kernel/numa_balancing ] && [ -f "$NUMA_FILE" ]; then   # the real VM: survive a reboot
    echo "kernel.numa_balancing = $WANT_NUMA" | as_root tee /etc/sysctl.d/90-mi300x-numa.conf
  fi
  echo "after: $(cat "$NUMA_FILE" 2>/dev/null || echo n/a)"; } > "$S0/numa.txt" 2>&1
cat "$S0/numa.txt"
[ ! -f "$NUMA_FILE" ] || [ "$(cat "$NUMA_FILE")" = "$WANT_NUMA" ] || FAILED+=("kernel.numa_balancing is not $WANT_NUMA")

# ---- 4. images ---------------------------------------------------------------------------------------------------
log "4/9 images: ${IMAGES:-none given}"
echo '{}' > "$S0/images.json"
for s in "${!IMG[@]}"; do
  ref="${IMG[$s]}"
  if [ "${SKIP_PULL:-0}" != 1 ]; then $DOCKER pull "$ref" || { FAILED+=("pull $s"); continue; }; fi
  digest=$($DOCKER image inspect -f '{{index .RepoDigests 0}}' "$ref" 2>/dev/null) || { FAILED+=("inspect $s"); continue; }
  iid=$($DOCKER image inspect -f '{{.Id}}' "$ref")
  vers=$($DOCKER run --rm --entrypoint python3 "$ref" -c "
import importlib.metadata as m, torch
print(m.version('$s'), torch.__version__, getattr(torch.version, 'hip', None))" 2>/dev/null | tail -1)
  read -r sv tv hv <<< "${vers:-unknown unknown unknown}"
  python3 -I - "$S0/images.json" "$s" "$ref" "$digest" "$iid" "$sv" "$tv" "$hv" <<'EOF'
import json, sys
p, s, ref, digest, iid, sv, tv, hv = sys.argv[1:]
d = json.load(open(p))
d[s] = {"ref": ref, "pinned_ref": digest, "id": iid, "stack_version": sv, "torch_version": tv, "hip_version": hv}
json.dump(d, open(p, "w"), indent=1)
EOF
  log "  $s: $digest ($s $sv, torch $tv, HIP $hv)"
done

# ---- 5. client venv ------------------------------------------------------------------------------------------------
log "5/9 client venv"
if [ "${SKIP_VENV:-0}" != 1 ]; then
  python3 -m venv "$OUT/client-venv" && "$OUT/client-venv/bin/pip" install -q aiohttp==3.14.5 numpy==2.3.5 tokenizers==0.23.3 \
    && "$OUT/client-venv/bin/pip" freeze > "$S0/client-venv-freeze.txt" || FAILED+=("client venv")
fi

# ---- 6. models ---------------------------------------------------------------------------------------------------
log "6/9 models: ${MODELS_SPEC:-none given}"
[ -f "$S0/models.json" ] || echo '{}' > "$S0/models.json"
if [ "${SKIP_MODELS:-0}" != 1 ] && [ -n "$MODELS_SPEC" ]; then
  [ -x "$OUT/hf-venv/bin/python" ] || { python3 -m venv "$OUT/hf-venv" && "$OUT/hf-venv/bin/pip" install -q huggingface_hub; }
  for spec in $MODELS_SPEC; do
    mid="${spec%%=*}"; rest="${spec#*=}"; repo="${rest%@*}"; rev="${rest##*@}"; dir="${repo##*/}"
    [ "$rest" != "$repo" ] || { log "  $mid: give a revision ($spec)"; FAILED+=("model $mid"); continue; }
    log "  $mid: $repo @ $rev -> $MODELS/$dir"
    "$OUT/hf-venv/bin/python" -I - "$repo" "$rev" "$MODELS/$dir" "$S0/models.json" "$mid" <<'EOF' || { FAILED+=("model $mid"); continue; }
import json, sys
from huggingface_hub import HfApi, snapshot_download
repo, rev, local, out, mid = sys.argv[1:]
sha = HfApi().model_info(repo, revision=rev).sha   # a branch or tag resolves to the commit it points at now
snapshot_download(repo_id=repo, revision=sha, local_dir=local)
open(f"{local}/REVISION", "w").write(f"{repo} {sha}\n")
d = json.load(open(out)); d[mid] = {"repo": repo, "revision": sha, "dir": local.rstrip("/").rsplit("/", 1)[-1]}
json.dump(d, open(out, "w"), indent=1)
EOF
    (cd "$MODELS/$dir" && find . -type f ! -name SHA256SUMS ! -path './.cache/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
    log "  $mid: $(wc -l < "$MODELS/$dir/SHA256SUMS") files hashed"
  done
fi
# weight bytes per decode step, for E1 (headers only; the standard library, so the system python3)
WEIGHTS_PY="${WEIGHTS_PY:-$HOME/serving-worklog/analysis/weights.py}"
mapfile -t WARGS < <(python3 -I -c 'import json, sys
for m, v in json.load(open(sys.argv[1])).items(): print(m + "=" + sys.argv[2] + "/" + v["dir"])' "$S0/models.json" "$MODELS")
if [ ${#WARGS[@]} -gt 0 ]; then
  python3 -I "$WEIGHTS_PY" "$S0/model-bytes.json" "${WARGS[@]}" || FAILED+=("model bytes (weights.py)")
fi

# ---- 7. idle temperature and free VRAM (nothing on the GPU) --------------------------------------------------------
log "7/9 idle: ${IDLE_S} s of amd-smi at 1 Hz with nothing on the GPU"
SNAP=$("${TEL[@]}" snapshot)
if [ -n "$($DOCKER ps -q)" ] || [ "$(python3 -c 'import json,sys; p=json.load(sys.stdin)["processes"]; print("ok" if p == [] else "busy")' <<< "$SNAP")" != ok ]; then
  log "STOP: the GPU or Docker isn't idle; idle temperature and free VRAM need nothing running"; exit 1
fi
rm -rf "$S0/idle"; "${TEL[@]}" log "$S0/idle" --sensor "$SENSOR" > /dev/null 2>&1 & TP=$!
sleep "$IDLE_S"; kill $TP; wait $TP 2>/dev/null
"${TEL[@]}" snapshot > "$S0/idle-end-snapshot.json"
python3 -I - "$S0" "$SENSOR" "$H" <<'EOF' || { log "STOP: no idle reading"; exit 1; }
import json, pathlib, statistics, sys
s0, sensor, h = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, h)
import amd_telemetry as at
samples = at.read_samples(s0 / "idle" / "telemetry-amd.jsonl")
vals = [(t, r[f"temp_{sensor}"]) for t, r in samples if r[f"temp_{sensor}"] is not None]
t_end = vals[-1][0]
last = [v for t, v in vals if t > t_end - 60]   # the last 60 s, after the first part of the window settles
snap = json.loads((s0 / "idle-end-snapshot.json").read_text())
out = {"rocm_version": snap["rocm_version"], "driver_version": snap["driver_version"], "gate_sensor": sensor,
       "idle_c": round(statistics.mean(last), 1), "idle_window_s": 60, "idle_samples": len(last),
       "idle_min_c": min(last), "idle_max_c": max(last), "temps_c_end": snap["temps_c"],
       "free_mib": snap["free_mib"], "total_mib": snap["total_mib"], "used_mib": snap["used_mib"]}
(s0 / "step0.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
EOF

# ---- 8. bandwidth (the E1 ceiling), in the vLLM image -------------------------------------------------------------
log "8/9 bandwidth (${BW_GIB:-2,8} GiB copies)"
if [ "${SKIP_BW:-0}" != 1 ]; then
  if [ -n "${IMG[vllm]:-}" ]; then
    $DOCKER run --rm "${CONTAINER_FLAGS[@]}" -v "$H:/h:ro" -v "$S0:/out" --entrypoint python3 "${IMG[vllm]}" \
      -I /h/bandwidth.py --gib "${BW_GIB:-2,8}" --device "${BW_DEVICE:-cuda}" --out /out/bandwidth.json || FAILED+=("bandwidth")
  else FAILED+=("bandwidth: no vllm image"); fi
fi

# ---- 9. KV probe: each stack's own KV capacity at its default memory setting --------------------------------------
log "9/9 KV probe: ${KV_PROBE:-0}"
if [ "${KV_PROBE:-0}" = 1 ]; then
  echo '{}' > "$S0/kv-probe.json"
  for mid in $(python3 -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))))' "$S0/models.json"); do
    dir=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["dir"])' "$S0/models.json" "$mid")
    for s in vllm sglang; do
      [ -n "${IMG[$s]:-}" ] || continue
      case $s in
        vllm)   port=8000; cmd=(vllm serve "/models/$dir" --served-model-name m --host 127.0.0.1 --port "$port"
                               --max-model-len "$CTX" --seed 0) ;;
        sglang) port=30000; cmd=(python3 -m sglang.launch_server --model-path "/models/$dir" --served-model-name m
                                 --host 127.0.0.1 --port "$port" --context-length "$CTX" --random-seed 0) ;;
      esac
      c="kvprobe-$s-$mid-$$"; PROBE_CONTAINERS+=("$c")
      $DOCKER run -d --name "$c" "${CONTAINER_FLAGS[@]}" -v "$MODELS:/models:ro" "${IMG[$s]}" "${cmd[@]}" > /dev/null
      t0=$SECONDS; ok=0
      while [ $((SECONDS - t0)) -lt "$(pin ready_timeout_s)" ]; do
        curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null 2>&1 && { ok=1; break; }
        [ "$($DOCKER inspect -f '{{.State.Running}}' "$c" 2>/dev/null)" = true ] || break
        sleep 2
      done
      $DOCKER logs "$c" > "$S0/kv-probe-$s-$mid.log" 2>&1
      $DOCKER rm -f "$c" > /dev/null 2>&1
      [ $ok = 1 ] || { log "  $s $mid: server never ready (log in $S0/kv-probe-$s-$mid.log)"; FAILED+=("kv probe $s $mid"); }
      # parse the log; once both stacks are in, apply the model's rule (part 1's for full attention, the hybrid rule
      # for a model with linear-attention layers: mi300x/hybrid-kv-rule.md). Exit 1 = a line or check failed.
      python3 -I "$H/kv_rule.py" probe "$S0" "$mid" "$s" "$((SECONDS - t0))" "$MODELS/$dir" \
        || FAILED+=("kv rule $mid (see result.error in $S0/kv-probe.json)")
    done
  done
fi

python3 -I "$H/pins.py" suggest "$S0" > "$S0/pins-suggest.json" && { log "pins suggested by step 0:"; cat "$S0/pins-suggest.json"; }
grep -q differs_from_pins "$S0/pins-suggest.json" 2>/dev/null \
  && FAILED+=("a model's config.json gives other KV sizes than pins.json (differs_from_pins in pins-suggest.json)")
if [ ${#FAILED[@]} -gt 0 ]; then log "DONE WITH FAILURES: ${FAILED[*]}"; exit 1; fi
log "DONE. Next: python3 $H/pins.py fill $S0 (the step-0 pins, by rule; it writes nothing if a check fails)"
