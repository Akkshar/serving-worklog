#!/usr/bin/env bash
# #7 part 2 (MI300X), PROTOCOL v1.4: the native-client cross-check, part of the pilot (PROTOCOL 10.11; part 1's
#   PROTOCOL section 4, ported; the user's decision, 2026-12-08). Per stack, one run through run-linux.sh with
#   CROSSCHECK=1: M2 x W1 at c = 8 on one server, ours (after warm-up) -> the stack's native client inside the server's
#   container -> ours again, 64 requests each. Then part 1's bench/crosscheck.py on the run folder, unchanged: the
#   native output throughput and median TPOT must each be within 5 % of the mean of our two runs (TTFT shown, not
#   gated).
# The runs go to data/test-mi300x (never results); crosscheck.json sits in each run folder.
# It checks our client and doesn't gate the data (the user's decision, 2026-12-08): a FAIL (our client and the image's
# own disagree by more than 5 %), or a native client that can't run in the pinned image, is reported and the pilot goes
# on. The write-up reports it.
# The native clients' flags are part 1's, read from vLLM 0.34.0's and SGLang 1.0.0's help text and source. The pinned
# versions' source (vLLM 0.32.0, SGLang 994642f) has the same flags (checked 2026-12-08, when the digests were looked
# up). A change now would need a new PROTOCOL version; step0/images.json records the versions the VM ran.
# Usage: crosscheck-mi300x.sh [vllm] [sglang]   (default: both, vLLM first)
# Env: DATA_ROOT (~/serving-worklog/data), BENCH (~/serving-worklog/bench, where crosscheck.py is), and run-linux.sh's
# Exit: 0 every stack PASS; 1 a FAIL on a stack; 3 no FAIL, but a stack not checked (its run didn't finish, or its
#       native client gave no result: native.log says why).
set -u
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${DATA_ROOT:-$HOME/serving-worklog/data}"; BENCH="${BENCH:-$HOME/serving-worklog/bench}"
export BENCH
STACKS=("$@"); [ ${#STACKS[@]} -gt 0 ] || STACKS=(vllm sglang)
log() { echo "== $(date -u +%H:%M:%S) $*"; }
for s in "${STACKS[@]}"; do
  case "$s" in vllm|sglang) ;; *) echo "usage: crosscheck-mi300x.sh [vllm] [sglang]"; exit 2 ;; esac
done
PASSED=(); FAILED=(); UNCHECKED=()
for s in "${STACKS[@]}"; do
  d="$DATA/test-mi300x/$(date -u +%Y%m%dT%H%M%SZ)-crosscheck-$s-M2-W1"
  log "cross-check $s -> $d"
  if ! CROSSCHECK=1 NOTE="native-client cross-check (pilot)" bash "$H/run-linux.sh" "$d" "$s" M2 W1 --concurrency 8; then
    log "NOT CHECKED $s: the run didn't finish (exit above; see $d)"; UNCHECKED+=("$s"); continue
  fi
  if [ ! -s "$d/native.json" ] || [ ! -f "$d/after/summary.json" ]; then
    log "NOT CHECKED $s: no native.json or no after/summary.json (see $d/native.log, $d/after.log)"
    UNCHECKED+=("$s"); continue
  fi
  if python3 -I "$BENCH/crosscheck.py" "$d"; then PASSED+=("$s"); else FAILED+=("$s"); fi
done
log "cross-check: PASS on ${PASSED[*]:-none}; FAIL on ${FAILED[*]:-none}; not checked: ${UNCHECKED[*]:-none}"
[ ${#FAILED[@]} -eq 0 ] || exit 1
[ ${#UNCHECKED[@]} -eq 0 ] || exit 3
exit 0
