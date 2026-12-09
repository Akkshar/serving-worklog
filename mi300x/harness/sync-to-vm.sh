#!/usr/bin/env bash
# #7 part 2 (MI300X), PROTOCOL v1.4: copy the harness to the VM. Run in WSL on the laptop.
# Everything comes from the repo (~/serving-worklog), and only if the repo's copy is committed and clean, so the files
# the VM runs are the pre-registered ones (run-linux.sh records their sha256 in every run.json; PROTOCOL v1.4, 10.13):
#   - bench/client.py, points.py and crosscheck.py (the last for crosscheck-mi300x.sh, part 1's, unchanged);
#   - analysis/common.py, e2.py and weights.py: bootstrap.sh runs weights.py (E1's weight bytes), and
#     make_order_e3_mi300x.py runs e2.py before it writes E3's order;
#   - e0/chat_client.py and e0/prompts.json (part 1's E0 files, unchanged), for run-e0-mi300x.sh;
#   - mi300x/harness/ (without test/);
#   - runs/order-mi300x-*.txt, the pre-registered orders (and the pilot's), into ~/mi300x/.
# Never overwritten on the VM once there (rsync --ignore-existing):
#   - pins.json, which pins.py fill completes at step 0 on the VM;
#   - the order files, so an order the VM is running, or E3's order written there, stays as it is.
# Usage: sync-to-vm.sh <ssh-host>
#   ssh-host is a name from your ~/.ssh/config (user, key and port live there; nothing secret passes through here).
# Not tested yet: there's no VM. The CPU test covers everything that runs on the VM, not this copy.
set -euo pipefail
HOST="${1:?usage: sync-to-vm.sh <ssh-host>}"
REPO="${REPO:-$HOME/serving-worklog}"
HR="$REPO/mi300x/harness"
AN=(common.py e2.py weights.py)
[ -z "$(git -C "$REPO" status --porcelain -- bench analysis e0 mi300x runs)" ] \
  || { echo "ABORT: $REPO has uncommitted changes in bench, analysis, e0, mi300x or runs"; exit 1; }
grep -q '^PLATFORM = ' "$REPO/analysis/common.py" \
  || { echo "ABORT: $REPO/analysis has no part 2 support yet (commit the v1.4 analysis first)"; exit 1; }
[ -f "$HR/run-linux.sh" ] || { echo "ABORT: $HR isn't in the repo yet (it is committed with v1.4)"; exit 1; }
ORDERS=("$REPO"/runs/order-mi300x-*.txt)
[ -f "${ORDERS[0]}" ] || { echo "ABORT: no runs/order-mi300x-*.txt in $REPO"; exit 1; }
ssh "$HOST" 'mkdir -p ~/serving-worklog/bench ~/serving-worklog/analysis ~/serving-worklog/e0 ~/mi300x/harness'
rsync -av "$REPO/bench/client.py" "$REPO/bench/points.py" "$REPO/bench/crosscheck.py" "$HOST:serving-worklog/bench/"
rsync -av "${AN[@]/#/$REPO/analysis/}" "$HOST:serving-worklog/analysis/"
rsync -av "$REPO/e0/chat_client.py" "$REPO/e0/prompts.json" "$HOST:serving-worklog/e0/"
rsync -av --exclude test/ --exclude __pycache__/ --exclude pins.json "$HR/" "$HOST:mi300x/harness/"
rsync -av --ignore-existing "$HR/pins.json" "$HOST:mi300x/harness/"
rsync -av --ignore-existing "${ORDERS[@]}" "$HOST:mi300x/"
echo "local sha256 (compare with run.json harness_sha256 after the first run; the VM's pins.json differs once filled):"
sha256sum "$REPO/bench/client.py" "$REPO/bench/points.py" "$REPO/bench/crosscheck.py" "${AN[@]/#/$REPO/analysis/}" "$REPO/e0/chat_client.py" \
  "$REPO/e0/prompts.json" "$HR"/*.sh "$HR"/*.py "$HR"/*.json "${ORDERS[@]}"
echo "repo HEAD: $(git -C "$REPO" rev-parse --short HEAD)"
