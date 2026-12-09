#!/usr/bin/env bash
# #7 part 2 (MI300X), PROTOCOL v1.4: copy the VM's data back to the laptop, then check every file's sha256 against
# the VM's own. Run in WSL on the laptop after each experiment (PLAN: a destroyed VM loses its disk). Additive: nothing
# on the laptop is deleted or overwritten by an older copy (rsync --update); nothing on the VM is changed.
#   VM ~/serving-worklog/data/raw-mi300x/  -> $DEST/raw-mi300x/
#   VM ~/serving-worklog/data/test-mi300x/ -> $DEST/test-mi300x/   (pilot runs, and run-e0-mi300x.sh --test)
#   VM ~/serving-worklog/data/e0-mi300x/   -> $DEST/e0-mi300x/     (E0, run-e0-mi300x.sh)
#   VM ~/mi300x/step0/                     -> $DEST/mi300x-step0/  (with pins-filled.json, the pins step 0 filled)
#   VM ~/mi300x/logs/                      -> $DEST/mi300x-logs/
#   VM ~/mi300x/order-mi300x-*.txt         -> $RUNS/ (the repo's runs/), new files only (rsync --ignore-existing):
#     E3's order, written on the VM from E2 (make_order_e3_mi300x.py), arrives here to be committed with the data;
#     the orders written before the VM are already in runs/, and the sha256 check says whether the VM ran exactly them.
# Usage: pull-from-vm.sh <ssh-host>     Env: DEST (~/serving-worklog/data), RUNS (~/serving-worklog/runs)
# Not tested yet: there's no VM.
set -euo pipefail
HOST="${1:?usage: pull-from-vm.sh <ssh-host>}"
DEST="${DEST:-$HOME/serving-worklog/data}"; RUNS="${RUNS:-$HOME/serving-worklog/runs}"
mkdir -p "$DEST"
pull() {  # <remote dir> <local dir>
  ssh "$HOST" "test -d $1" || { echo "(no $1 on the VM)"; return 0; }
  mkdir -p "$2"
  rsync -av --update "$HOST:$1/" "$2/"
  ssh "$HOST" "cd $1 && find . -type f -print0 | sort -z | xargs -0 -r sha256sum" > "$2.remote-sha256"
  (cd "$2" && sha256sum --quiet -c "$2.remote-sha256") \
    && echo "OK: $(wc -l < "$2.remote-sha256") files in $2 match the VM" \
    || { echo "MISMATCH in $2 (a file still being written on the VM, or a bad copy): pull again"; return 1; }
  rm -f "$2.remote-sha256"
}
pull serving-worklog/data/raw-mi300x "$DEST/raw-mi300x"
pull serving-worklog/data/test-mi300x "$DEST/test-mi300x"
pull serving-worklog/data/e0-mi300x "$DEST/e0-mi300x"
pull mi300x/step0 "$DEST/mi300x-step0"
pull mi300x/logs "$DEST/mi300x-logs"
if ssh "$HOST" 'ls mi300x/order-mi300x-*.txt' > /dev/null 2>&1; then
  mkdir -p "$RUNS"; SUMS=$(mktemp)
  rsync -av --ignore-existing --include='order-mi300x-*.txt' --exclude='*' "$HOST:mi300x/" "$RUNS/"
  ssh "$HOST" 'cd mi300x && sha256sum order-mi300x-*.txt' > "$SUMS"
  (cd "$RUNS" && sha256sum --quiet -c "$SUMS") \
    && echo "OK: $(wc -l < "$SUMS") run orders in $RUNS match the VM's" \
    || { echo "MISMATCH: an order the VM ran differs from the one in $RUNS (see above); nothing was overwritten"; rm -f "$SUMS"; exit 1; }
  rm -f "$SUMS"
fi
