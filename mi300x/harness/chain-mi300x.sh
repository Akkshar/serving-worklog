#!/usr/bin/env bash
# #7 part 2 (MI300X), PROTOCOL v1.4: the unattended chain, started after the pilot (PROTOCOL 10.8 and 10.11).
#   E0, then the orders one after another, never two at once, with the budget checks (budget_check.py) deciding the
#   pre-registered cuts at their two checkpoints, and run_order.py's uptime limit H = CREDIT_H - 2 h (- hours used
#   before a reboot):
#     1. run-e0-mi300x.sh
#     2. order-mi300x-e1e2.txt                                   (never cut)
#     3. budget_check.py after-e2  -> high_c run or cut
#     4. order-mi300x-e2hc.txt, if high_c = run
#     5. budget_check.py before-e3 -> e5, m3_e3 run or cut
#     6. make_order_e3_mi300x.py order-mi300x-e3.txt (--models M2 if m3_e3 = cut)
#     7. order-mi300x-e3.txt
#     8. order-mi300x-e5.txt, if e5 = run
#   Any step that fails stops the chain (E0 incomplete, a refusal, the uptime limit, a budget or order script's stop).
#   Every step resumes on its own, and budget.json's decisions stand once written, so after an interruption the same
#   command continues where it stopped.
# Usage: CREDIT_H=<the credit's hours at the portal's rate> [HOURS_BEFORE_BOOT=<hours used before a reboot>] \
#          nohup bash chain-mi300x.sh > ~/mi300x/logs/chain.log 2>&1 &
#        Beside it: nohup bash watchdog.sh &
# Env: MI300X_HOME (~/mi300x: the order files), CLIENT_PY (~/mi300x/client-venv/bin/python, for the two scripts that
#      run analysis/e2.py), CHAIN_DRY=1 (print the run and order steps instead of running them; the budget decisions are
#      still read from budget.json; the CPU test uses it)
set -u
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="${MI300X_HOME:-$HOME/mi300x}"; PY="${CLIENT_PY:-$D/client-venv/bin/python}"
[ -n "${CREDIT_H:-}" ] || { echo "set CREDIT_H to the credit's hours at the portal's rate"; exit 2; }
X="${HOURS_BEFORE_BOOT:-0}"
LIMIT=$(python3 -c "import sys; print(f'{float(sys.argv[1]) - 2 - float(sys.argv[2]):.4g}')" "$CREDIT_H" "$X" 2>/dev/null) \
  || { echo "CREDIT_H and HOURS_BEFORE_BOOT must be numbers (got '$CREDIT_H', '$X')"; exit 2; }
log() { echo "== $(date -u +%FT%TZ) $*"; }
step() {  # run one step; stop the chain if it fails
  log "$*"
  if [ "${CHAIN_DRY:-0}" = 1 ]; then return 0; fi
  "$@"; local rc=$?
  [ $rc -eq 0 ] || { log "chain stops: exit $rc from: $*"; exit $rc; }
}
decision() {  # budget_check.py get <key>; stop the chain if it isn't recorded
  local v; v=$("$PY" "$H/budget_check.py" get "$1") || { log "chain stops: no budget decision on $1"; exit 2; }
  echo "$v"
}
BC=("$PY" "$H/budget_check.py")
log "chain: credit $CREDIT_H h, hours before this boot $X, uptime limit $LIMIT h"
step bash "$H/run-e0-mi300x.sh"
step python3 "$H/run_order.py" "$D/order-mi300x-e1e2.txt" --stop-after-uptime-h "$LIMIT"
log "${BC[*]} after-e2"
"${BC[@]}" after-e2 --credit-h "$CREDIT_H" --hours-before-boot "$X" || { log "chain stops: budget check after-e2"; exit 2; }
if [ "$(decision high_c)" = run ]; then
  step python3 "$H/run_order.py" "$D/order-mi300x-e2hc.txt" --stop-after-uptime-h "$LIMIT"
else
  log "high-c file cut by the budget check (budget.json)"
fi
log "${BC[*]} before-e3"
"${BC[@]}" before-e3 --credit-h "$CREDIT_H" --hours-before-boot "$X" || { log "chain stops: budget check before-e3"; exit 2; }
E3M=()
if [ "$(decision m3_e3)" != run ]; then E3M=(--models M2); log "M3's E3 lines cut by the budget check (budget.json)"; fi
step "$PY" "$H/make_order_e3_mi300x.py" "$D/order-mi300x-e3.txt" "${E3M[@]}"
step python3 "$H/run_order.py" "$D/order-mi300x-e3.txt" --stop-after-uptime-h "$LIMIT"
if [ "$(decision e5)" = run ]; then
  step python3 "$H/run_order.py" "$D/order-mi300x-e5.txt" --stop-after-uptime-h "$LIMIT"
else
  log "E5 file cut by the budget check (budget.json)"
fi
log "chain done"
