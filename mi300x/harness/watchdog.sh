#!/usr/bin/env bash
# #7 part 2 (MI300X), PROTOCOL v1.4: the credit watchdog (mi300x/PLAN.md, "Budget rules"). Runs beside
# run_order.py (e.g. under nohup or tmux) and:
#   - logs the credit meter: the VM's uptime in hours, every METER_EVERY_S, to $LOG_DIR/credit-meter.log;
#   - acts once nothing useful is happening:
#       ended   run_order.py's state file says the order ended, IDLE_AFTER_S ago or more;
#       idle    no run_order.py process, no container and GFX activity < IDLE_PCT, for IDLE_AFTER_S;
#       stalled a container is running but GFX activity has stayed < IDLE_PCT for STALL_AFTER_S. Model loading and
#               the cooldown gate are legitimately idle, so this is set well above a 70B model's load time.
#   - the action is WATCHDOG_ACTION: "log" (default; writes what it would do, then exits) or "poweroff".
# CAVEAT, before choosing poweroff: on many clouds (DigitalOcean droplets among them) a powered-off VM still bills
# until it is destroyed, so powering off may save nothing. Destroying it deletes its disk. This script never destroys
# anything: pull the data back first (pull-from-vm.sh), then destroy it from the provider's console yourself.
# Env: POLL_S (60), IDLE_AFTER_S (1800), STALL_AFTER_S (3600), METER_EVERY_S (600), IDLE_PCT (5), STATE_DIR
#      (~/mi300x/state), LOG_DIR (~/mi300x/logs), WATCHDOG_ACTION (log), AMDSMI, DOCKER
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export AMDSMI="${AMDSMI:-amd-smi}"; DOCKER="${DOCKER:-docker}"
POLL_S="${POLL_S:-60}"; IDLE_AFTER_S="${IDLE_AFTER_S:-1800}"; STALL_AFTER_S="${STALL_AFTER_S:-3600}"
METER_EVERY_S="${METER_EVERY_S:-600}"; IDLE_PCT="${IDLE_PCT:-5}"; ACTION="${WATCHDOG_ACTION:-log}"
STATE="${STATE_DIR:-$HOME/mi300x/state}/order.json"; LOG_DIR="${LOG_DIR:-$HOME/mi300x/logs}"
mkdir -p "$LOG_DIR"; WLOG="$LOG_DIR/watchdog.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$WLOG"; }
uptime_h() { awk '{printf "%.2f", $1 / 3600}' /proc/uptime; }
case "$ACTION" in log|poweroff) ;; *) echo "WATCHDOG_ACTION must be log or poweroff"; exit 2 ;; esac

act() {
  log "ACT ($1): VM uptime $(uptime_h) h; action: $ACTION"
  if [ "$ACTION" = poweroff ]; then
    log "powering off (a powered-off VM may still bill; destroy it from the console once the data is pulled)"
    sudo shutdown -h now
  else
    log "would power off now (WATCHDOG_ACTION=log); the VM keeps running and billing"
  fi
  exit 0
}

log "watchdog start: action $ACTION, idle after ${IDLE_AFTER_S} s, stalled after ${STALL_AFTER_S} s, VM uptime $(uptime_h) h"
idle_since=""; stall_since=""; last_meter=0
while true; do
  now=$(date +%s)
  if [ $((now - last_meter)) -ge "$METER_EVERY_S" ]; then
    echo "$(date -u +%FT%TZ) uptime_h=$(uptime_h)" >> "$LOG_DIR/credit-meter.log"; last_meter=$now
  fi
  # the order's own word first
  read -r st ended_age < <(python3 -I - "$STATE" <<'EOF'
import datetime as dt, json, sys
try:
    s = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    print("none 0"); sys.exit()
age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(s["utc"])).total_seconds()
print(s["status"], int(age))
EOF
  )
  if [ "$st" = ended ] && [ "$ended_age" -ge "$IDLE_AFTER_S" ]; then act "order ended ${ended_age} s ago"; fi
  act_pct=$(python3 -I "$H/amd_telemetry.py" snapshot 2>/dev/null \
            | python3 -c 'import json,sys; v=json.load(sys.stdin)["gfx_activity_pct"]; print(-1 if v is None else int(v))' \
            2>/dev/null || echo -1)
  containers=$($DOCKER ps -q | wc -l)
  orders=$(pgrep -fc 'run_order\.py' || true)
  gpu_idle=0; [ "$act_pct" -ge 0 ] && [ "$act_pct" -lt "$IDLE_PCT" ] && gpu_idle=1
  if [ "$orders" = 0 ] && [ "$containers" = 0 ] && [ $gpu_idle = 1 ]; then
    idle_since=${idle_since:-$now}
    [ $((now - idle_since)) -ge "$IDLE_AFTER_S" ] && act "idle for $((now - idle_since)) s"
  else idle_since=""; fi
  if [ "$containers" -gt 0 ] && [ $gpu_idle = 1 ]; then
    stall_since=${stall_since:-$now}
    [ $((now - stall_since)) -ge "$STALL_AFTER_S" ] && act "container up, GPU idle for $((now - stall_since)) s"
  else stall_since=""; fi
  sleep "$POLL_S"
done
