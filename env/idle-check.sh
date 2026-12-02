#!/usr/bin/env bash
# Step 0: idle GPU baseline from WSL (no server running). D x 1 s samples (default 61). Reports the mean of the last
# 31 samples and the previous 31, so you can see whether the temperature has settled (|difference| <= 1 C).
# Same telemetry fields as PROTOCOL section 5.
# Usage (from Windows): wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/idle-check.sh <label> [seconds]
set -uo pipefail
R="$HOME/serving-worklog"; L="${1:-idle}"; D="${2:-61}"; OUT="$R/logs/idle-$L-$(date +%Y%m%dT%H%M%S).csv"
mkdir -p "$R/logs" "$R/env"; cp "$0" "$R/env/idle-check.sh"
NVSMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)
echo "== $(date -Is) label=$L  compute apps: [$("$NVSMI" --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')]"
timeout "$D" "$NVSMI" --query-gpu=timestamp,display_active,memory.used,memory.free,temperature.gpu,pstate,power.draw,clocks.sm,clocks.mem,utilization.gpu,clocks_event_reasons.active \
  --format=csv,noheader,nounits -l 1 > "$OUT"
echo "== samples: $(wc -l < "$OUT") -> $OUT"
awk -F', ' -v n="$(wc -l < "$OUT")" '
  { t[NR]=$5; used[NR]=$3; free[NR]=$4; p[NR]=$7; ps[$6]++; da[$2]++ }
  END {
    s=0; mn=999; mx=-1; k=0
    for (i=n-30; i<=n; i++) { if (i<1) continue; s+=t[i]; k++; if (t[i]<mn) mn=t[i]; if (t[i]>mx) mx=t[i] }
    fmin=1e9; fmax=0; for (i=1;i<=n;i++){ if (free[i]<fmin) fmin=free[i]; if (free[i]>fmax) fmax=free[i] }
    ps_s=""; for (x in ps) ps_s=ps_s x "x" ps[x] " "; da_s=""; for (x in da) da_s=da_s x "x" da[x] " "
    printf "== last %d samples: temp mean %.1f C (min %d, max %d); first sample %d C\n", k, s/k, mn, mx, t[1]
    s2=0; k2=0; for (i=n-61; i<=n-31; i++) { if (i<1) continue; s2+=t[i]; k2++ }
    if (k2>0) printf "== previous %d samples: temp mean %.1f C -> drift %.1f C (settled if |drift| <= 1)\n", k2, s2/k2, s/k - s2/k2
    printf "== free VRAM min %d / max %d MiB; used at end %d MiB; power at end %s W\n", fmin, fmax, used[n], p[n]
    printf "== pstates: %s | display_active: %s\n", ps_s, da_s
  }' "$OUT"
