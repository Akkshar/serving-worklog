#!/usr/bin/env bash
# Mimic run.sh's cooldown gate polling (one nvidia-smi call per second) for 60 s and summarise the P-states seen.
out=$(for i in $(seq 1 60); do nvidia-smi --query-gpu=temperature.gpu,pstate --format=csv,noheader,nounits; sleep 1; done)
echo "$out" | awk -F', ' '{n[$2]++; t[NR]=$1} END {for (p in n) printf "%s: %d samples\n", p, n[p]; s=0; for (i=NR-9;i<=NR;i++) s+=t[i]; printf "first temp %s, last temp %s, mean of last 10 = %.1f C\n", t[1], t[NR], s/10}'
