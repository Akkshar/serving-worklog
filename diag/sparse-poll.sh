#!/usr/bin/env bash
# One nvidia-smi query every 30 s for 6 min, then the v1 gate check itself (10 one-second samples), to see whether
# sparse polling lets a P0-latched GPU cool below the gate. Non-measurement; nothing else runs on the GPU.
for i in $(seq 1 12); do echo "$(date +%H:%M:%S) $(nvidia-smi --query-gpu=temperature.gpu,pstate --format=csv,noheader)"; sleep 30; done
echo "--- v1 gate check: 10 one-second samples"
s=0; for i in $(seq 1 10); do t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits); s=$((s+t)); printf '%s ' "$t"; sleep 1; done
echo; awk -v s=$s 'BEGIN{printf "mean of 10 = %.1f C\n", s/10}'
