#!/usr/bin/env bash
# The frozen gate's check, once: 10 one-second nvidia-smi samples from WSL and their mean.
s=0; for i in $(seq 1 10); do t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits); s=$((s+t)); printf '%s ' "$t"; sleep 1; done
echo; awk -v s=$s 'BEGIN{printf "gate mean of 10 = %.1f C\n", s/10}'
