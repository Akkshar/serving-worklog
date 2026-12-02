#!/usr/bin/env bash
# Step 0 smoke test: start each stack on M1, send one streamed + one chat request, stop.
# NOT a measurement. Memory fractions are lowered because, in Ultimate GPU mode, only ~6.0 GB is free.
# Usage (from Windows): wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/smoke-step0.sh [vllm|sglang|both]
set -uo pipefail

R="$HOME/serving-worklog"
M="$HOME/models/Qwen3-1.7B"
WHICH="${1:-both}"
# $2 = SGLang mode. "default" uses SGLang's own backend choice (FlashInfer, which JIT-compiles with nvcc).
# "nojit" uses Triton attention + PyTorch sampling: no nvcc needed (step 0 found no rule-compliant nvcc in WSL).
SGL_MODE="${2:-default}"
SGL_ARGS=""
[ "$SGL_MODE" = nojit ] && SGL_ARGS="--attention-backend triton --sampling-backend pytorch"
mkdir -p "$R/env" "$R/logs/smoke"
cp "$0" "$R/env/smoke-step0.sh"
NVSMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)

gpu() { "$NVSMI" --query-gpu=memory.used,memory.free,temperature.gpu,display_active --format=csv,noheader; }

# Run a server with its venv's toolchain. CUDA_HOME = the symlink shim from make-cuda-shim.sh, a standard layout
# (lib64/libcudart.so, lib64/stubs/libcuda.so) over the venv's pip CUDA 13.0.88 nvcc (fix-nvcc-13.0.sh).
# The venv's bin (ninja) goes on PATH. SGLang 1.0.0 JIT-compiles RoPE / QK-norm / FlashInfer kernels and fails without these.
# MAX_JOBS caps JIT build parallelism because WSL has only 7 GB RAM.
# Call as `launch <venv> cmd... > log 2>&1 &`: the backgrounded subshell execs setsid, so $! is the server's PID and process group.
launch() {
  local V="$R/.venv-$1"; export CUDA_HOME="$R/toolchain/cuda-$1"; shift
  export PATH="$V/bin:$CUDA_HOME/bin:$PATH" MAX_JOBS=4
  exec setsid "$@"
}

# Save CLI help, used to settle the "(verify)" items in PROTOCOL.md.
dump_help() {
  "$R/.venv-vllm/bin/vllm" serve --help=all        > "$R/env/help-vllm-serve.txt" 2>&1 || "$R/.venv-vllm/bin/vllm" serve --help > "$R/env/help-vllm-serve.txt" 2>&1
  "$R/.venv-vllm/bin/vllm" bench serve --help=all  > "$R/env/help-vllm-bench-serve.txt" 2>&1 || "$R/.venv-vllm/bin/vllm" bench serve --help > "$R/env/help-vllm-bench-serve.txt" 2>&1
  "$R/.venv-sglang/bin/python" -m sglang.launch_server --help > "$R/env/help-sglang-launch-server.txt" 2>&1
  "$R/.venv-sglang/bin/python" -m sglang.benchmark.serving --help > "$R/env/help-sglang-benchmark-serving.txt" 2>&1  # moved from sglang.bench_serving in 1.0.0
  wc -l "$R"/env/help-*.txt
}

wait_ready() {  # $1 = port, $2 = pid, $3 = timeout s
  local t=0
  while [ $t -lt "$3" ]; do
    curl -sf "http://127.0.0.1:$1/v1/models" > /dev/null 2>&1 && { echo "ready after ${t}s"; return 0; }
    kill -0 "$2" 2>/dev/null || { echo "server exited early"; return 1; }
    sleep 2; t=$((t+2))
  done
  echo "timeout after ${3}s"; return 1
}

probe() {  # $1 = name, $2 = port
  local out="$R/logs/smoke/$1"
  echo "-- GPU while serving: $(gpu)"
  # 1) streamed completion, fixed length via ignore_eos, usage in the final chunk
  curl -sN "http://127.0.0.1:$2/v1/completions" -H 'Content-Type: application/json' -d '{
    "model":"m1","prompt":"The three laws of thermodynamics are","max_tokens":32,"temperature":0,
    "stream":true,"stream_options":{"include_usage":true},"ignore_eos":true}' > "$out-stream.txt"
  echo "-- stream: data lines=$(grep -c '^data:' "$out-stream.txt")  [DONE]=$(grep -c '\[DONE\]' "$out-stream.txt")"
  echo "-- usage chunk: $(grep '"usage"' "$out-stream.txt" | grep -o '"usage":{[^}]*}' | tail -1)"
  # 2) non-streamed chat completion (chat template check)
  curl -s "http://127.0.0.1:$2/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model":"m1","messages":[{"role":"user","content":"Reply with exactly: hello world"}],"max_tokens":64,"temperature":0}' > "$out-chat.json"
  echo "-- chat: $(head -c 600 "$out-chat.json")"
}

stop() {  # kill the whole process group, then confirm VRAM is released
  kill -TERM -- "-$1" 2>/dev/null; sleep 5; kill -KILL -- "-$1" 2>/dev/null
  wait "$1" 2>/dev/null
  sleep 3; echo "-- GPU after stop: $(gpu)"
}

echo "== smoke $(date -Is)  GPU idle: $(gpu)"
dump_help

if [ "$WHICH" = vllm ] || [ "$WHICH" = both ]; then
  echo "== vLLM"
  launch vllm "$R/.venv-vllm/bin/vllm" serve "$M" --served-model-name m1 --port 8000 \
    --max-model-len 4096 --gpu-memory-utilization 0.65 --seed 0 > "$R/logs/smoke/vllm-server.log" 2>&1 &
  pid=$!
  if wait_ready 8000 $pid 900; then probe vllm 8000; fi
  echo "-- KV lines:"; grep -iE 'kv cache|maximum concurrency|attention backend|using .*backend|cuda graph' "$R/logs/smoke/vllm-server.log" | tail -12
  stop $pid
fi

if [ "$WHICH" = sglang ] || [ "$WHICH" = both ]; then
  echo "== SGLang (mode: $SGL_MODE)"
  SLOG="$R/logs/smoke/sglang-$SGL_MODE-server.log"
  # shellcheck disable=SC2086
  launch sglang "$R/.venv-sglang/bin/python" -m sglang.launch_server --model-path "$M" --served-model-name m1 --port 30000 \
    --context-length 4096 --mem-fraction-static 0.60 --random-seed 0 $SGL_ARGS > "$SLOG" 2>&1 &
  pid=$!
  # first start JIT-compiles kernels, so allow 30 min
  if wait_ready 30000 $pid 1800; then probe "sglang-$SGL_MODE" 30000; else echo "-- last error:"; grep -E 'Error|error:' "$SLOG" | tail -3 | cut -c1-300; fi
  echo "-- KV lines:"; grep -iE 'max_total_num_tokens|KV Cache is allocated|attention backend|Capture .*graph|graph.*(finished|end)' "$SLOG" | grep -v server_args | cut -c1-300 | tail -12
  stop $pid
fi
echo "== smoke done $(date -Is)"
