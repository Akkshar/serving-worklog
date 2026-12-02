# #7 serving worklog: frozen server configuration per stack and model (PROTOCOL sections 2 and 3). Sourced by run.sh.
# N (KV tokens) = 90% of the smaller spill-free capacity, rounded down to a multiple of 64 (PROTOCOL section 3).
#   M1: vLLM's automatic 12,800 (SGLang reaches >= 24,124)            -> N = 11,520
#   M2: SGLang's 8,862 at fraction 0.85 (vLLM can't start at defaults) -> N = 7,936
# Both verified at exactly N on both stacks with check-with-spill.ps1 (step0-log.md has the runs).
declare -A MODEL_DIR=([M1]=Qwen3-1.7B [M2]=Qwen2.5-7B-Instruct-AWQ)
declare -A KV_TOKENS=([M1]=11520 [M2]=7936)
declare -A KV_BYTES_PER_TOKEN=([M1]=114688 [M2]=57344)  # 2 x KV heads x 128 x 2 B x layers
declare -A SGL_FRACTION=([M1]=0.75 [M2]=0.85)            # M1: 1.33 GB left after graphs; M2: the capacity-setting fraction
VLLM_UTIL=0.85                                            # needed once --kv-cache-memory-bytes is set (default 0.92 > budget)
CONTEXT=4096

# server_cmd <stack> <model-id> <port>: fills the CMD array. Extra flags for knob runs (E4/E5) come from $SERVER_EXTRA.
server_cmd() {
  local S="$1" M="$2" P="$3" MODEL="$HOME/models/${MODEL_DIR[$2]}" N="${KV_TOKENS[$2]}"
  [[ "$N" =~ ^[0-9]+$ ]] || { echo "KV_TOKENS for $M is not frozen yet ($N)" >&2; return 1; }
  # shellcheck disable=SC2206
  local EXTRA=(${SERVER_EXTRA:-})
  case "$S" in
    vllm)   CMD=("$R/.venv-vllm/bin/vllm" serve "$MODEL" --served-model-name m --port "$P" --max-model-len $CONTEXT --seed 0
                 --kv-cache-memory-bytes $(( N * ${KV_BYTES_PER_TOKEN[$M]} )) --gpu-memory-utilization $VLLM_UTIL "${EXTRA[@]}") ;;
    sglang) CMD=("$R/.venv-sglang/bin/python" -m sglang.launch_server --model-path "$MODEL" --served-model-name m --port "$P"
                 --context-length $CONTEXT --random-seed 0 --max-total-tokens "$N" --mem-fraction-static "${SGL_FRACTION[$M]}" "${EXTRA[@]}") ;;
    *) echo "stack must be vllm or sglang" >&2; return 1 ;;
  esac
}
