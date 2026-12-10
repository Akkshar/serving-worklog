# #7 serving worklog: frozen server configuration per stack and model (PROTOCOL sections 2 and 3). Sourced by run.sh.
# N (KV tokens) = 90% of the smaller spill-free capacity, rounded down to a multiple of 64 (PROTOCOL section 3).
#   M1: vLLM's automatic 12,800 (SGLang reaches >= 24,124)            -> N = 11,520
#   M2: SGLang's 8,862 at fraction 0.85 (vLLM can't start at defaults) -> N = 7,936
# Both verified at exactly N on both stacks with check-with-spill.ps1 (step0-log.md has the runs).
# M4 (PROTOCOL v1.6): E7's Qwen3-8B-AWQ, which doesn't start on the stacks' defaults here. Its commands come from E7's
# grid (e7_cmd below), never from the frozen M1/M2 settings; its N is E4's 4,224 and its fraction is F(4,224).
declare -A MODEL_DIR=([M1]=Qwen3-1.7B [M2]=Qwen2.5-7B-Instruct-AWQ [M4]=Qwen3-8B-AWQ)
declare -A KV_TOKENS=([M1]=11520 [M2]=7936 [M4]=4224)
declare -A KV_BYTES_PER_TOKEN=([M1]=114688 [M2]=57344 [M4]=147456)  # 2 x KV heads x 128 x 2 B x layers
declare -A SGL_FRACTION=([M1]=0.75 [M2]=0.85 [M4]=0.94)  # M1: 1.33 GB left after graphs; M2: the capacity-setting
                                                         # fraction; M4: F(4224), e7_fraction below
VLLM_UTIL=0.85                                            # needed once --kv-cache-memory-bytes is set (default 0.92 > budget)
CONTEXT=4096

# E4 and E5 knobs (PROTOCOL v1.3, section 6): each changes ONE setting from the frozen default above, the same way on
# both stacks where both have it. "default" (or no knob) gives exactly the v1.2 command. The values were fixed in
# v1.3 before any E4/E5 data existed:
#   kv-4224          KV cache 4,224 tokens, about N/2 (replaces v1's "memory fraction 0.80/0.90": with the KV size fixed,
#                    a fraction's only effect is one stack's KV size; section 13). Planned as N/2 = 3,968 ("kv-half"),
#                    but vLLM refuses a KV cache below one 4,096-token request (about 4,160 tokens; plumbing test,
#                    2026-12-07), so it is the next multiple of 64 above that with a 64-token margin (the user's call)
#   maxseqs-15       at most 15 running sequences = floor(N / (256 + 256)), the most W1 requests N holds at full length
#   chunk-1024/4096  per-step prefill token budget at half / double the shared default 2048
#   graphs-8         vLLM only: CUDA graphs up to batch 8, SGLang's default here (vLLM's default goes to 512)
#   graphs-64        SGLang only: decode CUDA graphs up to batch 64, the sweep's top (SGLang's default stops at 8)
#   attn-flashinfer  vLLM only: FlashInfer attention, SGLang's default (the same-attention-backend control)
#   fp8-kv           FP8 (e4m3) KV cache at the same N tokens, so half the bytes. vLLM's default FLASH_ATTN can't use
#                    an FP8 KV cache on sm_86 (fa_utils.flash_attn_supports_kv_cache_dtype: FA3/FA4 on sm90/sm100
#                    only), so vLLM's fp8-kv also runs on FlashInfer and is compared with attn-flashinfer as well
#   prefix-off       E5: prefix caching off (vLLM's and SGLang's defaults have it on)
E4E5_KNOBS="default kv-4224 maxseqs-15 chunk-1024 chunk-4096 graphs-8 graphs-64 attn-flashinfer fp8-kv prefix-off"

# E6 (PROTOCOL v1.5, section 13): with E6_PROFILE set (node, graph or torch; run.sh sets it from an E6 run's knob, and
# the server settings are then `default`), vLLM gets its profiler flag, so /start_profile exists. This is the only
# change to a server command for tracing; without E6_PROFILE, every command is exactly as before.
#   node, graph  --profiler-config {"profiler": "cuda"}: /start_profile calls cudaProfilerStart, which opens nsys's
#                capture range, and the engine stops it itself after the request's max_iterations steps
#   torch        the fallback: the torch profiler, writing its trace under $TRACE_DIR/torch (outside git)
# SGLang's command doesn't change: run.sh sets SGLANG_ADMIN_API_KEY in its environment instead.
E6_LEVELS="node graph torch"

# E7 (PROTOCOL v1.6, section 13): model M4's grid. The knob is [fit-]<config>[-n<N>]: "fit-" marks a fit probe (the
# server is the same as for a timed run), and -n<N> sets the confirming probe's KV size (otherwise M4's 4,224). Every
# config but `default` fixes the KV size the study's way; the others add, on top of section 3's common settings:
#   default           nothing: each stack sizes its own KV (vLLM's extensible cache, SGLang's automatic fraction)
#   kv                vLLM --kv-cache-memory-bytes N x 147,456 --gpu-memory-utilization 0.85;
#                     SGLang --max-total-tokens N --mem-fraction-static F(N)
#   +chunk            vLLM --max-num-batched-tokens 1024; SGLang --chunked-prefill-size 1024 (E4's chunk-1024)
#   +trim             vLLM --max-cudagraph-capture-size 8 (E4's graphs-8); SGLang --disable-prefill-cuda-graph
#   +nograph          vLLM --compilation-config {"cudagraph_mode": "NONE"} (torch.compile stays);
#                     SGLang --disable-prefill-cuda-graph --disable-decode-cuda-graph
E7_CONFIGS="default kv kv-chunk kv-trim kv-chunk-trim kv-nograph kv-chunk-nograph"

# e7_fraction <N>: SGLang's F(N) (v1.6), the smallest multiple of 0.01 with 6.89 x F >= 5.73 + N x 147,456 / 2^30 +
# 0.10 (GiB, SGLang's "GB"), with two decimals. analysis/e7.py's sgl_fraction is the same. Above 0.99 SGLang isn't
# asked (it sizes against the 6.89 GiB it finds free), which caps its KV at 7,168 tokens: e7_cmd refuses more.
e7_fraction() {
  awk -v n="$1" 'BEGIN { x = sprintf("%.6f", (5.73 + n * 147456 / 1073741824 + 0.10) / 6.89 * 100) + 0
                         f = int(x); if (f < x) f++; printf "%.2f\n", f / 100 }'
}

# e7_cmd <stack> <port> <knob>: fills CMD and SERVER_KV_TOKENS for M4 (0 for `default`: the stack sizes its own KV).
e7_cmd() {
  local S="$1" P="$2" K="$3" MODEL="$HOME/models/${MODEL_DIR[M4]}" BPT="${KV_BYTES_PER_TOKEN[M4]}"
  local N="${KV_TOKENS[M4]}" C="${3#fit-}" KX=()
  if [[ "$C" =~ ^(.+)-n([0-9]+)$ ]]; then C="${BASH_REMATCH[1]}"; N="${BASH_REMATCH[2]}"; fi
  case " $E7_CONFIGS " in
    *" $C "*) ;;
    *) echo "'$K' is not an E7 knob: [fit-]<config>[-n<N>], config one of: $E7_CONFIGS" >&2; return 1 ;;
  esac
  [ "$C" != default ] || [ "$N" = "${KV_TOKENS[M4]}" ] || { echo "E7's default takes no -n<N>" >&2; return 1; }
  if [ "$C" = default ]; then
    SERVER_KV_TOKENS=0
  elif [ "$S" = vllm ]; then
    KX+=(--kv-cache-memory-bytes $(( N * BPT )) --gpu-memory-utilization $VLLM_UTIL); SERVER_KV_TOKENS=$N
  else
    local F; F=$(e7_fraction "$N")
    awk -v f="$F" 'BEGIN { exit !(f <= 0.99) }' || { echo "SGLang can't be given $N KV tokens: F($N) = $F > 0.99" >&2; return 1; }
    KX+=(--max-total-tokens "$N" --mem-fraction-static "$F"); SERVER_KV_TOKENS=$N
  fi
  case "-$C-" in
    *-chunk-*) if [ "$S" = vllm ]; then KX+=(--max-num-batched-tokens 1024); else KX+=(--chunked-prefill-size 1024); fi ;;
  esac
  case "$S:-$C-" in
    vllm:*-trim-*)      KX+=(--max-cudagraph-capture-size 8) ;;
    sglang:*-trim-*)    KX+=(--disable-prefill-cuda-graph) ;;
    vllm:*-nograph-*)   KX+=(--compilation-config '{"cudagraph_mode": "NONE"}') ;;
    sglang:*-nograph-*) KX+=(--disable-prefill-cuda-graph --disable-decode-cuda-graph) ;;
  esac
  case "$S" in
    vllm)   CMD=("$R/.venv-vllm/bin/vllm" serve "$MODEL" --served-model-name m --port "$P" --max-model-len $CONTEXT --seed 0
                 "${KX[@]}") ;;
    sglang) CMD=("$R/.venv-sglang/bin/python" -m sglang.launch_server --model-path "$MODEL" --served-model-name m --port "$P"
                 --context-length $CONTEXT --random-seed 0 "${KX[@]}") ;;
    *) echo "stack must be vllm or sglang" >&2; return 1 ;;
  esac
}

# server_cmd <stack> <model-id> <port> [knob]: fills the CMD array and sets SERVER_KV_TOKENS (the KV size the command
# asks for). Free-form extra flags still come from $SERVER_EXTRA (manual and test runs only).
server_cmd() {
  if [ "$2" = M4 ]; then e7_cmd "$1" "$3" "${4:-}"; return; fi  # E7 (v1.6): M4's commands are E7's grid
  local S="$1" M="$2" P="$3" K="${4:-default}" MODEL="$HOME/models/${MODEL_DIR[$2]}" N="${KV_TOKENS[$2]}"
  local BPT="${KV_BYTES_PER_TOKEN[$2]}" KX=()
  [[ "$N" =~ ^[0-9]+$ ]] || { echo "KV_TOKENS for $M is not frozen yet ($N)" >&2; return 1; }
  # shellcheck disable=SC2206
  local EXTRA=(${SERVER_EXTRA:-})
  case "$S:$K" in
    *:default) ;;
    *:kv-4224)                N=4224 ;;
    vllm:maxseqs-15)          KX=(--max-num-seqs 15) ;;
    sglang:maxseqs-15)        KX=(--max-running-requests 15) ;;
    vllm:chunk-1024)          KX=(--max-num-batched-tokens 1024) ;;
    sglang:chunk-1024)        KX=(--chunked-prefill-size 1024) ;;
    vllm:chunk-4096)          KX=(--max-num-batched-tokens 4096) ;;
    sglang:chunk-4096)        KX=(--chunked-prefill-size 4096) ;;
    vllm:graphs-8)            KX=(--max-cudagraph-capture-size 8) ;;
    sglang:graphs-64)         KX=(--cuda-graph-max-bs-decode 64) ;;
    vllm:attn-flashinfer)     KX=(--attention-backend FLASHINFER) ;;
    vllm:fp8-kv)              KX=(--kv-cache-dtype fp8_e4m3 --attention-backend FLASHINFER); BPT=$(( BPT / 2 )) ;;
    sglang:fp8-kv)            KX=(--kv-cache-dtype fp8_e4m3) ;;
    vllm:prefix-off)          KX=(--disable-prefix-caching) ;;
    sglang:prefix-off)        KX=(--disable-radix-cache) ;;
    *) echo "knob '$K' is not defined for $S" >&2; return 1 ;;
  esac
  SERVER_KV_TOKENS=$N
  case "${E6_PROFILE:-}" in
    "") ;;
    node|graph) [ "$S" = vllm ] && KX+=(--profiler-config '{"profiler": "cuda"}') ;;
    torch)      [ "$S" = vllm ] && KX+=(--profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$TRACE_DIR/torch\", \"torch_profiler_with_stack\": false, \"ignore_frontend\": true}") ;;
    *) echo "E6_PROFILE '$E6_PROFILE' is not one of: $E6_LEVELS" >&2; return 1 ;;
  esac
  case "$S" in
    vllm)   CMD=("$R/.venv-vllm/bin/vllm" serve "$MODEL" --served-model-name m --port "$P" --max-model-len $CONTEXT --seed 0
                 --kv-cache-memory-bytes $(( N * BPT )) --gpu-memory-utilization $VLLM_UTIL "${KX[@]}" "${EXTRA[@]}") ;;
    sglang) CMD=("$R/.venv-sglang/bin/python" -m sglang.launch_server --model-path "$MODEL" --served-model-name m --port "$P"
                 --context-length $CONTEXT --random-seed 0 --max-total-tokens "$N" --mem-fraction-static "${SGL_FRACTION[$M]}"
                 "${KX[@]}" "${EXTRA[@]}") ;;
    *) echo "stack must be vllm or sglang" >&2; return 1 ;;
  esac
}
