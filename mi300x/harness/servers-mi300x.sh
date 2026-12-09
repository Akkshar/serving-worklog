# shellcheck shell=bash disable=SC2034
# #7 part 2 (MI300X), PROTOCOL v1.4: server command per stack and model, the VM's version of bench/servers.sh.
# Sourced by run-linux.sh, which defines pin() (pins.py get). Every value comes from the pins file, frozen at
# pre-registration.
# The same flags as part 1, so the stacks run at their defaults apart from the fixed KV size, context length and seed.
# Differences from the laptop's commands:
#   - the model path is /models/<dir> inside the container ($MODELS is mounted read-only there);
#   - both servers bind 127.0.0.1 explicitly: with --network host, vLLM's default 0.0.0.0 would expose the port on the
#     VM's public address. It doesn't change what is measured;
#   - vLLM's --gpu-memory-utilization is not passed: vLLM's own default (v1.4, the user's decision 2026-12-08).
#     The laptop set 0.85 only to fit WSL2's budget; with --kv-cache-memory-bytes set, vLLM sizes the KV cache from
#     the bytes and uses the fraction only for its start check;
#   - SGLang's --mem-fraction-static is passed only if pinned (the laptop needed it to fit 8 GB; on 192 GB the default
#     may do, and step 0's KV probe decides);
#   - knobs: E5 only (PLAN: E4, E6 and E7 are laptop questions). "prefix-off" turns off the same feature as the
#     laptop's servers.sh; "default" (or none) gives the command above unchanged. SGLang's flag is the laptop's
#     (--disable-radix-cache, a field of ServerArgs at 994642f). vLLM's is spelled --no-enable-prefix-caching: the pinned
#     image is vLLM 0.32.0, whose BooleanOptionalAction gives only --enable-/--no-enable-; the laptop's
#     --disable-prefix-caching is an inverse alias that vLLM added in 0.33.0 (checked 2026-12-08 in the v0.32.0 source).
#   - a hybrid model (pins: "hybrid": true, M3) follows mi300x/hybrid-kv-rule.md: the same pool bytes on both stacks.
#     vLLM gets --kv-cache-memory-bytes <kv_pool_bytes>. SGLang gets --max-total-tokens <kv_tokens> and
#     --max-mamba-cache-size <state_slots>, its own default split of that pool, measured at step 0.
KNOBS="default prefix-off"

# server_cmd <stack> <model-id> <port> [knob]: fills CMD (the command run inside the container) and sets
# MODEL_DIRNAME, IMAGE_REF and the KV sizes the command pins: SERVER_KV_TOKENS (empty for vLLM on a hybrid model,
# which gets no token count), SERVER_KV_POOL_BYTES, SERVER_STATE_SLOTS (empty for a full-attention model) and
# SERVER_HYBRID. Free-form extra flags come from $SERVER_EXTRA (test runs only).
server_cmd() {
  local S="$1" M="$2" P="$3" K="${4:-default}" N BPT CTX FRAC HYB KX=() MX=()
  case "$S:$K" in
    *:default) ;;
    vllm:prefix-off)   KX=(--no-enable-prefix-caching) ;;
    sglang:prefix-off) KX=(--disable-radix-cache) ;;
    *) echo "knob '$K' is not defined for $S (known: $KNOBS)" >&2; return 1 ;;
  esac
  MODEL_DIRNAME=$(pin "models.$M.dir") || { echo "model $M is not in the pins file" >&2; return 1; }
  N=$(pin "models.$M.kv_tokens"); BPT=$(pin "models.$M.kv_bytes_per_token"); HYB=$(pin "models.$M.hybrid")
  CTX=$(pin context_length); FRAC=$(pin "models.$M.sglang_mem_fraction_static")
  IMAGE_REF=$(pin "images.$S")
  [[ "$N" =~ ^[0-9]+$ && "$BPT" =~ ^[0-9]+$ ]] || { echo "KV size for $M is not pinned ($N tokens x $BPT B)" >&2; return 1; }
  [[ "$HYB" == true || "$HYB" == false ]] || { echo "pins: models.$M.hybrid must be true or false ($HYB)" >&2; return 1; }
  [[ "$IMAGE_REF" == *@sha256:* ]] || { echo "image for $S is not pinned by digest ($IMAGE_REF)" >&2; return 1; }
  SERVER_HYBRID=$HYB SERVER_KV_TOKENS=$N SERVER_KV_POOL_BYTES=$(( N * BPT )) SERVER_STATE_SLOTS=
  if [ "$HYB" = true ]; then
    SERVER_KV_POOL_BYTES=$(pin "models.$M.kv_pool_bytes"); SERVER_STATE_SLOTS=$(pin "models.$M.state_slots")
    [[ "$SERVER_KV_POOL_BYTES" =~ ^[0-9]+$ && "$SERVER_STATE_SLOTS" =~ ^[0-9]+$ ]] || {
      echo "hybrid KV sizes for $M are not pinned (pool $SERVER_KV_POOL_BYTES B, $SERVER_STATE_SLOTS state slots)" >&2
      return 1; }
  fi
  case "$S" in
    vllm)   MX=(--kv-cache-memory-bytes "$SERVER_KV_POOL_BYTES")
            if [ "$HYB" = true ]; then SERVER_KV_TOKENS=; fi ;;
    sglang) MX=(--max-total-tokens "$N")
            if [ "$HYB" = true ]; then MX+=(--max-mamba-cache-size "$SERVER_STATE_SLOTS"); fi ;;
  esac
  # shellcheck disable=SC2206
  local EXTRA=(${SERVER_EXTRA:-}) FX=()
  [ "$FRAC" != null ] && FX=(--mem-fraction-static "$FRAC")
  case "$S" in
    vllm)   CMD=(vllm serve "/models/$MODEL_DIRNAME" --served-model-name m --host 127.0.0.1 --port "$P"
                 --max-model-len "$CTX" --seed 0 "${MX[@]}"
                 "${KX[@]}" "${EXTRA[@]}") ;;
    sglang) CMD=(python3 -m sglang.launch_server --model-path "/models/$MODEL_DIRNAME" --served-model-name m
                 --host 127.0.0.1 --port "$P" --context-length "$CTX" --random-seed 0 "${MX[@]}"
                 "${FX[@]}" "${KX[@]}" "${EXTRA[@]}") ;;
    *) echo "stack must be vllm or sglang" >&2; return 1 ;;
  esac
}

# The container flags AMD's ROCm Docker instructions use for vLLM and SGLang: the GPU devices, the video group,
# host IPC (shared memory for the workers) and an unconfined seccomp profile. Host networking, so the client reaches
# the server on 127.0.0.1 with no port mapping in the measured path.
CONTAINER_FLAGS=(--network host --ipc host --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined
                 --device /dev/kfd --device /dev/dri)
