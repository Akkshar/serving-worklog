#!/usr/bin/env python3
"""#7 part 2 (MI300X), PROTOCOL v1.4: KV sizes from a model's config.json and from the servers' logs, and the
two KV rules (mi300x/hybrid-kv-rule.md).

  kv_rule.py config <model dir>                 bytes per token of full-attention KV, and bytes per sequence of
                                                linear-attention state (0 for a full-attention model), as JSON
  kv_rule.py parse <vllm|sglang> <server log>   the KV capacity lines the server printed, as JSON (run-linux.sh puts
                                                this in run.json as kv_logged)
  kv_rule.py probe <step0 dir> <model id> <stack> <ready s> <model dir>
                                                bootstrap.sh's KV probe: parse step0/kv-probe-<stack>-<model>.log into
                                                kv-probe.json; once both stacks are in, apply the model's rule.
                                                Exit 1 if a line or field the rule needs is missing.

The rules. Both take 90 % of the smaller stack's default, as part 1 did:
- full attention (PROTOCOL v1, unchanged): kv_tokens = int(0.9 x min(vLLM tokens, SGLang tokens)) // 64 x 64.
- hybrid (v1.4): both stacks get the same pool bytes B = 0.9 x min(vLLM pool, SGLang pool). vLLM takes B as
  --kv-cache-memory-bytes. SGLang gets N tokens and S state slots in its own default proportion:
  --max-total-tokens N --max-mamba-cache-size S.
The log patterns are the laptop's vLLM 0.34.0 and SGLang 1.0.0, and match log lines in the pinned versions' source
too (vLLM 0.32.0, SGLang 994642f; checked 2026-12-08). The ROCm builds may still print differently, and the probe
stops rather than guess.
"""
import json
import pathlib
import re
import sys

GIB = 2 ** 30
DTYPE_BYTES = {"float32": 4, "float": 4, "bfloat16": 2, "float16": 2, "half": 2}
SGLANG_CROSSCHECK = 0.01   # SGLang's logged pool sizes vs the config arithmetic

PATTERNS = {
    "vllm": {
        "pool_gib": r"Available KV cache memory: ([\d.]+) GiB",
        "kv_cache_tokens": r"GPU KV cache size: ([\d,]+) tokens",
        "max_concurrency": r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x",
        "mamba_cache_mode": r"Mamba cache mode is set to '(\w+)'",
    },
    "sglang": {
        "max_total_num_tokens": r"max_total_num_tokens=(\d+)",
        "max_running_requests": r"max_running_requests=(\d+)",
        "kv_k_gib": r"#tokens: \d+, K size: ([\d.]+) GB",
        "kv_v_gib": r"#tokens: \d+, K size: [\d.]+ GB, V size: ([\d.]+) GB",
        "kv_gib": r"#tokens: \d+, KV size: ([\d.]+) GB",
        "max_mamba_cache_size": r"max_mamba_cache_size: (\d+)",
        "conv_gib": r"conv_state size: ([\d.]+) ?GB",
        "ssm_gib": r"ssm_state size: ([\d.]+) ?GB",
        "intermediate_ssm_gib": r"intermediate_ssm_state_cache size: ([\d.]+) ?GB",
    },
}


def config_bytes(cfg):
    """Bytes per token of full-attention KV and bytes per sequence of linear-attention state, from config.json. Reads
    text_config when there is one (Qwen3.5-family configs nest the language model's settings there)."""
    t = cfg.get("text_config") or cfg

    def field(k):
        if k in t and t[k] is not None:
            return t[k]
        if k in cfg and cfg[k] is not None:
            return cfg[k]
        raise SystemExit(f"kv_rule.py: config.json has no '{k}'")

    layers = field("num_hidden_layers")
    dtype = t.get("dtype") or t.get("torch_dtype") or cfg.get("dtype") or cfg.get("torch_dtype")
    if dtype not in DTYPE_BYTES:
        raise SystemExit(f"kv_rule.py: config.json's dtype is {dtype!r}, not one of {sorted(DTYPE_BYTES)}")
    db = DTYPE_BYTES[dtype]
    head_dim = t.get("head_dim") or field("hidden_size") // field("num_attention_heads")
    types = t.get("layer_types")
    if types is None and t.get("full_attention_interval"):
        k = t["full_attention_interval"]
        types = ["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(layers)]
    if types is None:
        types = ["full_attention"] * layers
    if len(types) != layers:
        raise SystemExit(f"kv_rule.py: {len(types)} layer types for {layers} layers")
    other = sorted(set(types) - {"full_attention", "linear_attention"})
    if other:
        raise SystemExit(f"kv_rule.py: layer types {other} are not covered by either KV rule")
    n_full, n_lin = types.count("full_attention"), types.count("linear_attention")
    out = {"layers": layers, "full_attention_layers": n_full, "linear_attention_layers": n_lin, "dtype": dtype,
           "kv_bytes_per_token": 2 * n_full * field("num_key_value_heads") * head_dim * db, "state_bytes_per_seq": 0}
    if n_lin:
        nk, nv = field("linear_num_key_heads"), field("linear_num_value_heads")
        dk, dv = field("linear_key_head_dim"), field("linear_value_head_dim")
        ssm_dtype = t.get("mamba_ssm_dtype") or dtype   # both stacks read mamba_ssm_dtype from the config
        if ssm_dtype not in DTYPE_BYTES:
            raise SystemExit(f"kv_rule.py: mamba_ssm_dtype is {ssm_dtype!r}")
        conv = (2 * nk * dk + nv * dv) * (field("linear_conv_kernel_dim") - 1) * db   # vLLM's gated_delta_net shape
        ssm = nv * dk * dv * DTYPE_BYTES[ssm_dtype]
        out.update(ssm_dtype=ssm_dtype, state_bytes_per_layer={"ssm": ssm, "conv": conv},
                   state_bytes_per_seq=n_lin * (ssm + conv))
    out["hybrid"] = n_lin > 0
    return out


def parse(stack, text):
    """The last value of each capacity line the server printed (None where it printed none)."""
    out = {}
    for k, pat in PATTERNS[stack].items():
        m = re.findall(pat, text)
        v = m[-1].replace(",", "") if m else None
        out[k] = v if v is None or k == "mamba_cache_mode" else (float(v) if "." in v else int(v))
    if stack == "sglang" and out["kv_gib"] is None and out["kv_k_gib"] is not None and out["kv_v_gib"] is not None:
        out["kv_gib"] = round(out["kv_k_gib"] + out["kv_v_gib"], 2)
    return out


def full_rule(v, s):
    tv, ts = v.get("kv_cache_tokens"), s.get("max_total_num_tokens")
    if not (tv and ts):
        return {"error": f"KV tokens missing (vLLM {tv}, SGLang {ts})"}
    return {"rule": "full", "kv_tokens": int(0.9 * min(tv, ts)) // 64 * 64}


def hybrid_rule(v, s, kvb, sb):
    need = {"vLLM pool_gib": v.get("pool_gib"), "SGLang max_total_num_tokens": s.get("max_total_num_tokens"),
            "SGLang max_mamba_cache_size": s.get("max_mamba_cache_size"), "SGLang kv_gib": s.get("kv_gib"),
            "SGLang conv_gib": s.get("conv_gib"), "SGLang ssm_gib": s.get("ssm_gib")}
    missing = [k for k, x in need.items() if x is None]
    if missing:
        return {"error": f"log lines missing: {', '.join(missing)}"}
    p_v = int(v["pool_gib"] * GIB)
    state_s = (s["max_mamba_cache_size"] + 1) * sb   # + 1: SGLang's padding slot
    p_s = s["max_total_num_tokens"] * kvb + state_s
    logged_s = (s["kv_gib"] + s["conv_gib"] + s["ssm_gib"] + (s.get("intermediate_ssm_gib") or 0)) * GIB
    if abs(logged_s - p_s) > SGLANG_CROSSCHECK * p_s:
        return {"error": f"SGLang logged {logged_s / GIB:.2f} GiB for its pools; the config's bytes give "
                         f"{p_s / GIB:.2f} GiB (more than {SGLANG_CROSSCHECK:.0%} apart)"}
    b = min(p_v, p_s) * 9 // 10
    slots = b * state_s // p_s // sb - 1
    tokens = (b - (slots + 1) * sb) // kvb // 64 * 64
    if slots < 1 or tokens < 64:
        return {"error": f"pool too small: B = {b} B gives {slots} state slots and {tokens} tokens"}
    return {"rule": "hybrid", "kv_pool_bytes": b, "kv_tokens": tokens, "state_slots": slots,
            "vllm_pool_bytes": p_v, "sglang_pool_bytes": p_s, "sglang_state_share": round(state_s / p_s, 4),
            "sglang_pool_bytes_at_rule": tokens * kvb + (slots + 1) * sb}


def probe(s0, mid, stack, secs, model_dir):
    s0 = pathlib.Path(s0)
    text = (s0 / f"kv-probe-{stack}-{mid}.log").read_text(errors="replace")
    p = s0 / "kv-probe.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    e = d.setdefault(mid, {})
    e[stack] = parse(stack, text)
    e[f"{stack}_ready_s"] = int(secs)
    cb = config_bytes(json.loads((pathlib.Path(model_dir) / "config.json").read_text()))
    e["config"] = cb
    rc = 0
    if "vllm" in e and "sglang" in e:
        e["result"] = (hybrid_rule(e["vllm"], e["sglang"], cb["kv_bytes_per_token"], cb["state_bytes_per_seq"])
                       if cb["hybrid"] else full_rule(e["vllm"], e["sglang"]))
        if "error" in e["result"]:
            rc = 1
        else:
            e["result"].update(hybrid=cb["hybrid"], kv_bytes_per_token=cb["kv_bytes_per_token"],
                               state_bytes_per_seq=cb["state_bytes_per_seq"])
    p.write_text(json.dumps(d, indent=1))
    shown = {k: e[stack][k] for k in ("pool_gib", "kv_cache_tokens", "max_total_num_tokens", "max_mamba_cache_size")
             if e[stack].get(k) is not None}
    print(f"  {stack} {mid}: {shown}" + (f"; rule: {e['result']}" if "result" in e else ""))
    return rc


def main(argv):
    if not argv:
        sys.exit(__doc__)
    if argv[0] == "config" and len(argv) == 2:
        print(json.dumps(config_bytes(json.loads((pathlib.Path(argv[1]) / "config.json").read_text())), indent=1))
        return 0
    if argv[0] == "parse" and len(argv) == 3 and argv[1] in PATTERNS:
        print(json.dumps(parse(argv[1], pathlib.Path(argv[2]).read_text(errors="replace"))))
        return 0
    if argv[0] == "probe" and len(argv) == 6:
        return probe(*argv[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
