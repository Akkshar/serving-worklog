#!/usr/bin/env python3
"""Check the E4/E5 plumbing -Test runs made by diag/test-e4e5.ps1 (data/test, knob runs with run ids after --since).

Per run, PROTOCOL v1.3's knob-evidence rule, as E4/E5's analysis will apply it:
- run.json: experiment and knob recorded, kv_tokens = the knob's KV size (7,936, or 4,224 for kv-4224);
- server.log: the KV size the server actually allocated equals kv_tokens (vLLM "GPU KV cache size: N tokens",
  SGLang "KV Cache is allocated. dtype: D, #tokens: N"), and every pattern listed for the knob below matches (the
  resolved arguments: vLLM's "non-default args" dict, SGLang's server_args dict; plus the attention backend and the
  KV dtype where the knob changes them);
- the verdict and any failed validity conditions; client exit; per point the request count, errors, exact tokens;
- context: the attention backend each server logged; vLLM's CUDA-graph memory, SGLang's free memory after graph
  capture; validate.py's Dedicated Usage peaks (startup and measured window) and Shared Usage, so the margin to
  condition 7's 7,800 MiB shows (condition 7 itself decides);
- environment (v1.3): the driver (must be 621.47), WSL's RAM, and swap in use at the start and end of the run;
- prefix-cache use, reported, not required: SGLang's #cached-token per prefill batch, vLLM's prefix cache hit rate.
The patterns come from the v1.2 logs' formats (E2's M2 W1 server.log); a test can correct a pattern (plumbing), never a
knob's value. No timing or throughput is printed: -Test runs are not results.
Run with the vLLM venv's python (bench/points.py needs numpy).
Usage: check-e4e5-test.py --since 20261207T010000Z [--dir ~/serving-worklog/data/test]
"""
import argparse
import json
import pathlib
import re
import sys

R = pathlib.Path.home() / "serving-worklog"
sys.path.insert(0, str(R / "bench"))
import points  # noqa: E402

N_M2 = 7936
KV = {"kv-4224": 4224, "kv-half": N_M2 // 2}  # kv-half: the planned value, tested once (2026-12-07 12:50)
VLLM_ARGS = r"non-default args: \{.*"
SGL_ARGS = r"server_args=\{.*"
EVIDENCE = {
    ("vllm", "default"): [],
    ("sglang", "default"): [],
    ("vllm", "kv-4224"): [VLLM_ARGS + r"'kv_cache_memory_bytes': 242221056\b"],
    ("sglang", "kv-4224"): [SGL_ARGS + r"'max_total_tokens': 4224\b"],
    ("vllm", "kv-half"): [VLLM_ARGS + r"'kv_cache_memory_bytes': 227540992\b"],
    ("sglang", "kv-half"): [SGL_ARGS + r"'max_total_tokens': 3968\b"],
    ("vllm", "maxseqs-15"): [VLLM_ARGS + r"'max_num_seqs': 15\b"],
    ("sglang", "maxseqs-15"): [SGL_ARGS + r"'max_running_requests': 15\b", r"max_running_requests=15\b"],
    ("vllm", "chunk-1024"): [VLLM_ARGS + r"'max_num_batched_tokens': 1024\b"],
    ("sglang", "chunk-1024"): [SGL_ARGS + r"'chunked_prefill_size': 1024\b", r"chunked_prefill_size=1024\b"],
    ("vllm", "chunk-4096"): [VLLM_ARGS + r"'max_num_batched_tokens': 4096\b"],
    ("sglang", "chunk-4096"): [SGL_ARGS + r"'chunked_prefill_size': 4096\b", r"chunked_prefill_size=4096\b"],
    ("vllm", "graphs-8"): [VLLM_ARGS + r"'max_cudagraph_capture_size': 8\b"],
    ("sglang", "graphs-64"): [SGL_ARGS + r"'cuda_graph_max_bs_decode': 64\b",
                              r"Capture target decode CUDA graph end\. bs=\[[^\]]*\b64\]"],
    # vLLM 0.34.0 logs an explicitly chosen backend as "Using AttentionBackendEnum.FLASHINFER backend." (plumbing
    # test 2026-12-07; the draft expected "Using FLASHINFER attention backend", the auto-selection line's wording).
    ("vllm", "attn-flashinfer"): [r"Using AttentionBackendEnum\.FLASHINFER backend"],
    ("vllm", "fp8-kv"): [VLLM_ARGS + r"'kv_cache_dtype': 'fp8_e4m3'", r"kv_cache_dtype=fp8_e4m3\b",
                         r"Using AttentionBackendEnum\.FLASHINFER backend",
                         r"FlashInfer resolved query dtypes: .*kv_cache_dtype=torch\.float8_e4m3fn",
                         VLLM_ARGS + r"'kv_cache_memory_bytes': 227540992\b"],
    ("sglang", "fp8-kv"): [SGL_ARGS + r"'kv_cache_dtype': 'fp8_e4m3'", r"KV Cache is allocated\. dtype: torch\.float8_e4m3"],
    ("vllm", "prefix-off"): [r"enable_prefix_caching=False\b"],
    ("sglang", "prefix-off"): [SGL_ARGS + r"'disable_radix_cache': True\b"],
}
# The frozen defaults a knob run must NOT show (so a stray flag can't pass as the default).
DEFAULT_ATTN = {"vllm": r"Using FLASH_ATTN attention backend", "sglang": r"Attention backend not specified\. Use flashinfer"}

ap = argparse.ArgumentParser()
ap.add_argument("--since", required=True, help="UTC run-id timestamp, e.g. 20261207T010000Z")
ap.add_argument("--dir", default=str(R / "data/test"), help="parent of the run folders (default data/test)")
a = ap.parse_args()
runs = []
for d in sorted(pathlib.Path(a.dir).glob("*-M2-*-E[45]-*-r1")):
    if d.name[:16] >= a.since and (d / "run.json").exists():
        runs.append(d)
if not runs:
    sys.exit(f"no E4/E5 knob test runs since {a.since}")


def kv_logged(stack, log):
    if stack == "vllm":
        m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", log)
        return [int(x.replace(",", "")) for x in m], None
    m = re.findall(r"KV Cache is allocated\. dtype: (\S+), #tokens: (\d+)", log)
    return [int(n) for _, n in m], (m[0][0] if m else None)


ok_all, n_ok = True, 0
for d in runs:
    run = json.loads((d / "run.json").read_text())
    s, knob, exp = run.get("stack"), run.get("knob"), run.get("experiment")
    log = (d / "server.log").read_text(errors="replace") if (d / "server.log").exists() else ""
    v = run.get("validity", {})
    bad = [k for k, x in v.get("conditions", {}).items() if not x]
    want = KV.get(knob, N_M2)
    kvs, dtype = kv_logged(s, log)
    ev = EVIDENCE.get((s, knob))
    problems = []
    if not (exp and knob):
        problems.append("run.json lacks experiment/knob")
    if run.get("kv_tokens") != want:
        problems.append(f"run.json kv_tokens {run.get('kv_tokens')} != {want}")
    if kvs != [want]:
        problems.append(f"server logged KV tokens {kvs or 'none'} != [{want}]")
    if ev is None:
        problems.append(f"no evidence patterns for ({s}, {knob})")
    else:
        for pat in ev:
            if not re.search(pat, log):
                problems.append(f"missing in server.log: {pat}")
    if knob not in ("attn-flashinfer", "fp8-kv") and not re.search(DEFAULT_ATTN[s], log):
        problems.append(f"default attention backend line not found: {DEFAULT_ATTN[s]}")
    if not v.get("valid"):
        problems.append("INVALID" + (f" (failed: {', '.join(bad)})" if bad else " (no verdict)"))
    if run.get("client_exit") != 0:
        problems.append(f"client exit {run.get('client_exit')}")
    print(f"{d.name}: {exp}:{knob} on {s}, {run.get('workload')}; "
          f"{'VALID' if v.get('valid') else 'INVALID'}; ready {run.get('server_ready_s')} s; KV logged {kvs}"
          + (f" ({dtype})" if dtype else ""))
    if (d / "requests.jsonl").exists() and (d / "summary.json").exists():
        recs = [json.loads(l) for l in open(d / "requests.jsonl")]
        for p in points.rows_for(d):
            rs = [r for r in recs if r["phase"] == "measure" and r["point"] == p["point"]]
            errs = sum(r["status"] != 200 or r["error"] is not None for r in rs)
            print(f"  {p['point']}: n {p['n']}, errors {errs}, exact {p['exact']}, points.py = summary: "
                  f"{p['matches_client_summary']}")
            if errs or not p["exact"] or not p["matches_client_summary"]:
                problems.append(f"{p['point']}: errors {errs}, exact {p['exact']}")
    else:
        problems.append("no requests.jsonl / summary.json (server didn't serve)")
    mem = []
    if s == "vllm":
        mem += re.findall(r"Graph capturing finished in [\d.]+ secs?, took ([\d.]+ GiB)", log)[:1]
    else:
        mem += [f"avail after decode graphs {x}" for x in re.findall(r"Capture target decode CUDA graph end\..*avail mem=([\d.]+ GB)", log)[:1]]
        mem += [f"decode graph bs {x}" for x in re.findall(r"Capture target decode CUDA graph end\. bs=(\[[^\]]*\])", log)[:1]]
    pf, po = run.get("preflight", {}), run.get("post", {})
    print(f"  environment: driver {pf.get('driver_version')}, host RAM {pf.get('host_mem_total_mib')} MiB, swap used "
          f"{pf.get('swap_used_mib')} -> {po.get('swap_used_mib')} of {pf.get('swap_total_mib')} MiB")
    if pf.get("driver_version") != "621.47":
        problems.append(f"driver {pf.get('driver_version')} is not 621.47")
    sp = v.get("spill", {})
    print(f"  memory: {', '.join(mem) or 'no graph line'}; Dedicated Usage peak startup "
          f"{sp.get('startup_dedicated_max_mib')} / measured {sp.get('dedicated_max_measured_mib')} MiB; Shared at "
          f"warm-up end {sp.get('shared_at_warmup_end_mib')}, measured max {sp.get('shared_max_measured_mib')} MiB")
    if s == "vllm":
        attn = set(re.findall(r"Using (?:AttentionBackendEnum\.)?(\w+) (?:attention )?backend", log))
    else:
        attn = {a or b for a, b in re.findall(r"Use (\w+) backend by default|'attention_backend': '(\w+)'", log)}
    print(f"  attention backend logged: {sorted(attn) or 'none'}")
    if run.get("workload") == "W4":
        if s == "sglang":
            cached = [int(x) for x in re.findall(r"Prefill batch,.*#cached-token: (\d+)", log)]
            print(f"  prefix: {len(cached)} prefill batches, {sum(c > 0 for c in cached)} with cached tokens, "
                  f"max #cached-token {max(cached) if cached else 'n/a'}")
        else:
            hits = re.findall(r"Prefix cache hit rate: ([\d.]+)%", log)
            print(f"  prefix: {len(hits)} stats lines, hit rate max {max(map(float, hits)) if hits else 'n/a'} %")
    for pr in problems:
        print(f"  PROBLEM: {pr}")
    ok_all &= not problems
    n_ok += not problems
print(f"{n_ok}/{len(runs)} runs pass every check" + (": ALL CHECKS PASS" if ok_all else ""))
sys.exit(0 if ok_all else 1)
