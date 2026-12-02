#!/usr/bin/env python3
"""#7 serving worklog: compare our client with the stack's native benchmark client (PROTOCOL section 4).

Reads <run_dir>/summary.json (ours, before), <run_dir>/after/summary.json (ours, after) and <run_dir>/native.json
(vllm bench serve --save-result, or one JSON line from sglang.benchmark.serving --output-file). Passes if the native
output throughput and median TPOT are each within 5% of the mean of our two runs. Writes crosscheck.json.
Usage: crosscheck.py <run_dir>
"""
import json
import pathlib
import sys

TOL = 0.05


def main(d):
    d = pathlib.Path(d)
    ours = [json.loads((d / p).read_text())["points"][0] for p in ("summary.json", "after/summary.json")]
    text = (d / "native.json").read_text().strip().splitlines()
    nat = json.loads(text[-1])
    keys = {"output_tok_per_s": "output_throughput", "tpot_ms_p50": "median_tpot_ms", "ttft_ms_p50": "median_ttft_ms"}
    rows, ok = {}, True
    for ok_key, nat_key in keys.items():
        mean = sum(o[ok_key] for o in ours) / 2
        n = nat.get(nat_key)
        diff = None if n is None else (n - mean) / mean
        gate = ok_key != "ttft_ms_p50"   # TTFT is shown, not gated (prompt text differs between clients)
        passed = (diff is not None and abs(diff) <= TOL) if gate else None
        ok = ok and (passed is not False)
        rows[ok_key] = {"ours_before": ours[0][ok_key], "ours_after": ours[1][ok_key], "native": n,
                        "diff_vs_mean": None if diff is None else round(diff, 4), "gated": gate, "pass": passed}
    extra = {k: nat.get(k) for k in ("completed", "total_input_tokens", "total_output_tokens", "total_output",
                                     "max_concurrency", "request_throughput") if k in nat}
    res = {"pass": ok, "tolerance": TOL, "metrics": rows, "native_extra": extra,
           "ours_exact": [o["n_exact_tokens"] == o["n"] for o in ours]}
    (d / "crosscheck.json").write_text(json.dumps(res, indent=1))
    print(("PASS" if ok else "FAIL") + f"  cross-check {d.name}")
    for k, r in rows.items():
        print(f"  {k:18s} ours {r['ours_before']} / {r['ours_after']}  native {r['native']}  diff {r['diff_vs_mean']}"
              + ("" if r["gated"] else "  (not gated)"))
    print(f"  native: {extra}")
    if not set(keys.values()) <= set(nat):
        print(f"  native keys available: {sorted(nat)[:60]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
