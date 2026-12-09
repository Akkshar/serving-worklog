#!/usr/bin/env python3
"""#7 part 2 (MI300X), PROTOCOL v1.4: decide whether one run on the native-Linux VM is VALID and record why in
run.json["validity"]. The laptop's bench/validate.py with the conditions mi300x/PLAN.md maps onto a datacenter GPU;
4 and 5 are the same code.

Reads from <run_dir>: run.json (run-linux.sh), summary.json and requests.jsonl (client.py), telemetry-amd.jsonl
(amd_telemetry.py log) and server.log.

Conditions:
1. n/a: a datacenter VM has no battery. Recorded as true, with "1_note".
2. No other process on the GPU (amd-smi process) and no other container, before the server starts and after it stops.
   A process list amd-smi couldn't read counts as not clean.
3. Cooldown gate met: the mean of the last 10 gate-sensor samples <= the pinned idle_c + gate_margin_c.
4. Every measured request returned exactly the expected prompt and completion tokens.
5. Zero errors or timeouts, warm-up included, and client exit 0.
6. Free VRAM at start >= the pinned step-0 free VRAM - free_margin_mib.
7. VRAM headroom while measuring. The measured window runs from the end of warm-up to the end of the client. In it:
   - VRAM used stays below total - vram_headroom_mib (pinned) in every sample;
   - at least one sample has a reading.
   This replaces the laptop's WSL2 spill check: native Linux has no silent spill to host memory, so the risk is the
   stack running out of VRAM, not slowing down.
   Reported, not decided on:
   - the stack's own out-of-memory and preemption log lines;
   - the samples with an active thermal or PROCHOT violation (the bits points.py counts);
   - those with an active PPT (power-limit) violation.

Usage: validate_linux.py <run_dir>   (exit 0 = VALID, 1 = INVALID)
"""
import datetime as dt
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # amd_telemetry, under python -I too
import amd_telemetry as at  # noqa: E402

COUNTED_BITS = at.BIT_THERMAL | at.BIT_PROCHOT
# Lines that mean the stack ran short of KV memory or GPU memory. Counted and kept (first 5) in run.json; they don't
# decide validity, since a preempting run still returned every token (conditions 4 and 5 hold it to that).
LOG_PATTERNS = {
    "oom": re.compile(r"out of memory|OutOfMemoryError|hipErrorOutOfMemory|CUDA error: out of memory", re.I),
    "preempt": re.compile(r"preempt|retract", re.I),
}


def main(d):
    d = pathlib.Path(d)
    run = json.loads((d / "run.json").read_text())
    summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
    reqs = [json.loads(l) for l in open(d / "requests.jsonl")] if (d / "requests.jsonl").exists() else []
    meas = [r for r in reqs if r["phase"] == "measure"]
    pins = run.get("pins", {})
    pre, post = run.get("preflight", {}), run.get("post", {})
    c = {}

    c["1_ac_power"] = True
    c["2_gpu_exclusive"] = (pre.get("gpu_processes") == [] and pre.get("containers") == []
                            and post.get("gpu_processes") == [] and post.get("containers") == [])
    threshold = pins.get("idle_c", 0) + pins.get("gate_margin_c", 0) if isinstance(pins.get("idle_c"), (int, float)) else None
    c["3_cooldown_gate"] = threshold is not None and pre.get("gate_mean_c", 999) <= threshold
    c["4_exact_tokens"] = bool(meas) and all(r["prompt_tokens"] == r["input_len"] and r["completion_tokens"] == r["output_len"]
                                             for r in meas)
    c["5_no_errors"] = bool(reqs) and all(r["status"] == 200 and r["error"] is None for r in reqs) and run.get("client_exit") == 0
    floor = (pins["free_vram_step0_mib"] - pins["free_margin_mib"]
             if isinstance(pins.get("free_vram_step0_mib"), (int, float)) else None)
    c["6_free_vram"] = floor is not None and (pre.get("free_mib") or 0) >= floor

    vram = {"checked": False}
    samples = at.read_samples(d / "telemetry-amd.jsonl")
    if samples and summ:
        w_end, c_end = summ["warmup_end_wall"], summ["client_end_wall"]
        t0 = dt.datetime.fromisoformat(run["server_started_utc"].replace("Z", "+00:00")).timestamp()
        in_meas = [r for t, r in samples if w_end < t <= c_end]
        used = [r["vram_used_mib"] for r in in_meas if r["vram_used_mib"] is not None]
        totals = [r["vram_total_mib"] for _, r in samples if r["vram_total_mib"] is not None]
        total = max(totals) if totals else pre.get("total_mib")
        limit = total - pins.get("vram_headroom_mib", 1024) if total else None
        startup = [r["vram_used_mib"] for t, r in samples if t0 <= t <= w_end and r["vram_used_mib"] is not None]
        vram = {"checked": True, "samples_measured": len(in_meas), "samples_with_vram": len(used),
                "total_mib": total, "limit_mib": limit,
                "used_max_measured_mib": max(used) if used else None,
                "startup_used_max_mib": max(startup) if startup else None,
                "samples_counted_throttle": sum(1 for r in in_meas if r["throttle_bits"] & COUNTED_BITS),
                "samples_power_limited": sum(1 for r in in_meas if r["throttle_bits"] & at.BIT_PPT),
                "violations_seen": sorted({v for r in in_meas for v in r["violations_active"]})}
        c["7_vram_headroom"] = bool(used) and limit is not None and max(used) < limit
    else:
        c["7_vram_headroom"] = False

    log = {}
    if (d / "server.log").exists():
        lines = (d / "server.log").read_text(errors="replace").splitlines()
        for k, pat in LOG_PATTERNS.items():
            hits = [l for l in lines if pat.search(l)]
            log[k] = {"count": len(hits), "first": [h[:300] for h in hits[:5]]}

    valid = all(c.values())
    run["validity"] = {"valid": valid, "conditions": c, "1_note": "n/a on a datacenter VM", "vram": vram,
                       "server_log": log, "checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    (d / "run.json").write_text(json.dumps(run, indent=1))
    print(("VALID" if valid else "INVALID") + f"  {d.name}")
    for k, v in c.items():
        print(f"  {'ok  ' if v else 'FAIL'} {k}")
    print(f"  vram: {vram}")
    print(f"  server log: " + ", ".join(f"{k} {v['count']}" for k, v in log.items()))
    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
