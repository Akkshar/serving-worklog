#!/usr/bin/env python3
"""#7 serving worklog: decide whether one run is VALID (PROTOCOL section 7) and record why in run.json["validity"].

Reads from <run_dir>:
- run.json (written by run.sh) and win.json (written by run.ps1: AC power, campaign check, Windows GPU processes);
- summary.json and requests.jsonl (from client.py);
- win-gpu-mem.csv (gpu-shared-mem.ps1: Windows Dedicated/Shared Usage per adapter at 1 Hz).

Conditions:
1. AC power at start and end.
2. No other compute process on the GPU (WSL nvidia-smi), no campaign process, no Windows app on the dGPU.
3. Cooldown gate met.
4. Every measured request returned exactly the expected prompt and completion tokens.
5. Zero errors or timeouts, warm-up included.
6. Display inactive (Standard mode) and free VRAM at start >= 7914 MiB.
7. No spill while measuring, on the NVIDIA adapter (the one with the largest Dedicated Usage). The measured window
   runs from the end of warm-up to the end of the client (through after/ on a cross-check run). In it:
   - Dedicated Usage stays below 7,800 MiB;
   - Shared Usage stays within 16 MiB of its value at the end of warm-up;
   - that value is at most 160 MiB, the stacks' normal resident level (vLLM ~85, SGLang ~151), so nothing spilled
     at startup is still spilled.
   Startup peaks are recorded but don't decide validity. vLLM's AWQ->Marlin repack on M2 spills ~1.7 GB for ~4 s
   during load.

Usage: validate.py <run_dir>   (exit 0 = VALID, 1 = INVALID)
"""
import csv
import datetime as dt
import json
import pathlib
import sys

DEDICATED_LIMIT_MIB = 7800
SHARED_RISE_MIB = 16
SHARED_RESIDENT_MAX_MIB = 160
FREE_FLOOR_MIB = 7914
T_START_C = 50.0


def epoch(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def main(d):
    d = pathlib.Path(d)
    run = json.loads((d / "run.json").read_text())
    win = json.loads((d / "win.json").read_text()) if (d / "win.json").exists() else {}
    summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
    reqs = [json.loads(l) for l in open(d / "requests.jsonl")] if (d / "requests.jsonl").exists() else []
    after = d / "after"   # cross-check runs: our client again after the native client
    if (after / "requests.jsonl").exists():
        reqs += [json.loads(l) for l in open(after / "requests.jsonl")]
    meas = [r for r in reqs if r["phase"] == "measure"]
    end_wall = summ.get("client_end_wall")
    if (after / "summary.json").exists():
        end_wall = json.loads((after / "summary.json").read_text())["client_end_wall"]
    pre = run.get("preflight", {})
    c = {}

    c["1_ac_power"] = bool(win.get("ac_start")) and bool(win.get("ac_end"))
    c["2_gpu_exclusive"] = (pre.get("compute_apps", "x") == "" and win.get("campaign_free_start") is True
                            and win.get("campaign_free_end") is True and not win.get("win_gpu_apps_start")
                            and not win.get("win_gpu_apps_end"))
    c["3_cooldown_gate"] = pre.get("gate_mean_c", 99) <= T_START_C
    c["4_exact_tokens"] = bool(meas) and all(r["prompt_tokens"] == r["input_len"] and r["completion_tokens"] == r["output_len"]
                                             for r in meas)
    c["5_no_errors"] = bool(reqs) and all(r["status"] == 200 and r["error"] is None for r in reqs) and run.get("client_exit") == 0
    c["6_standard_mode_free_vram"] = pre.get("display_active") == "Disabled" and pre.get("free_mib", 0) >= FREE_FLOOR_MIB

    spill = {"checked": False}
    mem = d / "win-gpu-mem.csv"
    if mem.exists() and summ:
        rows = list(csv.DictReader(open(mem, encoding="utf-8-sig")))
        ded = [r for r in rows if r["counter"] == "dedicated usage"]
        nv = max(ded, key=lambda r: int(r["MiB"]))["adapter"]
        t0 = epoch(run["server_started_utc"])
        w_end, c_end = summ["warmup_end_wall"], end_wall
        series = {}
        for r in rows:
            if r["adapter"] == nv:
                series.setdefault(r["counter"], []).append((epoch(r["timestamp"]), int(r["MiB"])))
        ded, sh = series["dedicated usage"], series["shared usage"]
        ded_meas = [v for t, v in ded if w_end < t <= c_end]
        sh_meas = [v for t, v in sh if w_end < t <= c_end]
        sh_before = [v for t, v in sh if t <= w_end]
        startup_ded = [v for t, v in ded if t0 <= t <= w_end]
        startup_sh = [v for t, v in sh if t0 <= t <= w_end]
        base = sh_before[-1] if sh_before else None
        spill = {"checked": True, "adapter": nv, "samples_measured": len(ded_meas),
                 "dedicated_max_measured_mib": max(ded_meas) if ded_meas else None,
                 "shared_at_warmup_end_mib": base,
                 "shared_max_measured_mib": max(sh_meas) if sh_meas else None,
                 "startup_dedicated_max_mib": max(startup_ded) if startup_ded else None,
                 "startup_shared_max_mib": max(startup_sh) if startup_sh else None}
        c["7_no_spill"] = (bool(ded_meas) and bool(sh_meas) and base is not None
                           and max(ded_meas) < DEDICATED_LIMIT_MIB
                           and max(sh_meas) <= base + SHARED_RISE_MIB
                           and base <= SHARED_RESIDENT_MAX_MIB)
    else:
        c["7_no_spill"] = False

    valid = all(c.values())
    run["validity"] = {"valid": valid, "conditions": c, "spill": spill,
                       "checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    (d / "run.json").write_text(json.dumps(run, indent=1))
    print(("VALID" if valid else "INVALID") + f"  {d.name}")
    for k, v in c.items():
        print(f"  {'ok  ' if v else 'FAIL'} {k}")
    print(f"  spill: {spill}")
    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
