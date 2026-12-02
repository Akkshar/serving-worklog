#!/usr/bin/env python3
"""#7 serving worklog: recompute per-point metrics from raw requests.jsonl (PROTOCOL section 5), independently of
client.py's own summary. Results in the write-up come from this script (via data/derived), never from summary.json.

Usage:
  points.py <run_dir> [<run_dir> ...]        print one row per (run, point) and compare with summary.json
  points.py --csv out.csv <run_dir> ...      also write the rows as CSV

Definitions (PROTOCOL section 5):
- TTFT: send to first chunk carrying a choice.
- TPOT: (e2e - TTFT) / (completion_tokens - 1), per request.
- ITL: gaps between consecutive chunks.
- Throughput: output tokens / (last finish - first send) over the point's measured requests.
- Goodput: requests/s meeting both per-request SLOs (TTFT, TPOT) for the workload.
Percentiles use numpy's default (linear) interpolation.

Thermal context per point, from telemetry.csv (nvidia-smi 1 Hz, UTC) over the point's window:
- throttle_share: fraction of samples whose clocks_event_reasons include SW thermal (0x20), HW slowdown (0x8),
  HW thermal (0x40) or HW power brake (0x80);
- sm_mhz_mean and temp_c_max.
"""
import csv
import datetime as dt
import json
import pathlib
import sys

import numpy as np

SLO = {"W1": (1000, 50), "W2": (2000, 50), "W3": (1000, 50), "W4": (1000, 50)}
THROTTLE_BITS = 0x20 | 0x08 | 0x40 | 0x80


def telemetry(d):
    rows = []
    p = d / "telemetry.csv"
    if not p.exists():
        return rows
    for r in list(csv.reader(open(p)))[1:]:
        if len(r) < 9:
            continue
        try:
            t = dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()
            rows.append((t, float(r[2].split()[0]), float(r[4]), int(r[7].strip(), 16)))
        except ValueError:
            continue
    return rows


def rows_for(run_dir):
    d = pathlib.Path(run_dir)
    run = json.loads((d / "run.json").read_text())
    wl = run["workload"]
    recs = [json.loads(l) for l in open(d / "requests.jsonl")]
    tel = telemetry(d)
    out = []
    for point in dict.fromkeys(r["point"] for r in recs if r["phase"] == "measure"):
        rs = [r for r in recs if r["phase"] == "measure" and r["point"] == point]
        ok = [r for r in rs if r["status"] == 200 and r["error"] is None and r["chunks"]]
        t_a, t_b = min(r["send_wall"] for r in rs), max(r["send_wall"] + r["e2e"] for r in rs)
        dur = t_b - t_a
        win = [s for s in tel if t_a <= s[0] <= t_b]
        ttft = np.array([r["chunks"][0][0] * 1e3 for r in ok])
        tpot = np.array([(r["e2e"] - r["chunks"][0][0]) * 1e3 / (r["completion_tokens"] - 1) for r in ok])
        itl = np.array([(b[0] - a[0]) * 1e3 for r in ok for a, b in zip(r["chunks"], r["chunks"][1:])])
        s_ttft, s_tpot = SLO[wl]
        good = int(np.sum((ttft <= s_ttft) & (tpot <= s_tpot)))
        out.append({
            "run_id": d.name, "stack": run["stack"], "model": run["model"], "workload": wl, "point": point,
            "valid": run.get("validity", {}).get("valid"), "n": len(rs), "n_ok": len(ok),
            "exact": all(r["prompt_tokens"] == r["input_len"] and r["completion_tokens"] == r["output_len"] for r in ok),
            "duration_s": round(dur, 3),
            "output_tok_per_s": round(sum(r["completion_tokens"] for r in ok) / dur, 2),
            "goodput_req_per_s": round(good / dur, 3),
            "ttft_ms_p50": round(float(np.percentile(ttft, 50)), 3), "ttft_ms_p99": round(float(np.percentile(ttft, 99)), 3),
            "tpot_ms_p50": round(float(np.percentile(tpot, 50)), 3), "tpot_ms_p99": round(float(np.percentile(tpot, 99)), 3),
            "itl_ms_p50": round(float(np.percentile(itl, 50)), 3), "itl_ms_p99": round(float(np.percentile(itl, 99)), 3),
            "chunks_per_request_mean": round(float(np.mean([len(r["chunks"]) for r in ok])), 2),
            "telemetry_samples": len(win),
            "throttle_share": round(sum(1 for s in win if s[3] & THROTTLE_BITS) / len(win), 3) if win else None,
            "sm_mhz_mean": round(float(np.mean([s[1] for s in win])), 0) if win else None,
            "temp_c_max": max(s[2] for s in win) if win else None,
        })
    # independent check against the client's own summary
    summ = json.loads((d / "summary.json").read_text())
    for row in out:
        sp = next((p for p in summ["points"] if p["point"] == row["point"]), None)
        keys = ("output_tok_per_s", "ttft_ms_p50", "ttft_ms_p99", "tpot_ms_p50", "tpot_ms_p99", "itl_ms_p50", "goodput_req_per_s")
        bad = [k for k in keys if sp is None or abs(sp[k] - row[k]) > 1e-6 + 1e-6 * abs(row[k])]
        row["matches_client_summary"] = not bad
    return out


def main(argv):
    out_csv = None
    if argv and argv[0] == "--csv":
        out_csv, argv = argv[1], argv[2:]
    rows = [r for d in argv for r in rows_for(d)]
    cols = ["run_id", "point", "valid", "n", "exact", "output_tok_per_s", "ttft_ms_p50", "tpot_ms_p50", "tpot_ms_p99",
            "itl_ms_p50", "goodput_req_per_s", "throttle_share", "sm_mhz_mean", "temp_c_max", "matches_client_summary"]
    print("\t".join(cols))
    for r in rows:
        print("\t".join(str(r[c]) for c in cols))
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0 if all(r["matches_client_summary"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
