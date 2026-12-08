#!/usr/bin/env python3
"""#7 serving worklog, E1: batch-1 decode vs the memory-bandwidth roofline (PROTOCOL sections 5, 6, 8).

Input: VALID W3 runs in data/raw (128 input tokens, 512 output, c=1, 32 requests) and data/derived/model-bytes.json
(analysis/weights.py). Per run:
- decode_tok_s = 1000 / TPOT p50 (bench/points.py), the measured batch-1 decode rate;
- roofline ceiling = 358 GB/s / (weight bytes + KV bytes read at the current context), at the start of decode
  (context = 128) and at the end (context = 640), so the fraction is a range (PROTOCOL section 5);
- the weight bytes are PROTOCOL v1.2's bytes read per decode step (no input-embedding table, LM head once; see
  weights.py). v1's on-disk count is computed too and shown next to it for reference (PROTOCOL section 13);
- early / late decode tok/s, within a request: the rate over output tokens 1-65 and over the last 65, from chunk
  arrival times, to show how much decode slows as the context grows. At c=1 each streamed chunk carries one token
  (client.py records each chunk's text length, not a token count), so only requests whose chunk count equals their
  completion tokens are used, and the count is reported;
- first-4 / last-8 decode tok/s, across the run: the median per-request rate (1000 / per-request TPOT) of the first 4
  and of the last 8 of the 32 measured requests. The requests run one after another while the GPU heats, so this
  shows the thermal drift inside a run that the TPOT p50 summarises;
- clocks across the run, from telemetry.csv (nvidia-smi 1 Hz, UTC, parsed as bench/points.py does) over each measured
  request's [send, send + e2e] window: per-request mean SM MHz, mean power and max temperature, and per run the
  median of those over the first 4 and the last 8 requests, the temperature and memory-clock range over all measured
  windows, and the clock-event reason codes seen there (to say which slowdown, if any, was active).
Per cell (model x stack): median of the 3 repeats with the min-max range. Stacks are compared with the section 8 rule.
Writes data/derived/e1.csv (per cell), e1-runs.csv (per run), e1-requests.csv (per request, in send order) and e1.md.

Part 2 (PLATFORM=mi300x, PROTOCOL v1.5 DRAFT; data/raw-mi300x -> data/derived-mi300x), models M2 and M3:
- the bandwidth is the VM's own, measured at step 0 (common.bandwidth(): data/mi300x-step0/bandwidth.json);
- the weight bytes come from the VM's step 0 too (data/mi300x-step0/model-bytes.json, weights.py run by bootstrap.sh),
  so M3's vision tower and MTP head are not counted (weights.py);
- KV bytes per token come from each run's pins, and M3's linear-attention layers add their state, read once and
  written once per step: 2 x state bytes per sequence, a constant at every context;
- telemetry.csv is the harness's amd-smi samples in nvidia-smi's layout: the clock is the GFX clock, and the reason
  codes are AMD's violations mapped onto nvidia-smi's bits (0x40 thermal, 0x08 PROCHOT, 0x04 power limit).
"""
import collections
import csv
import datetime as dt
import json
import statistics
import sys

from common import (DERIVED, KV_BYTES_PER_TOKEN, MODELS, PART2, RAW_NAME, STACKS, STEP0, WORKLOADS, all_runs,
                    bandwidth, compare, fmt, points, repeat_of, short, spread, write_csv)

IN, OUT = WORKLOADS["W3"]
BW, BW_SOURCE = bandwidth()  # part 1: 358 GB/s; part 2: the VM's step-0 measurement
KVB = dict(KV_BYTES_PER_TOKEN)  # part 2: filled from the runs' pins in main()
STATE = {}  # part 2: state bytes read and written per decode step, per hybrid model (2 x state bytes per sequence)
CLK = "GFX" if PART2 else "SM"
METRICS = ["decode_tok_s", "early_tok_s", "late_tok_s", "first4_tok_s", "last8_tok_s", "output_tok_per_s",
           "ttft_ms_p50", "tpot_ms_p50", "tpot_ms_p99", "frac_v1_start", "frac_v1_end", "frac_read_start",
           "frac_read_end", "first4_frac_read_start", "last8_frac_read_end", "throttle_share", "sm_mhz_mean",
           "temp_c_max", "first4_sm_mhz", "last8_sm_mhz", "first4_power_w", "last8_power_w", "measure_temp_c_min",
           "measure_temp_c_max", "measure_mem_mhz_min", "measure_mem_mhz_max"]


def ceiling(weight_bytes, model, ctx):
    return BW / (weight_bytes + ctx * KVB[model] + STATE.get(model, 0))


def span(lo, hi, f):
    a, b = f.format(lo), f.format(hi)
    return a if a == b else f"{a}–{b}"


def telemetry(d):
    """telemetry.csv rows as (t, sm_mhz, mem_mhz, temp_c, power_w, reasons), parsed as bench/points.py's telemetry()
    parses its subset (UTC timestamps; malformed rows skipped)."""
    rows = []
    for r in list(csv.reader(open(d / "telemetry.csv")))[1:]:
        if len(r) < 9:
            continue
        try:
            t = dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()
            rows.append((t, float(r[2].split()[0]), float(r[3].split()[0]), float(r[4]), float(r[1].split()[0]),
                         int(r[7].strip(), 16)))
        except ValueError:
            continue
    return rows


def in_window(tel, r):
    return [s for s in tel if r["send_wall"] <= s[0] <= r["send_wall"] + r["e2e"]]


def per_run(d, run, mb):
    (p,) = points.rows_for(d)  # W3 has a single point, c=1
    recs = [json.loads(l) for l in open(d / "requests.jsonl")]
    ok = sorted((r for r in recs if r["phase"] == "measure" and r["status"] == 200 and r["error"] is None),
                key=lambda r: r["index"])
    tel = telemetry(d)
    win = [in_window(tel, r) for r in ok]
    if any(not w for w in win):
        raise SystemExit(f"{d.name}: a measured request has no telemetry sample in its window")
    sm = [statistics.mean(s[1] for s in w) for w in win]
    pw = [statistics.mean(s[4] for s in w) for w in win]
    allw = list({s[0]: s for w in win for s in w}.values())  # a sample on a shared window edge counts once
    codes = collections.Counter(f"0x{s[5]:x}" for s in allw)
    early, late = [], []
    for r in ok:
        t = [c[0] for c in r["chunks"]]
        if len(t) == r["completion_tokens"]:  # one chunk per token
            early.append(64 / (t[64] - t[0]))
            late.append(64 / (t[-1] - t[-65]))
    rate = [1000 * (r["completion_tokens"] - 1) / ((r["e2e"] - r["chunks"][0][0]) * 1e3) for r in ok]
    m = run["model"]
    dec = 1000 / p["tpot_ms_p50"]
    w1, wr = mb[m]["on_disk_bytes"], mb[m]["read_per_step_bytes"]
    first4, last8 = statistics.median(rate[:4]), statistics.median(rate[-8:])
    return {
        "run_id": d.name, "model": m, "stack": run["stack"], "repeat": repeat_of(d.name),
        "decode_tok_s": dec, "early_tok_s": statistics.median(early), "late_tok_s": statistics.median(late),
        "n_window_requests": len(early), "first4_tok_s": first4, "last8_tok_s": last8,
        "first4_frac_read_start": first4 / ceiling(wr, m, IN), "last8_frac_read_end": last8 / ceiling(wr, m, IN + OUT),
        "output_tok_per_s": p["output_tok_per_s"], "ttft_ms_p50": p["ttft_ms_p50"], "tpot_ms_p50": p["tpot_ms_p50"],
        "tpot_ms_p99": p["tpot_ms_p99"],
        "frac_v1_start": dec / ceiling(w1, m, IN), "frac_v1_end": dec / ceiling(w1, m, IN + OUT),
        "frac_read_start": dec / ceiling(wr, m, IN), "frac_read_end": dec / ceiling(wr, m, IN + OUT),
        "throttle_share": p["throttle_share"], "sm_mhz_mean": p["sm_mhz_mean"], "temp_c_max": p["temp_c_max"],
        "first4_sm_mhz": statistics.median(sm[:4]), "last8_sm_mhz": statistics.median(sm[-8:]),
        "first4_power_w": statistics.median(pw[:4]), "last8_power_w": statistics.median(pw[-8:]),
        "measure_temp_c_min": min(s[3] for s in allw), "measure_temp_c_max": max(s[3] for s in allw),
        "measure_mem_mhz_min": min(s[2] for s in allw), "measure_mem_mhz_max": max(s[2] for s in allw),
        "measure_samples": len(allw), "measure_reasons": " ".join(f"{k}:{v}" for k, v in sorted(codes.items())),
        "chunks_per_request_mean": p["chunks_per_request_mean"],
        "_requests": [{"run_id": d.name, "model": m, "stack": run["stack"], "repeat": repeat_of(d.name),
                       "order": i + 1, "request_index": r["index"], "decode_tok_s": rt,
                       "ttft_ms": r["chunks"][0][0] * 1e3, "sm_mhz_mean": s, "power_w_mean": w,
                       "temp_c_max": max(x[3] for x in tw), "telemetry_samples": len(tw)}
                      for i, (r, rt, s, w, tw) in enumerate(zip(ok, rate, sm, pw, win))],
    }


def main():
    mb = json.loads(((STEP0 if PART2 else DERIVED) / "model-bytes.json").read_text())
    w3 = [(d, r) for d, r in all_runs() if r["workload"] == "W3" and r.get("validity", {}).get("valid")
          and not r.get("knob")]  # E4/E5 knob runs (PROTOCOL v1.3) are not E1 data
    if PART2:  # KV and state bytes from each run's pins; every run of a model must agree
        for d, r in w3:
            pm = r["pins"]["models"][r["model"]]
            kvb, st = pm["kv_bytes_per_token"], 2 * pm["state_bytes_per_seq"] if pm.get("hybrid") else 0
            if KVB.setdefault(r["model"], kvb) != kvb or STATE.setdefault(r["model"], st) != st:
                raise SystemExit(f"{d.name}: pinned KV or state bytes differ from another {r['model']} run")
    runs = [per_run(d, r, mb) for d, r in w3]
    reqs = [q for r in runs for q in r.pop("_requests")]
    write_csv(DERIVED / "e1-runs.csv", runs)
    write_csv(DERIVED / "e1-requests.csv", reqs)  # per measured request, in send order: the thermal-drift view
    cells = []
    for m in MODELS:
        for s in STACKS:
            rs = sorted((r for r in runs if r["model"] == m and r["stack"] == s), key=lambda r: r["repeat"])
            row = {"model": m, "stack": s, "n_runs": len(rs), "run_ids": " ".join(r["run_id"] for r in rs)}
            for k in METRICS:
                row[k], row[k + "_min"], row[k + "_max"] = spread([r[k] for r in rs])
            cells.append(row)
    write_csv(DERIVED / "e1.csv", cells)

    L = ["# E1 on MI300X: batch-1 decode vs the bandwidth roofline" if PART2 else
         "# E1: batch-1 decode vs the bandwidth roofline", "",
         f"Generated by `analysis/e1.py` from the VALID W3 runs in `{RAW_NAME}` (v1 client). W3 = 128 input tokens, "
         "512 output, c=1, 32 requests per run. Each value is the median of 3 runs, with the min–max range in "
         "brackets. Decode tok/s = 1000 / TPOT p50."
         + (" A cell the uptime limit left with fewer than 3 VALID runs is marked short, with n, and section 8's rule "
            "isn't applied to it (PROTOCOL v1.5, 10.10)." if PART2 else ""), "",
         f"## Ceilings ({BW / 1e9:,.0f} GB/s ÷ bytes per decode step)", ""]
    if PART2:
        L += [f"Bandwidth: {BW / 1e9:,.1f} GB/s, {BW_SOURCE}.", ""]
    st_h, st_c = (" State per step |", "---|") if PART2 else ("", "")
    L += [f"| Model | Weights read per step (v1.2) | KV per token |{st_h} Ceiling v1.2, start → end of decode "
          "| For reference: weights on disk (v1) | Ceiling v1, start → end |", f"|---|---|---|{st_c}---|---|---|"]
    for m in MODELS:
        if m not in KVB or m not in mb:
            L.append(f"| {m} | no VALID W3 run or no model bytes yet |")
            continue
        w1, wr = mb[m]["on_disk_bytes"], mb[m]["read_per_step_bytes"]
        st = f" {STATE.get(m, 0) / 1e9:.3f} GB |" if PART2 else ""
        L.append(f"| {m} | {wr / 1e9:.3f} GB | {KVB[m]:,} B |{st} "
                 f"{ceiling(wr, m, IN):.1f} → {ceiling(wr, m, IN + OUT):.1f} tok/s | {w1 / 1e9:.3f} GB | "
                 f"{ceiling(w1, m, IN):.1f} → {ceiling(w1, m, IN + OUT):.1f} tok/s |")
    L += ["", "PROTOCOL v1.2 (section 13): a decode step reads every weight tensor except the input-embedding table "
          "(one row of it), with the LM head once. v1 counted every tensor on disk, which put M1 above 100 %."]
    if PART2:
        L += ["", "Part 2 (PROTOCOL v1.5 draft): M3's vision tower and multi-token-prediction head aren't read by a text "
              "decode step, so they are left out of the bytes read (they are in the on-disk figure). M3's "
              "linear-attention layers read and write their recurrent state once per step: 2 × the state bytes per "
              "sequence, the same at every context. The weight bytes are from the VM's step 0 "
              "(`data/mi300x-step0/model-bytes.json`)."]
    L += ["", "## Measured", "",
          "| Model | Stack | Decode tok/s | % of ceiling, v1.2 (start → end) | For reference: % of ceiling, v1 "
          "| Within a request: early → late tok/s | Across the run: first 4 → last 8 requests, tok/s "
          f"| TTFT p50 ms | Throttled share | Mean {CLK} MHz |",
          "|---|---|---|---|---|---|---|---|---|---|"]

    def rng(c, k, nd=1, pct=False):
        f = 100 if pct else 1
        return f"{fmt(c[k] * f, nd)} [{fmt(c[k + '_min'] * f, nd)}–{fmt(c[k + '_max'] * f, nd)}]"

    for c in cells:
        if c["n_runs"] == 0:  # part 2, while E1's runs aren't all in
            L.append(f"| {c['model']} | {c['stack']} | no VALID run yet |")
            continue
        mark = f" (short, n = {c['n_runs']})" if short(c["n_runs"]) else ""
        L.append(f"| {c['model']} | {c['stack']}{mark} | {rng(c, 'decode_tok_s')} | "
                 f"{c['frac_read_start'] * 100:.1f} → {c['frac_read_end'] * 100:.1f} % | "
                 f"{c['frac_v1_start'] * 100:.1f} → {c['frac_v1_end'] * 100:.1f} % | "
                 f"{c['early_tok_s']:.1f} → {c['late_tok_s']:.1f} | {c['first4_tok_s']:.1f} → {c['last8_tok_s']:.1f} | "
                 f"{rng(c, 'ttft_ms_p50')} | "
                 f"{c['throttle_share']:.2f} | {c['sm_mhz_mean']:,.0f} |")
    codes_note = ("Reason codes are amd-smi's violation flags in nvidia-smi's bits (0x40 = thermal, 0x08 = PROCHOT, "
                  "0x04 = power limit; harness/amd_telemetry.py) with their sample counts, summed over the 3 runs."
                  if PART2 else
                  "Reason codes are nvidia-smi `clocks_event_reasons` (0x20 = SW thermal slowdown) with their sample "
                  "counts, summed over the 3 runs.")
    L += ["", "## Clocks across the run", "",
          f"Per measured request's window (telemetry at 1 Hz): {CLK} clock and power are the median over the first 4 "
          "and the last 8 of the 32 requests (median of 3 runs); temperature and memory clock are the range over every "
          "measured window of all 3 runs. " + codes_note, "",
          f"| Model | Stack | {CLK} MHz, first 4 → last 8 | Power W, first 4 → last 8 | Temperature °C | Memory MHz "
          "| Reason codes (samples) |", "|---|---|---|---|---|---|---|"]
    for c in cells:
        if c["n_runs"] == 0:
            L.append(f"| {c['model']} | {c['stack']} | no VALID run yet |")
            continue
        rs = [r for r in runs if r["model"] == c["model"] and r["stack"] == c["stack"]]
        codes = collections.Counter()
        for r in rs:
            for kv in r["measure_reasons"].split():
                k, v = kv.split(":")
                codes[k] += int(v)
        L.append(f"| {c['model']} | {c['stack']} | {c['first4_sm_mhz']:,.0f} → {c['last8_sm_mhz']:,.0f} | "
                 f"{c['first4_power_w']:.1f} → {c['last8_power_w']:.1f} | "
                 f"{span(c['measure_temp_c_min_min'], c['measure_temp_c_max_max'], '{:.0f}')} | "
                 f"{span(c['measure_mem_mhz_min_min'], c['measure_mem_mhz_max_max'], '{:,.0f}')} | "
                 f"{', '.join(f'{k} ({v:,})' for k, v in sorted(codes.items()))} |")
    L += ["", "## vLLM vs SGLang (PROTOCOL section 8: > 10 % apart and ranges don't overlap)", ""]
    for m in MODELS:
        a = [r for r in runs if r["model"] == m and r["stack"] == "vllm"]
        b = [r for r in runs if r["model"] == m and r["stack"] == "sglang"]
        for k, hib, label in (("decode_tok_s", True, "decode tok/s"), ("ttft_ms_p50", False, "TTFT p50")):
            if not (a and b):  # part 2, while E1's runs aren't all in
                L.append(f"- {m} {label}: no data on {'both stacks' if not (a or b) else 'one stack'} yet")
                continue
            if short(len(a), len(b)):
                L.append(f"- {m} {label}: short ({len(a)} vLLM and {len(b)} SGLang VALID runs): not compared")
                continue
            w, ratio = compare([r[k] for r in a], [r[k] for r in b], hib)
            verdict = "no clear difference" if w is None else f"{'vLLM' if w == 'a' else 'SGLang'} better"
            L.append(f"- {m} {label}: {verdict} (ratio of medians {fmt(ratio, 3)})")
    L += ["", "Run ids per cell are in `e1.csv`; per-run values in `e1-runs.csv`.", ""]
    (DERIVED / "e1.md").write_text("\n".join(L))
    print(f"e1: {len(runs)} VALID W3 runs -> e1.csv, e1-runs.csv, e1.md")
    return 0 if len(runs) == 12 else 1


if __name__ == "__main__":
    sys.exit(main())
