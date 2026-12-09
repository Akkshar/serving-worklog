#!/usr/bin/env python3
"""#7 part 2 (MI300X), PROTOCOL v1.4: amd-smi telemetry for the Linux runner. Reads amd-smi only; never changes a
GPU setting. Standard library only, so it runs on the VM's system python3.

Subcommands:
  snapshot                 one JSON object: ROCm and driver versions, VRAM total/used/free (MiB), temperatures, GFX
                           activity, and the processes amd-smi lists on the GPU (None if that couldn't be read).
                           run-linux.sh's preflight and post-run checks, and watchdog.sh, use it
  log <run_dir>            sample `amd-smi metric` once a second until SIGTERM, writing
                             telemetry-amd.jsonl  every sample exactly as amd-smi printed it, with its UTC time and how
                                                  long the call took (the raw record; validate_linux.py reads it)
                             telemetry.csv        the same samples in the nvidia-smi CSV layout that the laptop's
                                                  bench/points.py reads (NORMALIZED below), so the per-point metrics and
                                                  their thermal context come from the same code as part 1
  gate <jsonl> --threshold C [--sensor S] [--window 10] [--timeout 1800] [--since EPOCH]
                           the cooldown gate (condition 3): wait until the mean of the last <window> samples of the gate
                           sensor, taken after --since, is <= C. Prints "<mean> <wait_s>"; exit 0, or 4 on timeout
  check <metric.json> [--sensor S]
                           which fields resolve in a saved `amd-smi metric --json` output. Exit 1 if the gate sensor,
                           VRAM used/total or the GFX clock don't. bootstrap.sh runs it in the VM's first minutes

amd-smi's JSON layout has changed between ROCm releases, and it hasn't been seen on a real MI300X here yet. So every
field is looked up through a list of candidate key paths (FIELDS), matched case-insensitively. Values may be plain
numbers, "N/A", strings with units, or {"value": x, "unit": u}. A field nothing matches is None and shows up in
`check`; it is never guessed. The paths below come from AMD's amd-smi documentation and output examples for ROCm 6.x;
`check` on the VM is what confirms them.

NORMALIZED (telemetry.csv), one row per sample, the columns points.py reads by position:
  0 timestamp (UTC, %Y/%m/%d %H:%M:%S.%f)   1 socket power [W]   2 GFX clock [MHz] (points.py: sm_mhz_mean)
  3 memory clock [MHz]   4 temperature: the gate sensor (points.py: temp_c_max)   5 VRAM used [MiB]
  6 GFX activity [%]   7 throttle bits, mapped onto the NVIDIA clocks_event_reasons bits points.py counts:
      any active *thermal* violation (socket, VR, HBM)  -> 0x40 (HW thermal slowdown; counted)
      PROCHOT                                           -> 0x08 (HW slowdown; counted)
      PPT, the package power limit                      -> 0x04 (SW power cap; recorded, not counted, as on the laptop)
  8 "-" (no P-state column on AMD)
A value amd-smi reports as N/A is written "[N/A]", as nvidia-smi does; points.py skips such a row, and the raw JSONL
still has the sample.
"""
import argparse
import datetime as dt
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

AMDSMI = os.environ.get("AMDSMI", "amd-smi")
GPU = os.environ.get("AMDSMI_GPU", "0")
FIELDS = {
    "power_w": [("power", "socket_power"), ("power", "current_socket_power"), ("power", "average_socket_power")],
    "gfx_mhz": [("clock", "gfx_0", "clk"), ("clock", "gfx", "clk"), ("clock", "gfx_0", "cur_clk")],
    "mem_mhz": [("clock", "mem_0", "clk"), ("clock", "mem", "clk"), ("clock", "mem_0", "cur_clk")],
    "temp_hotspot": [("temperature", "hotspot"), ("temperature", "junction")],
    "temp_edge": [("temperature", "edge")],
    "temp_mem": [("temperature", "mem"), ("temperature", "hbm")],
    "vram_used_mib": [("mem_usage", "used_vram"), ("vram", "used"), ("mem_usage", "vram_used")],
    "vram_total_mib": [("mem_usage", "total_vram"), ("vram", "total"), ("mem_usage", "vram_total")],
    "vram_free_mib": [("mem_usage", "free_vram"), ("vram", "free"), ("mem_usage", "vram_free")],
    "gfx_activity_pct": [("usage", "gfx_activity"), ("gfx_activity",)],
}
VIOLATION_SECTIONS = ("throttle", "violation")
BIT_THERMAL, BIT_PROCHOT, BIT_PPT = 0x40, 0x08, 0x04
CSV_HEADER = ("timestamp, power.draw [W], clocks.current.sm [MHz], clocks.current.memory [MHz], temperature.gpu, "
              "memory.used [MiB], utilization.gpu [%], clocks_event_reasons.active, pstate")


def run_json(*args, timeout=30):
    """Run amd-smi with --json; the parsed output, or None if it failed or wasn't JSON."""
    try:
        p = subprocess.run([AMDSMI, *args, "--json"], capture_output=True, text=True, timeout=timeout)
        return json.loads(p.stdout) if p.returncode == 0 and p.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None


def gpu_entry(obj, gpu=GPU):
    """amd-smi prints a list of per-GPU objects (ROCm 6.x) or {"gpu_data": [...]} (later releases); pick this GPU's."""
    if isinstance(obj, dict) and isinstance(obj.get("gpu_data"), list):
        obj = obj["gpu_data"]
    if isinstance(obj, list):
        for e in obj:
            if isinstance(e, dict) and str(e.get("gpu")) == str(gpu):
                return e
        return obj[0] if obj and isinstance(obj[0], dict) else {}
    return obj if isinstance(obj, dict) else {}


def num(v):
    """A number from amd-smi's value forms, or None for N/A and anything unparseable."""
    if isinstance(v, dict) and "value" in v:
        v = v["value"]
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        tok = v.strip().split()
        try:
            return float(tok[0]) if tok else None
        except ValueError:
            return None
    return None


def lookup(entry, path):
    cur = entry
    for key in path:
        if not isinstance(cur, dict):
            return None
        match = next((k for k in cur if str(k).lower() == key), None)
        if match is None:
            return None
        cur = cur[match]
    return cur


def field(entry, name):
    for path in FIELDS[name]:
        v = num(lookup(entry, path))
        if v is not None:
            return v
    return None


def is_active(v):
    if isinstance(v, dict) and "value" in v:
        v = v["value"]
    if isinstance(v, bool):
        return v
    return isinstance(v, str) and v.strip().upper() in ("ACTIVE", "TRUE", "YES")


def violations(entry):
    """(active flag names, bits) from the throttle/violation section's *status / *active fields."""
    active = []
    for sec in VIOLATION_SECTIONS:
        d = lookup(entry, (sec,))
        if not isinstance(d, dict):
            continue
        for k, v in d.items():
            kl = str(k).lower()
            if ("status" in kl or kl.endswith("active")) and "accumulat" not in kl and is_active(v):
                active.append(kl)
    bits = 0
    for k in active:
        if "thermal" in k:
            bits |= BIT_THERMAL
        elif "prochot" in k:
            bits |= BIT_PROCHOT
        elif "ppt" in k or "power" in k:
            bits |= BIT_PPT
    return active, bits


def resolve(entry):
    out = {name: field(entry, name) for name in FIELDS}
    out["violations_active"], out["throttle_bits"] = violations(entry)
    return out


def find_key(obj, keys):
    """First value under any of keys, searched depth-first (for version fields whose nesting varies)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in keys and isinstance(v, (str, int, float)):
                return str(v)
        for v in obj.values():
            r = find_key(v, keys)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, keys)
            if r is not None:
                return r
    return None


def processes():
    """Processes amd-smi lists on this GPU as [{"pid", "name"}], or None if the list couldn't be read."""
    obj = run_json("process", "-g", GPU)
    if obj is None:
        return None
    found = []

    def walk(o):
        if isinstance(o, dict):
            if "pid" in o and num(o["pid"]) is not None:
                found.append({"pid": int(num(o["pid"])), "name": str(o.get("name", o.get("process_name", "")))})
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(obj)
    return found


def snapshot():
    ver = run_json("version") or {}
    static = gpu_entry(run_json("static", "-g", GPU) or {})
    drv = lookup(static, ("driver",))
    r = resolve(gpu_entry(run_json("metric", "-g", GPU) or {}))
    rocm = find_key(ver, {"rocm_version", "rocm version"})
    if rocm is None and pathlib.Path("/opt/rocm/.info/version").exists():
        rocm = pathlib.Path("/opt/rocm/.info/version").read_text().strip()
    total, used, free = (None if v is None else int(v) for v in
                         (r["vram_total_mib"], r["vram_used_mib"], r["vram_free_mib"]))
    if free is None and None not in (total, used):
        free = total - used
    return {
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "rocm_version": rocm,
        "amdsmi_version": find_key(ver, {"amdsmi_library_version", "amd-smi", "tool_version"}),
        "driver_version": (drv if isinstance(drv, str) else find_key(drv, {"version", "driver_version"})
                           if drv is not None else find_key(static, {"driver_version"})),
        "total_mib": total, "used_mib": used, "free_mib": free,   # whole MiB, so the shell can compare them
        "temps_c": {"hotspot": r["temp_hotspot"], "edge": r["temp_edge"], "mem": r["temp_mem"]},
        "gfx_activity_pct": r["gfx_activity_pct"],
        "processes": processes(),
    }


def fmt(v, unit=""):
    if v is None:
        return "[N/A]"
    return f"{v:g} {unit}".strip()


def csv_row(t, r, sensor):
    ts = dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
    return ", ".join([ts, fmt(r["power_w"], "W"), fmt(r["gfx_mhz"], "MHz"), fmt(r["mem_mhz"], "MHz"),
                      fmt(r[f"temp_{sensor}"]), fmt(r["vram_used_mib"], "MiB"), fmt(r["gfx_activity_pct"], "%"),
                      f"0x{r['throttle_bits']:016X}", "-"])


def cmd_log(run_dir, sensor):
    d = pathlib.Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    with open(d / "telemetry-amd.jsonl", "a") as raw, open(d / "telemetry.csv", "a") as norm:
        if norm.tell() == 0:
            norm.write(CSV_HEADER + "\n")
        nxt = time.time()
        while not stop:
            t0 = time.time()
            obj = run_json("metric", "-g", GPU, timeout=10)
            t1 = time.time()
            t = (t0 + t1) / 2  # the sample's time: the middle of the amd-smi call
            raw.write(json.dumps({"t": round(t, 3), "poll_s": round(t1 - t0, 3), "metric": obj},
                                 separators=(",", ":")) + "\n")
            norm.write(csv_row(t, resolve(gpu_entry(obj or {})), sensor) + "\n")
            raw.flush()
            norm.flush()
            nxt += 1.0
            if nxt < time.time():  # a slow call: don't try to catch up, keep a 1 s cadence from now
                nxt = time.time() + 1.0
            while not stop and time.time() < nxt:
                time.sleep(min(0.1, max(0.0, nxt - time.time())))
    return 0


def read_samples(path, since=0.0):
    out = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    s = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line still being written
                if s["t"] >= since:
                    out.append((s["t"], resolve(gpu_entry(s["metric"] or {}))))
    except FileNotFoundError:
        pass
    return out


def cmd_gate(path, threshold, sensor, window, timeout, since):
    t0 = time.time()
    mean = None
    while True:
        vals = [r[f"temp_{sensor}"] for _, r in read_samples(path, since)]
        vals = [v for v in vals if v is not None]
        if len(vals) >= window:
            mean = sum(vals[-window:]) / window
            if mean <= threshold:
                print(f"{mean:.1f} {int(time.time() - t0)}")
                return 0
        if time.time() - t0 > timeout:
            print(f"{'nan' if mean is None else f'{mean:.1f}'} {int(time.time() - t0)}")
            return 4
        time.sleep(0.5)


def cmd_check(path, sensor):
    obj = json.loads(pathlib.Path(path).read_text())
    r = resolve(gpu_entry(obj))
    for name in FIELDS:
        print(f"  {'ok     ' if r[name] is not None else 'MISSING'} {name:18s} {r[name]}")
    print(f"  violations active: {r['violations_active'] or 'none'} (bits 0x{r['throttle_bits']:X})")
    sec = [s for s in VIOLATION_SECTIONS if isinstance(lookup(gpu_entry(obj), (s,)), dict)]
    print(f"  violation section: {sec or 'NOT FOUND (throttle bits will always read 0)'}")
    need = [f"temp_{sensor}", "vram_used_mib", "vram_total_mib", "gfx_mhz"]
    missing = [n for n in need if r[n] is None]
    if missing or not sec:
        print(f"FAIL: missing {missing + ([] if sec else ['violation section'])}; fix FIELDS before any run")
        return 1
    print("check: all required fields resolve")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("snapshot")
    p = sub.add_parser("log")
    p.add_argument("run_dir")
    p.add_argument("--sensor", default=os.environ.get("GATE_SENSOR", "hotspot"))
    p = sub.add_parser("gate")
    p.add_argument("jsonl")
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--sensor", default="hotspot")
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--since", type=float, default=0.0)
    p = sub.add_parser("check")
    p.add_argument("metric_json")
    p.add_argument("--sensor", default="hotspot")
    a = ap.parse_args(argv)
    if a.cmd == "snapshot":
        print(json.dumps(snapshot()))
        return 0
    if a.cmd == "log":
        return cmd_log(a.run_dir, a.sensor)
    if a.cmd == "gate":
        return cmd_gate(a.jsonl, a.threshold, a.sensor, a.window, a.timeout, a.since)
    return cmd_check(a.metric_json, a.sensor)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
