#!/usr/bin/env python3
"""CPU test only: a stand-in for `amd-smi` (version / static / metric / process, --json), so the MI300X harness can run
end to end on the laptop. All numbers here are invented test values, never measurements.

The GPU it pretends to be is driven by the stand-in server through $FAKE_GPU_STATE:
- a server process writes busy-<pid> while loaded (VRAM in use, and it is listed as a GPU process);
- it touches `active` on every request (GFX activity high, and the temperature heads to the busy level).
The temperature relaxes exponentially (tau FAKE_TAU_S, default 4 s) toward FAKE_IDLE_C (38) or FAKE_BUSY_C (58), so the
cooldown gate has something real to wait for.

Env switches for the negative tests:
  FAKE_SHAPE=2          the other JSON layout: {"gpu_data": [...]}, plain numbers and "N MB" strings, "junction"
                        instead of "hotspot", a "violation" section with boolean *_active keys, a string driver version
  FAKE_SHAPE=broken     no temperature section at all (amd_telemetry.py check must fail)
  FAKE_FOREIGN_PROC=1   another process is on the GPU
  FAKE_THERMAL=1        a thermal violation is active while busy;  FAKE_PPT=1  a power-limit (PPT) violation is
  FAKE_VRAM_FREE_MIB=N  while a server is loaded, only N MiB stay free
"""
import json
import math
import os
import pathlib
import sys
import time

STATE = pathlib.Path(os.environ.get("FAKE_GPU_STATE", "/tmp/fake-gpu"))
SHAPE = os.environ.get("FAKE_SHAPE", "1")
TOTAL, IDLE_USED, MODEL_USED = 196592, 290, 168000


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def servers():
    STATE.mkdir(parents=True, exist_ok=True)
    out = []
    for f in STATE.glob("busy-*"):
        pid = int(f.name.split("-", 1)[1])
        if alive(pid):
            out.append(pid)
        else:
            f.unlink(missing_ok=True)
    return out


def is_active():
    a = STATE / "active"
    return a.exists() and time.time() - a.stat().st_mtime < 1.5 and bool(servers())


def temperature():
    idle, busy = float(os.environ.get("FAKE_IDLE_C", 38)), float(os.environ.get("FAKE_BUSY_C", 58))
    tau = float(os.environ.get("FAKE_TAU_S", 4))
    p = STATE / "temp.json"
    now = time.time()
    try:
        s = json.loads(p.read_text())
        t_prev, temp = s["t"], s["temp"]
    except (OSError, ValueError, KeyError):
        t_prev, temp = now, idle
    target = busy if is_active() else idle
    temp = target + (temp - target) * math.exp(-max(0.0, now - t_prev) / tau)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"t": now, "temp": temp}))
    tmp.replace(p)
    return round(temp, 1)


def metric():
    busy, act, temp = bool(servers()), is_active(), temperature()
    free_busy = os.environ.get("FAKE_VRAM_FREE_MIB")
    used = (TOTAL - int(free_busy) if free_busy else IDLE_USED + MODEL_USED) if busy else IDLE_USED
    thermal = busy and os.environ.get("FAKE_THERMAL") == "1"
    ppt = busy and os.environ.get("FAKE_PPT") == "1"
    gfx_clk, power, activity = (2100, 650, 92) if act else (132, 140, 0)
    if SHAPE == "2":
        return {"gpu_data": [{
            "gpu": 0,
            "power": {"current_socket_power": f"{power} W"},
            "clock": {"gfx": {"clk": f"{gfx_clk} MHz"}, "mem": {"clk": "1300 MHz"}},
            "temperature": {"edge": "N/A", "junction": temp, "hbm": temp - 4},
            "mem_usage": {"total_vram": f"{TOTAL} MB", "used_vram": f"{used} MB", "free_vram": f"{TOTAL - used} MB"},
            "gfx_activity": activity,
            "violation": {"socket_thermal_active": thermal, "prochot_active": False, "ppt_active": ppt,
                          "ppt_accumulated": 7},
        }]}
    v = lambda x, u: {"value": x, "unit": u}  # noqa: E731
    entry = {
        "gpu": 0,
        "usage": {"gfx_activity": v(activity, "%"), "umc_activity": v(0, "%")},
        "power": {"socket_power": v(power, "W"), "gfx_voltage": "N/A"},
        "clock": {"gfx_0": {"clk": v(gfx_clk, "MHz")}, "mem_0": {"clk": v(1300, "MHz")}},
        "temperature": {"edge": "N/A", "hotspot": v(temp, "C"), "mem": v(round(temp - 4, 1), "C")},
        "mem_usage": {"total_vram": v(TOTAL, "MB"), "used_vram": v(used, "MB"), "free_vram": v(TOTAL - used, "MB")},
        "throttle": {"accumulation_counter": 1234, "prochot_accumulated": 0, "ppt_accumulated": 5,
                     "socket_thermal_accumulated": 0,
                     "prochot_violation_status": "NOT ACTIVE",
                     "ppt_violation_status": "ACTIVE" if ppt else "NOT ACTIVE",
                     "socket_thermal_violation_status": "ACTIVE" if thermal else "NOT ACTIVE",
                     "vr_thermal_violation_status": "NOT ACTIVE", "hbm_thermal_violation_status": "NOT ACTIVE"},
    }
    if SHAPE == "broken":
        del entry["temperature"]
    return [entry]


def processes():
    pids = servers()
    if os.environ.get("FAKE_FOREIGN_PROC") == "1":
        pids = pids + [999999]
    plist = [{"process_info": {"name": "python3", "pid": p, "memory_usage": {"vram_mem": {"value": 1, "unit": "B"}}}}
             for p in pids]
    return {"gpu_data": [{"gpu": 0, "process_list": plist}]} if SHAPE == "2" else [{"gpu": 0, "process_list": plist}]


def main(argv):
    if "--json" not in argv or not argv:
        print("fake amd-smi: only --json output", file=sys.stderr)
        return 1
    cmd = argv[0]
    if cmd == "version":
        out = [{"tool": "AMDSMI Tool", "version": "0.0.0-fake", "amdsmi_library_version": "0.0.0-fake",
                "rocm_version": "6.0.0-fake"}]
    elif cmd == "static":
        out = ({"gpu_data": [{"gpu": 0, "driver": "0.0.0-fake-drv"}]} if SHAPE == "2" else
               [{"gpu": 0, "asic": {"market_name": "FAKE MI300X"}, "driver": {"name": "amdgpu", "version": "0.0.0-fake-drv"}}])
    elif cmd == "metric":
        out = metric()
    elif cmd == "process":
        out = processes()
    else:
        print(f"fake amd-smi: {cmd} not faked", file=sys.stderr)
        return 1
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
