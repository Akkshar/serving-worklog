#!/usr/bin/env python3
"""#7 part 2 (MI300X), PROTOCOL v1.4: execute a pre-registered order file line by line through run-linux.sh and
validate_linux.py. The VM's version of run-order.ps1, with the same rules:
- Skips lines that already have a VALID run in the data directory, so a session resumes after an interruption.
- An INVALID run is kept and re-run once, right away. A second INVALID is logged and the order moves on.
- Stops the session if run-linux.sh refuses to start: exit 2 (pins or arguments), 3 (preflight) or 4 (cooldown gate).
- Line format: "<repeat> <stack> <model> <workload> <list> [<experiment>:<knob>]". A list starting "rate:" is an
  open-loop rate list (client --rate); any other list is a concurrency list (--concurrency). The resume key is
  "<repeat> <stack> <model> <workload> <rate|c> <tag or ->", as on the laptop (bench/valid_cells.py).
- A list may end in "/n<N>" (v1.4): the client gets --num-requests N, and the key's pattern becomes "c-n<N>" or
  "rate-n<N>". Two uses: the high-concurrency E2 runs ("128,256/n1024"), so a cell's main run (c = 1..64) and its
  high-c run are separate cells for the resume; and E3's rate lists where 120 s at the top rate needs more than the
  client's 200 requests per rate ("rate:13,17,23,31,41,55/n6600", written by make_order_e3_mi300x.py).
Not ported: the laptop's rest step (a workaround for the 3070 Ti's P0 latch; the frozen gate is unchanged and decides).

Added for a paid VM:
- a credit meter: the VM's uptime in hours, from /proc/uptime, logged before and after every run;
- --stop-after-uptime-h H: start no new run once the uptime reaches H (exit 6). The run in progress always finishes;
- a state file ($STATE_DIR/order.json: running or ended, with the time) that watchdog.sh reads.

Usage: run_order.py <order file> [--test] [--dry-run] [--max-runs N] [--stop-after-uptime-h H]
Env: DATA_ROOT (~/serving-worklog/data; runs go to raw-mi300x/, or test-mi300x/ with --test), LOG_DIR (~/mi300x/logs),
     STATE_DIR (~/mi300x/state), and everything run-linux.sh reads (PINS, MODELS, BENCH, CLIENT_PY, AMDSMI, DOCKER)
Exit: 0 order done; 2/3/4 run-linux.sh refused (as it exited); 6 uptime limit reached.
"""
import argparse
import datetime as dt
import json
import os
import pathlib
import re
import subprocess
import sys

H = pathlib.Path(__file__).resolve().parent
HOME = pathlib.Path.home()
TAG_RE = re.compile(r"^(E5):([a-z0-9]+(-[a-z0-9]+)*)$")
LIST_RE = re.compile(r"^(rate:)?([0-9.]+(,[0-9.]+)*)(/n([0-9]+))?$")


def uptime_h():
    return float(open("/proc/uptime").read().split()[0]) / 3600


def pattern_of(sweep_args):
    """'rate' (open loop) or 'c' (closed loop), at the client's own request counts; '-n<N>' added for --num-requests N."""
    p = "rate" if "--rate" in sweep_args else "c"
    if "--num-requests" in sweep_args:
        p += "-n" + sweep_args[sweep_args.index("--num-requests") + 1]
    return p


def valid_cells(data_dir):
    cells = set()
    for rj in sorted(data_dir.glob("*/run.json")):
        r = json.loads(rj.read_text())
        if r.get("validity", {}).get("valid"):
            pattern = pattern_of(r.get("sweep_args", []))
            tag = f'{r["experiment"]}:{r["knob"]}' if r.get("knob") else "-"
            cells.add(f'{rj.parent.name.rsplit("-r", 1)[-1]} {r["stack"]} {r["model"]} {r["workload"]} {pattern} {tag}')
    return cells


def parse(line):
    f = line.split()
    if len(f) not in (5, 6):
        return None
    rep, stack, model, wl, lst = f[:5]
    tag = f[5] if len(f) == 6 else "-"
    exp = knob = None
    if tag != "-":
        m = TAG_RE.match(tag)
        if not m:
            return None
        exp, knob = m.group(1), m.group(2)
    m = LIST_RE.match(lst)
    if not m:
        return None
    sweep = ["--rate" if m.group(1) else "--concurrency", m.group(2)]
    if m.group(5):
        sweep += ["--num-requests", m.group(5)]
    return {"rep": rep, "stack": stack, "model": model, "wl": wl, "sweep": sweep, "exp": exp, "knob": knob,
            "key": f"{rep} {stack} {model} {wl} {pattern_of(sweep)} {tag}"}


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("order")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-runs", type=int, default=0)
    ap.add_argument("--stop-after-uptime-h", type=float, default=0)
    ap.add_argument("--warmup", type=int, default=20)
    a = ap.parse_args(argv)
    data_dir = pathlib.Path(os.environ.get("DATA_ROOT", HOME / "serving-worklog/data")) / (
        "test-mi300x" if a.test else "raw-mi300x")
    log_dir = pathlib.Path(os.environ.get("LOG_DIR", HOME / "mi300x/logs"))
    state = pathlib.Path(os.environ.get("STATE_DIR", HOME / "mi300x/state")) / "order.json"
    for p in (data_dir, log_dir, state.parent):
        p.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"order-session-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}.log"
    logf = open(log_path, "a")

    def log(m):
        line = f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    def set_state(status, **kw):
        state.write_text(json.dumps({"status": status, "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                     "pid": os.getpid(), "order": a.order, "log": str(log_path), **kw}))

    def finish(rc, why):
        log(f"session end ({why}); runs started: {started}; VM uptime {uptime_h():.2f} h")
        set_state("ended", exit=rc, why=why)
        return rc

    valid = valid_cells(data_dir)
    log(f"order {a.order} -> {data_dir}; {len(valid)} VALID cells already there; VM uptime {uptime_h():.2f} h")
    set_state("running")
    started = 0
    for raw in pathlib.Path(a.order).read_text().splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        c = parse(raw.strip())
        if c is None:
            log(f"SKIP malformed line: {raw}")
            continue
        if c["key"] in valid:
            log(f"already VALID: {c['key']}")
            continue
        if a.max_runs and started >= a.max_runs:
            return finish(0, f"max-runs {a.max_runs} reached")
        for attempt in (1, 2):
            if a.stop_after_uptime_h and uptime_h() >= a.stop_after_uptime_h:
                return finish(6, f"uptime {uptime_h():.2f} h >= limit {a.stop_after_uptime_h} h")
            tag = f"-{c['exp']}-{c['knob']}" if c["knob"] else ""
            rid = f"{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}-{c['stack']}-{c['model']}-{c['wl']}{tag}-r{c['rep']}"
            run_dir = data_dir / rid
            cmd = ["bash", str(H / "run-linux.sh"), str(run_dir), c["stack"], c["model"], c["wl"], *c["sweep"],
                   "--warmup", str(a.warmup)]
            if a.dry_run:
                log(f"DRY-RUN would run: {' '.join(cmd)}  (EXPERIMENT={c['exp'] or ''} KNOB={c['knob'] or ''})")
                break
            env = dict(os.environ, NOTE=f"order {pathlib.Path(a.order).name}; attempt {attempt}/2",
                       EXPERIMENT=c["exp"] or "", KNOB=c["knob"] or "")
            log(f"START ({attempt}/2): {c['key']} -> {rid}; VM uptime {uptime_h():.2f} h")
            set_state("running", run=rid)
            tail = []
            with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
                for line in p.stdout:
                    logf.write(line)
                    tail = (tail + [line.rstrip()])[-12:]
                logf.flush()
            rc = p.returncode
            print("\n".join(tail), flush=True)
            if rc in (2, 3, 4):
                log(f"run-linux.sh refused to start (exit {rc}); stopping the session")
                return finish(rc, f"run-linux.sh exit {rc}")
            v = subprocess.run([sys.executable, "-I", str(H / "validate_linux.py"), str(run_dir)],
                               capture_output=True, text=True)
            logf.write(v.stdout + v.stderr)
            log(f"{'VALID' if v.returncode == 0 else 'INVALID'} (run exit {rc}): {c['key']}; VM uptime {uptime_h():.2f} h")
            if v.returncode == 0:
                break
        started += 1
    return finish(0, "order done")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
