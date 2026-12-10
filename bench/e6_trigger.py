#!/usr/bin/env python3
"""#7 serving worklog, E6 (PROTOCOL v1.5, section 13): start one capture at the right moment of a traced run.

Started by bench/run.sh in the background once the server is ready, just before the client. It
1. follows <run_dir>/requests.jsonl (the client writes one line per request as it completes) and counts the point's
   requests (phase "measure"); warm-up lines don't count;
2. once --after of them have completed (25 % of the point: 8 at c = 1, 32 at c = 16), takes the time on this machine's
   clock (time.time(), the client's clock too) as trigger_wall and sends /start_profile for --steps forward steps:
     vLLM          POST /start_profile {"max_iterations": steps}                 (nsys and torch levels alike)
     SGLang nsys   POST /start_profile {"activities": ["CUDA_PROFILER"], "num_steps": steps}
     SGLang torch  POST /start_profile {"activities": ["GPU"], "num_steps": steps, "output_dir": <torch dir>,
                                        "with_stack": false}
   SGLang's request carries the run's admin key (SGLANG_ADMIN_API_KEY, from run.sh's environment). Each stack stops
   the capture itself after that many steps; nothing here stops it;
3. watches <run_dir>/server.log for the line that says the capture ended (CAPTURE_END below; the plumbing test
   confirms the patterns) and records when it first appeared, so the margin to the point's last request is known;
4. exits a few seconds after the point's last request has completed, or after --timeout, writing
   <run_dir>/trigger.json. run.sh copies its fields into run.json's "profile".
A request counts as completed before the trigger if its line was in requests.jsonl when the trigger fired; e6.py
uses send_wall + e2e <= trigger_wall, which is the same set (a line is written after its request ends).
Only the standard library: it runs with the frozen vLLM venv's Python, as the client does.
"""
import argparse
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

POLL_S = 0.05          # how often requests.jsonl is read (a few small reads per second: no load to speak of)
AFTER_LAST_S = 5.0     # keep watching server.log this long after the point's last request
CAPTURE_END = re.compile(r"Max profiling iterations reached|Stop profiling|[Cc]apture range ended|"
                         r"Profiler stopped successfully")


def body(stack, level, steps, torch_dir):
    if stack == "vllm":
        return {"max_iterations": steps}
    if level == "torch":
        return {"activities": ["GPU"], "num_steps": steps, "output_dir": torch_dir, "with_stack": False}
    return {"activities": ["CUDA_PROFILER"], "num_steps": steps}


def post(url, data, key):
    req = urllib.request.Request(url, data=json.dumps(data).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {key}"} if key else {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read(200).decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(200).decode(errors="replace")
    except OSError as e:
        return None, repr(e)


class Tail:
    """New complete lines of a file that is being appended to."""

    def __init__(self, path):
        self.path, self.pos, self.buf = path, 0, b""

    def lines(self):
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                chunk = f.read()
        except FileNotFoundError:
            return []
        self.pos += len(chunk)
        self.buf += chunk
        *done, self.buf = self.buf.split(b"\n")
        return [x.decode("utf-8", errors="replace") for x in done]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True, choices=("vllm", "sglang"))
    ap.add_argument("--port", required=True, type=int)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--level", required=True, choices=("node", "graph", "torch"))
    ap.add_argument("--after", required=True, type=int, help="point requests completed before the capture starts")
    ap.add_argument("--requests", required=True, type=int, help="the point's request count")
    ap.add_argument("--steps", required=True, type=int)
    ap.add_argument("--torch-dir", default="")
    ap.add_argument("--timeout", type=float, default=4 * 3600)
    a = ap.parse_args()
    d = pathlib.Path(a.run_dir)
    out = {"after": a.after, "requests": a.requests, "steps": a.steps, "trigger_wall": None, "trigger_count": None,
           "start_body": body(a.stack, a.level, a.steps, a.torch_dir), "start_status": None, "start_reply": None,
           "start_returned_wall": None, "capture_end_wall": None, "capture_end_line": None,
           "last_completion_wall": None, "measure_seen": 0, "error": None}
    key = os.environ.get("SGLANG_ADMIN_API_KEY") if a.stack == "sglang" else None
    if a.stack == "sglang" and not key:
        out["error"] = "no SGLANG_ADMIN_API_KEY in the environment"
    reqs, log = Tail(d / "requests.jsonl"), Tail(d / "server.log")
    t0, t_last = time.time(), None
    try:
        while time.time() - t0 < a.timeout:
            for line in reqs.lines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("phase") == "measure":
                    out["measure_seen"] += 1
                    out["last_completion_wall"] = r["send_wall"] + r["e2e"] if r.get("e2e") is not None else None
            if out["trigger_wall"] is None and out["measure_seen"] >= a.after and not out["error"]:
                log.lines()  # skip server.log's lines from before the capture
                out["trigger_wall"], out["trigger_count"] = time.time(), out["measure_seen"]
                st, reply = post(f"http://127.0.0.1:{a.port}/start_profile", out["start_body"], key)
                out["start_status"], out["start_reply"], out["start_returned_wall"] = st, reply.strip(), time.time()
                print(f"trigger: {out['trigger_count']} point requests done; /start_profile -> {st}", flush=True)
                if st != 200:
                    out["error"] = f"/start_profile returned {st}: {reply.strip()[:120]}"
            if out["trigger_wall"] is not None and out["capture_end_wall"] is None:
                for line in log.lines():
                    if CAPTURE_END.search(line):
                        out["capture_end_wall"], out["capture_end_line"] = time.time(), line.strip()[-200:]
                        print(f"capture end seen: {out['capture_end_line']}", flush=True)
                        break
            if out["measure_seen"] >= a.requests:
                t_last = t_last or time.time()
                if out["capture_end_wall"] is not None or time.time() - t_last > AFTER_LAST_S:
                    break
            time.sleep(POLL_S)
        else:
            out["error"] = out["error"] or f"timeout after {a.timeout:.0f} s"
    finally:
        (d / "trigger.json").write_text(json.dumps(out, indent=1))
        end = out["capture_end_wall"]
        margin = (f"{out['last_completion_wall'] - end:.1f} s" if end and out["last_completion_wall"] else "unknown")
        print(f"done: {out['measure_seen']} point requests seen, trigger "
              f"{'at ' + str(out['trigger_count']) if out['trigger_wall'] else 'NOT sent'}, capture end "
              f"{'seen' if end else 'NOT seen'}, last request {margin} after it; error {out['error']}", flush=True)
    return 0 if out["trigger_wall"] and not out["error"] else 1


if __name__ == "__main__":
    sys.exit(main())
