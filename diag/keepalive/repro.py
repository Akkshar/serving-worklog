#!/usr/bin/env python3
"""v1.1 keep-alive tests against fake_server.py (no GPU). Uses the real client code (one_request, run_point):
  v1          = the frozen client in ~/serving-worklog/bench/client.py, with v1's TCPConnector(limit=0) session;
  v1.1        = the edited client in GPU/bench/client.py, with its make_session() (pool keep-alive 2 s);
  force_close = the alternative fix, a new connection per request (compared, not adopted).
Tests:
  race     - warm up like client.py (20 requests at c=8), stay idle, send one request; the idle time sweeps across
             the server's 5 s keep-alive close. Counts ServerDisconnectedError.
  rotation - r1's pattern: warm-up at c=8 leaves 8 pooled connections; then c=1 with requests sized so that the
             oldest pooled connection (the one aiohttp hands out) has been idle ~5 s. Counts errors.
  reuse    - 300 sequential requests: connections reused (server-side client port) and TTFT for new vs reused ones.
  closed   - closed loop c=8, 256 requests after warm-up: connections used and TTFT p50/p99.
Prints one JSON object per (test, client).
"""
import argparse
import asyncio
import importlib.util
import json
import os
import urllib.request

import aiohttp
import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def session(ver, mod):
    t = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=60)
    if ver == "v1":  # exactly v1's main()
        return aiohttp.ClientSession(timeout=t, connector=aiohttp.TCPConnector(limit=0))
    if ver == "force_close":
        return aiohttp.ClientSession(timeout=t, connector=aiohttp.TCPConnector(limit=0, force_close=True))
    return mod.make_session(60)


def drain_ports(base):
    return json.load(urllib.request.urlopen(base + "/ports"))


def nop(_):
    pass


async def warmup(s, mod, url, ids):
    await mod.run_point(s, url, [ids] * 20, 8, {"phase": "warmup"}, concurrency=8, sink=nop)


async def race(ver, mod, base, idles, reps):
    url, ids, out = base + "/v1/completions", list(range(16)), []
    for idle in idles:
        for _ in range(reps):
            async with session(ver, mod) as s:
                await warmup(s, mod, url, ids)
                await asyncio.sleep(idle)
                r = await mod.one_request(s, url, ids, 8, {"phase": "probe"})
            drain_ports(base)
            out.append({"idle": idle, "error": r["error"]})
    fails = [o for o in out if o["error"]]
    return {"test": "race", "client": ver, "trials": len(out), "failures": len(fails),
            "failed_idles_s": [o["idle"] for o in fails], "errors": sorted({o["error"][:60] for o in fails})}


async def rotation(ver, mod, base, targets, n):
    url, ids = base + "/v1/completions", list(range(16))
    async with session(ver, mod) as s:
        durs = [(await mod.one_request(s, url, ids, 300, {}))["e2e"] for _ in range(3)]
    per_tok = float(np.median(durs)) / 300
    res = {"test": "rotation", "client": ver, "points": []}
    for target in targets:
        out_len = max(8, round(target / 7 / per_tok))
        async with session(ver, mod) as s:
            await warmup(s, mod, url, ids)
            drain_ports(base)
            recs = await mod.run_point(s, url, [ids] * n, out_len, {"phase": "measure"}, concurrency=1, sink=nop)
        ports = drain_ports(base)
        dur = float(np.median([r["e2e"] for r in recs]))
        res["points"].append({"target_idle_s": target, "out_len": out_len, "req_s_median": round(dur, 4),
                              "requests": n, "errors": sum(bool(r["error"]) for r in recs),
                              "connections": len(set(ports))})
    res["errors_total"] = sum(p["errors"] for p in res["points"])
    return res


async def reuse(ver, mod, base, n):
    url, ids = base + "/v1/completions", list(range(16))
    drain_ports(base)
    async with session(ver, mod) as s:
        recs = [await mod.one_request(s, url, ids, 8, {"i": i}) for i in range(n)]
    ports = drain_ports(base)
    seen, new_t, reused_t = set(), [], []
    for r, p in zip(recs[1:], ports[1:]):  # skip the session's very first request (cold start)
        seen.add(ports[0])
        (reused_t if p in seen else new_t).append(r["chunks"][0][0] * 1e3)
        seen.add(p)
    med = lambda x: round(float(np.median(x)), 3) if x else None
    return {"test": "reuse", "client": ver, "requests": n, "errors": sum(bool(r["error"]) for r in recs),
            "new_connections": len(new_t) + 1, "reused": len(reused_t),
            "ttft_ms_median_new": med(new_t), "ttft_ms_median_reused": med(reused_t)}


async def closed(ver, mod, base, n, c, out_len):
    url, ids = base + "/v1/completions", list(range(256))
    async with session(ver, mod) as s:
        await warmup(s, mod, url, ids)
        drain_ports(base)
        recs = await mod.run_point(s, url, [ids] * n, out_len, {"phase": "measure"}, concurrency=c, sink=nop)
    ports = drain_ports(base)
    t = [r["chunks"][0][0] * 1e3 for r in recs if r["chunks"]]
    return {"test": "closed", "client": ver, "c": c, "requests": n, "errors": sum(bool(r["error"]) for r in recs),
            "connections": len(set(ports)), "ttft_ms_p50": round(float(np.percentile(t, 50)), 3),
            "ttft_ms_p99": round(float(np.percentile(t, 99)), 3)}


async def main(a):
    v1 = load(os.path.expanduser(a.v1), "client_v1")
    v11 = load(a.v11, "client_v11")
    assert not hasattr(v1, "make_session") and v11.CLIENT_VERSION == "v1.1"
    mods = {"v1": v1, "v1.1": v11, "force_close": v11}
    base = f"http://127.0.0.1:{a.port}"
    idles = [round(float(x), 3) for x in np.arange(a.idle_lo, a.idle_hi + 1e-9, a.idle_step)]
    for test in a.tests.split(","):
        vers = ("v1", "v1.1") if test in ("race", "rotation") else ("v1", "v1.1", "force_close")
        for ver in vers:
            if test == "race":
                res = await race(ver, mods[ver], base, idles, a.reps)
            elif test == "rotation":
                res = await rotation(ver, mods[ver], base, [4.98, 5.0, 5.02], a.rot_n)
            elif test == "reuse":
                res = await reuse(ver, mods[ver], base, a.n)
            else:
                res = await closed(ver, mods[ver], base, 256, 8, 64)
            print(json.dumps(res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="~/serving-worklog/bench/client.py")
    ap.add_argument("--v11", default="/mnt/c/Users/akksh/OneDrive/Desktop/GPU/bench/client.py")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--tests", default="reuse,closed,rotation,race")
    ap.add_argument("--idle-lo", type=float, default=4.95)
    ap.add_argument("--idle-hi", type=float, default=5.05)
    ap.add_argument("--idle-step", type=float, default=0.005)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--rot-n", type=int, default=40)
    ap.add_argument("--n", type=int, default=300)
    asyncio.run(main(ap.parse_args()))
