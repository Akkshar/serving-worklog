#!/usr/bin/env python3
"""Why does a client open a new connection? Instruments aiohttp's pool (release, acquire, cleanup) and sends 300
sequential requests through the real one_request() of the v1 and v1.1 clients against fake_server.py. Counts:
  release_pool / release_close (+ which ResponseHandler.should_close condition was true),
  acquire_hit / acquire_miss (a miss = a new connection) and acquire_discard (pooled but expired or dead),
  cleanup_runs / cleanup_closed (closed by the periodic keep-alive sweep).
"""
import asyncio
import collections
import importlib.util
import json
import os
import sys
import urllib.request

import aiohttp
from aiohttp import connector as C

S = collections.Counter()
_release, _get, _cleanup = C.BaseConnector._release, C.BaseConnector._get, C.BaseConnector._cleanup


def pool_size(conn):
    return sum(len(v) for v in conn._conns.values())


def release(self, key, protocol, *, should_close=False):
    p = protocol
    why = {"payload_not_eof": p._payload is not None and not p._payload.is_eof(), "flag": bool(p._should_close),
           "exception": p._exception is not None, "parser": p._payload_parser is not None,
           "buffer": bool(p._buffer), "tail": bool(p._tail), "upgraded": bool(p._upgraded)}
    if self._force_close or should_close or p.should_close:
        S["release_close"] += 1
        for k, v in why.items():
            S["release_close:" + k] += v
    else:
        S["release_pool"] += 1
    return _release(self, key, protocol, should_close=should_close)


async def get(self, key, traces):
    before = pool_size(self)
    r = await _get(self, key, traces)
    S["acquire_hit" if r else "acquire_miss"] += 1
    S["acquire_discard"] += before - pool_size(self) - (1 if r else 0)
    return r


def cleanup(self):
    before = pool_size(self)
    _cleanup(self)
    S["cleanup_runs"] += 1
    S["cleanup_closed"] += before - pool_size(self)


C.BaseConnector._release, C.BaseConnector._get, C.BaseConnector._cleanup = release, get, cleanup


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


async def main(port, n):
    v1 = load(os.path.expanduser("~/serving-worklog/bench/client.py"), "c1")
    v11 = load("/mnt/c/Users/akksh/OneDrive/Desktop/GPU/bench/client.py", "c11")
    url = f"http://127.0.0.1:{port}/v1/completions"
    t = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=60)
    for name, mod, mk in (("v1", v1, lambda: aiohttp.ClientSession(timeout=t, connector=aiohttp.TCPConnector(limit=0))),
                          ("v1.1", v11, lambda: v11.make_session(60))):
        S.clear()
        drain = lambda: json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/ports"))
        drain()
        async with mk() as s:
            recs = [await mod.one_request(s, url, list(range(16)), 8, {}) for _ in range(n)]
        ports = drain()
        S["errors"] = sum(bool(r["error"]) for r in recs)
        S["server_requests"], S["server_distinct_ports"] = len(ports), len(set(ports))
        S["server_port_changes"] = sum(a != b for a, b in zip(ports, ports[1:]))
        print(json.dumps({"client": name, "requests": n, **{k: v for k, v in sorted(S.items()) if v}}), flush=True)


asyncio.run(main(int(sys.argv[1]), int(sys.argv[2])))
