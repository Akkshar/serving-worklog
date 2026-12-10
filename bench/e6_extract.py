#!/usr/bin/env python3
"""#7 serving worklog, E6 (PROTOCOL v1.5): one trace -> the compact tables that analysis/e6.py reads.

Written 2026-12-07 before nsys was installed or any trace existed. The nsys SQLite names used below (tables
CUPTI_ACTIVITY_KIND_KERNEL / _GRAPH_TRACE / _MEMCPY / _MEMSET, NVTX_EVENTS, StringIds and their columns) are Nsight
Systems' export schema as documented; the plumbing test's 8 nsys traces (2026-12-10) were exported and extracted with
them, without a stop. If one is missing the script stops and names it, rather than guessing.

Usage:
  extract.py nsys  <trace.sqlite>       <run_dir>   after: nsys export --type sqlite -o trace.sqlite trace.nsys-rep
  extract.py torch <trace.json[.gz]>    <run_dir>   fallback: the torch profiler's Chrome trace (one per server)

Writes into run_dir (and nothing else):
  gpu.csv.gz   one row per GPU activity in the capture, sorted by start:
               kind   K kernel, G one whole CUDA-graph replay (graph-level traces), C memcpy, S memset
               start_ns, end_ns   GPU timestamps, ns (torch: its microseconds x 1000)
               stream             CUDA stream id
               name               the kernel's demangled name; for C the copy direction (HtoD, DtoH, DtoD, ...)
               bytes              C and S only
               graph              1 if the kernel ran as a node of a CUDA graph (node-level traces), else 0
  nvtx.csv.gz  ranges with a start and an end: start_ns, end_ns, text. nsys: NVTX push/pop and start/end ranges
               (vLLM labels each step during capture: execute_context_<n>(<tokens>)_generation_<n>(<tokens>)).
               torch: the trace's user_annotation events (vLLM's step labels and SGLang's step spans).
  trace.json   source kind, counts per kind, first and last GPU timestamps, the input file's name, size and sha256,
               and any metadata rows the export carries whose name mentions a version
"""
import csv
import gzip
import hashlib
import json
import pathlib
import sqlite3
import sys

# CUPTI's CUpti_ActivityMemcpyKind, used only if the export has no ENUM_CUDA_MEMCPY_OPER table
COPY_KIND = {0: "unknown", 1: "HtoD", 2: "DtoH", 3: "HtoA", 4: "AtoH", 5: "AtoA", 6: "AtoD", 7: "DtoA", 8: "DtoD",
             9: "HtoH", 10: "PtoP"}
GPU_COLS = ["kind", "start_ns", "end_ns", "stream", "name", "bytes", "graph"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def need(db, table, cols):
    """Stop with a clear message if the export lacks a table or column this script relies on."""
    have = [r[1] for r in db.execute(f"PRAGMA table_info({table})")]
    if not have:
        sys.exit(f"extract.py: no table {table} in the export (schema differs from the documented one)")
    missing = [c for c in cols if c not in have]
    if missing:
        sys.exit(f"extract.py: table {table} lacks {missing}; it has {have}")
    return have


def has_table(db, table):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def copy_names(db):
    if has_table(db, "ENUM_CUDA_MEMCPY_OPER"):
        out = {}
        for i, name in db.execute("SELECT id, name FROM ENUM_CUDA_MEMCPY_OPER"):
            # e.g. CUDA_MEMCPY_KIND_DTOH -> DtoH
            tail = str(name).rsplit("_", 1)[-1].upper()
            out[i] = {"HTOD": "HtoD", "DTOH": "DtoH", "DTOD": "DtoD", "HTOH": "HtoH", "PTOP": "PtoP"}.get(tail, tail)
        return out
    return COPY_KIND


def from_nsys(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    gpu, nvtx, meta = [], [], {}
    kcols = need(db, "CUPTI_ACTIVITY_KIND_KERNEL", ["start", "end", "streamId", "demangledName"])
    gcol = "graphNodeId" if "graphNodeId" in kcols else None
    q = f"SELECT start, end, streamId, demangledName, {gcol or 'NULL'} FROM CUPTI_ACTIVITY_KIND_KERNEL"
    for s, e, st, nm, node in db.execute(q):
        gpu.append(("K", s, e, st, strings.get(nm, str(nm)), "", 1 if node else 0))
    if has_table(db, "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):  # graph-level traces: one row per graph replay
        need(db, "CUPTI_ACTIVITY_KIND_GRAPH_TRACE", ["start", "end", "streamId", "graphId"])
        for s, e, st, gid in db.execute("SELECT start, end, streamId, graphId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):
            gpu.append(("G", s, e, st, f"graph {gid}", "", 0))
    if has_table(db, "CUPTI_ACTIVITY_KIND_MEMCPY"):
        need(db, "CUPTI_ACTIVITY_KIND_MEMCPY", ["start", "end", "streamId", "bytes", "copyKind"])
        kinds = copy_names(db)
        for s, e, st, b, k in db.execute("SELECT start, end, streamId, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
            gpu.append(("C", s, e, st, kinds.get(k, str(k)), b, 0))
    if has_table(db, "CUPTI_ACTIVITY_KIND_MEMSET"):
        need(db, "CUPTI_ACTIVITY_KIND_MEMSET", ["start", "end", "streamId", "bytes"])
        for s, e, st, b in db.execute("SELECT start, end, streamId, bytes FROM CUPTI_ACTIVITY_KIND_MEMSET"):
            gpu.append(("S", s, e, st, "memset", b, 0))
    if has_table(db, "NVTX_EVENTS"):
        ncols = need(db, "NVTX_EVENTS", ["start", "end"])
        text = "text" if "text" in ncols else "NULL"
        tid = "textId" if "textId" in ncols else "NULL"
        for s, e, t, ti in db.execute(f"SELECT start, end, {text}, {tid} FROM NVTX_EVENTS WHERE end IS NOT NULL"):
            nvtx.append((s, e, t if t is not None else strings.get(ti, "")))
    for table in ("META_DATA_CAPTURE", "META_DATA_EXPORT"):
        if has_table(db, table):
            cols = [r[1] for r in db.execute(f"PRAGMA table_info({table})")]
            if {"name", "value"} <= set(cols):
                for n, v in db.execute(f"SELECT name, value FROM {table}"):
                    if "version" in str(n).lower():
                        meta[f"{table}.{n}"] = v
    return gpu, nvtx, meta


def from_torch(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        events = json.load(f)
    events = events.get("traceEvents", events) if isinstance(events, dict) else events
    gpu, nvtx = [], []
    for ev in events:
        if ev.get("ph") != "X" or "dur" not in ev:
            continue
        cat, args = ev.get("cat", ""), ev.get("args") or {}
        s = int(round(float(ev["ts"]) * 1000))
        e = s + int(round(float(ev["dur"]) * 1000))
        stream = args.get("stream", "")
        if cat == "kernel":
            graph = 1 if any("graph" in k.lower() and v not in (None, 0, -1, "") for k, v in args.items()) else 0
            gpu.append(("K", s, e, stream, ev.get("name", ""), "", graph))
        elif cat == "gpu_memcpy":
            name = ev.get("name", "")  # e.g. "Memcpy DtoH (Device -> Pinned)"
            direction = next((w for w in name.split() if len(w) == 4 and w[1] == "t"), name)
            gpu.append(("C", s, e, stream, direction, args.get("bytes", ""), 0))
        elif cat == "gpu_memset":
            gpu.append(("S", s, e, stream, "memset", args.get("bytes", ""), 0))
        elif cat == "user_annotation":
            nvtx.append((s, e, ev.get("name", "")))
    return gpu, nvtx, {}


def write_gz(path, header, rows):
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(argv):
    if len(argv) != 4 or argv[1] not in ("nsys", "torch"):
        sys.exit(__doc__)
    kind, src, out = argv[1], pathlib.Path(argv[2]), pathlib.Path(argv[3])
    gpu, nvtx, meta = (from_nsys if kind == "nsys" else from_torch)(src)
    if not gpu:
        sys.exit(f"extract.py: no GPU activity in {src}; was anything captured?")
    gpu.sort(key=lambda r: (r[1], r[2]))
    nvtx.sort()
    write_gz(out / "gpu.csv.gz", GPU_COLS, gpu)
    write_gz(out / "nvtx.csv.gz", ["start_ns", "end_ns", "text"], nvtx)
    counts = {k: sum(1 for r in gpu if r[0] == k) for k in "KGCS"}
    info = {"source": kind, "file": src.name, "bytes": src.stat().st_size, "sha256": sha256(src), "counts": counts,
            "graph_kernels": sum(r[6] for r in gpu), "nvtx_ranges": len(nvtx), "first_ns": gpu[0][1],
            "last_ns": max(r[2] for r in gpu), "meta": meta}
    (out / "trace.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"{out.name}: {len(gpu)} GPU activities {counts}, {len(nvtx)} ranges")


if __name__ == "__main__":
    main(sys.argv)
