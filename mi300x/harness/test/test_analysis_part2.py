#!/usr/bin/env python3
"""#7 part 2 (MI300X), PROTOCOL v1.4: unit tests of the part 2 analysis changes, on synthetic inputs. No GPU,
no network; writes only under a new temporary folder. Every number here is a test value, never a finding.

Covers:
- common.limits(): KV-limited from the logged token capacity (pinned if none logged), M3's vLLM pool in bytes, the
  slot cap SGLang logs, W4's shared prefix held once; common.bandwidth() from a step-0 bandwidth.json;
- weights.py: the vision and MTP groups left out of the bytes read per step, on a fake M3-shaped safetensors file;
  part 1's tensor names keep their groups;
- e1.ceiling() with M3's state traffic; e2.agree(); short cells (common.short, n_txt; e3.better, delta);
- make_order_e3_mi300x.py: part 1's rate rule (rates worked out by hand below), with and without the high-c runs; v1.4's
  requests per rate, max(200, 120 s x the top rate), and the run-time estimate that uses it (by hand); the stops (an
  incomplete cell, a partial high-c file); --without-high-c; --models M2; the order's layout, each line parsed by
  run_order.py; an existing order that differs is never replaced;
- budget_check.py (PROTOCOL v1.4, 10.11) on synthetic run folders, with the stub e2.py: a run's wall, measured and fixed
  times; the fixed costs and c = 64 throughputs from VALID main runs only (an INVALID run, a knob run and the high-c
  runs left out); the pilot's projection (the latest run per stack and model) and its exit 3; after-e2's projection
  (high-c and E5 by hand, E3 from the plan's estimates) and its decision either side of the line, the hours used before
  a reboot counted; a decision kept once written; get; before-e3's three outcomes, the high-c ceiling, the stops.
Usage: test_analysis_part2.py <workspace analysis dir> <harness dir>
       test_analysis_part2.py --fake-safetensors <model dir>   (writes the fake M3 weights file; run-cpu-test.sh uses it)
"""
import contextlib
import csv
import datetime as dt
import hashlib
import io
import json
import os
import pathlib
import struct
import sys
import shutil
import tempfile

# a fake M3-shaped checkpoint: (name, dtype, shape); BF16 = 2 B, F32 = 4 B. Groups by hand:
#   input_embedding 16x8x2 = 256; layers 48x4 + 8x8x2 + 8x8x2 = 448; other 8x2 = 16; lm_head 256;
#   vision 128 + 128 = 256; mtp 128 + 8x16x2 = 384
#   read per step = layers + other + lm_head = 720; on disk = 1,616
FAKE_M3 = [("model.language_model.embed_tokens.weight", "BF16", [16, 8]),
           ("model.language_model.layers.0.linear_attn.A_log", "F32", [48]),
           ("model.language_model.layers.0.mlp.down_proj.weight", "BF16", [8, 8]),
           ("model.language_model.layers.3.self_attn.q_proj.weight", "BF16", [8, 8]),
           ("model.language_model.norm.weight", "BF16", [8]),
           ("lm_head.weight", "BF16", [16, 8]),
           ("model.visual.blocks.0.attn.qkv.weight", "BF16", [8, 8]),
           ("model.visual.merger.mlp.0.weight", "BF16", [8, 8]),
           ("mtp.layers.0.mlp.down_proj.weight", "BF16", [8, 8]),
           ("mtp.fc.weight", "BF16", [8, 16])]
FAKE_M3_GROUPS = {"input_embedding": 256, "layers": 448, "other": 16, "lm_head": 256, "vision": 256, "mtp": 384}


def write_fake_safetensors(model_dir):
    header, off = {}, 0
    for name, dt, shape in FAKE_M3:
        n = {"BF16": 2, "F32": 4}[dt]
        for s in shape:
            n *= s
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(header).encode()
    pathlib.Path(model_dir, "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + bytes(off))


if sys.argv[1:2] == ["--fake-safetensors"]:
    write_fake_safetensors(sys.argv[2])
    sys.exit(0)

AN, HR = map(pathlib.Path, sys.argv[1:3])
TMP = pathlib.Path(tempfile.mkdtemp(prefix="part2-analysis-test-"))
STEP0 = TMP / "step0"
STEP0.mkdir()
(STEP0 / "bandwidth.json").write_text(json.dumps({"device_name": "fake-gpu", "results": [
    {"gib": 2.0, "bytes": 2 * 2 ** 30, "iters": 11, "gb_per_s": 4000.5},
    {"gib": 8.0, "bytes": 8 * 2 ** 30, "iters": 11, "gb_per_s": 4100.0}]}))
os.environ.update(PLATFORM="mi300x", RAW_DIR=str(TMP / "raw"), DERIVED_DIR=str(TMP / "derived"), STEP0_DIR=str(STEP0))
sys.path[:0] = [str(AN), str(HR)]
import budget_check as bc  # noqa: E402
import common  # noqa: E402
import e1  # noqa: E402
import e2  # noqa: E402
import e3  # noqa: E402
import make_order_e3_mi300x as mo  # noqa: E402
import run_order  # noqa: E402
import weights  # noqa: E402

N_OK, FAILS = 0, []


def check(name, got, want):
    global N_OK
    if got == want:
        N_OK += 1
        print(f"  ok   {name}")
    else:
        FAILS.append(name)
        print(f"  FAIL {name}: got {got!r}, expected {want!r}")


def stops(fn, *args):
    """The SystemExit message fn raises, or None if it returns."""
    try:
        fn(*args)
    except SystemExit as e:
        return str(e.code)
    return None


# ---------------------------------------------------------------- common
check("PLATFORM=mi300x: models M2, M3; c up to 256; no part 1 sizes",
      (common.MODELS, common.CONCURRENCY[-2:], common.N_KV, common.RAW_NAME), (("M2", "M3"), (128, 256), {},
                                                                                 "data/raw-mi300x"))
check("short cells (v1.4, 10.10): 1 or 2 VALID runs are short, 0 or 3 aren't; a pair is short if either side is",
      [common.short(n) for n in (0, 1, 2, 3)] + [common.short(3, 2), common.short(3, 0), common.n_txt(2), common.n_txt(3)],
      [False, True, True, False, True, False, " (n = 2)", ""])
check("e3: a short pair isn't compared ('short'); no data on a side stays 'no data'; 3 a side is section 8's",
      [e3.better([1.0, 2.0], [1.0, 2.0, 3.0], "a"), e3.better([], [1.0, 1.0], None), e3.better([5.0] * 3, [1.0] * 3, "a"),
       e3.delta("short", 1.5)], ["short", "no data", "vllm", "short"])
PINS = {"models": {"M2": {"kv_bytes_per_token": 57344, "hybrid": False},
                   "M3": {"kv_bytes_per_token": 65536, "state_bytes_per_seq": 153944064, "hybrid": True}}}


def run(stack, model, wl, logged=None, kv_tokens=None, pool=None):
    return {"stack": stack, "model": model, "workload": wl, "kv_hybrid": model == "M3", "kv_tokens": kv_tokens,
            "kv_pool_bytes": pool, "kv_logged": logged, "pins": PINS}


def lim(r, c, prefix=False):
    d = common.limits(r, c, prefix)
    return d["kv_limited"], d["slot_limited"]


r = run("vllm", "M2", "W1", {"kv_cache_tokens": 100000}, kv_tokens=100000)
check("M2 vLLM W1 at N = 100,000: c = 195 holds 99,840 tokens (fits), c = 196 holds 100,352 (KV-limited); no slot cap",
      (lim(r, 195), lim(r, 196)), ((False, None), (True, None)))
check("nothing logged: the pinned kv_tokens", lim(run("vllm", "M2", "W1", None, kv_tokens=100000), 196), (True, None))
check("the logged capacity wins over the pinned one (99,000 logged: c = 194 holds 99,328)",
      lim(run("vllm", "M2", "W1", {"kv_cache_tokens": 99000}, kv_tokens=100000), 194), (True, None))
r = run("sglang", "M2", "W1", {"max_total_num_tokens": 100000, "max_running_requests": 150}, kv_tokens=100000)
check("M2 SGLang: c = 128 neither; c = 256 KV-limited and above the running cap 150", (lim(r, 128), lim(r, 256)),
      ((False, False), (True, True)))
r = run("sglang", "M3", "W1", {"max_total_num_tokens": 632064, "max_running_requests": 89}, kv_tokens=632064)
check("M3 SGLang (S = 269, cap S // 3 = 89): c = 64 neither; c = 128 slot-limited only", (lim(r, 64), lim(r, 128)),
      ((False, False), (False, True)))
# M3 vLLM, W2: one sequence = 2,176 x 65,536 + 153,944,064 = 296,550,400 B; a pool of exactly 100 of them
r = run("vllm", "M3", "W2", {"pool_gib": 27.62}, pool=29_655_040_000)
check("M3 vLLM: pool = 100 sequences' KV + state; c = 100 fits, c = 101 doesn't (the pinned bytes, not the rounded log)",
      (lim(r, 100), lim(r, 101)), ((False, None), (True, None)))
r = run("sglang", "M2", "W4", {"max_total_num_tokens": 4224}, kv_tokens=4224)
check("W4 at N = 4,224, prefix held once: c = 12 (4,096) fits, c = 13 (4,352) doesn't; no prefix: c = 3 fits, 4 doesn't",
      (lim(r, 12, True), lim(r, 13, True), lim(r, 3), lim(r, 4)),
      ((False, None), (True, None), (False, None), (True, None)))
bw, src = common.bandwidth()
check("bandwidth(): the largest copy's GB/s, with where it comes from", (bw, "8 GiB" in src, "fake-gpu" in src),
      (4100.0e9, True, True))

# ---------------------------------------------------------------- weights.py
check("weights.group(): M3's vision tower and MTP head have their own groups; part 1's names keep theirs",
      [weights.group(n) for n in ("model.visual.blocks.0.attn.qkv.weight", "visual.merger.mlp.0.weight",
                                  "mtp.layers.0.mlp.down_proj.weight", "model.language_model.embed_tokens.weight",
                                  "lm_head.weight", "model.language_model.layers.0.linear_attn.A_log",
                                  "model.language_model.norm.weight", "model.layers.0.self_attn.q_proj.qweight",
                                  "model.embed_tokens.weight", "model.norm.weight")],
      ["vision", "vision", "mtp", "input_embedding", "lm_head", "layers", "other", "layers", "input_embedding", "other"])
fake = TMP / "Qwen3.8-27B-fake"
fake.mkdir()
(fake / "config.json").write_text(json.dumps({"text_config": {"tie_word_embeddings": False}}))
write_fake_safetensors(fake)
mb = weights.model_bytes("M3", fake)
check("model_bytes, fake M3: groups by hand; read per step 720 B (no vision, no MTP); on disk 1,616 B",
      (mb["groups"], mb["read_per_step_bytes"], mb["on_disk_bytes"], mb["tie_word_embeddings"]),
      (FAKE_M3_GROUPS, 720, 1616, False))
check("weights.py <out> M3=<dir>: the explicit model replaces the laptop's two",
      (weights.main(TMP / "mb.json", {"M3": fake}), sorted(json.loads((TMP / "mb.json").read_text()))), (None, ["M3"]))

# ---------------------------------------------------------------- e1, e2
e1.KVB["M3"], e1.STATE["M3"] = 65536, 2 * 153944064
check("e1.ceiling(): bandwidth / (weights + context x KV bytes + 2 x state bytes)",
      e1.ceiling(1_000_000_000, "M3", 128), 4100.0e9 / (1_000_000_000 + 128 * 65536 + 2 * 153944064))
check("e2.agree(): one value, none, or mixed", [e2.agree([]), e2.agree([True, True]), e2.agree([False, True]),
                                                e2.agree([None, None])], [None, True, "mixed", None])

# ---------------------------------------------------------------- make_order_e3_mi300x.py
# Synthetic E2 cells: goodput = c x 0.1 req/s on vLLM, c x 0.09 on SGLang; output = c x 50 tok/s on vLLM, c x 45 on
# SGLang. M2 x W1 (256 output tokens), by hand:
#   c = 1..64 only: G* = 6.4 (vLLM c = 64), X* = 3,200 / 256 = 12.5; 0.5 G* = 3.2 to 1.1 X* = 13.75, ratio 4.296875,
#   step 4.296875 ** (1/5) = 1.33854: 3.2, 4.2833, 5.7334, 7.6744, 10.272, 13.75 -> 3.2, 4.3, 5.7, 7.7, 10, 14
#   with c = 128, 256: G* = 25.6, X* = 12,800 / 256 = 50; 12.8 to 55 (the same ratio): 12.8, 17.133, 22.934, 30.698,
#   41.090, 55 -> 13, 17, 23, 31, 41, 55
# Requests per rate (v1.4), max(200, ceil(120 s x top rate)): top 14 -> 1,680; top 55 -> 6,600.
# Estimated measured time with the high-c runs, M2 W1, per rate N / min(rate, the stack's capacity) + 2 s:
#   vLLM capacity 50 req/s (12,800 / 256): 6,600 x (1/13 + 1/17 + 1/23 + 1/31 + 1/41 + 1/50) + 12
#     = 6,600 x 0.2558732 + 12 = 1,700.8 s = 28.3 min;
#   SGLang capacity 45 req/s (11,520 / 256): 41 stays, 55 -> 45: 6,600 x 0.2580954 + 12 = 1,715.4 s = 28.6 min.
# A slow cell (M3 W2's goodput and output divided by 20), c = 1..64: G* = 0.32 (vLLM c = 64), X* = 160 / 128 = 1.25;
#   0.16 to 1.375, ratio 8.59375, step 1.53757: 0.16, 0.24601, 0.37826, 0.58160, 0.89425, 1.375
#   -> 0.16, 0.25, 0.38, 0.58, 0.89, 1.4; 120 x 1.4 = 168 < 200, so 200 and no "/n".
COLS = ["model", "workload", "stack", "concurrency", "kv_limited", "slot_limited", "n_runs", "run_ids",
        "output_tok_per_s", "goodput_req_per_s"]


def e2_rows(high="3", tweak=None):
    rows = []
    for m in mo.MODELS:
        for w in mo.WLS:
            for c in mo.MAIN_C + mo.HIGH_C:
                for s in mo.STACKS:
                    n = high if c in mo.HIGH_C else "3"
                    g, x = (0.1, 50) if s == "vllm" else (0.09, 45)
                    rows.append({"model": m, "workload": w, "stack": s, "concurrency": str(c), "kv_limited": "False",
                                 "slot_limited": "", "n_runs": n,
                                 "run_ids": " ".join(f"{m}-{w}-{s}-{c}-r{i}" for i in range(int(n))),
                                 "output_tok_per_s": str(c * x) if n != "0" else "",
                                 "goodput_req_per_s": str(round(c * g, 4)) if n != "0" else ""})
    if tweak:
        tweak(rows)
    return rows


MAIN_ONLY, WITH_HIGH = [3.2, 4.3, 5.7, 7.7, 10.0, 14.0], [13.0, 17.0, 23.0, 31.0, 41.0, 55.0]
check("rule, M2 W1, c = 1..64: 3.2, 4.3, 5.7, 7.7, 10, 14 (by hand)",
      mo.plan_for(e2_rows(), ["M2"], False)[("M2", "W1")]["rates"], MAIN_ONLY)
check("rule, M2 W1, with the high-c runs: 13, 17, 23, 31, 41, 55 (by hand)",
      mo.plan_for(e2_rows(), ["M2"], True)[("M2", "W1")]["rates"], WITH_HIGH)
check("requests per rate: max(200, ceil(120 s x top)); 120 x 2.2 = 264.00000000000006 still gives 264",
      [mo.n_requests(x) for x in (14, 55, 2.2, 1.7, 1.66, 1.4, 0.2)], [1680, 6600, 264, 204, 200, 200, 200])
check("plan, M2 W1: N = 1,680 (c = 1..64), 6,600 (with the high-c runs)",
      (mo.plan_for(e2_rows(), ["M2"], False)[("M2", "W1")]["n"], mo.plan_for(e2_rows(), ["M2"], True)[("M2", "W1")]["n"]),
      (1680, 6600))
est = mo.plan_for(e2_rows(), ["M2"], True)[("M2", "W1")]["est"]
check("estimate with N, M2 W1 with the high-c runs: vLLM 28.3 min, SGLang 28.6 min (by hand)",
      (round(est["vllm"] / 60, 1), round(est["sglang"] / 60, 1)), (28.3, 28.6))


def slow_m3w2(rows):
    for r in rows:
        if (r["model"], r["workload"]) == ("M3", "W2") and r["output_tok_per_s"]:
            r["output_tok_per_s"] = str(float(r["output_tok_per_s"]) / 20)
            r["goodput_req_per_s"] = str(round(float(r["goodput_req_per_s"]) / 20, 4))


slow = mo.plan_for(e2_rows(tweak=slow_m3w2), ["M3"], False)[("M3", "W2")]
check("a slow cell: rates 0.16, 0.25, 0.38, 0.58, 0.89, 1.4; N = 200, part 1's count (by hand)",
      (slow["rates"], slow["n"]), ([0.16, 0.25, 0.38, 0.58, 0.89, 1.4], 200))


def short_cell(rows):
    next(r for r in rows if (r["model"], r["concurrency"], r["stack"]) == ("M3", "32", "sglang"))["n_runs"] = "2"


check("rule stops on a c = 1..64 cell without its 3 runs",
      "M3 W1 is not complete" in (stops(mo.plan_for, e2_rows(tweak=short_cell), ["M2", "M3"], False) or ""), True)

stub = TMP / "stub-analysis"
stub.mkdir()
(stub / "e2.py").write_text("import os, pathlib, shutil\n"
                            "d = pathlib.Path(os.environ['DERIVED_DIR']); d.mkdir(parents=True, exist_ok=True)\n"
                            "shutil.copy(os.environ['STUB_E2_CSV'], d / 'e2.csv')\n"
                            "print('stub e2.py: copied', os.environ['STUB_E2_CSV'])\n")


def e2_csv(rows):
    """Writes rows as an e2.csv for the stub e2.py to copy, and points the stub at it."""
    src = TMP / f"e2-{len(list(TMP.glob('e2-*.csv')))}.csv"
    with open(src, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    os.environ.update(ANALYSIS=str(stub), STUB_E2_CSV=str(src))
    return src


def gen(rows, out, *flags):
    """make_order_e3_mi300x.main() on rows, with the stub e2.py; returns (stop message or None, order lines)."""
    src = e2_csv(rows)
    msg = stops(mo.main, [str(out), *flags])
    lines = pathlib.Path(out).read_text().splitlines() if pathlib.Path(out).exists() else []
    return msg, lines, hashlib.sha256(src.read_bytes()).hexdigest()


out = TMP / "order-mi300x-e3.txt"
msg, lines, sha = gen(e2_rows(), out)
body = [x for x in lines if not x.startswith("#")]
check("order, both models with the high-c runs: written, 24 runs (2 models x 2 workloads x 2 stacks x 3)",
      (msg, len(body)), (None, 24))
check("order: r1 vLLM first, rates ascending; r2 SGLang first, rates descending; r3 as r1",
      (body[0], body[8], body[16]), ("1 vllm M2 W1 rate:13,17,23,31,41,55/n6600",
                                     "2 sglang M2 W1 rate:55,41,31,23,17,13/n6600",
                                     "3 vllm M2 W1 rate:13,17,23,31,41,55/n6600"))
check("order header: M2 W1's N and its estimate (by hand above)",
      any("M2 W1:" in x and "; N 6600; " in x and "vllm 28.3 min, sglang 28.6 min" in x for x in lines), True)
check("order header: e2.csv's sha256, and that the high-c runs set the ceilings",
      (any(f"sha256 {sha}" in x for x in lines), any("and the high-c runs (c = 128, 256)" in x for x in lines)),
      (True, True))
parsed = [run_order.parse(x) for x in body]
check("every line parses with run_order.py as an open-loop rate list; 24 distinct resume keys",
      (all(p is not None and p["sweep"][0] == "--rate" for p in parsed), len({p["key"] for p in parsed if p})),
      (True, 24))
check("run_order.py gives the client --num-requests 6600; the resume key's pattern is rate-n6600",
      (parsed[0]["sweep"], parsed[0]["key"]),
      (["--rate", "13,17,23,31,41,55", "--num-requests", "6600"], "1 vllm M2 W1 rate-n6600 -"))
msg_s, lines_s, _ = gen(e2_rows(high="0", tweak=slow_m3w2), TMP / "o-slow.txt", "--models", "M3")
check("high-c cut, M3: the slow W2 lines have no /n (the client's 200); W1 has /n1680",
      sorted({x.split()[4].partition("/n")[2] or "200" for x in lines_s if not x.startswith("#") and " W2 " in x}) +
      sorted({x.split()[4].partition("/n")[2] or "200" for x in lines_s if not x.startswith("#") and " W1 " in x}),
      ["200", "1680"])
msg2, lines2, _ = gen(e2_rows(), out)
check("the same E2 again: the same order, kept", (msg2, lines2 == lines), (None, True))
msg3, _, _ = gen(e2_rows(high="0"), out)
check("an existing order that differs is never replaced", ("differs from what E2 gives now" in (msg3 or ""),
                                                          out.read_text().splitlines() == lines), (True, True))
msg, lines, _ = gen(e2_rows(high="0"), TMP / "o-cut.txt")
body = [x for x in lines if not x.startswith("#")]
check("high-c file cut (every high-c cell 0 runs): c = 1..64 only, said in the header",
      (msg, body[0], any("no high-c runs (the file was cut)" in x for x in lines)),
      (None, "1 vllm M2 W1 rate:3.2,4.3,5.7,7.7,10,14/n1680", True))


def one_high(rows):
    next(r for r in rows if (r["model"], r["concurrency"]) == ("M3", "128"))["n_runs"] = "1"


msg, lines, _ = gen(e2_rows(high="3", tweak=one_high), TMP / "o-mixed.txt")
check("a partial high-c file stops the script, and nothing is written", ("not all 3 or all 0" in (msg or ""), lines),
      (True, []))
msg, lines, _ = gen(e2_rows(high="3", tweak=one_high), TMP / "o-mixed.txt", "--without-high-c")
body = [x for x in lines if not x.startswith("#")]
check("--without-high-c: c = 1..64 for every model, said in the header",
      (msg, body[0], any("--without-high-c" in x for x in lines)),
      (None, "1 vllm M2 W1 rate:3.2,4.3,5.7,7.7,10,14/n1680", True))
msg, lines, _ = gen(e2_rows(), TMP / "o-m2.txt", "--models", "M2")
body = [x for x in lines if not x.startswith("#")]
check("--models M2: M2's 12 runs only, said in the header",
      (msg, len(body), {x.split()[2] for x in body}, any("M2 only" in x for x in lines)), (None, 12, {"M2"}, True))
check("--models with an unknown model stops", "a comma list" in (stops(mo.main, [str(TMP / "x.txt"), "--models", "M9"])
                                                                or ""), True)

# ---------------------------------------------------------------- budget_check.py (PROTOCOL v1.4, 10.11)
# Synthetic runs. Each closed-loop run has 7 points (c = 1..64), c requests each (64 at c = 64 unless n64 says), all sent
# at once and each taking 10 s, so every point lasts 10 s. By hand:
#   measured = 7 x (10 + 2 s gap) = 84 s; M2 runs: server up 1,000 s + gate 200 s = wall 1,200 s, fixed 1,116 s;
#   M3 runs: 1,900 + 200 = 2,100 s, fixed 2,016 s; request throughput at c = 64 = 64 / 10 = 6.4 req/s.
T0 = 1_800_000_000.0
START = dt.datetime(2026, 12, 8, tzinfo=dt.timezone.utc)
MAIN7 = (1, 2, 4, 8, 16, 32, 64)


def fake_run(root, rid, stack, model, wl, server_s, gate_s=200, valid=True, client_exit=0, knob=None, conc=MAIN7,
             n64=64):
    d = root / rid
    d.mkdir(parents=True)
    z = "%Y-%m-%dT%H:%M:%SZ"
    (d / "run.json").write_text(json.dumps({
        "run_id": rid, "stack": stack, "model": model, "workload": wl, "knob": knob,
        "sweep_args": ["--concurrency", ",".join(map(str, conc))], "server_started_utc": START.strftime(z),
        "server_stopped_utc": (START + dt.timedelta(seconds=server_s)).strftime(z), "preflight": {"gate_wait_s": gate_s},
        "validity": {"valid": valid}, "client_exit": client_exit}))
    recs = [{"phase": "warmup", "point": "c=1", "send_wall": T0 - 500, "e2e": 60.0}]
    for i, c in enumerate(conc):
        recs += [{"phase": "measure", "point": f"c={c}", "send_wall": T0 + 100 * i, "e2e": 10.0}
                 for _ in range(n64 if c == 64 else c)]
    recs.append({"phase": "measure", "point": "c=1", "send_wall": T0, "e2e": None})   # a failed request
    (d / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return d


SERVER_S = {"M2": 1000, "M3": 1900}
RAWB, TESTB = TMP / "bc-raw", TMP / "bc-test"
for m in mo.MODELS:
    for s in mo.STACKS:
        for w in mo.WLS:
            fake_run(RAWB, f"20261208T01-{s}-{m}-{w}", s, m, w, SERVER_S[m])
fake_run(RAWB, "20261208T02-vllm-M2-W1-invalid", "vllm", "M2", "W1", 9000, valid=False, n64=640)
fake_run(RAWB, "20261208T02-vllm-M3-W2-knob", "vllm", "M3", "W2", 9000, knob="prefix-off", n64=640)
for w in mo.WLS:
    fake_run(RAWB, f"20261208T03-sglang-M2-{w}-highc", "sglang", "M2", w, 5000, conc=(128, 256))
FIXED = {(s, m): SERVER_S[m] + 200 - 84 for s in mo.STACKS for m in mo.MODELS}

_, wall, measured, pts = bc.run_times(RAWB / "20261208T01-vllm-M2-W1")
check("budget_check run_times: wall 1,200 s, measured 84 s, c = 64 point 64 requests in 10 s, warm-up and a failed "
      "request's missing e2e handled (by hand)", (wall, measured, pts["c=64"], pts["c=1"][0]), (1200.0, 84.0, (64, 10.0), 2))
fixed, x64, w2 = bc.costs(bc.load(RAWB))
check("costs: fixed 1,116 s (M2) and 2,016 s (M3) on both stacks; the high-c runs left out (by hand)", fixed, FIXED)
check("costs: 6.4 req/s at c = 64 in every cell; the INVALID run and the knob run (64 req/s) left out",
      sorted(set(x64.values())) + [len(x64)], [6.4, 8])
check("costs: M3's W2 measured time 84 s per stack", w2, {"vllm": 84.0, "sglang": 84.0})

for m in mo.MODELS:
    for s in mo.STACKS:
        fake_run(TESTB, f"20261208T05-{s}-{m}-W1", s, m, "W1", SERVER_S[m])
    fake_run(TESTB, f"20261208T06-vllm-{m}-W4-knob", "vllm", m, "W4", 9000, knob="prefix-off", conc=(64,))
fake_run(TESTB, "20261208T04-vllm-M2-W1-older", "vllm", "M2", "W1", 4000)
fake_run(TESTB, "20261208T07-sglang-M3-W1-failed", "sglang", "M3", "W1", 100, client_exit=1)
fake_run(TESTB, "20261208T08-vllm-M2-W1-crosscheck", "vllm", "M2", "W1", 300, conc=(8,))
os.environ.update(RAW_DIR=str(RAWB), TEST_DIR=str(TESTB), DERIVED_DIR=str(TMP / "bc-derived"), UPTIME_H="1.5")


def bcall(log, *argv):
    """budget_check.main(argv) with LOG_DIR = TMP/log; returns (exit code or stop message, stdout, budget.json)."""
    os.environ["LOG_DIR"] = str(TMP / log)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            rc = bc.main(list(argv))
        except SystemExit as e:
            rc = str(e.code)
    bj = TMP / log / "budget.json"
    return rc, buf.getvalue(), (json.loads(bj.read_text()) if bj.exists() else None)


# pilot, by hand: the latest W1 run over c = 1..64 per stack and model (the older vLLM M2 run, the failed SGLang M3 run
#   and the one-point cross-check run left out),
#   9 x (1,200 + 1,200 + 2,100 + 2,100) s = 59,400 s = 16.5 h; used 1.5 h. Credit 38 h: line 32 h, 18 h fits.
#   Credit 23 h: line 17 h, past it: exit 3.
rc, _, book = bcall("bc-pilot", "pilot", "--credit-h", "38")
pr = book["stages"]["pilot"]
check("pilot: 16.5 h projected for E1 + E2 from the latest W1 runs (by hand); fits a 38 h credit, exit 0",
      (rc, pr["e1e2_projected_h"], pr["fits"], pr["per_stack_model"]["vllm M2"]["run_id"],
       pr["per_stack_model"]["sglang M3"]["wall_s"]), (0, 16.5, True, "20261208T05-vllm-M2-W1", 2100.0))
check("pilot: a 23 h credit (line 17 h) gives exit 3", bcall("bc-pilot-over", "pilot", "--credit-h", "23")[0], 3)

# after-e2, by hand: high-c = per model, workload and stack 3 x (fixed + 2 x (1,024 / 6.4 + 2 s)) = 3 x (fixed + 324 s):
#   M2 4 x 3 x 1,440 = 17,280 s, M3 4 x 3 x 2,340 = 28,080 s; 45,360 s = 12.6 h.
#   E5 = 2 stacks x 6 runs x (2,016 + 84 s) = 25,200 s = 7.0 h. E3 = 3 x (fixed + the plan's estimate) per model,
#   workload and stack, c = 1..64 (the order tests above check the estimates by hand).
e2_csv(e2_rows())
E3_LOW = sum(3 * (FIXED[(s, m)] + p["est"][s]) for (m, w), p in mo.plan_for(e2_rows(), list(mo.MODELS), False).items()
             for s in mo.STACKS) / 3600
TOTAL = 12.6 + E3_LOW + 7.0
rc, _, book = bcall("bc-a", "after-e2", "--credit-h", "100")
a2 = book["stages"]["after-e2"]
check("after-e2: high-c 12.6 h and E5 7.0 h (by hand), E3 from the plan; plenty of credit: high_c = run",
      (rc, a2["high_c_h"], a2["e5_h"], a2["e3_h"], a2["remaining_projected_h"], a2["used_h"], a2["decisions"]),
      (0, 12.6, 7.0, round(E3_LOW, 2), round(TOTAL, 2), 1.5, {"high_c": "run"}))
rc, out, book2 = bcall("bc-a", "after-e2", "--credit-h", "10")
check("after-e2 again with less credit: the first decision is kept, not recomputed",
      (rc, "already decided" in out, book2 == book), (0, True, True))
x = ("--hours-before-boot", "2")
cut = bcall("bc-b", "after-e2", "--credit-h", str(6 + 1.5 + 2 + TOTAL - 0.01), *x)
run_ = bcall("bc-c", "after-e2", "--credit-h", str(6 + 1.5 + 2 + TOTAL + 0.01), *x)
check("after-e2 either side of the line, 2 h used before a reboot counted: cut 0.01 h short, run 0.01 h over",
      (cut[2]["stages"]["after-e2"]["decisions"]["high_c"], cut[2]["stages"]["after-e2"]["used_h"],
       run_[2]["stages"]["after-e2"]["decisions"]["high_c"]), ("cut", 3.5, "run"))
check("get high_c prints the decision", (bcall("bc-a", "get", "high_c")[:2]), (0, "run\n"))
check("get e5 before before-e3 has run: exit 2", bcall("bc-a", "get", "e5")[0], 2)
check("get with an unknown key stops", "get: one of" in str(bcall("bc-a", "get", "bogus")[0]), True)
check("before-e3 without after-e2's decision: exit 2", bcall("bc-none", "before-e3", "--credit-h", "100")[0], 2)


def before_e3(log, credit, rows):
    (TMP / log).mkdir()
    shutil.copy(TMP / "bc-a" / "budget.json", TMP / log / "budget.json")
    e2_csv(rows)
    rc, _, book = bcall(log, "before-e3", "--credit-h", str(credit))
    return rc, (book["stages"].get("before-e3") if book else None)


# before-e3 with the high-c file cut (every high-c cell 0 runs): E3 as after-e2's; left = credit - 6 - 1.5 h
rc, b = before_e3("bc-d", 100, e2_rows(high="0"))
check("before-e3, plenty left: e5 and m3_e3 run; E3 per model from the plan, E5 7.0 h, c = 1..64 ceilings",
      (rc, b["decisions"], round(sum(b["e3_h"].values()), 1), b["e5_h"], b["high_c_in_ceiling"]),
      (0, {"e5": "run", "m3_e3": "run"}, round(E3_LOW, 1), 7.0, False))
b = before_e3("bc-e", 7.5 + E3_LOW + 7.0 - 0.01, e2_rows(high="0"))[1]
check("before-e3, E3 + E5 0.01 h past what's left: e5 cut, m3_e3 run", b["decisions"], {"e5": "cut", "m3_e3": "run"})
b = before_e3("bc-f", 7.5 + E3_LOW - 0.01, e2_rows(high="0"))[1]
check("before-e3, E3 alone 0.01 h past what's left: e5 and m3_e3 cut", b["decisions"], {"e5": "cut", "m3_e3": "cut"})
E3_HIGH = sum(3 * (FIXED[(s, m)] + p["est"][s]) for (m, w), p in mo.plan_for(e2_rows(), list(mo.MODELS), True).items()
              for s in mo.STACKS) / 3600
b = before_e3("bc-g", 100, e2_rows())[1]
check("before-e3 after the high-c file ran: its runs set the ceilings (N 6,600 for M2 W1), E3 from that plan; about "
      "as long as at c = 1..64, since N grows with the top rate", (b["high_c_in_ceiling"], round(sum(b["e3_h"].values()), 1),
                                                                  round(E3_HIGH, 2) != round(E3_LOW, 2)),
      (True, round(E3_HIGH, 1), True))
check("before-e3 stops on a partial high-c file, as make_order_e3_mi300x.py does",
      "not all 3 or all 0" in str(before_e3("bc-h", 100, e2_rows(tweak=one_high))[0]), True)
gone = TMP / "bc-raw-gap"
shutil.copytree(RAWB, gone)
shutil.rmtree(gone / "20261208T01-vllm-M3-W2")
os.environ["RAW_DIR"] = str(gone)
e2_csv(e2_rows())
check("after-e2 stops when a cell has no VALID c = 64 point",
      "no c = 64 point for ('vllm', 'M3', 'W2')" in str(bcall("bc-gap", "after-e2", "--credit-h", "100")[0]), True)
print(f"  (budget_check test values: E3 {E3_LOW:.2f} h at c = 1..64, {E3_HIGH:.2f} h with the high-c runs)")

print(f"\n{N_OK} ok, {len(FAILS)} FAIL" + (": " + "; ".join(FAILS) if FAILS else "") + f"  (scratch: {TMP})")
sys.exit(1 if FAILS else 0)
