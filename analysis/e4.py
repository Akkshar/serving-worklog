#!/usr/bin/env python3
"""#7 serving worklog, E4: server knobs, one at a time from the default, on M2 × W1 (PROTOCOL v1.3, section 13).

Input: the E4 runs in data/raw (run.json experiment "E4"), against the pre-registered runs/order-e4e5.txt (plus
runs/order-e4e5-contingent.txt once written). analysis/knobs.py holds the rules shared with E5: which runs are used
(VALID and the knob-evidence rule), the 3-repeat requirement for a comparison, and the failure rule.

Comparisons, all by section 8 (> 10 % apart and the min-max ranges don't overlap), per c and metric (output tok/s,
TTFT p50/p99, TPOT p50/p99, goodput):
- every knob against the same stack's in-session E4:default;
- the further comparisons fixed in v1.3: vLLM fp8-kv vs vLLM attn-flashinfer (FP8 alone); fp8-kv vs kv-4224 on each
  stack (KV bytes within 6 %); vLLM attn-flashinfer vs SGLang default (both on FlashInfer); vLLM graphs-8 vs SGLang
  default (decode graphs up to batch 8 on both); vLLM default vs SGLang graphs-64 (decode graphs covering c = 64);
- vLLM vs SGLang at each knob run on both stacks, next to the same at the default;
- a reproducibility check, not a baseline: E4:default against E2's M2 W1 runs, which ran on driver 592.00, Windows
  build 26200 and WSL's default 7 GB, where E4 runs on 621.47, 26300 and 6 GB.
Points are marked KV-limited at the run's own KV size (kv-4224: 4,224 tokens), and maxseqs-15's points above c = 15 as
queued by design.

Writes data/derived/e4-runs.csv (every attempt), e4.csv (one row per stack, knob, c), e4-compare.csv (one row per
comparison, c and metric) and e4.md. Exits 1 while planned runs are still due, so run.sh stops until E4 is done.
"""
import sys

from common import CONCURRENCY, DERIVED, all_runs, conc, pattern, points, repeat_of, write_csv
import knobs as K

EXP, WL = "E4", "W1"
FURTHER = [  # (title, a, b, a's name, b's name), PROTOCOL v1.3 "Further comparisons, fixed now"
    ("FP8 KV cache alone: vLLM `fp8-kv` vs vLLM `attn-flashinfer` (both on FlashInfer)",
     ("vllm", "fp8-kv"), ("vllm", "attn-flashinfer"), "fp8-kv", "attn-flashinfer"),
    ("FP8 vs FP16 at about the same KV bytes: vLLM `fp8-kv` vs vLLM `kv-4224`",
     ("vllm", "fp8-kv"), ("vllm", "kv-4224"), "fp8-kv", "kv-4224"),
    ("FP8 vs FP16 at about the same KV bytes: SGLang `fp8-kv` vs SGLang `kv-4224`",
     ("sglang", "fp8-kv"), ("sglang", "kv-4224"), "fp8-kv", "kv-4224"),
    ("Both stacks on FlashInfer: vLLM `attn-flashinfer` vs SGLang `default`",
     ("vllm", "attn-flashinfer"), ("sglang", "default"), "vLLM", "SGLang"),
    ("Decode CUDA graphs up to batch 8 on both: vLLM `graphs-8` vs SGLang `default`",
     ("vllm", "graphs-8"), ("sglang", "default"), "vLLM", "SGLang"),
    ("Decode CUDA graphs covering c = 64 on both: vLLM `default` vs SGLang `graphs-64`",
     ("vllm", "default"), ("sglang", "graphs-64"), "vLLM", "SGLang"),
]
REPRO = (("output_tok_per_s", "Output tok/s", 1), ("tpot_ms_p50", "TPOT p50 ms", 1), ("ttft_ms_p50", "TTFT p50 ms", 0))


def marks(knob, c):
    return {"kv_limited": K.kv_limited_e(WL, knob, c), "queued_by_design": knob == "maxseqs-15" and c > 15}


def e2_points():
    """E2's VALID M2 W1 closed-loop runs (no knob): {(stack, c): [point rows]}, for the reproducibility check."""
    by = {}
    for d, run in all_runs():
        if (run.get("model"), run.get("workload")) == (K.MODEL, WL) and pattern(run) == "c" and not run.get("knob") \
                and run.get("validity", {}).get("valid"):
            for p in points.rows_for(d):
                p.update(repeat=repeat_of(d.name), concurrency=conc(p["point"]))
                by.setdefault((run["stack"], "E2"), {}).setdefault(p["concurrency"], []).append(p)
    return by


def main():
    plan = K.planned(EXP)
    if not plan:
        print(f"e4: no {EXP} lines in {K.ORDER}")
        return 2
    atts = K.attempts(EXP)
    write_csv(DERIVED / "e4-runs.csv", atts or [{c: None for c in K.ATTEMPT_COLS}], K.ATTEMPT_COLS)
    statuses = {cell: K.cell_status(cell, plan, atts) for cell in K.ordered(plan)}
    pts = K.cell_points(atts)
    cells = K.cell_rows(plan, pts, marks)
    write_csv(DERIVED / "e4.csv", cells)
    cell_ix = {(r["stack"], r["knob"], r["concurrency"]): r for r in cells}

    comps = K.baseline_comps(plan, pts)
    for title, a, b, _, _ in FURTHER:
        if a in plan and b in plan:
            comps += K.pair_comps(pts, a, b, CONCURRENCY, "further", title)
    comps += K.cross_comps(plan, pts)
    e2 = e2_points()
    for s in ("vllm", "sglang"):  # reproducibility: E4's default (a) vs E2's runs (b)
        for c in CONCURRENCY:
            pts[(s, "E2", c)] = e2.get((s, "E2"), {}).get(c, [])
        if (s, "default") in plan:
            comps += K.pair_comps(pts, (s, "default"), (s, "E2"), CONCURRENCY, "reproducibility",
                                  f"{K.STACK_NAME[s]} E4 default vs E2")
    write_csv(DERIVED / "e4-compare.csv", comps)
    idx = K.index(comps)

    L = ["# E4: server knobs on M2 × W1, one at a time from the default", "",
         "Generated by `analysis/e4.py` from the E4 runs in `data/raw`, against the pre-registered "
         "`runs/order-e4e5.txt` (PROTOCOL v1.3, section 13). W1 = chat (256 in, 256 out), closed loop, c = 1 to 64. "
         "A run is used only if it is VALID and its `server.log` shows the knob in effect, with the knob's KV size. "
         "Values are the median over the used repeats; n is shown when there are fewer than 3, and a comparison needs "
         "3 on each side. Δ follows section 8: more than 10 % apart and min–max ranges that don't overlap; ≈ means no "
         "clear difference, – means the comparison isn't possible yet. Min–max ranges are in `e4.csv`.", "",
         "## Runs", ""]
    L += K.md_runs(plan, atts, statuses)
    L += K.md_environment(atts)
    L += ["## Each knob against the same stack's in-session default", "",
          "Knob rows give the knob's value and how it compares with the default at that c (better or worse, by the "
          "ratio of medians).", ""]
    L += K.md_marks(plan, WL)
    L += K.md_vs_default(plan, cell_ix, idx)
    L += ["## Further comparisons (fixed in v1.3)", ""]
    for title, a, b, an, bn in FURTHER:
        if a in plan and b in plan:
            L += [f"### {title}", ""]
            L += K.md_pair(cell_ix, idx, a, b, "further", an, bn)
    L += ["## vLLM vs SGLang at each knob, against the gap at the default", "",
          "Each row compares the two stacks at one knob; the `default` row is the gap the knob rows read against.", ""]
    L += K.md_cross(plan, idx)
    L += ["## Reproducibility check: E4's default against E2's M2 W1 runs", "",
          "Not a baseline. E2 ran on driver 592.00, Windows build 26200 and WSL's default 7 GB; E4 runs on 621.47, "
          "26300 and 6 GB, days later. A difference here spans all of those, and time.", ""]
    for s in ("vllm", "sglang"):
        if (s, "default") not in plan:
            continue
        e2c = {(s, "E2", c): {"n_runs": len(pts[(s, "E2", c)]),
                              **{m: K.spread([p[m] for p in pts[(s, "E2", c)]])[0] for m in K.METRICS}}
               for c in CONCURRENCY}
        L += [f"### {K.STACK_NAME[s]}", "", "| c |" + "".join(f" {lab}: E4 | E2 | Δ |" for _, lab, _ in REPRO),
              "|---|" + "---|" * (3 * len(REPRO))]
        for c in CONCURRENCY:
            line = f"| {c} |"
            for m, _, nd in REPRO:
                line += (f" {K.val_txt(cell_ix.get((s, 'default', c)), m, nd)} | {K.val_txt(e2c[(s, 'E2', c)], m, nd)}"
                         f" | {K.delta_txt(idx.get(('reproducibility', (s, 'default'), (s, 'E2'), c, m)), 'E4', 'E2')} |")
            L.append(line)
        L.append("")
    L += ["Every comparison, including TTFT and TPOT p99, is in `e4-compare.csv`; every attempt, with its validity, "
          "knob evidence, memory peaks and swap use, is in `e4-runs.csv`.", ""]
    (DERIVED / "e4.md").write_text("\n".join(L))

    n = {st: sum(1 for v in statuses.values() if v[0] == st) for st in ("complete", "awaiting", "failed", "incomplete")}
    print(f"e4: {len(atts)} attempts, {sum(a['used'] for a in atts)} used; cells {n}; "
          f"{sum(r['status'] == 'compared' for r in comps)} of {len(comps)} comparisons possible "
          "-> e4-runs.csv, e4.csv, e4-compare.csv, e4.md")
    return 1 if n["awaiting"] else 0


if __name__ == "__main__":
    sys.exit(main())
