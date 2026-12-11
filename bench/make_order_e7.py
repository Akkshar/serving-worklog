#!/usr/bin/env python3
"""#7 serving worklog: E7's order files (PROTOCOL v1.6, section 13), for run-order.ps1.

  make_order_e7.py --stage fit    > runs/order-e7-fit.txt     the 14 fit probes: W1 at c = 4, one per configuration
                                                              and stack, all of them, in the pre-registered order
  make_order_e7.py --stage points > runs/order-e7-points.txt  the confirming probes, then the timed runs, from the
                                                              fit probes' data by analysis/e7.py's rules

--stage points refuses (exit 1) while any probe is undone (no VALID run and fewer than two attempts), so no choice is
made by hand or early. It imports analysis/e7.py (from the analysis/ folder next to this script's bench/: the
workspace's when run from there, the repo's in a clone; or --analysis directories, first one first), so the order
and the report apply the same rules. Run with the frozen vLLM venv's Python in WSL:
  ~/serving-worklog/.venv-vllm/bin/python bench/make_order_e7.py --stage fit
"""
import argparse
import pathlib
import sys

WORKSPACE_ANALYSIS = str(pathlib.Path(__file__).resolve().parents[1] / "analysis")  # 2026-12-10: not written in
REPEATS = (1, 2, 3)  # v1.6 (decision 3): 3 repeats per timed point


def stage_fit(e7):
    out = ["# E7 fit probes (PROTOCOL v1.6, section 13): W1 at c = 4 on M4, one per configuration and stack, all 14,",
           "# whatever the results. The stack that goes first alternates by configuration. run-order.ps1 re-runs an",
           "# INVALID probe once. Written by bench/make_order_e7.py --stage fit."]
    for i, cfg in enumerate(e7.CONFIGS):
        for s in (e7.STACKS if i % 2 == 0 else e7.STACKS[::-1]):
            out.append(f"1 {s} {e7.MODEL} W1 4 E7:fit-{cfg}")
    return out


def stage_points(e7):
    atts = e7.attempts()
    g = e7.grid(atts)
    waiting = []
    for s in e7.STACKS:
        cfg, status = e7.choice(g, s)
        if status.startswith("awaiting"):
            waiting.append(f"{s}: {status}")
    if waiting:
        sys.exit("not yet: " + "; ".join(waiting))
    out = ["# E7 confirming probes and timed runs (PROTOCOL v1.6, section 13), from the fit probes' data by",
           "# analysis/e7.py's rules. Written by bench/make_order_e7.py --stage points."]
    chosen = {}
    for s in e7.STACKS:
        cfg, status = e7.choice(g, s)
        h = e7.headroom(g[s][cfg]) if cfg else None
        _, n2 = e7.confirm_plan(g, s)
        out.append(f"# {s}: {cfg or '-'} ({status})"
                   + (f"; measured peak {h['P']:,} MiB, headroom {h['headroom_mib']:,} MiB = {h['tokens']:,} tokens, "
                      f"estimate {h['capacity']:,}" if h else ""))
        if cfg:
            chosen[s] = cfg
    for s in e7.STACKS:
        cfg, n2 = e7.confirm_plan(g, s)
        if cfg and n2:
            out.append(f"1 {s} {e7.MODEL} W1 4 E7:fit-{cfg}-n{n2}")
        elif cfg:
            out.append(f"# {s}: no confirming probe (less than {e7.STEP} tokens of room)")
    for r in REPEATS:
        for s in (e7.STACKS if r % 2 == 1 else e7.STACKS[::-1]):
            if s not in chosen:
                continue
            for wl, c in e7.POINTS:
                out.append(f"{r} {s} {e7.MODEL} {wl} {c} E7:{chosen[s]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("fit", "points"), required=True)
    ap.add_argument("--analysis", action="append", default=[],
                    help=f"directory to import e7 and common from (repeatable; default {WORKSPACE_ANALYSIS})")
    a = ap.parse_args()
    for d in reversed(a.analysis or [WORKSPACE_ANALYSIS]):
        sys.path.insert(0, d)
    import e7
    print("\n".join(stage_fit(e7) if a.stage == "fit" else stage_points(e7)))


if __name__ == "__main__":
    main()
