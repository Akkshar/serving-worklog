#!/usr/bin/env python3
"""#7 serving worklog, E1 charts (PROTOCOL v1.2 section 5). Reads data/derived/e1.csv, e1-runs.csv,
e1-requests.csv and model-bytes.json; writes docs/img/e1-decode.png and docs/img/e1-thermal.png. Titles and subtitles
are computed from the data.
"""
import json
import statistics

from common import compare  # PROTOCOL section 8 rule, the same function e1.py uses
from plotstyle import (BAND, DERIVED, INK, INK2, LINE_W, MARK_S, MARKER, MODEL_NAME, NAME, SERIES, _renderer, footer,
                       header, plt, read, rng, save, setup, stack_handles, style_ax)

BW = 358e9
KV = {"M1": 114_688, "M2": 57_344}
IN, OUT = 128, 512


def ceiling(model, mb, ctx):
    return BW / (mb[model]["read_per_step_bytes"] + ctx * KV[model])


def decode_chart(cells, runs, mb):
    rows = [("M1", "vllm"), ("M1", "sglang"), ("M2", "vllm"), ("M2", "sglang")]
    ypos = {r: y for r, y in zip(rows, (4.0, 3.0, 1.0, 0.0))}
    fr = [r[k] for r in cells for k in ("frac_read_start", "frac_read_end")]
    assert 0 < min(fr) and max(fr) < 1, "a fraction outside 0-100 % means the ceiling is wrong"
    m1 = [r[k] * 100 for r in cells if r["model"] == "M1" for k in ("frac_read_start", "frac_read_end")]
    m2 = [r[k] * 100 for r in cells if r["model"] == "M2" for k in ("frac_read_start", "frac_read_end")]
    verdicts = []
    for m in ("M1", "M2"):
        a = [r["decode_tok_s"] for r in runs if r["model"] == m and r["stack"] == "vllm"]
        b = [r["decode_tok_s"] for r in runs if r["model"] == m and r["stack"] == "sglang"]
        verdicts.append(compare(a, b, True)[0])
    diff = "No clear vLLM–SGLang difference in either model (PROTOCOL section 8)." if verdicts == [None, None] else \
        "vLLM–SGLang differences: see e1.md."

    fig, ax = plt.subplots(figsize=(8, 3.7))
    fig.subplots_adjust(left=0.20, right=0.97)
    header(fig, f"E1: batch-1 decode runs at {rng(min(m1), max(m1))} % (M1) and {rng(min(m2), max(m2))} % (M2) "
                f"of the memory-bandwidth ceiling",
           f"Ceiling = 358 GB/s ÷ (weight bytes a decode step reads + KV cache), from context 128 to 640, so each "
           f"run's share is a range. {diff}", axes_titles=False)
    footer(fig, "Dot = median of 3 runs, line = min–max. W3: 128 in, 512 out, c=1, 32 requests per run. "
                "PROTOCOL v1.2. Source: data/derived/e1.csv via analysis/plot_e1.py.")
    for m in ("M1", "M2"):
        lo, hi = ceiling(m, mb, IN + OUT), ceiling(m, mb, IN)
        y0 = min(ypos[(m, s)] for s in ("vllm", "sglang")) - 0.45
        y1 = max(ypos[(m, s)] for s in ("vllm", "sglang")) + 0.45
        ax.fill_betweenx([y0, y1], lo, hi, color=BAND, lw=0)
        ax.plot([hi, hi], [y0, y1], color=INK2, lw=0.8)
        ax.text(hi + 1.2, y1 - 0.05, f"ceiling\n{lo:.0f}–{hi:.0f} tok/s", va="top", ha="left", fontsize=7.5, color=INK2)
    for (m, s), y in ypos.items():
        c = next(r for r in cells if r["model"] == m and r["stack"] == s)
        ax.plot([c["decode_tok_s_min"], c["decode_tok_s_max"]], [y, y], color=SERIES[s], lw=LINE_W, solid_capstyle="round")
        ax.plot(c["decode_tok_s"], y, MARKER[s], ms=MARK_S, color=SERIES[s], mec="white", mew=1.0, zorder=3)
        ax.text(c["decode_tok_s_min"] - 1.5, y,
                f"{c['decode_tok_s']:.1f} tok/s  ·  "
                f"{rng(c['frac_read_start'] * 100, c['frac_read_end'] * 100, '{:.1f}')} % of ceiling",
                ha="right", va="center", fontsize=8, color=INK)
    ax.set_yticks([ypos[r] for r in rows])
    ax.set_yticklabels([f"{m}  {NAME[s]}" for m, s in rows], fontsize=8.5, color=INK)
    ax.set_xlim(0, 118)
    ax.set_ylim(-0.7, 4.7)
    ax.set_xlabel("Batch-1 decode, tokens/s (1000 / TPOT p50)")
    style_ax(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return save(fig, "e1-decode.png")


def end_labels(ax, items, gap_pt=10):
    """items: [(y, text)] drawn just right of the axes at their y, nudged apart so no two overlap."""
    r = _renderer(ax.figure)
    y0, y1 = ax.get_ylim()
    gap = gap_pt * ax.figure.dpi / 72 * (y1 - y0) / ax.get_window_extent(r).height
    items = sorted(items)
    ys = [y for y, _ in items]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < gap:
            mid = (ys[i] + ys[i - 1]) / 2
            ys[i - 1], ys[i] = mid - gap / 2, mid + gap / 2
    for y, (_, t) in zip(ys, items):
        ax.text(1.02, y, t, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7.5, color=INK)


def by_order(reqs, m, s, k):
    xs, med, mn, mx = [], [], [], []
    for o in range(1, 33):
        v = [r[k] for r in reqs if r["model"] == m and r["stack"] == s and r["order"] == o]
        assert len(v) == 3, (m, s, o, len(v))
        xs.append(o)
        med.append(statistics.median(v))
        mn.append(min(v))
        mx.append(max(v))
    return xs, med, mn, mx


def thermal_chart(reqs, cells, runs, mb):
    cell = {(c["model"], c["stack"]): c for c in cells}
    drop = {k: (1 - c["last8_tok_s"] / c["first4_tok_s"]) * 100 for k, c in cell.items()}
    smdrop = {k: (1 - c["last8_sm_mhz"] / c["first4_sm_mhz"]) * 100 for k, c in cell.items()}
    d1, d2 = ([drop[(m, s)] for s in ("vllm", "sglang")] for m in ("M1", "M2"))
    s1, s2 = ([smdrop[(m, s)] for s in ("vllm", "sglang")] for m in ("M1", "M2"))
    codes = {kv.split(":")[0] for r in runs for kv in r["measure_reasons"].split()}
    n = sum(r["measure_samples"] for r in runs)
    tlo, thi = min(r["measure_temp_c_min"] for r in runs), max(r["measure_temp_c_max"] for r in runs)
    mlo, mhi = min(r["measure_mem_mhz_min"] for r in runs), max(r["measure_mem_mhz_max"] for r in runs)
    why = (f"SW thermal slowdown (0x20) is the only clock-event reason in all {n:,} telemetry samples, the GPU holds "
           f"{rng(tlo, thi)} °C" if codes == {"0x20"} else
           f"Clock-event reasons seen: {', '.join(sorted(codes))} (e1.md); the GPU spans {rng(tlo, thi)} °C")

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.09, right=0.88, wspace=0.34, hspace=0.12)
    header(fig, f"E1: decode slows as thermal throttling lowers the SM clock: M2 loses {rng(min(d2), max(d2))} %, "
                f"M1 {rng(min(d1), max(d1))} % over a run",
           f"From the first 4 to the last 8 of 32 back-to-back requests, the SM clock falls {rng(min(s1), max(s1))} % "
           f"(M1) and {rng(min(s2), max(s2))} % (M2). {why}, and the memory clock stays at {rng(mlo, mhi, '{:,.0f}')} "
           f"MHz.", handles=stack_handles())
    footer(fig, "Line = median of 3 runs at each request position, band = min–max. SM clock = mean of the 1 Hz "
                "samples in each request's window. Source: data/derived/e1-requests.csv via analysis/plot_e1.py.")
    for col, m in enumerate(("M1", "M2")):
        top, bot = axes[0][col], axes[1][col]
        lo, hi = ceiling(m, mb, IN + OUT), ceiling(m, mb, IN)
        top.axhspan(lo, hi, color=INK2, lw=0, alpha=0.5)
        top.text(32.5, hi + 1.5, "ceiling", ha="right", va="bottom", fontsize=7.5, color=INK2)
        top.set_title(MODEL_NAME[m], fontsize=9)
        ends = {top: [], bot: []}
        for s in ("vllm", "sglang"):
            for ax, k in ((top, "decode_tok_s"), (bot, "sm_mhz_mean")):
                xs, med, mn, mx = by_order(reqs, m, s, k)
                ax.fill_between(xs, mn, mx, color=SERIES[s], alpha=0.15, lw=0)
                ax.plot(xs, med, color=SERIES[s], lw=LINE_W, marker=MARKER[s], ms=3.2, mec="white", mew=0.5)
                ends[ax].append((med[-1], f"{NAME[s].split()[0]} {med[-1]:,.0f}"))
        top.set_ylim(0, 112)
        bot.set_ylim(0, 200 * (1 + int(max(r["sm_mhz_mean"] for r in reqs) * 1.05 // 200)))
        bot.set_xlim(0.5, 32.5)
        bot.set_xticks([1, 8, 16, 24, 32])
        bot.set_xlabel("Request, in send order (one at a time)")
        for ax in (top, bot):
            style_ax(ax, "y")
            end_labels(ax, ends[ax])
    axes[0][0].set_ylabel("Decode tokens/s, per request")
    axes[1][0].set_ylabel("SM clock, MHz")
    return save(fig, "e1-thermal.png")


def main():
    setup()
    cells, runs, reqs = read("e1.csv"), read("e1-runs.csv"), read("e1-requests.csv")
    mb = json.loads((DERIVED / "model-bytes.json").read_text())
    for p in (decode_chart(cells, runs, mb), thermal_chart(reqs, cells, runs, mb)):
        print("wrote", p)


if __name__ == "__main__":
    main()
