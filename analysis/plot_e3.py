#!/usr/bin/env python3
"""#7 serving worklog, E3 charts. Reads data/derived/e3.csv, e3-compare.csv and e3-max.csv; writes docs/img/
e3-goodput.png, e3-ttft-p99.png and e3-tpot-p99.png, each as 2 x 2 small multiples (M1, M2 x W1, W2).

x is the realised offered rate, (n - 1) / (last send - first send), the median over both stacks' runs at each nominal
rate (they share one seeded schedule, so the two stacks sit at the same x; each is nudged 1 % sideways so the
min-max bars don't hide each other). Titles are tallies from e3-compare.csv with the PROTOCOL section 8 rule, over
the points where both stacks have data. The goodput chart carries a thin solid reference line, goodput = offered
rate (dashed lines are kept for SLOs), and labels each stack's max goodput from e3-max.csv. In-panel labels go
through plotstyle.place(), which picks a position that covers no mark and warns if it can't.
"""
import math

from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from plot_e2 import PANELS, SLO_TPOT, SLO_TTFT, axis_labels, grid, panel_title, slo_label
from plotstyle import (AXIS, INK2, LINE_W, MARK_S, MARKER, NAME, SERIES, around, footer, header, place, plt, read,
                       save, setup, stack_handles, style_ax)

NUDGE = {"vllm": 0.99, "sglang": 1.01}
REF = AXIS
XLABEL = "Offered rate, req/s (realised)"
SRC = "Source: data/derived/e3.csv via analysis/plot_e3.py."


def realised(comps):
    """{(model, workload, nominal rate): realised rate, median over both stacks' runs}, from e3-compare.csv."""
    return {(r["model"], r["workload"], r["rate_nominal"]): r["realised_rate"] for r in comps
            if r["metric"] == "goodput_req_per_s" and r["realised_rate"] is not None}


def series(cells, x_of, m, w, s, k):
    rs = sorted((r for r in cells if (r["model"], r["workload"], r["stack"]) == (m, w, s) and r[k] is not None),
                key=lambda r: r["rate_nominal"])
    return ([x_of[(m, w, r["rate_nominal"])] for r in rs], [r[k] for r in rs], [r[k + "_min"] for r in rs],
            [r[k + "_max"] for r in rs])


def tally(comps, metric):
    """(title part, subtitle lead) for one metric, PROTOCOL section 8 rule, over points with data on both stacks."""
    rows = [r for r in comps if r["metric"] == metric and r["better"] not in ("no data", "short")]
    t = {"vllm": 0, "sglang": 0, "none": 0}
    for r in rows:
        t[r["better"]] += 1
    n_all = sum(1 for r in comps if r["metric"] == metric)
    a, b = sorted(("vllm", "sglang"), key=lambda s: -t[s])
    short = {s: NAME[s].split()[0] for s in NAME}
    part = (f"PARTIAL: {len(rows)} of {n_all} rates compared (the rest have no runs on a stack, or fewer than 3). "
            if len(rows) < n_all else "")
    return (f"no clear vLLM–SGLang difference at {t['none']} of {len(rows)} rates",
            f"{part}{short[a]} is better at {t[a]} rates, {short[b]} at {t[b]} (PROTOCOL section 8: > 10 % apart and "
            f"the min–max ranges don't overlap; per rate in e3.md).")


def draw(ax, cells, x_of, m, w, k):
    """Median markers with min-max bars for both stacks; returns every plotted value (for limits)."""
    vals = []
    for s in ("vllm", "sglang"):
        x, med, mn, mx = series(cells, x_of, m, w, s, k)
        if not x:
            continue
        vals += mn + mx
        ax.errorbar([v * NUDGE[s] for v in x], med,
                    yerr=[[a - b for a, b in zip(med, mn)], [b - a for a, b in zip(med, mx)]],
                    color=SERIES[s], lw=LINE_W, marker=MARKER[s], ms=MARK_S - 1.5, mec="white", mew=0.8,
                    elinewidth=1.0, capsize=0)
    return vals


def x_limits(ax, x_of, m, w):
    xs = [v for (mm, ww, _), v in x_of.items() if (mm, ww) == (m, w)]
    if xs:
        ax.set_xlim(0, max(xs) * 1.08)
    return xs


def empty(ax):
    ax.text(0.5, 0.5, "no runs yet", transform=ax.transAxes, ha="center", va="center", color=INK2, fontsize=8)


def goodput_chart(cells, comps, maxes, x_of):
    fig, axs = grid(sharex=False)
    head, lead = tally(comps, "goodput_req_per_s")
    ref = plt.Line2D([], [], color=REF, lw=0.9, label="goodput = offered rate")
    header(fig, "E3 goodput at the SLO: " + head,
           lead + " Open loop, Poisson arrivals, 200 requests per rate, the same arrival times for both stacks. "
           "Goodput = requests per second meeting both per-request SLOs (W1 TTFT ≤ 1000 ms, W2 TTFT ≤ 2000 ms, "
           "TPOT ≤ 50 ms), counted from first send to last finish, so it sits a little under the grey line even when "
           "every request meets them.", handles=stack_handles(ref))
    footer(fig, "Marker = median of 3 runs, bar = min–max. x = realised offered rate, (n − 1) ÷ (last send − first "
                "send); nominal rates in e3.md. max = median of each run's highest goodput (e3-max.csv). v1.1 client. "
                + SRC)
    peaks = {}
    for (m, w), ax in axs.items():
        xs = x_limits(ax, x_of, m, w)
        vals = draw(ax, cells, x_of, m, w, "goodput_req_per_s")
        if xs:
            top = max(xs + vals) * 1.1
            ax.plot([0, top], [0, top], color=REF, lw=0.9, zorder=1)  # no gid: labels keep off it too
            ax.set_ylim(0, top)
        if not vals:
            empty(ax)
        for s in ("vllm", "sglang"):
            x, med, _, _ = series(cells, x_of, m, w, s, "goodput_req_per_s")
            mx = next((r for r in maxes if (r["model"], r["workload"], r["stack"]) == (m, w, s)), None)
            if x and mx and mx["max_goodput"] is not None:
                i = max(range(len(med)), key=lambda j: med[j])
                peaks[(m, w, s)] = (x[i] * NUDGE[s], med[i], mx["max_goodput"])
        axis_labels(ax, m, w, XLABEL, "Goodput, req/s")
        panel_title(ax, m, w)
        style_ax(ax, "y")
    for (m, w), ax in axs.items():  # labels last, once every mark and limit is final
        for s in ("vllm", "sglang"):
            if (m, w, s) in peaks:
                x, y, v = peaks[(m, w, s)]
                place(ax, f"{NAME[s].split()[0]} max {v:.2f}", around((x, y), dists=(9, 16, 24)), leader=True,
                      leader_min=10)
    return save(fig, "e3-goodput.png")


def latency_chart(cells, comps, x_of, k, what, note, ylabel, slo, log_y, name):
    fig, axs = grid(sharex=False)
    head, lead = tally(comps, k)
    header(fig, f"E3 {what}: " + head,
           f"{lead} {note} Dashed = the per-request SLO; a p99 above it means more than 1 % of requests missed it.",
           handles=stack_handles())
    footer(fig, "Marker = median of 3 runs, bar = min–max." + (" Log scale." if log_y else "") +
           " x = realised offered rate, (n − 1) ÷ (last send − first send); nominal rates in e3.md. v1.1 client. " + SRC)
    for (m, w), ax in axs.items():
        x_limits(ax, x_of, m, w)
        vals = draw(ax, cells, x_of, m, w, k)
        lim = slo[w] if isinstance(slo, dict) else slo
        ax.axhline(lim, color=INK2, lw=0.8, ls=(0, (4, 3)), gid="ref")
        if log_y:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            lo = min(vals + [lim]) * 0.9
            ax.set_ylim(10 ** math.floor(math.log10(lo)), 10 ** math.ceil(math.log10(max(vals + [lim]) * 1.05)))
        else:
            ax.set_ylim(0, max(vals + [lim]) * 1.12)
        if not vals:
            empty(ax)
        axis_labels(ax, m, w, XLABEL, ylabel)
        panel_title(ax, m, w)
        style_ax(ax, "y")
    for (m, w), ax in axs.items():
        lim = slo[w] if isinstance(slo, dict) else slo
        slo_label(ax, lim, f"SLO {lim:,} ms")
    return save(fig, name)


def main():
    setup()
    cells, comps, maxes = read("e3.csv"), read("e3-compare.csv"), read("e3-max.csv")
    x_of = realised(comps)
    for p in (goodput_chart(cells, comps, maxes, x_of),
              latency_chart(cells, comps, x_of, "ttft_ms_p99", "time to first token (p99)",
                            "Open loop: a request's wait for a batch slot or KV space counts in its TTFT.",
                            "TTFT p99, ms (log)", SLO_TTFT, True, "e3-ttft-p99.png"),
              latency_chart(cells, comps, x_of, "tpot_ms_p99", "time per output token (p99)",
                            "TPOT = (end-to-end − TTFT) ÷ (output tokens − 1), per request.", "TPOT p99, ms",
                            SLO_TPOT, False, "e3-tpot-p99.png")):
        print("wrote", p)


if __name__ == "__main__":
    main()
