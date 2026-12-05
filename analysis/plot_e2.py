#!/usr/bin/env python3
"""#7 serving worklog, E2 charts. Reads data/derived/e2.csv and e2-compare.csv; writes docs/img/e2-throughput.png,
e2-tpot-vs-throughput.png and e2-ttft.png, each as 2 x 2 small multiples (M1, M2 x W1, W2). Titles are tallies
computed from e2-compare.csv with the PROTOCOL section 8 rule. KV-limited points (c x (in + out) > N) are shaded on
the concurrency axes and drawn hollow on the trade-off chart. In-panel labels go through plotstyle.place(), which
picks a position that covers no mark and warns if it can't.
"""
import math

from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from plotstyle import (BAND, INK2, LINE_W, MARK_S, MARKER, MODEL_NAME, NAME, SERIES, WL_NAME, around, footer, header,
                       place, plt, read, save, setup, stack_handles, style_ax)

C = (1, 2, 4, 8, 16, 32, 64)
PANELS = [("M1", "W1"), ("M1", "W2"), ("M2", "W1"), ("M2", "W2")]
SLO_TTFT = {"W1": 1000, "W2": 2000}
SLO_TPOT = 50
OFFSET = {"vllm": 0.95, "sglang": 1.05}  # small horizontal nudge on log-2 axes so ranges don't hide each other


def series(cells, m, w, s, k):
    rs = sorted((r for r in cells if (r["model"], r["workload"], r["stack"]) == (m, w, s)), key=lambda r: r["concurrency"])
    return rs, [r[k] for r in rs], [r[k + "_min"] for r in rs], [r[k + "_max"] for r in rs]


def tally(comps, metric):
    """(title part, subtitle lead) for one metric's 28 points, PROTOCOL section 8 rule (e2-compare.csv)."""
    t = {"vllm": 0, "sglang": 0, "none": 0}
    for r in comps:
        if r["metric"] == metric:
            t[r["better"]] += 1
    a, b = sorted(("vllm", "sglang"), key=lambda s: -t[s])
    short = {s: NAME[s].split()[0] for s in NAME}
    return (f"no clear vLLM–SGLang difference at {t['none']} of {sum(t.values())} points",
            f"{short[a]} is better at {t[a]} points, {short[b]} at {t[b]} (PROTOCOL section 8: > 10 % apart and the "
            f"min–max ranges don't overlap; per point in e2.md).")


def grid(sharex):
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.8), sharex=sharex)
    fig.subplots_adjust(left=0.085, right=0.98, hspace=0.28 if sharex else 0.40, wspace=0.18)
    return fig, dict(zip(PANELS, axes.flat))


def panel_title(ax, m, w):
    ax.set_title(f"{MODEL_NAME[m].split('  ')[0]}  {WL_NAME[w].split(':')[0]}", fontsize=9)


def axis_labels(ax, m, w, xlabel, ylabel):
    if m == "M2":
        ax.set_xlabel(xlabel)
    if w == "W1":
        ax.set_ylabel(ylabel)


def first_kv(cells, m, w):
    kv = [r["concurrency"] for r in cells if (r["model"], r["workload"], r["stack"]) == (m, w, "vllm") and r["kv_limited"]]
    return min(kv) if kv else None


def slo_label(ax, y, text):
    yt = ax.get_yaxis_transform()
    place(ax, text, [((x, y), (dx, dy), ha, va, yt) for x, dx, ha in ((0, 3, "left"), (1, -3, "right"))
                     for dy, va in ((2, "bottom"), (-2, "top"))])


def vs_concurrency(cells, k, ylabel, title, subtitle, note, log_y=False, slo=None):
    fig, axs = grid(sharex=True)
    header(fig, title, subtitle, handles=stack_handles())
    footer(fig, note)
    for (m, w), ax in axs.items():
        first = first_kv(cells, m, w)
        if first:
            ax.axvspan(first / math.sqrt(2), 90, color=BAND, lw=0, zorder=0)  # from halfway (log) past the last c below
        lows = []
        for s in ("vllm", "sglang"):
            rs, med, mn, mx = series(cells, m, w, s, k)
            lows += mn
            ax.errorbar([r["concurrency"] * OFFSET[s] for r in rs], med,
                        yerr=[[a - b for a, b in zip(med, mn)], [b - a for a, b in zip(med, mx)]],
                        color=SERIES[s], lw=LINE_W, marker=MARKER[s], ms=MARK_S - 1.5, mec="white", mew=0.8,
                        elinewidth=1.0, capsize=0)
        if slo:
            ax.axhline(slo[w], color=INK2, lw=0.8, ls=(0, (4, 3)), gid="ref")
        ax.set_xscale("log", base=2)
        ax.set_xticks(C)
        ax.set_xticklabels([str(c) for c in C])
        ax.set_xlim(0.8, 80)
        if log_y:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(bottom=10 ** math.floor(math.log10(min(lows))))
        else:
            ax.set_ylim(bottom=0)
        axis_labels(ax, m, w, "Concurrency (closed loop)", ylabel)
        panel_title(ax, m, w)
        style_ax(ax, "y")
    for (m, w), ax in axs.items():  # labels last, once every mark and limit is final
        first = first_kv(cells, m, w)
        if first:
            xt, x0 = ax.get_xaxis_transform(), first / math.sqrt(2)
            place(ax, "KV-limited", [((x0, 0), (3, 3), "left", "bottom", xt), ((x0, 1), (3, -3), "left", "top", xt)])
        if slo:
            slo_label(ax, slo[w], f"SLO {slo[w]:,} ms")
    return fig


def throughput_chart(cells, comps):
    head, lead = tally(comps, "output_tok_per_s")
    fig = vs_concurrency(
        cells, "output_tok_per_s", "Output tokens/s", "E2 output throughput: " + head,
        lead + " M1 = Qwen3-1.7B BF16, M2 = Qwen2.5-7B AWQ. W1 = chat (256 in, 256 out), W2 = RAG (2048 in, 128 out). "
        "Fixed KV cache: M1 11,520 tokens, M2 7,936; shaded = KV-limited, where c × (in + out) exceeds it.",
        "Marker = median of 3 runs, bar = min–max. v1 client. Source: data/derived/e2.csv via analysis/plot_e2.py.")
    return save(fig, "e2-throughput.png")


def ttft_chart(cells, comps):
    head, lead = tally(comps, "ttft_ms_p50")
    fig = vs_concurrency(
        cells, "ttft_ms_p50", "TTFT p50, ms (log)", "E2 time to first token (p50): " + head,
        lead + " Closed loop: past the KV limit (shaded), requests queue for KV space, so TTFT grows with concurrency. "
        "Dashed = the per-request TTFT SLO.",
        "Marker = median of 3 runs, bar = min–max. Log scale. v1 client. "
        "Source: data/derived/e2.csv via analysis/plot_e2.py.", log_y=True, slo=SLO_TTFT)
    return save(fig, "e2-ttft.png")


def tradeoff_chart(cells, comps):
    fig, axs = grid(sharex=False)
    hollow = plt.Line2D([], [], color=INK2, lw=0, marker="o", ms=MARK_S - 1.5, mfc="white", mec=INK2,
                        label="hollow = KV-limited")
    head, lead = tally(comps, "tpot_ms_p50")
    header(fig, "E2 TPOT p50 vs output throughput: " + head,
           lead + " Each curve steps c = 1, 2, 4 … 64 (c = 1, 8 and 64 labelled on vLLM). Lower and further right is better. "
           "Dashed = the per-request TPOT SLO.", handles=stack_handles(hollow))
    footer(fig, "Marker = median of 3 runs, whiskers = min–max on both axes. v1 client. "
                "Source: data/derived/e2.csv via analysis/plot_e2.py.")
    pts = {}
    for (m, w), ax in axs.items():
        for s in ("vllm", "sglang"):
            rs, tp, tp_lo, tp_hi = series(cells, m, w, s, "output_tok_per_s")
            _, lat, lat_lo, lat_hi = series(cells, m, w, s, "tpot_ms_p50")
            ax.plot(tp, lat, color=SERIES[s], lw=LINE_W, zorder=2)
            for r, x, y, xl, xh, yl, yh in zip(rs, tp, lat, tp_lo, tp_hi, lat_lo, lat_hi):
                ax.plot([xl, xh], [y, y], color=SERIES[s], lw=0.9, alpha=0.6, zorder=2)
                ax.plot([x, x], [yl, yh], color=SERIES[s], lw=0.9, alpha=0.6, zorder=2)
                ax.plot(x, y, MARKER[s], ms=MARK_S - 1.5, zorder=3, mew=1.2,
                        mfc="white" if r["kv_limited"] else SERIES[s], mec=SERIES[s] if r["kv_limited"] else "white")
            if s == "vllm":
                pts[(m, w)] = [(r["concurrency"], x, y) for r, x, y in zip(rs, tp, lat) if r["concurrency"] in (1, 8, 64)]
        ax.axhline(SLO_TPOT, color=INK2, lw=0.8, ls=(0, (4, 3)), gid="ref")
        ax.set_ylim(0, 56)
        ax.set_xlim(left=0)
        axis_labels(ax, m, w, "Output tokens/s", "TPOT p50, ms")
        panel_title(ax, m, w)
        style_ax(ax, "both")
    for (m, w), ax in axs.items():
        slo_label(ax, SLO_TPOT, f"TPOT SLO {SLO_TPOT} ms")
        for c, x, y in pts[(m, w)]:
            place(ax, f"c={c}", around((x, y), dists=(10, 16, 24)), leader=True, leader_min=9)
    return save(fig, "e2-tpot-vs-throughput.png")


def main():
    setup()
    cells, comps = read("e2.csv"), read("e2-compare.csv")
    for p in (throughput_chart(cells, comps), tradeoff_chart(cells, comps), ttft_chart(cells, comps)):
        print("wrote", p)


if __name__ == "__main__":
    main()
