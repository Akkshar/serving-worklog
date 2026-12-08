#!/usr/bin/env python3
"""#7 serving worklog, E4 charts. Reads data/derived/e4.csv and e4-compare.csv; writes docs/img/e4-throughput.png,
e4-ttft.png and e4-tpot.png.

One small panel per knob (2 x 4). In each, per stack, the knob's median divided by the same stack's in-session default
median at every c: indexed to the default, so every knob shares one log axis centred on 1. A filled marker is a clear
difference by PROTOCOL section 8 (> 10 % apart and min-max ranges that don't overlap), a hollow one is no clear
difference. Points where either side has fewer than 3 used repeats aren't drawn (e4.md lists them). Dotted lines at
1.1 and 1/1.1 mark the size half of section 8's rule. Shaded = KV-limited at the knob's own KV size. Colour follows the
stack (plotstyle's two validated slots) and each stack has its own marker, so identity is never colour alone.
A panel, or a stack in it, with nothing drawn says how many used repeats the cell has (n_runs in e4.csv). The y ticks
thin out as the axis widens, so their labels don't overlap: fine steps up to 2x either way, coarser up to 5x, then
powers of 2.
"""
import math

from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

from plotstyle import (BAND, INK, INK2, LINE_W, MARK_S, MARKER, SERIES, footer, header, place, plt, read, save, setup,
                       stack_handles, style_ax)

C = (1, 2, 4, 8, 16, 32, 64)
OFFSET = {"vllm": 0.95, "sglang": 1.05}  # small horizontal nudge on log-2 axes so the two stacks don't hide each other
KNOBS = [("kv-4224", "KV cache 4,224 tokens (≈ N/2)"), ("maxseqs-15", "At most 15 running requests"),
         ("chunk-1024", "Prefill budget 1,024 tokens"), ("chunk-4096", "Prefill budget 4,096 tokens"),
         ("graphs-8", "vLLM: CUDA graphs to batch 8"), ("graphs-64", "SGLang: CUDA graphs to batch 64"),
         ("attn-flashinfer", "vLLM: FlashInfer attention"), ("fp8-kv", "FP8 (e4m3) KV cache")]
# y ticks by the axis span (the axis runs from 1/span to span): fine near 1, coarser as it widens, so labels don't overlap
TICKS = ((2.0, (0.5, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0)),
         (5.0, (0.2, 0.25, 0.33, 0.5, 0.67, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)),
         (math.inf, tuple(2.0 ** k for k in range(-6, 7))))
STACK_NAME = {"vllm": "vLLM", "sglang": "SGLang"}
ONE_STACK = {"graphs-8": ("vllm",), "graphs-64": ("sglang",), "attn-flashinfer": ("vllm",)}  # knobs on one stack only


def ratios(comps, kind, metric, a, b):
    """[(c, a median / b median, clear difference?)] for compared points of one (a, b) pair of cells."""
    out = []
    for r in comps:
        if (r["kind"], r["metric"], (r["a_stack"], r["a_knob"]), (r["b_stack"], r["b_knob"])) == (kind, metric, a, b) \
                and r["status"] == "compared" and r["a"] and r["b"]:
            out.append((r["concurrency"], r["a"] / r["b"], r["better"] != "none"))
    return sorted(out)


def marker_handles():
    kw = dict(color=INK2, lw=0, marker="o", ms=MARK_S - 1)
    return [plt.Line2D([], [], mfc=INK2, mec="white", mew=0.8, label="filled = clear difference", **kw),
            plt.Line2D([], [], mfc="white", mec=INK2, mew=1.2, label="hollow = no clear difference", **kw)]


def used_txt(cells, stack, knob):
    """'vLLM: 1 used repeat' / 'SGLang: no used run', from e4.csv's or e5.csv's n_runs for the cell."""
    n = max((r["n_runs"] or 0 for r in cells if (r["stack"], r["knob"]) == (stack, knob)), default=0)
    return f"{STACK_NAME[stack]}: " + (f"{n} used repeat{'' if n == 1 else 's'}" if n else "no used run")


def empty_note(ax, lines=()):
    ax.text(0.5, 0.5, "\n".join(("no comparison possible",) + tuple(lines)), transform=ax.transAxes, ha="center",
            va="center", fontsize=7.5, color=INK2, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=2))


def counts_txt(n, done, better, worse, what="knob × c points", subject="the knob"):
    """The subtitle's tally sentence, computed from the compare CSV."""
    if not done:
        return (f"None of the {n} {what} has 3 used repeats on both sides, so nothing is drawn; the .md table "
                "lists the runs.")
    return (f"Of the {done} {what} with 3 used repeats on both sides, {subject} is better at {better} and worse at "
            f"{worse} (PROTOCOL section 8: > 10 % apart and min–max ranges don't overlap)." +
            (f" {n - done} of {n} can't be compared (fewer than 3 used repeats on a side) and aren't drawn."
             if n > done else ""))


def ratio_panel(ax, comps, kind, metric, pairs, first_kv):
    """Draw one panel: for each (stack, a, b) in pairs, a/b against c. Returns the ratios drawn and the stacks drawn."""
    if first_kv:
        ax.axvspan(first_kv / math.sqrt(2), 90, color=BAND, lw=0, zorder=0)
    ax.axhline(1.0, color=INK2, lw=0.9, gid="ref", zorder=1)
    for y in (1.1, 1 / 1.1):
        ax.axhline(y, color=INK2, lw=0.7, ls=(0, (1, 2)), gid="ref", zorder=1)
    drawn, stacks = [], []
    for s, a, b in pairs:
        pts = ratios(comps, kind, metric, a, b)
        if not pts:
            continue
        stacks.append(s)
        xs = [c * OFFSET[s] for c, _, _ in pts]
        ax.plot(xs, [y for _, y, _ in pts], color=SERIES[s], lw=LINE_W, zorder=2)
        for x, (_, y, clear) in zip(xs, pts):
            ax.plot(x, y, MARKER[s], ms=MARK_S - 1.5, mew=1.2, zorder=3,
                    mfc=SERIES[s] if clear else "white", mec="white" if clear else SERIES[s])
        drawn += [y for _, y, _ in pts]
    ax.set_xscale("log", base=2)
    ax.set_xticks(C)
    ax.set_xticklabels([str(c) for c in C])
    ax.set_xlim(0.8, 80)
    ax.set_yscale("log")
    style_ax(ax, "y")
    return drawn, stacks


def set_ratio_ylim(axes, drawn):
    span = max([1.25] + [max(y, 1 / y) * 1.08 for y in drawn])
    ticks = next(t for top, t in TICKS if span <= top)
    for ax in axes:
        ax.set_ylim(1 / span, span)
        ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if 1 / span <= t <= span]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×" if v >= 0.2 else f"1/{1 / v:g}×"))
        ax.yaxis.set_minor_formatter(NullFormatter())


def first_kv(cells, knob):
    kv = [r["concurrency"] for r in cells if r["knob"] == knob and r["kv_limited"]]
    return min(kv) if kv else None


def tally(comps, metric, kind="vs default"):
    rows = [r for r in comps if r["kind"] == kind and r["metric"] == metric]
    done = [r for r in rows if r["status"] == "compared"]
    return len(rows), len(done), sum(r["better"] == "a" for r in done), sum(r["better"] == "b" for r in done)


def chart(cells, comps, metric, label, direction, fname):
    fig, axes = plt.subplots(2, 4, figsize=(10.8, 6.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, hspace=0.36, wspace=0.08)
    n, done, better, worse = tally(comps, metric)
    head = (f"E4 {label}: each knob ÷ the same stack's default" +
            (f" ({better + worse} of {done} compared points differ clearly)" if done else " (no comparison possible)"))
    sub = (f"{direction} {counts_txt(n, done, better, worse)} M2 = Qwen2.5-7B AWQ, W1 = chat (256 in, 256 out), "
           "closed loop. Shaded = KV-limited at the knob's KV size; dotted = ±10 %.")
    header(fig, head, sub, handles=stack_handles(*marker_handles()))
    footer(fig, "Marker = ratio of medians over the used repeats (3 each). Knob and default ran in the same sessions "
                "(PROTOCOL v1.3). Source: data/derived/e4-compare.csv via analysis/plot_e4.py.")
    drawn = []
    for ax, (knob, title) in zip(axes.flat, KNOBS):
        on = ONE_STACK.get(knob, ("vllm", "sglang"))
        pairs = [(s, (s, knob), (s, "default")) for s in on]
        got, stacks = ratio_panel(ax, comps, "vs default", metric, pairs, first_kv(cells, knob))
        drawn += got
        ax.set_title(title, fontsize=8.5)
        ax._missing = [used_txt(cells, s, knob) for s in on if s not in stacks]
        ax._empty = not got
    set_ratio_ylim(axes.flat, drawn)
    for i, ax in enumerate(axes.flat):
        if i >= 4:
            ax.set_xlabel("Concurrency")
        if i % 4 == 0:
            ax.set_ylabel("knob ÷ default")
        if ax._empty:
            empty_note(ax, ax._missing)
        elif ax._missing:  # one stack drawn, the other not: say why at the foot of the panel
            ax.text(0.5, 0.05, "; ".join(ax._missing), transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5,
                    color=INK2, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=2))
    fk = first_kv(cells, KNOBS[0][0])
    if fk:
        ax0 = axes.flat[0]
        xt = ax0.get_xaxis_transform()
        place(ax0, "KV-limited", [((fk / math.sqrt(2), 0), (3, 3), "left", "bottom", xt),
                                  ((fk / math.sqrt(2), 1), (3, -3), "left", "top", xt)], color=INK)
    return save(fig, fname)


def main():
    setup()
    cells, comps = read("e4.csv"), read("e4-compare.csv")
    for metric, label, direction, fname in (
            ("output_tok_per_s", "output throughput", "Above 1 = more tokens/s than the default.", "e4-throughput.png"),
            ("ttft_ms_p50", "TTFT p50", "Below 1 = a faster first token than the default.", "e4-ttft.png"),
            ("tpot_ms_p50", "TPOT p50", "Below 1 = less time per output token than the default.", "e4-tpot.png")):
        print("wrote", chart(cells, comps, metric, label, direction, fname))


if __name__ == "__main__":
    main()
