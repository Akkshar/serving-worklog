#!/usr/bin/env python3
"""#7 serving worklog, E5 chart. Reads data/derived/e5.csv and e5-compare.csv; writes docs/img/e5-prefix.png.

Three panels (output throughput, TTFT p50, TPOT p50). In each, per stack, the median with prefix caching off divided
by the median with it on (the default), at every c, on the same log ratio axis as E4's charts (plot_e4.ratio_panel):
filled = a clear difference by PROTOCOL section 8, hollow = none, points with fewer than 3 used repeats on either side
not drawn. Shaded = KV-limited with caching off (c × 1,280 > 7,936); with caching on the shared prefix is held once, and
points are KV-limited only from c = 32 (e5.md marks both).
"""
from plotstyle import INK, footer, header, place, plt, read, save, setup, stack_handles
from plot_e4 import counts_txt, empty_note, first_kv, marker_handles, ratio_panel, set_ratio_ylim, tally

PANELS = (("output_tok_per_s", "Output throughput (higher is better)"), ("ttft_ms_p50", "TTFT p50 (lower is better)"),
          ("tpot_ms_p50", "TPOT p50 (lower is better)"))


def main():
    setup()
    cells, comps = read("e5.csv"), read("e5-compare.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, wspace=0.08)
    counts = [tally(comps, m) for m, _ in PANELS]
    n, done, better, worse = (sum(c[i] for c in counts) for i in range(4))
    head = ("E5 prefix caching off ÷ on" +
            (f": {better + worse} of {done} compared points differ clearly" if done else ": no comparison possible"))
    sub = ("Per stack, the median with prefix caching off divided by the median with it on (both stacks' default), on "
           "M2 = Qwen2.5-7B AWQ × W4: a 1,024-token prefix shared by every request, plus 128 unique input tokens, "
           "128 out; closed loop. " + counts_txt(n, done, better, worse, "stack × c × metric points", "caching off") +
           " Shaded = KV-limited with caching off; with it on, from c = 32. Dotted = ±10 %.")
    header(fig, head, sub, handles=stack_handles(*marker_handles()))
    footer(fig, "Marker = ratio of medians over the used repeats (3 each); points with fewer aren't drawn (e5.md lists "
                "them). Source: data/derived/e5-compare.csv via analysis/plot_e5.py.")
    drawn = []
    fk = first_kv(cells, "prefix-off")
    for ax, (m, title) in zip(axes, PANELS):
        pairs = [(s, (s, "prefix-off"), (s, "default")) for s in ("vllm", "sglang")]
        got, _ = ratio_panel(ax, comps, "vs default", m, pairs, fk)
        drawn += got
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("Concurrency")
        if not got:
            empty_note(ax)
    set_ratio_ylim(axes, drawn)
    axes[0].set_ylabel("caching off ÷ on")
    if fk:
        xt = axes[0].get_xaxis_transform()
        place(axes[0], "KV-limited (off)", [((fk / 2 ** 0.5, 0), (3, 3), "left", "bottom", xt),
                                            ((fk / 2 ** 0.5, 1), (3, -3), "left", "top", xt)], color=INK)
    print("wrote", save(fig, "e5-prefix.png"))


if __name__ == "__main__":
    main()
