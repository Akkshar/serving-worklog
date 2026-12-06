"""#7 serving worklog: shared chart style for analysis/plot_*.py (static PNGs for the README, light surface).

Two series only (vLLM, SGLang) on categorical slots 1 and 2 of the reference palette, validated with the dataviz
validate_palette.js on 2026-12-05 (light: all checks pass; orange is 2.88:1 on white, so every chart carries direct
labels and the .md tables are its table view). Identity is never colour alone: each stack also has its own marker.
Charts read data/derived/*.csv only, so every plotted number traces to data/raw through analysis/*.py.
"""
import csv
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = pathlib.Path.home() / "serving-worklog"
# DERIVED_DIR / IMG_DIR only for trying the scripts without touching the committed outputs; run.sh never sets them
DERIVED = pathlib.Path(os.environ.get("DERIVED_DIR", REPO / "data/derived"))
IMG = pathlib.Path(os.environ.get("IMG_DIR", REPO / "docs/img"))

SURFACE, INK, INK2, GRID, AXIS, BAND = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
SERIES = {"vllm": "#257de0", "sglang": "#f47230"}
MARKER = {"vllm": "o", "sglang": "s"}
NAME = {"vllm": "vLLM 0.34.0", "sglang": "SGLang 1.0.0"}
MODEL_NAME = {"M1": "M1  Qwen3-1.7B (BF16)", "M2": "M2  Qwen2.5-7B-Instruct (AWQ 4-bit)"}
WL_NAME = {"W1": "W1 chat: 256 in, 256 out", "W2": "W2 RAG: 2048 in, 128 out"}
LINE_W, MARK_S = 1.6, 6.5  # ~2 px lines and >= 8 px markers at the saved size


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8, "axes.titlesize": 10,
        "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "legend.frameon": False, "legend.fontsize": 8, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    })


def style_ax(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis=grid_axis)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.6)


def read(name):
    rows = []
    for r in csv.DictReader(open(DERIVED / name)):
        out = {}
        for k, v in r.items():
            if v in ("True", "False"):
                out[k] = v == "True"
            else:
                try:
                    out[k] = int(v)
                except ValueError:
                    try:
                        out[k] = float(v)
                    except ValueError:
                        out[k] = v if v != "" else None
        rows.append(out)
    return rows


PAD_IN = 0.1  # figure edge padding, inches


def _renderer(fig):
    return fig.canvas.get_renderer()


def wrap_lines(fig, s, width_in, **kw):
    """Greedy word wrap measured with the renderer, so a computed title never runs off the figure."""
    r, t, out = _renderer(fig), fig.text(0, 0, "", **kw), []
    for para in s.split("\n"):
        cur = ""
        for w in para.split(" "):
            trial = f"{cur} {w}" if cur else w
            t.set_text(trial)
            if cur and t.get_window_extent(r).width > width_in * fig.dpi:
                out.append(cur)
                cur = w
            else:
                cur = trial
        out.append(cur)
    t.remove()
    return "\n".join(out)


def stack_handles(*extra):
    """Legend proxies: one line + marker per stack, then any extra handles."""
    return [plt.Line2D([], [], color=SERIES[s], lw=LINE_W, marker=MARKER[s], ms=MARK_S - 1, mec="white", mew=0.8,
                       label=NAME[s]) for s in ("vllm", "sglang")] + list(extra)


def header(fig, title, subtitle, handles=None, axes_titles=True):
    """Title, subtitle and (optionally) a one-row legend, stacked from the top edge and wrapped to the figure width;
    sets the subplots' top so the axes (and their titles) start below them. Call after creating the axes and before
    drawing labels that depend on the layout (place())."""
    W, H = fig.get_size_inches()
    r, x, y = _renderer(fig), PAD_IN / W, H - 0.08
    for s, kw in ((title, dict(fontsize=12, fontweight="bold", color=INK, linespacing=1.2)),
                  (subtitle, dict(fontsize=8.5, color=INK2, linespacing=1.35))):
        t = fig.text(x, y / H, wrap_lines(fig, s, W - 2 * PAD_IN, **kw), ha="left", va="top", **kw)
        y -= t.get_window_extent(r).height / fig.dpi + 0.07
    if handles:
        lg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, y / H), ncols=len(handles),
                        borderaxespad=0, borderpad=0, handlelength=2.4, columnspacing=2.0, fontsize=8)
        y -= lg.get_window_extent(r).height / fig.dpi + 0.08
    fig.subplots_adjust(top=(y - (0.30 if axes_titles else 0.10)) / H)


def footer(fig, text, xlabel=True):
    """Source / method note at the bottom edge, wrapped; sets the subplots' bottom to leave room for it plus the
    bottom row's tick labels (and x label)."""
    W, H = fig.get_size_inches()
    t = fig.text(PAD_IN / W, 0.06 / H, wrap_lines(fig, text, W - 2 * PAD_IN, fontsize=7), ha="left", va="bottom",
                 fontsize=7, color=INK2, linespacing=1.3)
    h = t.get_window_extent(_renderer(fig)).height / fig.dpi
    fig.subplots_adjust(bottom=(0.06 + h + (0.52 if xlabel else 0.32)) / H)


def rng(lo, hi, f="{:.0f}"):
    """'a–b', or just 'a' when both ends print the same."""
    a, b = f.format(lo), f.format(hi)
    return a if a == b else f"{a}–{b}"


def _obstacles(ax):
    """Display-space points a label must not cover: every marker, and points every 2 px along every line and error
    bar in the axes. Artists with gid 'ref' (the SLO or ceiling line a label belongs to) are left out."""
    import numpy as np
    from matplotlib.collections import LineCollection
    pts, rad = [], []
    px = ax.figure.dpi / 72

    def seg(xy, r):
        for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
            n = max(2, int(np.hypot(x1 - x0, y1 - y0) / 2))
            for t in np.linspace(0, 1, n):
                pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
                rad.append(r)

    for ln in ax.lines:
        if ln.get_gid() == "ref" or not ln.get_visible():
            continue
        xy = ln.get_transform().transform(ln.get_xydata())
        if ln.get_linestyle() not in ("None", "none", "", " "):
            seg(xy, ln.get_linewidth() * px / 2)
        if ln.get_marker() not in ("None", "none", "", " ", None):
            for p in xy:
                pts.append(tuple(p))
                rad.append(ln.get_markersize() * px / 2)
    for c in ax.collections:
        if isinstance(c, LineCollection) and c.get_gid() != "ref":
            for s in c.get_segments():
                if len(s) > 1:
                    seg(c.get_transform().transform(s), 1.0)
    return np.array(pts).reshape(-1, 2), np.array(rad)


def place(ax, s, cands, leader=False, leader_min=10, **kw):
    """Draw text s at the first candidate position whose box stays inside the axes and covers no marker, line, error
    bar or earlier placed label. cands: [(xy, (dx, dy) offset in points, ha, va, xycoords)]. If none is clear, the
    least-covered one is used and a warning printed, so a collision never passes silently. leader=True draws a thin
    line from the text to xy when the offset is more than leader_min pt."""
    import numpy as np
    r = _renderer(ax.figure)
    pts, rad = _obstacles(ax)
    taken = getattr(ax, "_placed", [])
    box = ax.get_window_extent(r)
    kw = {"fontsize": 7, "color": INK2, **kw}
    best = None
    for xy, off, ha, va, xyc in cands:
        a = ax.annotate(s, xy, xytext=off, textcoords="offset points", xycoords=xyc, ha=ha, va=va, **kw)
        bb = a.get_window_extent(r)
        a.remove()
        x0, y0, x1, y1 = bb.x0 - 2, bb.y0 - 2, bb.x1 + 2, bb.y1 + 2
        hits = int(np.sum((pts[:, 0] + rad >= x0) & (pts[:, 0] - rad <= x1) &
                          (pts[:, 1] + rad >= y0) & (pts[:, 1] - rad <= y1))) if len(pts) else 0
        hits += sum(1 for t in taken if t.x0 <= x1 and x0 <= t.x1 and t.y0 <= y1 and y0 <= t.y1)
        inside = box.x0 <= x0 and x1 <= box.x1 and box.y0 <= y0 and y1 <= box.y1
        score = hits + (0 if inside else 10 ** 6)
        if best is None or score < best[0]:
            best = (score, xy, off, ha, va, xyc, bb)
        if score == 0:
            break
    score, xy, off, ha, va, xyc, bb = best
    if score:
        print(f"  warning: label {s!r} in '{ax.get_title()}' covers {score} marks (no clear position)")
    long = leader and max(map(abs, off)) > leader_min
    ap = dict(arrowstyle="-", lw=0.6, color=INK2, shrinkA=1, shrinkB=4) if long else None
    a = ax.annotate(s, xy, xytext=off, textcoords="offset points", xycoords=xyc, ha=ha, va=va, arrowprops=ap, **kw)
    ax._placed = taken + [bb]
    return a


def around(xy, xycoords="data", dists=(7, 14)):
    """Candidate positions around a point: right, left, above, below, then the diagonals, near first."""
    out = []
    for d in dists:
        e = round(d * 0.75)
        out += [(xy, (d, 0), "left", "center", xycoords), (xy, (-d, 0), "right", "center", xycoords),
                (xy, (0, d), "center", "bottom", xycoords), (xy, (0, -d), "center", "top", xycoords),
                (xy, (e, e), "left", "bottom", xycoords), (xy, (e, -e), "left", "top", xycoords),
                (xy, (-e, e), "right", "bottom", xycoords), (xy, (-e, -e), "right", "top", xycoords)]
    return out


def save(fig, name):
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / name, dpi=200)
    plt.close(fig)
    return IMG / name
