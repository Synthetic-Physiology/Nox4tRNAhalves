"""186 — writes and executes one self-contained notebook per figure (TrnaFragmentsThreeTreatments_186a ... _186j.ipynb) that plots from
TrnaFragmentsThreeTreatments_186.csv. Run: python TablesAndScripts/TrnaFragmentsThreeTreatmentsNotebooks_186.py (in Nox4tRNAAnalyses)."""
import os, subprocess, sys
import nbformat as nbf

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)

HEAD = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker  # (user 2026-12-26, V05f rules)
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "lines.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
cm = 1 / 2.54
D = pd.read_csv("TrnaFragmentsThreeTreatments_186.csv", low_memory=False)
COL = {"HEK293": "#2166ac", "U251": "#b2182b", 1: "#a1d99b", 4: "#41ab5d", 8: "#006d2c"}
MK = {1: "o", 2: "s", 3: "^"}
# * = treated and ctl do not overlap: plain-text asterisk, Aptos (fallback Arial), regular weight, 11 pt, black, the same glyph in plot and key (user 2026-12-26)
import matplotlib.text as mtext, matplotlib.artist as martist
from matplotlib.legend_handler import HandlerBase
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import Bbox
STAR_FS = 11
STAR_INK = TextPath((0, 0), "*", size=STAR_FS, prop=FontProperties(family=["Aptos", "Arial"])).get_extents()   # ink box of the glyph in points from its baseline origin; the asterisk sits high in its em box, so it is placed by its ink
STARS = []
def _star_off(side, clear, gap=1.0):
    # offset (points) of the text origin from the anchor. above: ink centred on x, its bottom clear + gap above y. right / left: ink centred on y,
    # its near edge clear + gap right / left of x. clear = half the marker size at the anchor.
    if side == "above": return -(STAR_INK.x0 + STAR_INK.x1) / 2, clear + gap - STAR_INK.y0
    if side in ("right", "column"): return clear + gap - STAR_INK.x0, -(STAR_INK.y0 + STAR_INK.y1) / 2
    return -(clear + gap) - STAR_INK.x1, -(STAR_INK.y0 + STAR_INK.y1) / 2
def put_star(ax, x, y, side="above", clear=1.6, alt=None, gap=1.0):
    # * next to a group; alt = (x, side) of a second place, used by place_stars() if the first one leaves the axes or must move far
    # side "column": x is ignored; the * stands in one column just right of the lane (x = right edge of the axes, y = the row), outside the data area
    d0 = _star_off(side, clear, gap)
    tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData) if side == "column" else ax.transData
    t = ax.annotate("*", (1.0 if side == "column" else x, y), xycoords=tr, xytext=d0, textcoords="offset points", ha="left", va="baseline", fontsize=STAR_FS,
                    fontweight="regular", color="k", zorder=10, annotation_clip=False, clip_on=False)
    t._star_tr = tr
    opts = [(x, y, side, d0)] + ([(alt[0], y, alt[1], _star_off(alt[1], clear))] if alt else [])
    STARS.append(dict(ax=ax, t=t, opts=opts, side=side, d0=d0)); return t
def star_beside(ax, c1, c0, y, clear=1.6):
    # rows: the * in one fixed column just right of the lane, outside the data area, centred on the treated row; all stars of a lane aligned
    # (user 2026-12-26: stars next to the points got lost among them). Constrained layout widens the gap between lanes to make room for the column.
    return put_star(ax, 1.0, y, side="column", clear=0.0, gap=2.0)
def _star_box(t):
    k = t.figure.dpi / 72.0; X, Y = t._star_tr.transform(t.xy); dx, dy = t.xyann
    return Bbox.from_extents(X + (dx + STAR_INK.x0) * k, Y + (dy + STAR_INK.y0) * k, X + (dx + STAR_INK.x1) * k, Y + (dy + STAR_INK.y1) * k)
def _obstacles(fig):
    # display boxes of every visible text, marker, error-bar line, spine and tick mark of the figure (the stars themselves excluded)
    rr = fig.canvas.get_renderer(); k = fig.dpi / 72.0; own = {id(S["t"]) for S in STARS}; B = []
    axes_ = [a for a in fig.axes]; tl = {id(l_) for a in axes_ for ax_ in (a.xaxis, a.yaxis) for tk in ax_.majorTicks + ax_.minorTicks for l_ in (tk.label1, tk.label2)}
    seen = lambda t: t.get_visible() and t.get_text().strip() and t.get_alpha() != 0 and matplotlib.colors.to_rgba(t.get_color())[3] > 0
    for t in fig.findobj(mtext.Text):
        if id(t) not in own and id(t) not in tl and seen(t): B.append(t.get_window_extent(rr))
    for a in axes_:   # tick labels of the ticks that are drawn; spines with their tick marks (the spine box includes the tick length)
        for ax_ in (a.xaxis, a.yaxis):
            B += [l_.get_window_extent(rr) for tk in ax_._update_ticks() for l_ in (tk.label1, tk.label2) if seen(l_)]
        B += [sp.get_window_extent(rr) for sp in a.spines.values() if sp.get_visible()]
    for ax in fig.axes:
        for l in ax.get_lines():
            m = l.get_marker()
            if not l.get_visible() or m in (None, "None", "", " "): continue
            P = l.get_transform().transform(l.get_xydata()); h = l.get_markersize() / 2 * k; e = l.get_markeredgewidth() / 2 * k
            hw, hh = (0, h) if m == "|" else (h, 0) if m == "_" else (h, h)
            B += [Bbox.from_extents(X - hw - e, Y - hh - e, X + hw + e, Y + hh + e) for X, Y in P if np.isfinite(X) and np.isfinite(Y)]
        for c in ax.collections:
            if not hasattr(c, "get_segments"): continue
            tr = c.get_transform(); lw = (max(c.get_linewidths()) if len(c.get_linewidths()) else 1.0) / 2 * k
            for s in c.get_segments():
                if len(s): Q = tr.transform(s); B.append(Bbox.from_extents(Q[:, 0].min() - lw, Q[:, 1].min() - lw, Q[:, 0].max() + lw, Q[:, 1].max() + lw))
    return B
def place_stars(fig, step=0.5, nmax=40):
    # each * is moved outwards (above: up, right / left: sideways) in 0.5-pt steps until it touches no text, marker, error bar, spine or tick mark.
    # A row * that then leaves its axes, or had to move more than 2 pt, is tried at its second place; the clear place inside the axes with the smaller shift is kept.
    fig.canvas.draw(); B = _obstacles(fig)
    for S in STARS:
        if S["side"] == "column": continue   # fixed column, not moved
        t = S["t"]; ab = S["ax"].get_window_extent(); best = None
        for x, y, side, d0 in S["opts"]:
            t.xy = (x, y); t.xyann = d0
            for i in range(nmax + 1):
                s = _star_box(t); clear_ = not any(s.overlaps(b) for b in B)
                if clear_ or i == nmax: break
                dx, dy = t.xyann; t.xyann = (dx, dy + step) if side == "above" else (dx + step, dy) if side == "right" else (dx - step, dy)
            score = (not clear_, not (ab.x0 <= s.x0 and s.x1 <= ab.x1), i)
            if best is None or score < best[0]: best = (score, (x, y), t.xyann, side, d0)
            if score[:2] == (False, False) and i * step <= 2.0: break
        t.xy, t.xyann, S["side"], S["d0"] = best[1], best[2], best[3], best[4]
def star_report(fig, name):
    fig.canvas.draw(); B = _obstacles(fig); bx = [_star_box(S["t"]) for S in STARS]
    hit = sum(any(b_.overlaps(b) for b in B) for b_ in bx)
    out = sum(S["side"] != "column" and not (S["ax"].get_window_extent().x0 <= b_.x0 and b_.x1 <= S["ax"].get_window_extent().x1) for S, b_ in zip(STARS, bx))
    moved = max([abs(S["t"].xyann[0] - S["d0"][0]) + abs(S["t"].xyann[1] - S["d0"][1]) for S in STARS], default=0)
    sides = {s_: sum(S["side"] == s_ for S in STARS) for s_ in ("above", "right", "left", "column") if any(S["side"] == s_ for S in STARS)}
    print(f"{name}: {len(STARS)} stars {sides}, {STAR_FS} pt, touching something: {hit}, outside their axes: {out}, largest shift outwards {moved:.1f} pt")
class StarKey(martist.Artist):
    # placeholder handle for the * entry of a key
    def __init__(self, label="no overlap with ctl"):
        super().__init__(); self.set_label(label)
class HandlerStar(HandlerBase):
    # the key shows the same * as the plot: plain text, 11 pt, regular, ink centred in the handle box
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        cx, cy = width / 2 - xdescent, (height - ydescent) / 2   # where HandlerLine2D puts a marker
        t = mtext.Text(cx - (STAR_INK.x0 + STAR_INK.x1) / 2, cy - (STAR_INK.y0 + STAR_INK.y1) / 2, "*", ha="left", va="baseline",
                       fontsize=STAR_FS, fontweight="regular", color="k")
        t.set_transform(trans); return [t]
STAR_MAP = {StarKey: HandlerStar()}


def finish(fig, name, maxw=10.0):
    for _ in range(10):
        fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
        if bb.width * 2.54 <= maxw: break
        fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - (maxw - 0.2)) / 2.54, fig.get_size_inches()[1])
    place_stars(fig); place_stars(fig); star_report(fig, name)   # * clear of points, bars and text (user 2026-12-26)
    fig.canvas.draw()
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
    assert not small, small
    rr = fig.canvas.get_renderer()
    for ax_ in fig.axes:
        bbs = [t.get_window_extent(rr) for t in ax_.get_xticklabels() if t.get_text().strip()]
        hit = [(a, b) for i_, a in enumerate(bbs) for b in bbs[i_ + 1:] if a.overlaps(b)]
        if hit: print(f"{name}: WARNING {len(hit)} overlapping x tick labels")
    fig.savefig(name + ".png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    bb = fig.get_tightbbox(fig.canvas.get_renderer()); print(f"{name}: {bb.width * 2.54:.1f} x {bb.height * 2.54:.1f} cm")
'''

LIBPLOT = r'''
# Figure 1 layout (user 2026-12-26, V05f rules): the cell line inside the plot above its group, only the treatments on the x-axis,
# ctl open grey circles, treated filled squares in the lane colour, no replicate shapes, black bar mean +/- SE, * no overlap with ctl.
COLH = {1: "#a1d99b", 8: "#006d2c"}                                  # (user 2026-12-26, V05f rules) HeLa 1 h / 8 h lane colours
def lib_panel(ax, measure, ylabel, hela_note=None, hek_note=None, hours=(1, 8)):
    """Per library, relative to the mean of the ctl libraries of its data set (HeLa: the three 0-h libraries are the ctl).
    Black bars: mean +/- standard error of the group. *: consistent change, every treated library above (or below) every ctl library."""
    L = D[(D.kind == "lib_change") & (D.measure == measure)]
    P = D[(D.kind == "change") & (D.measure == measure)]
    xs, labels = [], []
    hx = {h: 3.4 + i for i, h in enumerate(hours)}                 # HeLa ctl at 2.4, time points after it
    u251_x = 3.4 + len(hours) + 0.4
    def bar(x, v):
        ax.errorbar(x + 0.28, np.mean(v), yerr=np.std(v, ddof=1) / np.sqrt(len(v)), fmt="_", ms=7, color="k", lw=0.8, capsize=1.5)
    def star(x, v, ok):                                              # * = consistent change, no overlap with ctl (user 2026-12-26: criterion of the Methods, not Welch p)
        if ok:
            top = max(np.max(v), np.mean(v) + np.std(v, ddof=1) / np.sqrt(len(v)))
            put_star(ax, x + 0.12, top, side="above", clear=1.9, gap=2.5)   # 11 pt plain *, centred over the treated squares and their mean bar, ink bottom 2.5 pt clear of the highest square or SE cap (user 2026-12-26)
    def pv(data, h=None):
        w = P[(P.data == data) & ((P.hour == h) if h is not None else P.hour.isna())]
        return bool(len(w)) and str(w.consistent.iloc[0]) == "True"   # consistent column of the change rows (old rule restored, user 2026-12-26)
    for x0, data, trt in ((0, "HEK293", "Nox4" + chr(10) + "OE"), (u251_x, "U251", "5 Gy")):
        if data == "HEK293" and hek_note is not None:
            ax.text(x0 + 0.5, 0, hek_note, ha="center", va="center", fontsize=7, color="0.3"); xs += [x0, x0 + 1]; labels += ["ctl", trt]; continue
        w = L[L.data == data]; c = w[w.group == "control"].value.values; t = w[w.group == "treated"].value.values
        ax.plot(np.full(len(c), x0) + np.linspace(-0.08, 0.08, len(c)), c, "o", ms=3.2, mfc="white", mec="0.35", mew=0.6)
        ax.plot(np.full(len(t), x0 + 1) + np.linspace(-0.08, 0.08, len(t)), t, "s", ms=3.2, color=COL[data])
        bar(x0, c); bar(x0 + 1, t); star(x0 + 1, t, pv(data)); xs += [x0, x0 + 1]; labels += ["ctl", trt]
    w = L[L.data == "HeLa"]
    if hela_note is None:
        z = w[w.hour == 0].value.values                               # the 0-h libraries, the ctl group of the series
        ax.plot(np.full(len(z), 2.4) + np.linspace(-0.08, 0.08, len(z)), z, "o", ms=3.2, mfc="white", mec="0.35", mew=0.6)
        bar(2.4, z); xs.append(2.4); labels.append("ctl")
        for h in hours:
            v = w[w.hour == h].value.values
            ax.plot(np.full(len(v), hx[h]) + np.linspace(-0.08, 0.08, len(v)), v, "s", ms=3.2, color=COLH[h], mec="0.2", mew=0.3)
            bar(hx[h], v); star(hx[h], v, pv("HeLa", float(h))); xs.append(hx[h]); labels.append(f"{h} h")
    else:
        ax.text(2.4 + len(hours) / 2.0, 0, hela_note, ha="center", va="center", fontsize=7, color="0.3")
        xs += [2.4] + [hx[h] for h in hours]; labels += ["ctl"] + [f"{h} h" for h in hours]
    ax.axhline(0, color="0.6", lw=0.5, ls="--")
    ax.set_xticks(xs); ax.set_xticklabels(labels); ax.set_xlim(-0.5, u251_x + 1.6)
    y0, y1 = ax.get_ylim(); ax.set_ylim(y0, y1 + 0.28 * (y1 - y0))    # room for the cell names inside the plot
    for xc, t in ((0.6, "HEK293"), (2.4 + len(hours) / 2.0 + 0.1, "HeLa"), (u251_x + 0.6, "U251")):
        ax.text(xc, 0.98, t, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
    ax.set_ylabel(ylabel)


def lib_key(fig, invisible=False, lines=False):
    """The one key of the figure, on top (user 2026-12-26, V05f rules). invisible: same space, nothing drawn (keeps the row partner the same height)."""
    hs = [Line2D([], [], marker="o", ls="--" if lines else "", ms=3.2, mfc="white", mec="0.35", mew=0.6, color="0.55", lw=0.7, label="ctl library"),
          Line2D([], [], marker="s", ls="-" if lines else "", ms=3.2, color="0.4", lw=0.7, label="treated library"),
          Line2D([], [], marker="_", ls="", ms=7, color="k", mew=0.8, label="mean ± SE"),
          StarKey("no overlap with ctl")]   # the same plain 11-pt * as in the plot (user 2026-12-26)
    leg = fig.legend(handles=hs, handler_map=STAR_MAP, loc="outside upper center", ncol=2, fontsize=7, handlelength=1.6 if lines else 1.0, columnspacing=1.0, handletextpad=0.4)
    if invisible:
        for t_ in leg.get_texts(): t_.set_color("none")
        for h_ in leg.legend_handles: h_.set_alpha(0)
'''

AAPLOT = r'''
# Figure 2A/B (user 2026-12-26, V05f rules): four lanes, one per cell line and treatment; filled = consistent change (the consistent
# column of this csv: treated and ctl libraries do not overlap; old rule restored, user 2026-12-26); one shared x label; the key only on 2A.
LANES = (("HEK293", None, "HEK293" + chr(10) + "Nox4 OE"), ("HeLa", 1.0, "HeLa" + chr(10) + "H₂O₂ 1 h"),
         ("HeLa", 8.0, "HeLa" + chr(10) + "H₂O₂ 8 h"), ("U251", None, "U251" + chr(10) + "5 Gy"))
LCOL = {("HEK293", None): "#2166ac", ("HeLa", 1.0): "#a1d99b", ("HeLa", 8.0): "#006d2c", ("U251", None): "#b2182b"}
def aa_panel(axs, prefix, order=None):
    """Per amino acid: change of log2(per million + 1), mean +/- standard error; filled = consistent (no overlap with ctl); '–' = fewer than 10 per million."""
    S = D[(D.kind == "change") & D.measure.str.startswith(prefix)].copy(); S["aa"] = S.measure.str.replace(prefix + " ", "", regex=False)
    if order is None:
        order = S[S.data == "HEK293"].sort_values("change", ascending=False).aa.tolist()
        order += [a for a in S.aa.unique() if a not in order]
    for ax, (data, h, title) in zip(axs, LANES):
        w = S[(S.data == data) & ((S.hour == h) if h else S.hour.isna())].set_index("aa")
        c = LCOL[(data, h)]; ec = "0.2" if h == 1.0 else c
        for k, aa in enumerate(order):
            if aa not in w.index:
                ax.text(0.5, k, "\u2013", ha="center", va="center", fontsize=7, color="0.5", transform=ax.get_yaxis_transform()); continue
            r = w.loc[aa]; sig = str(r.consistent) == "True"   # old rule restored (user 2026-12-26)
            ax.errorbar(r.change, k, xerr=r.se, fmt="o", ms=3.0, color=c, ecolor=c, mec=ec, mfc=c if sig else "white", mew=0.7, lw=0.7, capsize=1.2)
        ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_title(title, fontsize=7)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
    axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels(order); axs[0].invert_yaxis()
    return order


def sig_key(fig, invisible=False):
    """The one key of Figure 2, on top of 2A (user 2026-12-26, V05f rules)."""
    hs = [Line2D([], [], marker="o", ls="", ms=3.0, color="0.4", label="no overlap with ctl (A, B) or p < 0.05 (C, D)"),
          Line2D([], [], marker="o", ls="", ms=3.0, mfc="white", mec="0.4", mew=0.7, label="not")]   # one key for all of Figure 2 (user 2026-12-26)
    leg = fig.legend(handles=hs, loc="outside upper center", ncol=2, fontsize=7, handlelength=1.0, columnspacing=1.0, handletextpad=0.3)
    if invisible:
        for t_ in leg.get_texts(): t_.set_color("none")
        for h_ in leg.legend_handles: h_.set_alpha(0)
'''

COVPLOT = r'''
# Four lanes (user 2026-12-26, V05f rules): HEK293 Nox4 OE | HeLa H2O2 1 h | HeLa H2O2 8 h | U251 5 Gy; the HeLa ctl libraries in both HeLa lanes.
LANES = (("HEK293", None, "HEK293" + chr(10) + "Nox4 OE"), ("HeLa", 1.0, "HeLa" + chr(10) + "H₂O₂ 1 h"),
         ("HeLa", 8.0, "HeLa" + chr(10) + "H₂O₂ 8 h"), ("U251", None, "U251" + chr(10) + "5 Gy"))
LCOL = {("HEK293", None): "#2166ac", ("HeLa", 1.0): "#a1d99b", ("HeLa", 8.0): "#006d2c", ("U251", None): "#b2182b"}
def lane_lines(axs, C, scale=1.0):
    """One line per library; grey dashed = ctl library, lane colour = treated library."""
    for ax, (data, h, title) in zip(axs, LANES):
        w = C[C.data == data]
        for lib, v in w.groupby("library"):
            g = v.group.iloc[0]
            if g == "treated" and data == "HeLa" and v.hour.iloc[0] != h: continue
            ax.plot(v.position, scale * v.value, color="0.55" if g == "control" else LCOL[(data, h)], ls="--" if g == "control" else "-", lw=0.7)
        ax.set_title(title, fontsize=7)


def line_key(fig):
    """The one key of the supplementary figure, on top of its first panel (user 2026-12-26, V05f rules)."""
    hs = [Line2D([], [], ls="--", color="0.55", lw=0.7, label="ctl library"), Line2D([], [], ls="-", color="0.4", lw=0.7, label="treated library")]
    fig.legend(handles=hs, loc="outside upper center", ncol=2, fontsize=7, handlelength=1.8, columnspacing=1.2, handletextpad=0.4)


def cov_panels(axs, trna):
    """Reads covering each position of the tRNA, per 1,000 reads."""
    lane_lines(axs, D[(D.kind == "coverage") & (D.measure == trna)])
    for ax in axs: ax.set_xlim(1, 90); ax.set_xticks([1, 30, 60, 90])
    axs[0].set_ylabel("reads covering the position" + chr(10) + "per 1,000 reads")
'''

FIGS = {
"a": ("tRNA reads per library in the three treatments.", r'''
fig, ax = plt.subplots(figsize=(9 * cm, 5.6 * cm), layout="constrained")
lib_panel(ax, "tRNA reads per million", "tRNA reads, log2 − ctl", hours=(1, 8))   # (user 2026-12-26, V05f rules)
lib_key(fig)                                                                       # the one key of Figure 1
finish(fig, "TrnaFragmentsThreeTreatments_186a", maxw=6.6)'''),
"b": ("5' tRNA halves per library in the three treatments.", r'''
fig, ax = plt.subplots(figsize=(9 * cm, 5.6 * cm), layout="constrained")
lib_panel(ax, "5' halves per million", "5′-tiRNAs, log2 − ctl", hours=(1, 8))        # (user 2026-12-26, V05f rules)
lib_key(fig, invisible=True)                                                       # same height as 1A, its row partner, nothing drawn
finish(fig, "TrnaFragmentsThreeTreatments_186b", maxw=6.6)'''),
"c": ("Change of tRNA reads per amino acid, four lanes side by side.", r'''
# 2A and 2B side by side in one row (user 2026-12-23), both 8.6 cm wide, same height; four lanes (user 2026-12-26, V05f rules)
fig, axs = plt.subplots(1, 4, figsize=(8.6 * cm, 9.4 * cm), layout="constrained", sharey=True, sharex=True)
aa_panel(axs, "aa reads")
fig.supxlabel("tRNA reads, log2 − ctl", fontsize=7)
sig_key(fig)                                                                       # the one key of Figure 2
finish(fig, "TrnaFragmentsThreeTreatments_186c", maxw=8.6)'''),
"d": ("Change of 5' tRNA halves per amino acid, four lanes side by side.", r'''
# same amino-acid axis as 186c (order and rows of 2A; "–" where no halves were counted) and the same size, so 2A and 2B fit in one row (user 2026-12-23)
fig, axs = plt.subplots(1, 4, figsize=(8.6 * cm, 9.4 * cm), layout="constrained", sharey=True, sharex=True)
S_ = D[(D.kind == "change") & D.measure.str.startswith("aa reads")].copy(); S_["aa"] = S_.measure.str.replace("aa reads ", "", regex=False)
o_ = S_[S_.data == "HEK293"].sort_values("change", ascending=False).aa.tolist(); o_ += [a for a in S_.aa.unique() if a not in o_]
aa_panel(axs, "aa halves", order=o_)
fig.supxlabel("5′-tiRNAs, log2 − ctl", fontsize=7)
sig_key(fig, invisible=True)                                                       # same height as 2A, nothing drawn (user 2026-12-26, V05f rules)
finish(fig, "TrnaFragmentsThreeTreatments_186d", maxw=8.6)'''),
"e": ("Coverage along tRNA-Glu-CTC, four lanes.", r'''
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 4.2 * cm), layout="constrained", sharex=True)
cov_panels(axs, "Glu-CTC")
fig.supxlabel("position on the tRNA (nt)", fontsize=7)                              # shown once (user 2026-12-26, V05f rules)
finish(fig, "TrnaFragmentsThreeTreatments_186e")'''),
"f": ("Coverage along the proline tRNAs, four lanes.", r'''
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 4.2 * cm), layout="constrained", sharex=True)
cov_panels(axs, "Pro")
fig.supxlabel("position on the tRNA (nt)", fontsize=7)                              # shown once (user 2026-12-26, V05f rules)
finish(fig, "TrnaFragmentsThreeTreatments_186f")'''),
"g": ("Proline tRNA reads per library in the three treatments.", r'''
fig, ax = plt.subplots(figsize=(9 * cm, 5.8 * cm), layout="constrained")
lib_panel(ax, "proline tRNA reads per million", "proline tRNA reads, log2 − ctl", hours=(1, 8))   # (user 2026-12-26, V05f rules)
lib_key(fig, lines=True)                                                           # the one key of the figure: symbols of A, lines of B
finish(fig, "TrnaFragmentsThreeTreatments_186g", maxw=7.2)'''),
"h": ("23-nt proline pieces per library; not measurable in the HeLa reads (25 nt or longer).", r'''
fig, ax = plt.subplots(figsize=(9 * cm, 5 * cm), layout="constrained")
lib_panel(ax, "proline pieces per million", "23-nt proline pieces, log2 − ctl", hours=(1, 8), hela_note="not measurable:" + chr(10) + "reads ≥ 25 nt" + chr(10) + "deposited", hek_note="< 1 per million" + chr(10) + "in every" + chr(10) + "library")
finish(fig, "TrnaFragmentsThreeTreatments_186h")'''),
"i": ("Length of tRNA reads per library, four lanes.", r'''
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 4.6 * cm), layout="constrained", sharey=True, sharex=True)
for ax in axs: ax.axvspan(30, 36, color="0.92", lw=0, zorder=0)                   # grey band 30-36 nt, explained in the legend (user 2026-12-26, V05f rules)
lane_lines(axs, D[D.kind == "tRNA read length"], scale=100)
axs[0].set_xlim(15, 45); axs[0].set_xticks([15, 30, 45])
axs[0].set_ylabel("share of tRNA reads (%)"); fig.supxlabel("read length (nt)", fontsize=7)
line_key(fig)                                                                      # the one key of the figure
finish(fig, "TrnaFragmentsThreeTreatments_186i")'''),
"j": ("RNA of the genes that control tRNA cleavage, rejoining and t⁶A, and of CHOP, three treatments side by side; genes ordered by the change with Nox4 overexpression.", r'''
G = ["RNH1", "ANG", "RTCB", "YRDC", "DDIT3"]; GL = {"RNH1": "RNH1 (angiogenin inhibitor)", "ANG": "ANG (angiogenin)", "RTCB": "RTCB (tRNA ligase)",
                                                   "YRDC": "YRDC (t⁶A)", "DDIT3": "DDIT3 (CHOP)"}
S = D[(D.kind == "change") & D.measure.str.startswith("RNA ")].copy(); S["g"] = S.measure.str[4:]
hk = S[S.data == "HEK293"].set_index("g").change; G = sorted(G, key=lambda g: -hk[g])   # order by the change with Nox4 overexpression
fig, axs = plt.subplots(1, 3, figsize=(10 * cm, 4.8 * cm), layout="constrained", sharey=True, sharex=True)
for ax, data, title in zip(axs, ("HEK293", "HeLa", "U251"), ("HEK293" + chr(10) + "Nox4 OE", "HeLa" + chr(10) + "H₂O₂ 1, 8 h", "U251" + chr(10) + "5 Gy 24 h")):
    for k, g in enumerate(G):
        w = S[(S.data == data) & (S.g == g)]
        if data == "HeLa":
            for off, h in ((-0.18, 1), (0.18, 8)):   # user 2026-12-16: 4 h is not shown in the figures
                r = w[w.hour == h].iloc[0]
                ax.errorbar(r.change, k + off, xerr=r.se, fmt="o", ms=2.8, color=COL[h], mfc=COL[h] if r.consistent else "white", mew=0.7, lw=0.7, capsize=1)
        elif not len(w):
            ax.text(0.02, k, "not detected", ha="center", va="center", fontsize=7, color="0.4")
        else:
            r = w.iloc[0]
            ax.errorbar(r.change, k, xerr=r.se, fmt="o", ms=3.2, color=COL[data], mfc=COL[data] if r.consistent else "white", mew=0.7, lw=0.7, capsize=1.2)
    ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_title(title, loc="left", fontsize=7)
axs[0].set_yticks(range(len(G))); axs[0].set_yticklabels([GL[g] for g in G]); axs[0].invert_yaxis()
pass  # HeLa key (1 h / 8 h) removed, user 2026-12-26: no keys in the HeLa panels; the caption names light = 1 h, dark = 8 h
fig.supxlabel("RNA, log2 change against control (HeLa: own ctl), ± SE", fontsize=7)
finish(fig, "TrnaFragmentsThreeTreatments_186j")'''),
}

for k, (title, code) in FIGS.items():
    if len(sys.argv) > 1 and k not in sys.argv[1]: continue
    nb = nbf.v4.new_notebook()
    extra = (LIBPLOT if ("lib_panel" in code or "lib_key" in code) else "") + (AAPLOT if "aa_panel" in code else "") + (COVPLOT if ("cov_panels" in code or "lane_lines" in code) else "")
    nb.cells = [nbf.v4.new_markdown_cell(f"# TrnaFragmentsThreeTreatments_186{k}\n{title} Plots from `TrnaFragmentsThreeTreatments_186.csv` (analysis 186)."),
                nbf.v4.new_code_cell(HEAD + extra + code)]
    fn = f"TrnaFragmentsThreeTreatments_186{k}.ipynb"; nbf.write(nb, fn)
    r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", fn], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = nbf.read(fn, as_version=4).cells[1].get("outputs", [])
    txt = " ".join(o.get("text", "") for o in out if o.get("output_type") == "stream").strip()
    err = [o for o in out if o.get("output_type") == "error"]
    print(fn, "OK" if r.returncode == 0 and not err else "FAILED", txt, (err[0]["evalue"] if err else r.stderr[-800:] if r.returncode else ""))
