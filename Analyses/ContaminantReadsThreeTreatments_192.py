"""192 — Are the extra tRNA reads part of a general rise of contaminant reads? Checked in all three data sets.

User 2026-12-16 (comment C155 in Nox4tRNAPaperManuscriptV05.docx): "Do we need this for the HeLa as well? At least I think,
comparing all three here supports the claim of an H2O2 specific effect. Could even be part of the main figures if it holds."
Until now the check existed only for HEK293 (168, Figure S1). Here it is run for HEK293, HeLa and U251 with one rule.

A Ribo-seq library is first aligned to a contaminant index that holds ribosomal RNA (rRNA), small nucleolar RNA (snoRNA),
small nuclear RNA (snRNA) and tRNA. The share of reads that align there is read from the bowtie2 log of that step
(`<library>.contam.log`). The tRNA reads of the same library are counted from the tRNA alignment of 186, which aligns the
same trimmed reads to the 432 human tRNA genes. The non-tRNA contaminant share is the contaminant share minus the tRNA
share, so it counts rRNA, snoRNA and snRNA. It is approximate, because the two alignments use different settings; the two
read counts are printed per library so the size of that approximation is visible.

Tests: treated against control libraries, as everywhere in this paper (Welch t-test on log2 of the share; separated = the
two groups do not overlap). HeLa: the three 0-h libraries are the control group (191).

Writes ContaminantReadsThreeTreatments_192.csv (kind library / change), _192.log, the figure _192a.png and its notebook.
Run: python ContaminantReadsThreeTreatments_192.py (in Nox4tRNAAnalyses).
"""
import json, os, re
import numpy as np, pandas as pd
from scipy.stats import ttest_ind

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
RS = "Ribomodel/RiboSeq"
log = open("ContaminantReadsThreeTreatments_192.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


# library, its tRNA read table (186) and the bowtie2 log of the contaminant step
LIBS = ([("HEK293", f"TrnaFragmentsHek293_166Reads/{k}", f"{RS}/KS2059RiboSeq/logs/{k}.contam.log", v,
          "control" if v.startswith("control") else "treated", None, None)
         for k, v in {"XN24114037": "control 1", "XN24114038": "control 2", "XN24114039": "control 3",
                      "XN24114034": "Nox4 1", "XN24114035": "Nox4 2", "XN24114036": "Nox4 3"}.items()]
        + [("U251", f"TrnaFragmentsU251_167Reads/{k}", f"{RS}/GSE141013/logs/{k}.contam.log", v,
            "control" if v.startswith("before") else "treated", None, None)
           for k, v in {"SRR10533453": "before 1", "SRR10533456": "before 2", "SRR10533455": "24 h 1",
                        "SRR10533458": "24 h 2", "SRR10533460": "24 h 3"}.items()]
        + [("HeLa", f"TrnaFragmentsHelaH2o2_181ReadsAll/Ribosome_footprint_H2O2_Rep{r}_{t}hr",
            f"{RS}/GSE113171/logs/Ribosome_footprint_H2O2_Rep{r}_{t}hr.contam.log", f"rep {r} {t} h",
            "control" if t == 0 else "treated", r, t) for r in (1, 2, 3) for t in (0, 1, 4, 8)])

MIN_LEN = 18   # as in 168: a read shorter than this is not counted as a tRNA read
rows = []
for data, base, clog, lab, grp, rep, hour in LIBS:
    txt = open(clog).read()
    n_con = float(re.search(r"(\d+) reads; of these", txt).group(1))              # reads given to the contaminant index
    unal = float(re.search(r"(\d+) \([\d.]+%\) aligned 0 times", txt).group(1))
    contam = 1.0 - unal / n_con
    n_trna_in = float(re.search(r"(\d+) reads; of these", open(base + ".bt2.log").read()).group(1))
    d = pd.read_csv(base + ".tsv.gz", sep="\t", header=None, names=["trna", "pos", "len"])
    trna = float((d.len >= MIN_LEN).sum()) / n_con
    r_ = dict(data=data, library=lab, group=grp, replicate=rep, hour=hour)
    for meas, v in (("contaminant-aligned reads (share)", contam),
                    ("rRNA, snoRNA, snRNA reads (share)", contam - trna),
                    ("tRNA reads (share)", trna)):
        rows.append(dict(kind="library", measure=meas, value=v, **r_))
    say(f"{data:6s} {lab:12s} contaminant step {int(n_con):>11,} reads, tRNA step {int(n_trna_in):>11,} "
        f"({100 * (n_trna_in - n_con) / n_con:+5.1f} %)  contaminant {100 * contam:5.2f} %  tRNA {100 * trna:5.2f} %  "
        f"rRNA/snoRNA/snRNA {100 * (contam - trna):5.2f} %")

L = pd.DataFrame(rows)
C = []
for data in ("HEK293", "HeLa", "U251"):
    for meas in L.measure.unique():
        s = L[(L.data == data) & (L.measure == meas)].copy(); s["y"] = np.log2(s.value)
        if data == "HeLa":
            W = s.pivot_table(index="replicate", columns="hour", values="y"); c = W[0].dropna().values
            for h in (1, 4, 8):
                t = W[h].dropna().values
                se = np.sqrt(c.var(ddof=1) / len(c) + t.var(ddof=1) / len(t))
                C.append(dict(kind="change", data=data, measure=meas, hour=h, change=t.mean() - c.mean(), se=se,
                              p=ttest_ind(t, c, equal_var=False).pvalue,
                              consistent=bool(t.min() > c.max() or t.max() < c.min()), n=len(t)))
        else:
            c = s[s.group == "control"].y.values; t = s[s.group == "treated"].y.values
            se = np.sqrt(c.var(ddof=1) / len(c) + t.var(ddof=1) / len(t))
            C.append(dict(kind="change", data=data, measure=meas, hour=np.nan, change=t.mean() - c.mean(), se=se,
                          p=ttest_ind(t, c, equal_var=False).pvalue,
                          consistent=bool(t.min() > c.max() or t.max() < c.min()), n=len(t)))
O = pd.concat([L, pd.DataFrame(C)], ignore_index=True)
O.to_csv("ContaminantReadsThreeTreatments_192.csv", index=False)
pd.set_option("display.width", 200)
say("")
say(pd.DataFrame(C).round(4).to_string(index=False))

# Figure 1C keeps both measures (nothing is dropped): the two plots stand side by side, each the size of Figure 1A
# and 1B (analysis 186, 6.5 x 4.9 cm printed), same x layout and same symbols, so all plots of Figure 1 match.
# _192b holds the tRNA plot on its own, for the day Figure 1 is laid out as four separate panels.
# 4 h is not shown (user 2026-12-16); the table keeps 0, 1, 4 and 8 h.
CODE = r"""import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos (Office cloud font) if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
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
d = pd.read_csv("ContaminantReadsThreeTreatments_192.csv"); cm = 1 / 2.54
L = d[d.kind == "library"]
MEASURES, NAME, YLAB = "__MEAS__", "__NAME__", "__YLAB__"
TITLE = {"rRNA, snoRNA, snRNA reads (share)": "rRNA, snoRNA and snRNA reads", "tRNA reads (share)": "tRNA reads"}
HOURS = (1, 8)                       # the time points shown; the table holds 0, 1, 4 and 8 h
COL = {"HEK293": "#2166ac", "U251": "#b2182b", 1: "#a1d99b", 8: "#006d2c"}
C = d[d.kind == "change"]
hx = {h: 3.4 + i for i, h in enumerate(HOURS)}   # (user 2026-12-26, V05f rules) same x layout as Figure 1A and 1B
u251_x = 3.4 + len(HOURS) + 0.4


def panel(ax, measure):
    # Laid out like Figure 1A and 1B (user 2026-12-26, V05f rules): each library relative to the mean of the ctl libraries of its data set
    # (HeLa: the three 0-h libraries), ctl open grey circles, treated filled squares, no replicate shapes; cell line inside the plot,
    # treatments on the x-axis; black bars mean +/- standard error; * consistent change, no overlap with ctl (the change rows of this csv).
    w = L[L.measure == measure]; P = C[C.measure == measure]
    xs, labels = [], []
    def bar(x, v):
        ax.errorbar(x + 0.28, np.mean(v), yerr=np.std(v, ddof=1) / np.sqrt(len(v)), fmt="_", ms=7, color="k", lw=0.8, capsize=1.5)
    def star(x, v, ok):                    # * = consistent change, no overlap with ctl (old rule restored, user 2026-12-26)
        if ok:
            top = max(np.max(v), np.mean(v) + np.std(v, ddof=1) / np.sqrt(len(v)))
            put_star(ax, x + 0.12, top, side="above", clear=1.9, gap=2.5)   # 11 pt plain *, centred over the treated squares and their mean bar, ink bottom 2.5 pt clear of the highest square or SE cap (user 2026-12-26)
    for x0, data, trt in ((0, "HEK293", "Nox4" + chr(10) + "OE"), (u251_x, "U251", "5 Gy")):
        q = w[w.data == data]
        c = np.log2(q[q.group == "control"].value.values); t = np.log2(q[q.group == "treated"].value.values) - c.mean(); c = c - c.mean()
        ax.plot(np.full(len(c), x0) + np.linspace(-0.08, 0.08, len(c)), c, "o", ms=3.2, mfc="white", mec="0.35", mew=0.6)
        ax.plot(np.full(len(t), x0 + 1) + np.linspace(-0.08, 0.08, len(t)), t, "s", ms=3.2, color=COL[data])
        bar(x0, c); bar(x0 + 1, t); star(x0 + 1, t, str(P[P.data == data].consistent.iloc[0]) == "True"); xs += [x0, x0 + 1]; labels += ["ctl", trt]
    hl = w[w.data == "HeLa"]; z = np.log2(hl[hl.hour == 0].value.values)
    ax.plot(np.full(len(z), 2.4) + np.linspace(-0.08, 0.08, len(z)), z - z.mean(), "o", ms=3.2, mfc="white", mec="0.35", mew=0.6)
    bar(2.4, z - z.mean()); xs.append(2.4); labels.append("ctl")
    for h in HOURS:
        v = np.log2(hl[hl.hour == h].value.values) - z.mean()
        ax.plot(np.full(len(v), hx[h]) + np.linspace(-0.08, 0.08, len(v)), v, "s", ms=3.2, color=COL[h], mec="0.2", mew=0.3)
        bar(hx[h], v); star(hx[h], v, str(P[(P.data == "HeLa") & (P.hour == h)].consistent.iloc[0]) == "True"); xs.append(hx[h]); labels.append(f"{h} h")
    ax.axhline(0, color="0.6", lw=0.5, ls="--")
    ax.set_xticks(xs); ax.set_xticklabels(labels); ax.set_xlim(-0.5, u251_x + 1.6)
    y0, y1 = ax.get_ylim(); ax.set_ylim(y0, y1 + 0.28 * (y1 - y0))      # room for the cell names inside the plot
    for xc, t_ in ((0.6, "HEK293"), (2.4 + len(HOURS) / 2.0 + 0.1, "HeLa"), (u251_x + 0.6, "U251")):
        ax.text(xc, 0.98, t_, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
    if len(MEASURES) > 1: ax.set_title(TITLE[measure], loc="left", fontsize=7, pad=12)


fig, axs = plt.subplots(1, len(MEASURES), figsize=(9 * len(MEASURES) * cm, 5.2 * cm), layout="constrained", sharey=True, squeeze=False)
for ax, measure in zip(axs[0], MEASURES): panel(ax, measure)
axs[0][0].set_ylabel(YLAB)
MAXW = 6.6 * len(MEASURES)                       #per plot the width of Figure 1A and 1B
for _ in range(10):
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
    if bb.width * 2.54 <= MAXW: break
    fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - (MAXW - 0.2)) / 2.54, fig.get_size_inches()[1])
place_stars(fig); place_stars(fig); star_report(fig, NAME)   # * clear of points, bars and text (user 2026-12-26)
fig.canvas.draw()
assert not [t_ for t_ in fig.findobj(matplotlib.text.Text) if t_.get_visible() and t_.get_text().strip() and t_.get_fontsize() < 7]
rr = fig.canvas.get_renderer()
for ax in axs[0]:
    bbs = [t_.get_window_extent(rr) for t_ in ax.get_xticklabels() if t_.get_text().strip()]
    assert not [(a, b) for i_, a in enumerate(bbs) for b in bbs[i_ + 1:] if a.overlaps(b)], "overlapping x tick labels"
fig.savefig(NAME + ".png", dpi=600, bbox_inches="tight", pad_inches=0.02)
bb = fig.get_tightbbox(rr); print(f"{NAME}: {bb.width * 2.54:.2f} x {bb.height * 2.54:.2f} cm")
"""

# Two panels of Figure 1, each the size of Figure 1A and 1B (6.5 x 4.9 cm printed): _192a is panel C, _192b is
# panel D (user 2026-12-16: "You can name the second plot of the current C as D").
# y labels "log2 − ctl", layout of Figure 1A/B (user 2026-12-26, V05f rules)
PANELS = (("a", ["rRNA, snoRNA, snRNA reads (share)"],
           "rRNA, snoRNA, snRNA share," + chr(10) + "log2 − ctl",
           "Figure 1C. Reads of the contaminant index that are not tRNA (ribosomal, small nucleolar and small nuclear RNA), share of the trimmed reads, per library."),
          ("b", ["tRNA reads (share)"],
           "tRNA share, log2 − ctl",
           "Figure 1D. tRNA reads of 18 nt and longer, share of the trimmed reads, per library."))
for letter, meas, ylab, text in PANELS:
    name = f"ContaminantReadsThreeTreatments_192{letter}"
    code = CODE.replace('"__MEAS__"', repr(meas)).replace('"__NAME__"', repr(name)).replace('"__YLAB__"', repr(ylab))
    exec(compile(code, name, "exec"), {})
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
              cells=[dict(cell_type="markdown", id="m", metadata={},
                          source=["# " + name + chr(10), text + " Plots from `ContaminantReadsThreeTreatments_192.csv`."]),
                     dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[],
                          source=[l + chr(10) for l in code.strip(chr(10)).split(chr(10))])])
    json.dump(nb, open(name + ".ipynb", "w", encoding="utf-8", newline=chr(10)), indent=1)
say("")
say("figures and notebooks written")
