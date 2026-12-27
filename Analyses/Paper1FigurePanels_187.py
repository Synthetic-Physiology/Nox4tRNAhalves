"""187 — Manuscript V05 figure panels in one order (user 2026-12-15): left to right HEK293 Nox4 overexpression, HeLa H2O2, U251 irradiation; a
missing data set is skipped, not left empty. Label axes without numbers are ordered by the change with Nox4 overexpression (as Figure 2A, B).
No protein data (not available for all three data sets). H₂O₂, t⁶A etc. with sub- and superscripts.
Collects the rows needed from existing tables (162, 163, 182, 183, 184, 185, 150, 151, 152) into Paper1FigurePanels_187.csv, then writes and
executes one self-contained notebook per panel (Paper1FigurePanels_187a ... _187i.ipynb) that plots from that table.
Run: python TablesAndScripts/Paper1FigurePanels_187.py (in Nox4tRNAAnalyses).
Panels: a decoding features, footprint density (replaces 183a); b decoding features, fitted rates (162); c tRNA-modification enzyme RNA (152c);
d codon groups by anticodon modification (152g); e net direction vs RNA, Nox4 (151f); f the same, irradiation (150f); g hallmark scores per sample
(163); h responses that differ (185a); i collision sensors and ribosome quality-control genes, supplement (182c).
"""
import os, subprocess, sys
import numpy as np, pandas as pd
import nbformat as nbf

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
T = "TablesAndScripts/"
parts = []
def add(df, src):
    df = df.copy(); df.insert(0, "src", src); parts.append(df)

add(pd.read_csv("HelaH2o2DecodingPanels_183.csv"), "decoding_density")
x = pd.read_csv(T + "LibraryFeatureTest_162.csv", low_memory=False); add(x[x.measure == "fit"], "decoding_fit")
x = pd.read_csv(T + "Paper1V02Figure5CodonRandom_152.csv", low_memory=False)
add(x[(x.panel == "c") & (x.data != "KS2064 protein") & (x.gene_set == "tRNA-modification enzymes")], "enzymes")
add(x[x.panel == "f"], "codon_groups")
add(pd.read_csv("HelaInterim294CodonGroups_199.csv"), "codon_groups")   # HeLa 1 h, 8 h (fits of the 300 random mRNAs as far as complete)
add(x[x.panel == "a"], "serine_codons")
x = pd.read_csv(T + "Paper1V02Figure3Nox4Random_151.csv", low_memory=False); add(x[x.panel.isin(["f", "f_test"])], "net_nox4")
x = pd.read_csv(T + "Paper1V02Figure2IrradiationRandom_150.csv", low_memory=False); add(x[x.panel.isin(["f", "f_test"])], "net_irr")
# HeLa, preliminary (user 2026-12-23: "Figures 5, S3, S4, S6 miss the preliminary HeLa data"): net direction of the local changes against the
# RNA change (DESeq2 ~ time of 200), 1 h and 8 h. Since 2026-12-26 ("Please use what we have and prepare the new figure.pptx") from the 294 of
# 300 random HeLa mRNAs whose 18 fits are complete (HelaInterim294FittedFeatures_199.csv; before: the 49 pilot genes, HelaPilotFittedFeatures_199.csv)
x = pd.read_csv("HelaInterim294FittedFeatures_199.csv", low_memory=False); add(x[x.kind.isin(["gene", "net_test"])], "net_hela")
x = pd.read_csv(T + "ProgrammeSampleTest_163.csv", low_memory=False); add(x[x.data.isin(["HEK293 RNA, Nox4", "U251 RNA, irradiation"])], "hallmark")
x = pd.read_csv("HelaH2o2Expression_184.csv", low_memory=False); add(x[(x.kind == "score") & (x.data == "HeLa RNA")], "hallmark_hela")
x = pd.read_csv("TreatmentContrastButterfly_185.csv"); add(x[x.row != "collision sensors"], "contrast")
x = pd.read_csv("TrnaPaperV04Panels_182.csv", low_memory=False); add(x[((x.kind == "sensor_sample") & (x.data != "HEK293 protein")) | (x.kind == "sensor_change")], "sensors")
x = pd.read_csv("HelaH2o2Expression_184.csv", low_memory=False); add(x[(x.kind == "gene_value") & (x.data == "HeLa RNA")], "sensors_hela")
D = pd.concat(parts, ignore_index=True); D.to_csv("Paper1FigurePanels_187.csv", index=False)
print("table", D.shape, D.src.value_counts().to_dict())

HEAD = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import ttest_1samp, ttest_ind
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "lines.linewidth": 0.7, "mathtext.fontset": "custom", "mathtext.rm": "Aptos", "mathtext.default": "regular", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
cm = 1 / 2.54
D = pd.read_csv("Paper1FigurePanels_187.csv", low_memory=False)
HEK, U251 = "#2166ac", "#b2182b"; HOURS = ((1, -0.2, "#a1d99b"), (8, 0.2, "#006d2c"))   # user 2026-12-16: 4 h is not shown in the figures
HOURS_K = ((1, "#a1d99b"), (8, "#006d2c"))


def finish(fig, name, maxw=10.0):
    for _ in range(10):
        fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
        if bb.width * 2.54 <= maxw: break
        fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - (maxw - 0.2)) / 2.54, fig.get_size_inches()[1])
    place_stars(fig); place_stars(fig); star_report(fig, name)   # * clear of points, bars and text (user 2026-12-26)
    fig.canvas.draw()
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
    assert not small, small
    rr = fig.canvas.get_renderer()   # narrow lanes: warn when x tick labels collide (user 2026-12-26, V05f rules)
    for ax_ in fig.axes:
        bbs = [t.get_window_extent(rr) for t in ax_.get_xticklabels() if t.get_visible() and t.get_text().strip()]
        if any(a.overlaps(b) for i_, a in enumerate(bbs) for b in bbs[i_ + 1:]): print(f"{name}: WARNING overlapping x tick labels")
    fig.savefig(name + ".png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    bb = fig.get_tightbbox(fig.canvas.get_renderer()); print(f"{name}: {bb.width * 2.54:.1f} x {bb.height * 2.54:.1f} cm")


def pfmt(p):
    return f"{p:.2f}" if p >= 0.01 else "{} × 10{}".format(*f"{p:.0e}".split("e")).replace("10-0", "10-").replace("-", "⁻").replace("⁻", "⁻", 1)
'''
SUP = r'''# * = treated and ctl do not overlap: plain-text asterisk, Aptos (fallback Arial), regular weight, 11 pt, black, the same glyph in plot and key (user 2026-12-26)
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
def grouped(groups, nox):
    """Keep logically connected labels together. groups: list of (labels, sort) with sort True = order by the Nox4 change (largest first),
    False = keep the given order (positions along the ribosome). Groups are ordered by their largest Nox4 change. Returns labels and the
    y positions of the separators between groups."""
    gs = sorted(groups, key=lambda g: -max(nox[x] for x in g[0]))
    out, seps = [], []
    for labels, srt in gs:
        out += sorted(labels, key=lambda x: -nox[x]) if srt else list(labels); seps.append(len(out) - 0.5)
    return out, seps[:-1]
def sci(p):
    if p >= 0.01: return f"{p:.2f}"
    m, e = f"{p:.0e}".split("e"); return f"{m} × 10$^{{{int(e)}}}$"   # math text in Aptos (Aptos has no superscript minus)
# Lanes, symbols and the key, the same in every figure (user 2026-12-26, V05f rules; Nox4tRNAPaper/Paper1FigureRulesV05f.md)
LG, DG = "#a1d99b", "#006d2c"
LANES = (("HEK293", "Nox4 OE", HEK), ("HeLa", "H₂O₂ 1 h", LG), ("HeLa", "H₂O₂ 8 h", DG), ("U251", "5 Gy", U251))   # (user 2026-12-26, V05f rules)
LT = [c_ + chr(10) + t_ for c_, t_, _ in LANES]                                                                    # (user 2026-12-26, V05f rules)
def trt_kw(col):   # treated library / sample: filled square in the lane colour; the light green gets a dark edge (user 2026-12-26, V05f rules)
    return dict(color=col, mec="0.2" if col == LG else col, mew=0.3)
def sum_kw(col, sig):   # summary mark: circle in the lane colour, filled = p < 0.05, open = not (user 2026-12-26, V05f rules)
    return dict(color=col, mfc=col if sig else "white", mec="0.2" if col == LG else col, mew=0.6)
def ctl_marks(ax, x, y, ms=2.6):   # ctl library / sample: open grey circle (user 2026-12-26, V05f rules)
    ax.plot(x, y, "o", ms=ms, mfc="white", mec="0.35", mew=0.5, ls="")
def sep(c1, c0):   # no overlap: every treated value above, or below, every ctl value, the criterion of the Methods (user 2026-12-26 correction: no switch to Welch)
    return bool(np.min(c1) > np.max(c0) or np.max(c1) < np.min(c0))
def star(ax, c1, c0, y):   # * = treated and ctl do not overlap (user 2026-12-26 correction)
    star_beside(ax, c1, c0, y)   # 11 pt plain *, in the star column right of the lane, centred on the treated row (user 2026-12-26)
KEYH = {"ctl library": Line2D([], [], marker="o", ls="", ms=3, mfc="white", mec="0.35", mew=0.6),
        "ctl sample": Line2D([], [], marker="o", ls="", ms=3, mfc="white", mec="0.35", mew=0.6),
        "treated library": Line2D([], [], marker="s", ls="", ms=3, color="0.35"),
        "treated sample": Line2D([], [], marker="s", ls="", ms=3, color="0.35"),
        "mean ± SE": Line2D([], [], color="k", lw=0.7, marker="|", ms=4),
        "* p < 0.05": StarKey("p < 0.05"),
        "* no overlap with ctl": StarKey("no overlap with ctl"),   # the same plain 11-pt * as in the plot (user 2026-12-26)
        "p < 0.05": Line2D([], [], marker="o", ls="", ms=3, color=HEK),
        "not significant": Line2D([], [], marker="o", ls="", ms=3, color=HEK, mfc="white", mew=0.6)}
def figkey(fig, labels, ncol=None):   # the one key of a figure, on top, outside the axes (user 2026-12-26, V05f rules)
    lb = [l_.replace("* ", "") for l_ in labels]
    fig.legend([KEYH[l_] for l_ in labels], lb, handler_map=STAR_MAP, loc="outside upper center", ncol=ncol or len(labels), fontsize=7,
               handletextpad=0.3, columnspacing=1.0, handlelength=1.3, borderaxespad=0.1)
'''
HEAD = HEAD.replace(HEAD[HEAD.index("def pfmt"):], "") + SUP

NET = r'''
# Figure 5 (user 2026-12-23): x from -1.2 to +1.2, mRNAs beyond named at the edge, identical panel and axes size, no key in the plot
XL = 1.2; W_, H_ = 5.6, 5.4; AX = (1.25, 1.20, 4.15, 3.05)   # figure width, height; axes left, bottom, width, height (cm)
def net_panel(sets, xlabel, lines, name):
    fig = plt.figure(figsize=(W_ * cm, H_ * cm)); h = fig.add_axes((AX[0] / W_, AX[1] / H_, AX[2] / W_, AX[3] / H_))
    out = []
    for g, col in sets:
        inr = g[g.rna_log2FC.abs() <= XL]; h.scatter(inr.rna_log2FC, inr.net_direction, s=6, lw=0, color=col)
        out += [(r, col) for r in g[g.rna_log2FC.abs() > XL].itertuples()]
    h.axhline(0, color="0.8", lw=0.4); h.axvline(0, color="0.8", lw=0.4); h.set_ylim(-1.15, 1.15); h.set_xlim(-XL, XL)
    h.set_xticks([-1, -0.5, 0, 0.5, 1]); h.set_yticks([-1, -0.5, 0, 0.5, 1])
    for r, col in out:   # mRNAs beyond the x range: arrow to the edge at their net direction, gene and RNA change written
        x0 = XL if r.rna_log2FC > 0 else -XL; yt = max(-0.8, min(0.8, r.net_direction + (0.42 if r.net_direction <= 0 else -0.42) * (-1 if abs(r.net_direction) < 0.6 else 1)))
        nm = r.gene; dx = max(0.42, 0.072 * len(nm))   # long names further inside, so the text stays in the panel
        h.annotate(f"{nm}" + chr(10) + f"RNA {r.rna_log2FC:+.1f}".replace("-", "−"), xy=(x0, r.net_direction), xytext=(x0 - dx * np.sign(x0), yt), fontsize=7, color="0.3",
                   ha="center", va="center", arrowprops=dict(arrowstyle="->", lw=0.5, color=col))
    h.set_xlabel(xlabel); h.set_ylabel("net direction")
    for k, (txt, col) in enumerate(lines):
        fig.text(AX[0] / W_ - 0.2, 1 - (0.12 + 0.33 * k) / H_, txt.replace("-", "−"), fontsize=7, color=col, ha="left", va="top")
    fig.canvas.draw()
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
    assert not small, small
    rr = fig.canvas.get_renderer(); fb = fig.bbox
    cut = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and
           (t.get_window_extent(rr).x1 > fb.x1 + 1 or t.get_window_extent(rr).x0 < -1 or t.get_window_extent(rr).y1 > fb.y1 + 1 or t.get_window_extent(rr).y0 < -1)]
    assert not cut, ("text outside the panel", cut)
    fig.savefig(name + ".png", dpi=600)   # no tight crop: every Figure 5 panel has the same size and the same axes box
    print(f"{name}: {W_} x {H_} cm, axes {AX[2]} x {AX[3]} cm")
'''

FIGS = {
"a": ("Figure 3A. Decoding features from footprint density in four lanes, HEK293 Nox4 OE | HeLa H₂O₂ 1 h | HeLa H₂O₂ 8 h | U251 5 Gy; features grouped by kind; groups, and features within a group, ordered by the change with Nox4 overexpression; windows along the ribosome in their order; * treated and ctl libraries do not overlap. Carries the one key of Figure 3.", r'''
d = D[D.src == "decoding_density"]
lab = {"DE": "Asp+Glu", "KR": "Lys+Arg"}
AA3 = {"D": "Asp", "E": "Glu", "P": "Pro", "G": "Gly", "A": "Ala", "S": "Ser"}   # user 2026-12-22: "A site A, A site S" unreadable
def name(f):
    if f.startswith("A site ") and f[7:] in AA3: return AA3[f[7:]] + " in the A site"
    for k, v in lab.items():
        if f.startswith(k + " "): return v + " " + f[3:]
    return f.replace("guanine: most − fewest G synonym", "guanine: most − fewest G").replace("after i+2 to i+6", "i+2 to i+6").replace("chain ", "")
h = d[(d.data == "HEK293") & (d.group == "perturbed")].groupby("feature").value.mean()
allf = d.drop_duplicates("feature").sort_values("order").feature.tolist()
GR = [([f for f in allf if f.startswith("A site")], True), ([f for f in allf if f.startswith("DE ")], False), ([f for f in allf if f.startswith("KR ")], False),
      ([f for f in allf if f.startswith("slope")], True), ([f for f in allf if f.startswith("guanine")], True), ([f for f in allf if f.startswith("serine")], True)]
feats, SEPS = grouped(GR, h)
fig, axs = plt.subplots(1, 4, figsize=(17.4 * cm, 9.6 * cm), layout="constrained", sharey=True, sharex=True)   # four lanes (user 2026-12-26, V05f rules); full column as asked 2026-12-16
def lane(i):   # ctl and treated libraries of one lane; HeLa: the three ctl libraries against 1 h or 8 h (user 2026-12-26, V05f rules)
    if i in (0, 3):
        w = d[d.data == ("HEK293" if i == 0 else "U251")]; return w[w.group == "control"], w[w.group == "perturbed"]
    w = d[d.data == "HeLa"]; return w[w.hour == 0], w[w.hour == (1 if i == 1 else 8)]
nsig = {}
for i, (ax, (cell, tr, col)) in enumerate(zip(axs, LANES)):
    c_, t_ = lane(i); nsig[LT[i].replace(chr(10), " ")] = []
    for k, f in enumerate(feats):
        c0 = c_[c_.feature == f].value.values; c1 = t_[t_.feature == f].value.values
        ctl_marks(ax, c0, np.full(len(c0), k) - 0.15, ms=2.5)
        ax.plot(c1, np.full(len(c1), k) + 0.15, "s", ms=2.5, ls="", **trt_kw(col))
        se = c1.std(ddof=1) / np.sqrt(len(c1))
        ax.errorbar(c1.mean(), k + 0.38, xerr=se, fmt="|", ms=4, color="k", lw=0.7, capsize=1.2)
        if sep(c1, c0):   # no overlap with the ctl libraries, as before (user 2026-12-26 correction)
            star(ax, c1, c0, k + 0.15); nsig[LT[i].replace(chr(10), " ")].append(name(f))
    ax.set_title(LT[i], loc="left", fontsize=7); ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_xlim(-0.3, 0.3)
    for y_ in SEPS: ax.axhline(y_, color="0.85", lw=0.5)
axs[0].set_yticks(range(len(feats))); axs[0].set_yticklabels([name(f) for f in feats]); axs[0].invert_yaxis()
fig.supxlabel("decoding feature (−log2 footprint density), log2 − ctl; negative = slower", fontsize=7)   # (user 2026-12-26, V05f rules)
figkey(fig, ["ctl library", "treated library", "mean ± SE", "* no overlap with ctl", "p < 0.05", "not significant"], ncol=3)   # the one key of Figure 3 (user 2026-12-26, V05f rules)
print("no overlap with ctl:", nsig)
finish(fig, "Paper1FigurePanels_187a", maxw=17.4)'''),
"b": ("Decoding features from the fitted elongation rates, HEK293 | U251 (HeLa not fitted); features grouped by kind; groups, and features within a group, ordered by the change with Nox4 overexpression; P site before A site.", r'''
d = D[D.src == "decoding_fit"]
FEAT = ["A site D", "A site E", "A site P", "A site G", "A site A", "A site S", "DE P site i", "DE A site i+1", "slope Asp + Glu ±5", "slope Pro ±5",
        "guanine: NNG − NNC", "guanine: most − fewest G synonym", "serine: AGY − UCN"]
Th = d[(d.kind == "test") & (d.cell == "HEK293")].set_index("feature")
GR = [([f for f in FEAT if f.startswith("A site")], True), (["DE P site i", "DE A site i+1"], False), ([f for f in FEAT if f.startswith("slope")], True),
      ([f for f in FEAT if f.startswith("guanine")], True), (["serine: AGY − UCN"], True)]
FEAT, SEPS = grouped(GR, Th["difference"])
fig, ax = plt.subplots(1, 2, figsize=(17.4 * cm, 8.2 * cm), layout="constrained", sharey=True)
for a, (cell, ctrl, pert, cc, title) in zip(ax, (("HEK293", "control", "Nox4", HEK, "HEK293, Nox4 overexpression"), ("U251", "before", "24 h", U251, "U251, 24 h after 5 Gy"))):
    L = d[(d.kind == "library") & (d.cell == cell)]; Tt = d[(d.kind == "test") & (d.cell == cell)].set_index("feature")
    for k, f in enumerate(FEAT):
        w = L[L.feature == f]; c0 = w[w.group == ctrl].value.values; c1 = w[w.group == pert].value.values; mu = c0.mean()
        a.plot(c0 - mu, np.full(len(c0), k) - 0.12, "o", ms=3, mfc="white", mec="0.35", mew=0.6)
        a.plot(c1 - mu, np.full(len(c1), k) + 0.12, "s", ms=3, color=cc)
        r = Tt.loc[f]; a.text(1.01, k, f"{r.perm_p:.2f}" + (" sep." if r.separated else ""), transform=a.get_yaxis_transform(), va="center", fontsize=7)
    a.axvline(0, color="0.6", lw=0.5, ls="--"); a.set_yticks(range(len(FEAT))); a.set_yticklabels(FEAT); a.invert_yaxis()
    for y_ in SEPS: a.axhline(y_, color="0.85", lw=0.5)
    a.set_xlabel("feature value per library, log2 λ scale," + chr(10) + "minus the control mean (fitted λ)")
    a.set_title(f"{title}: open = control, filled = treated; right: permutation p", fontsize=7, loc="left")
finish(fig, "Paper1FigurePanels_187b", maxw=17.4)'''),
"c": ("RNA change of tRNA-modification enzymes, HEK293 Nox4 overexpression and U251 irradiation (DESeq2 log2 fold change ± SE); genes ordered by the change with Nox4 overexpression.", r'''
v = D[D.src == "enzymes"]
h = v[v.data == "KS2059 RNA"].drop_duplicates("gene").set_index("gene").log2FC
genes = list(dict.fromkeys(v[v.data == "GSE141013 RNA"].gene)); genes = sorted(genes, key=lambda g: -h.get(g, -9))
x = np.arange(len(genes))
fig, c = plt.subplots(figsize=(9.8 * cm, 5.4 * cm), layout="constrained")
for k, (src, col, mk, lbl) in enumerate((("KS2059 RNA", HEK, "s", "HEK293, Nox4 overexpression"), ("GSE141013 RNA", U251, "o", "U251, irradiation"))):
    w = v[v.data == src].drop_duplicates("gene").set_index("gene").reindex(genes)
    xx = x + (k - 0.5) * 0.3
    c.errorbar(xx, w.log2FC, yerr=w["se"].astype(float), fmt=mk, ms=2.6, lw=0.5, capsize=0.8, color=col, label=lbl)
    sig = (w.padj < 0.05).values; c.plot(xx[sig], w.log2FC[sig], mk, ms=5, mfc="none", mec="k", mew=0.6)
c.axhline(0, color="0.5", lw=0.5, ls="--"); c.set_xticks(x); c.set_xticklabels(genes, rotation=90); c.set_xlim(-0.6, len(genes) - 0.4)
c.set_ylabel("RNA, log2 fold change (± SE)")
hd, lb = c.get_legend_handles_labels(); hd.append(Line2D([], [], marker="o", ls="", ms=5, mfc="none", mec="k", mew=0.6)); lb.append("adjusted p < 0.05")
c.legend(hd, lb, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
finish(fig, "Paper1FigurePanels_187c")'''),
"d": ("Figure 3D. Codon groups by the anticodon modification of the decoding tRNA, fitted elongation rates, four lanes HEK293 Nox4 OE | HeLa H₂O₂ 1 h | HeLa H₂O₂ 8 h | U251 5 Gy; tests grouped by modification (t⁶A, mcm⁵s²U, queuosine); groups, and tests within a group, ordered by the change with Nox4 overexpression; filled = per-gene Wilcoxon p < 0.05, open = not.", r'''
v = D[D.src == "codon_groups"]
N = chr(10)
SHORT = {"t6A37: ANN codons vs all other codons": "t⁶A37: ANN vs" + N + "other codons", "t6A37 vs i6A37 within Ser: AGY vs UCN": "Ser: AGY (t⁶A37)" + N + "vs UCN (i⁶A37)",
         "t6A37 within Arg: AGR vs CGN": "Arg: AGR (t⁶A37)" + N + "vs CGN", "t6A37 excluding Ser and Arg: ANN vs other codons": "t⁶A37 without" + N + "Ser and Arg",
         "mcm5s2U34: AAA, CAA, GAA vs AAG, CAG, GAG": "mcm⁵s²U34: AAA, CAA," + N + "GAA vs G-ending", "queuosine Q34: GAY, AAY, CAY, UAY vs all other codons": "queuosine Q34:" + N + "GAY, AAY, CAY, UAY"}
h = v[v.data == "KS2059"].set_index("test").gene_median_diff
alltests = list(dict.fromkeys(v.test))
tests, SEPS = grouped([([t_ for t_ in alltests if t_.startswith("t6A")], True), ([t_ for t_ in alltests if t_.startswith("mcm5s2U")], True),
                       ([t_ for t_ in alltests if t_.startswith("queuosine")], True)], h); y = np.arange(len(tests))
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 6.4 * cm), layout="constrained", sharey=True, sharex=True)   # four lanes (user 2026-12-26, V05f rules)
for i, (ax, n, (cell, tr, col)) in enumerate(zip(axs, ("KS2059", "HeLa_1h", "HeLa_8h", "GSE141013"), LANES)):
    w = v[v.data == n].set_index("test").reindex(tests)
    for yy, xx, ee, pg in zip(y, w.gene_median_diff, w.gene_median_se, w.p_genes):   # filled = per-gene Wilcoxon p < 0.05 (user 2026-12-26, V05f rules)
        ax.errorbar(xx, yy, xerr=ee, fmt="o", ms=3, lw=0.7, capsize=1.2, **sum_kw(col, pg < 0.05))
    for y_ in SEPS: ax.axhline(y_, color="0.85", lw=0.5)
    ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_title(LT[i], loc="left", fontsize=7)
axs[0].set_yticks(y); axs[0].set_yticklabels([SHORT.get(t_, t_) for t_ in tests]); axs[0].set_ylim(len(tests) - 0.5, -0.5)
from matplotlib.ticker import MaxNLocator; axs[0].xaxis.set_major_locator(MaxNLocator(3, symmetric=True))   # narrow lanes: three ticks (user 2026-12-26, V05f rules)
fig.supxlabel("elongation rate, log2 − ctl:" + N + "codon group − comparison codons (median ± SE)", fontsize=7)   # no key: Figure 3 has its key in 3A (user 2026-12-26, V05f rules)
finish(fig, "Paper1FigurePanels_187d")'''),
"e": ("Figure 5. Net direction of the local elongation changes against the RNA change of the same mRNA, four lanes HEK293 Nox4 OE | HeLa H₂O₂ 1 h | HeLa H₂O₂ 8 h | U251 5 Gy, one point per mRNA, same axes; Spearman coefficient in each lane.", r'''
# Figure 5 is this one PNG with four lanes and shared axes (user 2026-12-26, V05f rules); 187k and 187f are no longer used
XL = 1.2
gk = D[(D.src == "net_nox4") & (D.panel == "f")].dropna(subset=["net_direction", "rna_log2FC"])
tk = D[(D.src == "net_nox4") & (D.panel == "f_test")].set_index("test").loc["HEK293: Spearman net direction vs RNA log2FC (088)"]
gh = D[(D.src == "net_hela") & (D.kind == "gene")].dropna(subset=["net_direction", "rna_log2FC"]); th = D[(D.src == "net_hela") & (D.kind == "net_test")]
gu = D[(D.src == "net_irr") & (D.panel == "f")].dropna(subset=["net_direction", "rna_log2FC"])
tu = D[(D.src == "net_irr") & (D.panel == "f_test")].set_index("test").loc["U251: Spearman net direction vs RNA log2FC (082)"]
SETS = [(gk, tk.statistic, tk.p), (gh[gh.hour == 1], th[th.hour == 1].iloc[0].statistic, th[th.hour == 1].iloc[0].p),
        (gh[gh.hour == 8], th[th.hour == 8].iloc[0].statistic, th[th.hour == 8].iloc[0].p), (gu, tu.statistic, tu.p)]
fig, axs = plt.subplots(2, 2, figsize=(10 * cm, 8.8 * cm), layout="constrained", sharex=True, sharey=True)
for i, (h, (g, rs, p), (cell, tr, col)) in enumerate(zip(axs.flat, SETS, LANES)):
    inr = g[g.rna_log2FC.abs() <= XL]
    h.scatter(inr.rna_log2FC, inr.net_direction, s=6, color=col, edgecolors="0.3" if col == LG else "none", linewidths=0.2)
    h.axhline(0, color="0.8", lw=0.4); h.axvline(0, color="0.8", lw=0.4); h.set_ylim(-1.15, 1.15); h.set_xlim(-XL, XL)
    h.set_xticks([-1, -0.5, 0, 0.5, 1]); h.set_yticks([-1, -0.5, 0, 0.5, 1])
    for r in g[g.rna_log2FC.abs() > XL].itertuples():   # mRNAs beyond the x range: arrow to the edge, gene name only (user 2026-12-26, V05f rules)
        x0 = XL if r.rna_log2FC > 0 else -XL; yt = max(-0.8, min(0.8, r.net_direction + (0.42 if r.net_direction <= 0 else -0.42) * (-1 if abs(r.net_direction) < 0.6 else 1)))
        dx = max(0.35, 0.07 * len(r.gene))
        h.annotate(r.gene, xy=(x0, r.net_direction), xytext=(x0 - dx * np.sign(x0), yt), fontsize=7, color="0.3", ha="center", va="center",
                   arrowprops=dict(arrowstyle="->", lw=0.5, color=col))
    h.text(0.03, 0.97, f"Spearman {rs:+.2f}".replace("-", "−"), transform=h.transAxes, ha="left", va="top", fontsize=7)
    h.set_title(LT[i], loc="left", fontsize=7)
    print(LT[i].replace(chr(10), " "), f"{len(g)} mRNAs, {len(g) - len(inr)} beyond ±{XL}, Spearman {rs:+.3f}, p {p:.2g}")
fig.supxlabel("RNA, log2 − ctl", fontsize=7); fig.supylabel("net direction of the local changes", fontsize=7)   # axis labels once (user 2026-12-26, V05f rules)
finish(fig, "Paper1FigurePanels_187e")'''),
"k": ("Net direction of the local elongation changes against the RNA change, HeLa 1 h (light) and 8 h (dark green) after H₂O₂, preliminary: the 294 of 300 random mRNAs whose fits are complete.", NET + r'''
g = D[(D.src == "net_hela") & (D.kind == "gene")].dropna(subset=["net_direction", "rna_log2FC"]); tf = D[(D.src == "net_hela") & (D.kind == "net_test")]
lines = [("HeLa, H₂O₂, preliminary (294 of 300 mRNAs)", "k")]
for hr, col in HOURS_K:
    r1 = tf[tf.hour == hr].iloc[0]; lines.append((f"{hr} h, {(g.hour == hr).sum()} mRNAs: Spearman {r1.statistic:+.2f} (p {sci(r1.p)})", col))
net_panel([(g[g.hour == hr], col) for hr, col in HOURS_K], "RNA change, log2" + chr(10) + "(H₂O₂ / ctl)", lines, "Paper1FigurePanels_187k")'''),
"f": ("Net direction of the local elongation changes against the RNA change, U251 irradiation.", NET + r'''
g = D[(D.src == "net_irr") & (D.panel == "f")].dropna(subset=["net_direction", "rna_log2FC"]); tf = D[(D.src == "net_irr") & (D.panel == "f_test")].set_index("test")
r1 = tf.loc["U251: Spearman net direction vs RNA log2FC (082)"]
net_panel([(g, U251)], "RNA change, log2" + chr(10) + "(24 h after 5 Gy / ctl)",
          [("U251, 24 h after 5 Gy", "k"), (f"{len(g)} mRNAs", "k"), (f"Spearman {r1.statistic:+.2f} (p {sci(r1.p)})", U251)], "Paper1FigurePanels_187f")'''),
"g": ("Figure 6A. MSigDB hallmark gene sets and the NRF2 target set (MSigDB C2, IBRAHIM_NRF2_UP), score per sample, RNA, four lanes HEK293 Nox4 OE | HeLa H₂O₂ 1 h | HeLa H₂O₂ 8 h | U251 5 Gy; rows ordered by the change with Nox4 overexpression; * treated and ctl samples do not overlap. Carries the one key of Figure 6.", r'''
d = D[D.src == "hallmark"]; hl = D[D.src == "hallmark_hela"]
S = d[d.kind == "sample"]
hk = S[S.data == "HEK293 RNA, Nox4"]
eff = hk[hk.group == "perturbed"].groupby("set").score.mean() - hk[hk.group == "control"].groupby("set").score.mean()
sets = eff.sort_values(ascending=False).index.tolist()
nm = lambda s: s.replace("HALLMARK_", "").replace("IBRAHIM_NRF2_UP", "NRF2 targets").replace("_", " ").lower().replace("nrf2", "NRF2").replace("p53", "p53").replace("tnfa", "TNFα").replace("nfkb", "NF-κB").replace("interferon alpha", "interferon α").replace("interferon gamma", "interferon γ").replace("dna", "DNA").replace("uv", "UV").replace("mtorc1", "mTORC1").replace("e2f", "E2F").replace("g2m", "G2/M")
fig, ax = plt.subplots(1, 4, figsize=(17.4 * cm, 9.6 * cm), layout="constrained", sharey=True, sharex=True)   # four lanes (user 2026-12-26, V05f rules); full column as asked 2026-12-16
def lane(i, st):   # ctl and treated scores of one lane, minus the ctl mean; Welch p (user 2026-12-26, V05f rules)
    if i in (0, 3):
        nme = "HEK293 RNA, Nox4" if i == 0 else "U251 RNA, irradiation"
        w = S[(S.data == nme) & (S.set == st)]; mu = w[w.group == "control"].score.mean()
        Tt = d[(d.kind == "test") & (d.data == nme)].set_index("set")
        return w[w.group == "control"].score.values - mu, w[w.group == "perturbed"].score.values - mu
    v = hl[hl.set == st].set_index(["replicate", "hour"]).value; t_ = 1 if i == 1 else 8
    c0 = np.array([v[(r_, 0)] for r_ in (1, 2, 3)]); c1 = np.array([v[(r_, t_)] for r_ in (1, 2, 3)]); mu = c0.mean()
    return c0 - mu, c1 - mu
nsig = {}
for i, (a, (cell, tr, col)) in enumerate(zip(ax, LANES)):
    nsig[LT[i].replace(chr(10), " ")] = []
    for k, st in enumerate(sets):
        c0, c1 = lane(i, st)
        ctl_marks(a, c0, np.full(len(c0), k) - 0.13, ms=2.8)
        a.plot(c1, np.full(len(c1), k) + 0.13, "s", ms=2.8, ls="", **trt_kw(col))
        se = c1.std(ddof=1) / np.sqrt(len(c1))
        a.errorbar(c1.mean(), k + 0.36, xerr=se, fmt="|", ms=4, color="k", lw=0.7, capsize=1.2)
        if sep(c1, c0): star(a, c1, c0, k + 0.13); nsig[LT[i].replace(chr(10), " ")].append(nm(st))
    a.set_title(LT[i], fontsize=7, loc="left"); a.axvline(0, color="0.6", lw=0.5, ls="--")
ax[0].set_yticks(range(len(sets))); ax[0].set_yticklabels([nm(s) for s in sets]); ax[0].invert_yaxis()
fig.supxlabel("gene-set score, log2 − ctl", fontsize=7)   # (user 2026-12-26, V05f rules)
figkey(fig, ["ctl sample", "treated sample", "mean ± SE", "* no overlap with ctl", "p < 0.05", "not significant"], ncol=3)   # the one key of Figure 6 (user 2026-12-26, V05f rules)
print("no overlap with ctl:", nsig)
finish(fig, "Paper1FigurePanels_187g", maxw=17.4)'''),
"h": ("Figure 6B. Responses that differ between the treatments, RNA gene-set scores, change ± SE in four lanes HEK293 Nox4 OE | HeLa H₂O₂ 1 h | HeLa H₂O₂ 8 h | U251 5 Gy; rows ordered by the change with Nox4 overexpression; filled = p < 0.05.", r'''
d = D[D.src == "contrast"]
h = d[d.treatment == "Nox4 overexpression"].set_index("row").change
rows = h.sort_values(ascending=False).index.tolist()
SETS = [("Nox4 overexpression", None), ("H2O2", 1), ("H2O2", 8), ("irradiation", None)]
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 5.2 * cm), layout="constrained", sharey=True, sharex=True)   # four lanes, circles (user 2026-12-26, V05f rules)
for i, (ax, (tr, hr), (cell, t_, col)) in enumerate(zip(axs, SETS, LANES)):
    w = d[(d.treatment == tr) & ((d.hour == hr) if hr else d.hour.isna())].set_index("row").reindex(rows)
    for k, r in enumerate(w.itertuples()):
        ax.errorbar(r.change, k, xerr=r.se, fmt="o", ms=3, lw=0.7, capsize=1.2, **sum_kw(col, r.p < 0.05))
    ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_title(LT[i], loc="left", fontsize=7)
    print(LT[i].replace(chr(10), " "), "p < 0.05:", [r_ for r_, p_ in zip(rows, w.p) if p_ < 0.05])
axs[0].set_yticks(range(len(rows))); axs[0].set_yticklabels(rows); axs[0].invert_yaxis()
fig.supxlabel("gene-set score, log2 − ctl (mean ± SE)", fontsize=7)   # no key: Figure 6 has its key in 6A (user 2026-12-26, V05f rules)
finish(fig, "Paper1FigurePanels_187h")'''),
"i": ("Supplement: collision sensors and ribosome quality-control genes, RNA, four lanes HEK293 Nox4 OE | HeLa H₂O₂ 1 h | HeLa H₂O₂ 8 h | U251 5 Gy; genes ordered by the change with Nox4 overexpression within each group; * treated and ctl samples do not overlap.", r'''
d = D[D.src == "sensors"]; S = d[d.kind == "sensor_sample"]
HG = D[D.src == "sensors_hela"]
hk = S[(S.data == "HEK293 RNA") & (S.group == "perturbed")].groupby("gene").value.mean()
SENS = sorted(["EDF1", "GCN1", "MAP3K20", "RACK1"], key=lambda g: -hk[g]); RQC = sorted(["ZNF598", "ASCC3", "NEMF", "LTN1", "PELO", "HBS1L"], key=lambda g: -hk[g])
GENES = SENS + ["mean of sensors"] + RQC
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 7.8 * cm), layout="constrained", sharey=True, sharex=True)   # four lanes (user 2026-12-26, V05f rules)
def lane(i, g):   # ctl and treated samples, minus the ctl mean (user 2026-12-26, V05f rules)
    if i in (0, 3):
        w = S[(S.data == ("HEK293 RNA" if i == 0 else "U251 RNA")) & (S.gene == g)]
        if not len(w): return None
        return w[w.group == "control"].value.values, w[w.group == "perturbed"].value.values
    w = HG[HG.gene == g] if g != "mean of sensors" else HG[HG.gene.isin(SENS)].groupby(["replicate", "hour"], as_index=False).value.mean()
    if not len(w): return None
    t = w.set_index(["replicate", "hour"]).value; h_ = 1 if i == 1 else 8
    c0 = np.array([t[(r_, 0)] for r_ in (1.0, 2.0, 3.0)]); c1 = np.array([t[(r_, h_)] for r_ in (1.0, 2.0, 3.0)])
    return c0 - c0.mean(), c1 - c0.mean()
nsig = {}
for i, (ax, (cell, tr, col)) in enumerate(zip(axs, LANES)):
    nsig[LT[i].replace(chr(10), " ")] = []
    for k, g in enumerate(GENES):
        r = lane(i, g)
        if r is None: continue
        c0, c1 = r
        ctl_marks(ax, c0, np.full(len(c0), k) - 0.15, ms=2.6)
        ax.plot(c1, np.full(len(c1), k) + 0.15, "s", ms=2.6, ls="", **trt_kw(col))
        se = c1.std(ddof=1) / np.sqrt(len(c1))
        ax.errorbar(c1.mean(), k + 0.38, xerr=se, fmt="|", ms=4, color="k", lw=0.7, capsize=1.2)
        if sep(c1, c0): star(ax, c1, c0, k + 0.15); nsig[LT[i].replace(chr(10), " ")].append(g)
    ax.set_title(LT[i], loc="left", fontsize=7); ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.axhline(len(SENS) + 0.5, color="0.85", lw=0.5)
axs[0].set_yticks(range(len(GENES))); axs[0].set_yticklabels(GENES); axs[0].invert_yaxis()
fig.supxlabel("RNA, log2 − ctl", fontsize=7)   # (user 2026-12-26, V05f rules)
figkey(fig, ["ctl sample", "treated sample", "mean ± SE", "* no overlap with ctl"], ncol=2)   # the one key of this supplementary figure (user 2026-12-26, V05f rules)
print("no overlap with ctl:", nsig)
finish(fig, "Paper1FigurePanels_187i")'''),
"j": ("Change of the fitted elongation rate at the six serine codons, A site and P site, U251 24 h after 5 Gy against before (replaces the panel cropped from the V02 figure 152).", r'''
from matplotlib.patches import Patch
v = D[D.src == "serine_codons"]
order = ["AGC", "AGU", "UCA", "UCC", "UCG", "UCU"]
fig, a = plt.subplots(figsize=(6.6 * cm, 5.0 * cm), layout="constrained")
for k, (site, mk, col) in enumerate((("A", "o", U251), ("P", "s", "0.35"))):
    w = v[v.site == site].set_index("codon").reindex(order)
    a.errorbar(np.arange(6) + (k - 0.5) * 0.24, w.mean_change, yerr=w.se.astype(float), fmt=mk, ms=3, lw=0.7, capsize=1.2, color=col, label=f"{site} site")
a.axvspan(-0.5, 1.5, color="0.9", lw=0); a.axhline(0, color="0.5", lw=0.5, ls="--")
a.set_xticks(range(6)); a.set_xticklabels(order, rotation=90); a.set_xlim(-0.5, 5.5)
a.set_ylabel("change of log2 elongation" + chr(10) + "rate (\u03bb), 24 h \u2212 ctl (\u00b1 SE)")
hd, lb = a.get_legend_handles_labels(); hd.append(Patch(color="0.9")); lb.append("AGY, tRNA-Ser(GCU)")
a.legend(hd, lb, loc="lower left", bbox_to_anchor=(-0.03, 1.0), ncol=2, fontsize=7, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)
finish(fig, "Paper1FigurePanels_187j")'''),
}

for k, (title, code) in FIGS.items():
    if len(sys.argv) > 1 and k not in sys.argv[1]: continue
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(f"# Paper1FigurePanels_187{k}\n{title} Plots from `Paper1FigurePanels_187.csv` (analysis 187)."),
                nbf.v4.new_code_cell(HEAD + code)]
    fn = f"Paper1FigurePanels_187{k}.ipynb"; nbf.write(nb, fn)
    r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", fn], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = nbf.read(fn, as_version=4).cells[1].get("outputs", [])
    txt = " ".join(o.get("text", "") for o in out if o.get("output_type") == "stream").strip()
    err = [o for o in out if o.get("output_type") == "error"]
    print(fn, "OK" if r.returncode == 0 and not err else "FAILED", txt, (err[0]["evalue"] if err else r.stderr[-800:] if r.returncode else ""))
