"""188 — Supplementary figures of manuscript V05 (user 2026-12-15: "build the supplement").
Rules as for 187: left to right HEK293 Nox4 overexpression, HeLa H₂O₂, U251 irradiation (a data set that cannot show a result is skipped and the
legend says why); label axes grouped by logic, then ordered by the change with Nox4 overexpression; no protein data; Aptos, ≤ 10 cm.
Collects the rows needed from 138, 147, 150, 151, 159, 168, 169, 175 into Paper1SupplementPanels_188.csv. New computation: the acidosis gene
signature (Chen et al. 2008, Table S6; as in 113) is now tested in all three data sets, HeLa included; per set the median log2 change minus the
median of all other genes, 95 % bootstrap interval over genes (2,000 resamples), Mann-Whitney p. RNA change since 2026-12-22 (user, comment in
V05c: "This has to be changed and be consistent throughout all analyses"): DESeq2 log2 fold change in all three data sets, as Figures 2C, 2D
and 4C: HEK293 KS2059 paired DESeq2 (DE_TvsE_paired.csv), HeLa DESeq2 ~ time of 200 at 1 and 8 h (no 4 h), U251 DESeq2 of 062 over all genes
(U251_T24vsT0). Until 2026-12-21 HeLa was log2 CPM (1, 4, 8 h) and U251 came from 058 (5,767 pre-selected mRNAs only).
Run: python TablesAndScripts/Paper1SupplementPanels_188.py (in Nox4tRNAAnalyses). Writes and executes Paper1SupplementPanels_188a ... _188h.ipynb.
Panels: a HEK293 library properties (168); b footprint density around strong peaks (147); c density downstream of peaks (159); d decoding
features as a set against relabelled libraries (169); e Asp + Glu and Lys + Arg in windows along the ribosome (150, 151); f acidosis signature
(new); g codon change against tRNA gene supply within an amino acid (138); h housekeeping profile similarity between HEK293 libraries (175);
i, j redox proteome of HEK-tet-Nox4 cells (Löwe et al. 2019): protein groups of the translation machinery (109b, without the amount correction)
and tRNA enzymes (171).
"""
import os, subprocess, sys
import numpy as np, pandas as pd
import nbformat as nbf
from scipy.stats import mannwhitneyu

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
RS = "Ribomodel/RiboSeq"
T = "TablesAndScripts/"
log = open("Paper1SupplementPanels_188.log", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()

parts = []
def add(df, src):
    df = df.copy(); df.insert(0, "src", src); parts.append(df)

add(pd.read_csv(T + "Nox4OverexpressionBatchCheck_168.csv"), "library")
x = pd.read_csv(T + "CapturePeaksRandom_147.csv", low_memory=False); add(x[(x.set == "Random") & x.kind.isin(["metagene", "queue", "peaksummary"])], "peaks")
x = pd.read_csv(T + "PeakDropoffBoundRandom_159.csv", low_memory=False); add(x[x.kind.isin(["summary", "height_bin"])], "peak_dropoff")
x = pd.read_csv(T + "FeatureTestPowerAndChance_169.csv", low_memory=False); add(x[x.kind.isin(["chance", "chance_assignment"])], "chance")
x = pd.read_csv(T + "Paper1V02Figure3Nox4Random_151.csv", low_memory=False); add(x[x.panel == "e"].assign(cell="HEK293"), "windows")
x = pd.read_csv(T + "Paper1V02Figure2IrradiationRandom_150.csv", low_memory=False); add(x[x.panel == "e"].assign(cell="U251"), "windows")
add(pd.read_csv(T + "TrnaSupplyRandom_138.csv"), "supply")
# HeLa, preliminary (user 2026-12-23: "Figures 5, S3, S4, S6 miss the preliminary HeLa data"): the same measures, 1 h and 8 h against 0 h (code of 135,
# 138, 169 copied there). Since 2026-12-26 from the 294 of 300 random HeLa mRNAs whose fits are complete (HelaInterim294FittedFeatures_199.csv;
# before: the 49 pilot genes)
x = pd.read_csv("HelaInterim294FittedFeatures_199.csv", low_memory=False)
w_ = x[x.kind == "window"].copy(); w_["cell"] = "HeLa"; add(w_[["cell", "hour", "residues", "window", "slope", "lo", "hi", "p"]], "windows")
c_ = x[x.kind == "codon"].copy(); c_["data"] = "HeLa_" + c_.hour.astype(int).astype(str) + "h"; add(c_[["kind", "data", "hour", "codon", "amino_acid", "n", "mean_change", "se", "supply_active", "log2_supply", "change_within_aa", "supply_within_aa"]], "supply")
t_ = x[x.kind == "supply_test"].copy(); t_["kind"] = "test"; t_["data"] = "HeLa_" + t_.hour.astype(int).astype(str) + "h"; t_ = t_.rename(columns={"lo": "ci_lo", "hi": "ci_hi"})
add(t_[["kind", "data", "hour", "test", "statistic", "p", "ci_lo", "ci_hi", "n"]], "supply")
h_ = x[x.kind.isin(["chance", "chance_assignment"])].copy(); h_["cell"] = "HeLa " + h_.hour.astype(int).astype(str) + " h"
add(h_[["kind", "cell", "hour", "measure", "features", "separated_real", "relabelings", "null_mean", "p_joint", "control_libraries", "separated", "real"]], "chance")
x = pd.read_csv("HousekeepingProfileShapeKS2059_175.csv", low_memory=False); add(x[(x.kind == "pair_summary") & (x.set == "housekeeping")], "housekeeping")
x = pd.read_csv(T + "Nox4RedoxTranslationMachinery_109b.csv", low_memory=False); add(x[(x.kind == "set") & x.measure.isin(["N4_C", "N4_D"])], "redox_sets")   # user 2026-12-16: the two contrasts are Nox4 OE - control and Nox4 OE - (Nox4 OE + DPI)
x = pd.read_csv(T + "RedoxTrnaEnzymesPerSample_171.csv", low_memory=False); add(x[x.kind == "protein"].drop(columns=[c for c in x.columns if c[:1] in "CND" and c[1:].isdigit()]), "redox_trna")

# acidosis signature in the three data sets (new)
s6 = pd.read_excel("Literature/Chen2008AcidosisSupplement/pgen.1000293.s014.xls", header=None).iloc[3:]
RENAME = {"HNRPC": "HNRNPC", "HSPA9B": "HSPA9", "HNRPA1": "HNRNPA1", "HNRPK": "HNRNPK", "HNRPD": "HNRNPD", "HNRPU": "HNRNPU", "HNRPM": "HNRNPM",
          "HNRPA2B1": "HNRNPA2B1", "HNRPF": "HNRNPF", "HNRPH1": "HNRNPH1", "C14orf1": "ERG28", "SFRS1": "SRSF1", "SFRS2": "SRSF2", "SFRS3": "SRSF3",
          "SFRS7": "SRSF7", "TXNDC7": "PDIA6", "KIAA0101": "PCLAF", "H2AFZ": "H2AZ1", "HIST1H4C": "H4C3"}   # as in 113
def syms(col):
    v = s6[col].dropna().astype(str).str.split(" /// ").explode().str.strip()
    return sorted({RENAME.get(x_, x_).upper() for x_ in v if x_ and x_ != "---"})
SETS = {"acidosis induced": syms(1), "acidosis repressed": syms(3)}
both = set(SETS["acidosis induced"]) & set(SETS["acidosis repressed"]); SETS = {k: [g for g in v if g not in both] for k, v in SETS.items()}
ksr = pd.read_csv(f"{RS}/KS2059RNASeq/results/DE_TvsE_paired.csv").dropna(subset=["SYMBOL"]); ksr["g"] = ksr.SYMBOL.str.upper()
rn = pd.read_csv(T + "Gse141013ExpressionChangeAllGenes_062.csv", low_memory=False); rn = rn[(rn.contrast == "U251_T24vsT0") & (rn.layer == "rna")]   # all genes (062), 2026-12-22
rn["g"] = rn.gene.astype(str).str.upper()
hd = pd.read_csv("DecodingAndEnzymesThreeTreatmentsHelaDeseq2_200.csv"); hd = hd[hd.design == "~time"].dropna(subset=["gene"])   # HeLa DESeq2 of 200, unpaired
hd["g"] = hd.gene.astype(str).str.upper()
DATA = {("HEK293", np.nan): ksr.drop_duplicates("g").set_index("g").log2FoldChange, ("U251", np.nan): rn.drop_duplicates("g").set_index("g").log2FC}
for t_ in (1, 8):                                                                         # 4 h out of the paper (2026-12-16)
    DATA[("HeLa", t_)] = hd[hd.hour == t_].drop_duplicates("g").set_index("g").log2FoldChange
rng = np.random.default_rng(188); rows = []
for (dn, hr), v in DATA.items():
    v = v.dropna()
    for k, gs in SETS.items():
        inn = v[v.index.isin(gs)].values; out = v[~v.index.isin(gs)].values
        est = np.median(inn) - np.median(out)
        bs = [np.median(rng.choice(inn, len(inn))) - np.median(rng.choice(out, len(out))) for _ in range(2000)]
        rows.append(dict(kind="acidosis", data=dn, hour=hr, set=k, n=len(inn), n_signature=len(gs), difference=est, ci_lo=np.percentile(bs, 2.5),
                         ci_hi=np.percentile(bs, 97.5), p=mannwhitneyu(inn, out).pvalue))
Ac = pd.DataFrame(rows); add(Ac, "acidosis")
say("acidosis signature, median log2 change of the set minus all other genes (95 % bootstrap CI), Mann-Whitney p")
say(Ac.round(4).to_string(index=False))
D = pd.concat(parts, ignore_index=True); D.to_csv("Paper1SupplementPanels_188.csv", index=False)
say("table", D.shape, D.src.value_counts().to_dict())

HEAD = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "lines.linewidth": 0.7, "mathtext.fontset": "custom", "mathtext.rm": "Aptos", "mathtext.default": "regular",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
cm = 1 / 2.54
D = pd.read_csv("Paper1SupplementPanels_188.csv", low_memory=False)
HEK, U251 = "#2166ac", "#b2182b"; C_CTRL, C_DPI = "#2166ac", "#6baed6"   # user 2026-12-19 [417]: one colour, two shades for the two redox contrasts; filled = significant
HOURS = ((1, "#a1d99b"), (8, "#006d2c"))   # user 2026-12-16: 4 h is not shown in the figures
H1, H8 = "#a1d99b", "#006d2c"
from matplotlib.patches import Patch
# four lanes, one per cell line and treatment, two-line titles (user 2026-12-26, V05f rules)
LANES = (("HEK293", None, HEK, "HEK293" + chr(10) + "Nox4 OE"), ("HeLa", 1, H1, "HeLa" + chr(10) + "H₂O₂ 1 h"),
         ("HeLa", 8, H8, "HeLa" + chr(10) + "H₂O₂ 8 h"), ("U251", None, U251, "U251" + chr(10) + "5 Gy"))
def mkf(col, filled):
    """filled = p < 0.05, open = not significant; light green keeps a dark edge (user 2026-12-26, V05f rules)"""
    return dict(mfc=col if filled else "white", mec="0.2" if col == H1 else col, mew=0.7)
def key(fig, handles, ncol=None):
    """the one key of the figure, on top, outside the axes (user 2026-12-26, V05f rules)"""
    fig.legend(handles=handles, handler_map=STAR_MAP, loc="outside upper center", ncol=ncol or len(handles), fontsize=7, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.1)
SIG = [Line2D([], [], marker="o", ls="", ms=3, color="0.35", label="p < 0.05"), Line2D([], [], marker="o", ls="", ms=3, mfc="white", mec="0.35", label="not significant")]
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
    rr = fig.canvas.get_renderer()   # overlap check of lane titles and tick labels (user 2026-12-26, V05f rules)
    tb = [a.title.get_window_extent(rr) for a in fig.axes if a.get_title()]
    if any(tb[i].overlaps(tb[j]) for i in range(len(tb)) for j in range(i + 1, len(tb))): print(f"{name}: WARNING lane titles overlap")
    for a in fig.axes:
        for lab in (a.get_xticklabels(), a.get_yticklabels()):
            bbs = [t.get_window_extent(rr) for t in lab if t.get_text().strip() and t.get_visible()]
            if any(bbs[i].overlaps(bbs[j]) for i in range(len(bbs)) for j in range(i + 1, len(bbs))): print(f"{name}: WARNING overlapping tick labels")
    fig.savefig(name + ".png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    bb = fig.get_tightbbox(fig.canvas.get_renderer()); print(f"{name}: {bb.width * 2.54:.1f} x {bb.height * 2.54:.1f} cm")


def sci(p):
    if p >= 0.01: return f"{p:.2f}"
    m, e = f"{p:.0e}".split("e"); return f"{m} × 10$^{{{int(e)}}}$"


def grouped(groups, nox):
    """Logically connected labels stay together; groups and labels within a group ordered by the Nox4 change (largest first)."""
    gs = sorted(groups, key=lambda g: -max(nox[x] for x in g[0])); out, seps = [], []
    for labels, srt in gs:
        out += sorted(labels, key=lambda x: -nox[x]) if srt else list(labels); seps.append(len(out) - 0.5)
    return out, seps[:-1]
'''

FIGS = {
"a": ("HEK293 Ribo-seq libraries: read and footprint properties per library, Nox4 OE against ctl (only HEK293 has this check).", r'''
# V05f rules (user 2026-12-26): ctl open grey circles, Nox4 OE filled squares, black bar mean ± SE per group, * no overlap with ctl (as before), one key on top, no p values in the plot
d = D[D.src == "library"]; L = d[d.kind == "library"]; Tt = d[d.kind == "property_test"].set_index("property")
LAB = {"reads < 18 nt after adapter removal (share)": "reads < 18 nt", "non-tRNA contaminant (share of trimmed reads, approx.)": "rRNA, snoRNA, snRNA reads",
       "aligned to coding transcripts (share of non-contaminant reads)": "reads on coding transcripts", "multi-mappers (share of aligned)": "multi-mapping reads",
       "P sites in frame 0, all lengths (%)": "P sites in frame", "CDS reads 20-22 nt (share)": "footprints 20–22 nt", "CDS reads 28-31 nt (share)": "footprints 28–31 nt",
       "CDS reads 32-35 nt (share)": "footprints 32–35 nt", "FINDING tRNA reads per million trimmed reads": "tRNA reads",
       "FINDING tRNA 5' halves (30-36 nt) per million trimmed reads": "5′-tiRNAs"}   # 5′-tiRNAs as in the manuscript (user 2026-12-26, V05f rules)
P = list(LAB); nox = Tt.log2_difference
props, SEPS = grouped([(P[:4], True), (P[4:8], True), (P[8:], True)], nox)
fig, ax = plt.subplots(figsize=(8 * cm, 6.0 * cm), layout="constrained")
def mbar(v, y):
    ax.errorbar(np.mean(v), y, xerr=np.std(v, ddof=1) / np.sqrt(len(v)), fmt="|", ms=6, mew=1.0, color="k", lw=0.7, capsize=1.2, zorder=3)
for k, p in enumerate(props):
    w = L[L.property == p]; c = np.log2(w[w.library.str.startswith("control")].value.values); n = np.log2(w[w.library.str.startswith("Nox4")].value.values); mu = c.mean()
    ax.plot(c - mu, np.full(len(c), k) - 0.17, "o", ms=3, mfc="white", mec="0.35", mew=0.6)
    ax.plot(n - mu, np.full(len(n), k) + 0.17, "s", ms=3, color=HEK)
    mbar(c - mu, k - 0.17); mbar(n - mu, k + 0.17)
    if str(Tt.loc[p].separated) == "True": star_beside(ax, n - mu, c - mu, k + 0.17)   # * in the star column right of the plot, on the Nox4 OE row; * = no overlap with ctl, as before (user correction 2026-12-26: no switch to Welch p)
for y_ in SEPS: ax.axhline(y_, color="0.85", lw=0.5)
ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_yticks(range(len(props))); ax.set_yticklabels([LAB[p] for p in props]); ax.invert_yaxis()
ax.set_xlabel("value per library, log2 − ctl")
key(fig, [Line2D([], [], marker="o", ls="", ms=3, mfc="white", mec="0.35", label="ctl library"), Line2D([], [], marker="s", ls="", ms=3, color=HEK, label="Nox4 OE library"),
          Line2D([], [], marker="|", ls="", ms=6, mew=1.0, color="k", label="mean ± SE"), StarKey("no overlap with ctl")])   # the same plain 11-pt * as in the plot (user 2026-12-26)
finish(fig, "Paper1SupplementPanels_188a")'''),
"b": ("Footprint density around strong peaks, HEK293 | U251, 300 random mRNAs each (HeLa peaks not called).", r'''
# V05f rules (user 2026-12-26): lane titles only, no counts or p values in the plot, shared x label, the one key of the figure on top (covers 188c too)
d = D[D.src == "peaks"]
fig, axs = plt.subplots(1, 2, figsize=(9 * cm, 4.4 * cm), layout="constrained", sharey=True, sharex=True)
for ax, (cell, col) in zip(axs, (("HEK293", HEK), ("U251", U251))):
    m = d[(d.kind == "metagene") & (d.cell == cell)].sort_values("offset")
    m = m[m.offset != 0]
    ax.fill_between(m.offset, m.mean_height - m.se, m.mean_height + m.se, color=col, alpha=0.25, lw=0)
    ax.plot(m.offset, m.mean_height, color=col, lw=0.7)
    ax.axvspan(-11, -8, color="0.9", lw=0, zorder=0)
    ax.set_title(cell, fontsize=7)
fig.supxlabel("codons from the peak", fontsize=7)
axs[0].set_ylabel("footprints per codon," + chr(10) + "× profile mean (± SE)")
key(fig, [Line2D([], [], color=HEK, lw=1.2, label="HEK293"), Line2D([], [], color=U251, lw=1.2, label="U251"), Patch(color="0.9", label="queue window")])
finish(fig, "Paper1SupplementPanels_188b")'''),
"c": ("Footprint density downstream against upstream of strong peaks, minus the same ratio at control positions, HEK293 | U251.", r'''
# V05f rules (user 2026-12-26): no counts, loss percentages or p values in the plot; no legend (the key of the figure is on 188b)
d = D[D.src == "peak_dropoff"]; s = d[d.kind == "summary"].set_index("cell"); hb = d[d.kind == "height_bin"]
fig, ax = plt.subplots(1, 2, figsize=(9 * cm, 4.4 * cm), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.6]))
COL = {"HEK293": HEK, "U251": U251}
for k, c in enumerate(COL):
    r = s.loc[c]
    ax[0].errorbar(k, r.excess, yerr=[[r.excess - r.excess_lo], [r.excess_hi - r.excess]], fmt="o", ms=4, color=COL[c], capsize=2, lw=0.8)
ax[0].axhline(0, color="0.6", lw=0.5, ls="--"); ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(list(COL)); ax[0].set_xlim(-0.7, 1.7)
ax[0].set_ylabel("log2 downstream / upstream," + chr(10) + "peaks − control positions (95 % CI)")
for k, c in enumerate(COL):
    w = hb[hb.cell == c].sort_values("bin")
    ax[1].errorbar(w.height_median * (1 + 0.04 * (k - 0.5)), w.excess, yerr=w.excess_se, fmt="o", ms=3, color=COL[c], capsize=1.5, lw=0.7)
ax[1].axhline(0, color="0.6", lw=0.5, ls="--"); ax[1].set_xscale("log")
ax[1].set_xlabel("peak height (× profile mean)," + chr(10) + "median of each quarter"); ax[1].set_ylabel("same difference (± SE)")
finish(fig, "Paper1SupplementPanels_188c")'''),
"d": ("Decoding features as a set: number of the 21 features whose groups do not overlap, real grouping against all relabellings of the libraries, four lanes HEK293 Nox4 OE | HeLa H₂O₂ 1 h | HeLa H₂O₂ 8 h | U251 5 Gy.", r'''
# V05f rules (user 2026-12-26): four lanes with two-line titles, no p values or relabelling counts in the plot, shared x label, one key on top,
# real grouping filled if p < 0.05 (joint relabelling p), open if not; at most 10 cm wide (was 17.4 cm)
d = D[D.src == "chance"]; Ch = d[d.kind == "chance"]; As = d[d.kind == "chance_assignment"]
ML = [("fit", "fitted rates"), ("counts", "footprint density"), ("counts5", "footprint density," + chr(10) + "5 codons")]
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 4.0 * cm), layout="constrained", sharey=True, sharex=True)
for ax, (cell, col, title) in zip(axs, (("HEK293", HEK, LANES[0][3]), ("HeLa 1 h", H1, LANES[1][3]), ("HeLa 8 h", H8, LANES[2][3]), ("U251", U251, LANES[3][3]))):
    for k, (m, lab) in enumerate(ML):
        w = As[(As.cell == cell) & (As.measure == m)]; nul = w[w.real.astype(str) != "True"].separated.values
        ax.plot(nul, k + np.linspace(-0.15, 0.15, len(nul)), "o", ms=2.2, color="0.6", mew=0)
        c = Ch[(Ch.cell == cell) & (Ch.measure == m)].iloc[0]
        ax.plot(c.separated_real, k, "D", ms=4, **mkf(col, c.p_joint < 0.05))
    ax.set_title(title, fontsize=7)
from matplotlib.ticker import MaxNLocator; axs[0].xaxis.set_major_locator(MaxNLocator(3, integer=True))   # fewer ticks, lanes are narrow (user 2026-12-26, V05f rules)
fig.supxlabel("decoding features with separated groups", fontsize=7)
axs[0].set_yticks(range(len(ML))); axs[0].set_yticklabels([l for _, l in ML]); axs[0].invert_yaxis()
key(fig, [Line2D([], [], marker="o", ls="", ms=2.2, color="0.6", mew=0, label="relabelled libraries"),
          Line2D([], [], marker="D", ls="", ms=4, mfc="white", mec="0.2", mew=0.7, label="real grouping (open: not significant)")])
finish(fig, "Paper1SupplementPanels_188d")'''),
"e": ("Change of the fitted elongation rate per Asp + Glu and per Lys + Arg in windows along the ribosome, four lanes HEK293 Nox4 OE | HeLa H₂O₂ 1 h | HeLa H₂O₂ 8 h | U251 5 Gy.", r'''
# V05f rules (user 2026-12-26): transposed (windows as rows) so that four lanes fit into 10 cm (was 17.4 cm); filled = bootstrap p < 0.05,
# open = not significant; circles Asp + Glu, triangles Lys + Arg; shared x label; the one key of Figure S4 on top
d = D[D.src == "windows"]
WIN = ["tunnel far (i−30..i−11)", "tunnel near (i−10..i−1)", "P site (i)", "A site (i+1)", "downstream (i+2..i+6)"]
WL = ["chain, i−30 to i−11", "chain, i−10 to i−1", "P site, i", "A site, i+1", "after, i+2 to i+6"]
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 4.8 * cm), layout="constrained", sharey=True, sharex=True)
for ax, (cell, hr, col, title) in zip(axs, LANES):
    ax.axvline(0, color="0.6", lw=0.5, ls="--")
    for k, (res, mk) in enumerate((("DE", "o"), ("KR", "^"))):
        w = d[(d.cell == cell) & (d.residues == res) & ((d.hour == hr) if hr else d.hour.isna())].set_index("window").loc[WIN]
        for yy, (s_, lo, hi, p) in zip(np.arange(5) + (k - 0.5) * 0.32, zip(w.slope, w.lo, w.hi, w.p)):
            ax.errorbar(s_, yy, xerr=[[s_ - lo], [hi - s_]], fmt=mk, ms=3, color=col, ecolor=col, capsize=1.0, lw=0.6, **mkf(col, p < 0.05))
    ax.set_title(title, fontsize=7)
axs[0].set_yticks(range(5)); axs[0].set_yticklabels(WL); axs[0].invert_yaxis()
fig.supxlabel("elongation rate (λ), log2 − ctl," + chr(10) + "slope per residue in the window (95 % CI)", fontsize=7)
key(fig, [Line2D([], [], marker="o", ls="", ms=3, color="0.35", label="Asp + Glu"), Line2D([], [], marker="^", ls="", ms=3, color="0.35", label="Lys + Arg")] + SIG
    + [StarKey("no overlap with ctl")], ncol=3)   # the one key of Figure S4 also explains the * of S4B (200e) (user 2026-12-26)
finish(fig, "Paper1SupplementPanels_188e")'''),
"f": ("Acidosis gene signature (Chen et al. 2008): median RNA change of the acidosis-induced and acidosis-repressed genes minus that of all other genes, DESeq2 log2 fold change, four lanes HEK293 Nox4 OE | HeLa H₂O₂ 1 h | HeLa H₂O₂ 8 h | U251 5 Gy.", r'''
# V05f rules (user 2026-12-26): four lanes with two-line titles, no p values in the plot (filled = Mann-Whitney p < 0.05), shared x label, the one key of Figure S5 on top
d = D[D.src == "acidosis"]
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 4.2 * cm), layout="constrained", sharey=True, sharex=True)
for ax, (dn, hr, col, title) in zip(axs, LANES):
    ax.axvline(0, color="0.6", lw=0.5, ls="--")
    for k, st in enumerate(("acidosis induced", "acidosis repressed")):
        r = d[(d.data == dn) & (d.set == st) & ((d.hour == hr) if hr else d.hour.isna())].iloc[0]
        ax.errorbar(r.difference, k, xerr=[[r.difference - r.ci_lo], [r.ci_hi - r.difference]], fmt="o", ms=3, color=col, ecolor=col, capsize=1.2, lw=0.7, **mkf(col, r.p < 0.05))
    ax.set_title(title, fontsize=7)
axs[0].set_yticks([0, 1]); axs[0].set_yticklabels(["acidosis-induced" + chr(10) + "genes", "acidosis-repressed" + chr(10) + "genes"]); axs[0].set_ylim(1.5, -0.5)
axs[0].set_xticks([-0.15, 0, 0.15])   # fewer ticks, lanes are narrow (user 2026-12-26, V05f rules)
fig.supxlabel("RNA, log2 − ctl: median of the set" + chr(10) + "− median of all other genes (95 % CI)", fontsize=7)
key(fig, SIG)
finish(fig, "Paper1SupplementPanels_188f")'''),
"g": ("Codon change of the fitted elongation rate against the number of active tRNA genes for the codon, both relative to the mean of the amino acid, four lanes HEK293 Nox4 OE | HeLa H₂O₂ 1 h | HeLa H₂O₂ 8 h | U251 5 Gy.", r'''
# V05f rules (user 2026-12-26): lane titles only (codon counts and Spearman statistics go to the legend), shared x label, at most 10 cm (was 17.4 cm), no key
d = D[D.src == "supply"]; C = d[d.kind == "codon"]; Tt = d[d.kind == "test"]
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 4.0 * cm), layout="constrained", sharey=True, sharex=True)
for ax, (dn, col, title) in zip(axs, (("KS2059", HEK, LANES[0][3]), ("HeLa_1h", H1, LANES[1][3]), ("HeLa_8h", H8, LANES[2][3]), ("GSE141013", U251, LANES[3][3]))):
    w = C[C.data == dn].dropna(subset=["change_within_aa", "supply_within_aa"])
    ax.axhline(0, color="0.85", lw=0.4); ax.axvline(0, color="0.85", lw=0.4)
    ax.errorbar(w.supply_within_aa, w.change_within_aa, yerr=w.se, fmt="o", ms=2.2, color=col, ecolor=col, mec="0.2" if col == H1 else col, mew=0.3, lw=0.4, capsize=0)
    r = Tt[(Tt.data == dn) & Tt.test.str.startswith("within amino acid")].iloc[0]
    print(f"{title.replace(chr(10), ' ')}: {int(r.n)} codons, Spearman {r.statistic:+.2f} (95 % CI {r.ci_lo:+.2f} to {r.ci_hi:+.2f}), p {r.p:.2g}")
    ax.set_title(title, fontsize=7)
fig.supxlabel("active tRNA genes (log2), minus the amino-acid mean", fontsize=7)
axs[0].set_ylabel("elongation rate (λ) at the codon," + chr(10) + "log2 − ctl, minus the" + chr(10) + "amino-acid mean (± SE)")
finish(fig, "Paper1SupplementPanels_188g")'''),
"h": ("Profile-shape similarity of 57 housekeeping genes between the six HEK293 libraries: median Pearson r per library pair with 95 % CI, against the counting-noise ceiling (only HEK293).", r'''
# V05f rules (user 2026-12-26): ctl instead of control in the labels, the one key of the figure on top
d = D[D.src == "housekeeping"].copy(); d["pair"] = d.lib1.str.replace("control", "ctl") + " – " + d.lib2.str.replace("control", "ctl")
G = [("control-control", "0.35", "ctl – ctl"), ("between", "0.65", "ctl – Nox4 OE"), ("Nox4-Nox4", HEK, "Nox4 OE – Nox4 OE")]
order = []; seps = []
for g, _, _ in G:
    order += d[d.pair_group == g].sort_values("median_r", ascending=False).pair.tolist(); seps.append(len(order) - 0.5)
w = d.set_index("pair").loc[order]; y = np.arange(len(order))
fig, ax = plt.subplots(figsize=(8 * cm, 6.5 * cm), layout="constrained")
for g, col, lab in G:
    m = (w.pair_group == g).values
    ax.errorbar(w.median_r[m], y[m], xerr=[(w.median_r - w.r_ci_low)[m], (w.r_ci_high - w.median_r)[m]], fmt="o", ms=3, color=col, capsize=1.2, lw=0.7, label=lab)
ax.plot(w.median_ceiling, y, "|", ms=6, mew=1.0, color="k", label="counting-noise ceiling")
for s_ in seps[:-1]: ax.axhline(s_, color="0.85", lw=0.5)
ax.set_yticks(y); ax.set_yticklabels(order); ax.invert_yaxis()
ax.set_xlabel("median Pearson r of the footprint profiles (95 % CI)")
h_, l_ = ax.get_legend_handles_labels(); key(fig, h_, ncol=2)
finish(fig, "Paper1SupplementPanels_188h")'''),
"i": ("Redox proteome of HEK-tet-Nox4 cells (Löwe et al. 2019): reversibly oxidised cysteines captured per protein group of the translation machinery, Nox4 overexpression − control (dark blue) and Nox4 overexpression − (Nox4 overexpression + DPI) (light blue); filled: group differs from all other proteins, Mann-Whitney p < 0.05 (only HEK293).", r'''
d = D[D.src == "redox_sets"]
nm = {"cytosolic ribosomal proteins": "cytosolic ribosomal proteins", "exit tunnel (uL4, uL22, uL23, uL24, eL39)": "exit tunnel (uL4, uL22, uL23, uL24)",
      "eIF5A and polyamine synthesis": "eIF5A and hypusine synthesis", "elongation factors": "elongation factors", "aminoacyl-tRNA synthetases": "aminoacyl-tRNA synthetases",
      "tRNA-modification enzymes": "tRNA-modification enzymes", "exit-site factors (NAC, SRP, Sec61)": "exit-site factors (NAC, SRP, Sec61)",
      "peroxiredoxins and thioredoxins (control)": "peroxiredoxins, thioredoxins"}
n4 = d[d.measure == "N4_C"].set_index("set"); dc = d[d.measure == "N4_D"].set_index("set")
CTRL = "peroxiredoxins and thioredoxins (control)"
sets, SEPS = grouped([([x for x in n4.index if x != CTRL], True), ([CTRL], True)], n4.median_set)
fig, ax = plt.subplots(figsize=(9.5 * cm, 5.8 * cm), layout="constrained")
for j, (w, col, lab) in enumerate(((n4, C_CTRL, "Nox4 overexpression − control"), (dc, C_DPI, "Nox4 overexpression − (Nox4 overexpression + DPI)"))):
    w = w.reindex(sets); y = np.arange(len(sets)) + (j - 0.5) * 0.3; sig = (w.p_vs_rest < 0.05).values
    ax.errorbar(w.median_set, y, xerr=w.se_median, fmt="none", ecolor=col, lw=0.7, capsize=1.2)
    ax.plot(w.median_set[sig], y[sig], "o", ms=3.2, color=col, mew=0.7)
    ax.plot(w.median_set[~sig], y[~sig], "o", ms=3.2, mfc="white", mec=col, mew=0.7)
    ax.plot([], [], "s", ms=4, color=col, label=lab)
for k, st in enumerate(sets):
    ax.text(1.01, k, f"{int(n4.loc[st, 'n'])}  {sci(n4.loc[st, 'p_vs_rest'])}  {sci(dc.loc[st, 'p_vs_rest'])}", transform=ax.get_yaxis_transform(), va="center")
ax.text(1.01, 1.0, "n  p (dark)  p (light)", transform=ax.transAxes, va="bottom")
for y_ in SEPS: ax.axhline(y_, color="0.85", lw=0.5)
ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_yticks(range(len(sets))); ax.set_yticklabels([nm[x] for x in sets]); ax.invert_yaxis()
ax.set_xlabel("reversibly oxidised cysteines captured, log2 change," + chr(10) + "median over proteins ± bootstrap SE; filled: p < 0.05 against all other proteins")
fig.legend(loc="outside upper left", ncol=1, fontsize=7, handletextpad=0.2)
finish(fig, "Paper1SupplementPanels_188i")'''),
"j": ("Redox proteome: tRNA enzymes and the proteins that make and rejoin tRNA halves, Nox4 overexpression − control (dark blue) and Nox4 overexpression − (Nox4 overexpression + DPI) (light blue) in one panel; shown: Welch p < 0.1 in either comparison, and every protein of the tRNA-halves group; filled: Welch p < 0.05 (only HEK293).", r'''
d = D[D.src == "redox_trna"].copy(); d["grp"] = d.sets.astype(str).str.split(";").str[-1].str.strip()
GN = {"multi-synthetase complex": "cytosolic synthetases", "synthetases outside the complex": "cytosolic synthetases", "mitochondrial synthetases": "mitochondrial synthetases",
      "tRNA modification": "tRNA modification", "tRNA processing / export": "tRNA processing, export", "tRNA halves (angiogenin, inhibitor, ligase)": "tRNA halves"}
d["grp"] = d.grp.map(GN)
a = d[d.contrast == "Nox4 overexpression − control"].set_index("gene"); b = d[d.contrast == "Nox4 overexpression − (Nox4 overexpression + DPI)"].set_index("gene")
genes = [g for g in a.index if a.loc[g, "welch_p"] < 0.1 or b.welch_p.get(g, 1) < 0.1 or a.loc[g, "grp"] == "tRNA halves"]
GR = [([g for g in genes if a.loc[g, "grp"] == x], True) for x in dict.fromkeys(GN.values())]
genes, SEPS = grouped([g for g in GR if g[0]], a.log2_difference)
fig, ax = plt.subplots(figsize=(8 * cm, 10 * cm), layout="constrained")
for j, (w, col, lab) in enumerate(((a, C_CTRL, "Nox4 overexpression − control"), (b, C_DPI, "Nox4 overexpression − (Nox4 overexpression + DPI)"))):
    w = w.reindex(genes); y = np.arange(len(genes)) + (j - 0.5) * 0.3
    sig = (w.welch_p.fillna(1) < 0.05).values
    ax.errorbar(w.log2_difference, y, xerr=w.se_difference, fmt="none", ecolor=col, lw=0.7, capsize=1.2)
    ax.plot(w.log2_difference[sig], y[sig], "o", ms=3, color=col, mew=0.7); ax.plot(w.log2_difference[~sig], y[~sig], "o", ms=3, mfc="white", mec=col, mew=0.7)
    ax.plot([], [], "s", ms=4, color=col, label=lab)
for y_ in SEPS: ax.axhline(y_, color="0.85", lw=0.5)
ax.axvline(0, color="0.6", lw=0.5, ls="--")
ax.set_yticks(range(len(genes))); ax.set_yticklabels(genes); ax.invert_yaxis()
ax.set_xlabel("reversibly oxidised cysteines captured," + chr(10) + "log2 difference ± SE; filled: Welch p < 0.05")
fig.legend(loc="outside upper left", ncol=1, fontsize=7, handletextpad=0.2)
finish(fig, "Paper1SupplementPanels_188j")'''),
}

for k, (title, code) in FIGS.items():
    if len(sys.argv) > 1 and k not in sys.argv[1]: continue
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(f"# Paper1SupplementPanels_188{k}\n{title} Plots from `Paper1SupplementPanels_188.csv` (analysis 188)."),
                nbf.v4.new_code_cell(HEAD + code)]
    fn = f"Paper1SupplementPanels_188{k}.ipynb"; nbf.write(nb, fn)
    r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", fn], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = nbf.read(fn, as_version=4).cells[1].get("outputs", [])
    txt = " ".join(o.get("text", "") for o in out if o.get("output_type") == "stream").strip()
    err = [o for o in out if o.get("output_type") == "error"]
    say(fn, "OK" if r.returncode == 0 and not err else "FAILED", txt[-300:], (err[0]["evalue"] if err else r.stderr[-800:] if r.returncode else ""))
