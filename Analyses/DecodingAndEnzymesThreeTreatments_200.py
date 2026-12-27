"""200 — Figure 4 in the new order and Figure S3B, with only the data the user asked for added (2026-12-20).

Comments in Nox4tRNAPaperManuscriptV05a.docx: [319] the serine panel becomes 4A and includes HEK293 and HeLa; [331] the enzyme panel
needs METTL6 (and METTL2A/2B, which the text cites); [319] it becomes 4B and includes HeLa; [344] the codon-group panel becomes 4D and
includes HeLa; [402] the features from the fitted rates (old 4B) leave Figure 4 and the ones not already in the supplement go to
Figure S3B. Each panel keeps the design of its original (187j, 187c, 187b); 4C is 187a and 4D is 187d unchanged until the HeLa fits
(analysis 199) exist. The HeLa fitted values do not exist yet; 4A carries a HeLa column "fits pending".
2026-12-23 (user: "yes. Please change all V05 according to the new measurements"): the serine panel (Figure 3B of V05) gets the HeLa
values, 1 h and 8 h after H2O2, of the 294 of 300 random mRNAs whose fits are complete (2026-12-26; before: the 49 pilot genes), from HelaInterim294Serine_199.csv (same measure as 136), marked preliminary.

Data:
 serine   fitted change of log2 elongation rate (λ) per serine codon at the A and P site, mean over all occurrences in the 300 random
          mRNAs ± SE (CodonTestsRandom_136; KS2059 = HEK293, GSE141013 = U251), as 187j.
 enzyme   HEK293 and U251: DESeq2 log2 fold change ± lfcSE and adjusted p, as 187c (HEK293 DE_TvsE_paired; U251 058, METTL6 from 062). Gene list of 187c (33 tRNA-modification enzymes) plus METTL2A, METTL2B, METTL6.
          HeLa: DESeq2 on the GSE113171 salmon gene counts, ~ time (unpaired), 1 and 8 h against 0 h (user 2026-12-20), cached in
          DecodingAndEnzymesThreeTreatmentsHelaDeseq2_200.csv.
 fit_feature  the 11 decoding features of old 4B that are not in S3A, per library, fitted λ (LibraryFeatureTest_162), as 187b.
Outputs: DecodingAndEnzymesThreeTreatments_200.csv, .log, notebooks/PNGs _200a (4A), _200b (4B), _200e (S3B).
Run: python TablesAndScripts/DecodingAndEnzymesThreeTreatments_200.py [abe] (in Nox4tRNAAnalyses).
"""
import os, subprocess, sys
import numpy as np, pandas as pd
import nbformat as nbf
from scipy.stats import norm, ttest_ind

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); RS = "Ribomodel/RiboSeq"
T = "TablesAndScripts/"
for f_ in ("DecodingAndEnzymesThreeTreatments_200d.png", "DecodingAndEnzymesThreeTreatments_200d.ipynb"):   # 4D stays 187d (user 2026-12-20)
    if os.path.exists(f_): os.remove(f_)
log = open("DecodingAndEnzymesThreeTreatments_200.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


DS = {"KS2059": "HEK293", "GSE141013": "U251"}
rows = []

# serine codons, fitted rates (as 187j)
c = pd.read_csv(T + "CodonTestsRandom_136.csv", low_memory=False)
for r in c[(c.kind == "codon") & (c.amino_acid == "S")].itertuples():
    rows.append(dict(src="serine", data=DS[r.data], site=r.site, codon=r.codon, change=r.mean_change, se=r.se, n=r.n,
                     p=2 * norm.sf(abs(r.mean_change / r.se))))
h_ = pd.read_csv("HelaInterim294Serine_199.csv")   # preliminary HeLa values, 294 of the 300 random mRNAs (analysis 199, 2026-12-26; before: 49 pilot genes, HelaPilotSerine_199.csv)
for r in h_[h_.kind == "codon"].itertuples():
    rows.append(dict(src="serine", data="HeLa", hour=int(r.data.split("_")[1][:-1]), site=r.site, codon=r.codon, change=r.mean_change, se=r.se, n=r.n,
                     p=2 * norm.sf(abs(r.mean_change / r.se))))

# enzyme RNA (as 187c, plus METTL2A, METTL2B, METTL6 and HeLa)
x = pd.read_csv(T + "Paper1V02Figure5CodonRandom_152.csv", low_memory=False)
GENES = list(dict.fromkeys(x[(x.panel == "c") & (x.gene_set == "tRNA-modification enzymes") & (x.data == "GSE141013 RNA")].gene))
GENES += [g for g in ("METTL2A", "METTL2B", "METTL6") if g not in GENES]
t2g = pd.read_csv(f"{RS}/KS2059RNASeq/ref/tx2gene.tsv", sep="\t", header=None, names=["tx", "ensg", "sym"]); t2g["tx"] = t2g.tx.str.split(".").str[0]
# HeLa (user 2026-12-20: "Please go for it"): DESeq2 on the salmon gene counts of GSE113171, so that 4B has one measure in all three data
# sets. Gene counts = salmon NumReads summed per ENSG and rounded; genes with >= 10 counts in total (as 058); design ~ replicate + time
# (fitted too; the figure uses ~ time, see below); contrasts 1, 4 and 8 h against 0 h; pydeseq2 default Benjamini-Hochberg
# over the tested genes. Reported: the unpaired design ~ time (user 2026-12-20: no pairing of the HeLa replicates is known); the design ~ replicate + time is kept alongside. Full result cached in
# DecodingAndEnzymesThreeTreatmentsHelaDeseq2_200.csv.
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
HD = "DecodingAndEnzymesThreeTreatmentsHelaDeseq2_200.csv"
if not os.path.exists(HD):
    cols = {}
    for r_ in (1, 2, 3):
        for t_ in (0, 1, 4, 8):
            q = pd.read_csv(f"{RS}/GSE113171/rna/quant/Total_RNA_H2O2_Rep{r_}_{t_}hr/quant.sf", sep="\t", usecols=["Name", "NumReads"])
            q["tx"] = q.Name.str.split(".").str[0]; q = q.merge(t2g, on="tx", how="inner"); cols[f"R{r_}_T{t_}"] = q.groupby(q.ensg.str.split(".").str[0]).NumReads.sum()
    cnt = pd.DataFrame(cols).fillna(0).round().astype(int); cnt = cnt[cnt.sum(1) >= 10]
    sym = t2g.assign(e=t2g.ensg.str.split(".").str[0]).drop_duplicates("e").set_index("e").sym.str.upper()
    meta = pd.DataFrame({"replicate": [c.split("_")[0] for c in cnt.columns], "time": [c.split("_")[1] for c in cnt.columns]}, index=cnt.columns)
    out = []
    for design in ("~replicate + time", "~time"):
        dds = DeseqDataSet(counts=cnt.T, metadata=meta, design=design, quiet=True); dds.deseq2()
        for hr in (1, 4, 8):
            st = DeseqStats(dds, contrast=["time", f"T{hr}", "T0"], quiet=True); st.summary()
            r = st.results_df.copy(); r["ENSG"] = r.index; r["gene"] = sym.reindex(r.index).values; r["hour"] = hr; r["design"] = design
            out.append(r)
    pd.concat(out).to_csv(HD, index=False)
# RNA, one measure for all three data sets and all RNA panels (user 2026-12-20: "go for DESeq2"): Figure 2C, Figure 2D, Figure 4B.
# HEK293: the paired DESeq2 of the KS2059 pipeline (DE_TvsE_paired, ~ pair + condition: the cultures are paired by date).
# U251: the DESeq2 model of 023/062 (~ group, all genes, BH over all genes). HeLa: the run above, ~ time (no pairing known).
# A gene with a mean normalised count (baseMean) below 10 in a data set is marked "below 10 counts" there (the 10-count rule of 189).
# A missing adjusted p (pydeseq2 independent filtering) counts as not significant.
G2C = ["RNH1", "ANG", "RTCB", "YRDC", "DDIT3"]
G2D = ["ANG", "RNASE4", "RNASEL", "SLFN5", "SLFN11", "SLFN12", "SLFN12L", "SLFN13", "SLFN14"]
ALLG = list(dict.fromkeys(G2C + G2D + GENES))
dek = pd.read_csv(f"{RS}/KS2059RNASeq/results/DE_TvsE_paired.csv").dropna(subset=["SYMBOL"]).drop_duplicates("SYMBOL").set_index("SYMBOL")
deu = pd.read_csv(T + "Gse141013ExpressionChangeAllGenes_062.csv", low_memory=False)
deu = deu[(deu.contrast == "U251_T24vsT0") & (deu.layer == "rna")].drop_duplicates("gene").set_index("gene")
hd = pd.read_csv(HD); hu = hd[hd.design == "~time"]
for g in ALLG:
    panels = ",".join(k for k, L_ in (("2C", G2C), ("2D", G2D), ("4B", GENES)) if g in L_)
    src = [("HEK293", None, dek.loc[g, ["baseMean", "log2FoldChange", "lfcSE", "padj"]].values if g in dek.index else None)]
    src += [("U251", None, deu.loc[g, ["baseMean", "log2FC", "lfcSE", "padj"]].values if g in deu.index else None)]
    for hr in (1, 4, 8):
        w = hu[(hu.gene == g) & (hu.hour == hr)]
        src += [("HeLa", hr, w[["baseMean", "log2FoldChange", "lfcSE", "padj"]].values[0] if len(w) else None)]
    for data, hr, v in src:
        if v is None or v[0] < 10:
            rows.append(dict(src="rna", panels=panels, data=data, hour=hr, gene=g, expressed=False, baseMean=None if v is None else v[0])); continue
        rows.append(dict(src="rna", panels=panels, data=data, hour=hr, gene=g, expressed=True, baseMean=v[0], change=v[1], se=v[2], padj=v[3],
                         measure={"HEK293": "DESeq2 ~ pair + condition", "U251": "DESeq2 ~ group (062)", "HeLa": "DESeq2 ~ time"}[data]))
R_ = pd.DataFrame([r for r in rows if r.get("src") == "rna"])
for g in G2C + ["METTL6"]:
    say(g, "; ".join(f"{r.data}{'' if pd.isna(r.hour) else ' %d h' % r.hour} {r.change:+.3f} ± {r.se:.3f} padj {r.padj:.3g}" if r.expressed else f"{r.data} below 10"
                     for r in R_[R_.gene == g].itertuples() if pd.isna(r.hour) or r.hour != 4))

# the 11 fitted features of old 4B that are not in S3A (as 187b)
FEAT = ["A site D", "A site E", "A site P", "A site G", "A site A", "A site S", "slope Asp + Glu ±5", "slope Pro ±5",
        "guanine: NNG − NNC", "guanine: most − fewest G synonym", "serine: AGY − UCN"]
f = pd.read_csv(T + "LibraryFeatureTest_162.csv", low_memory=False); f = f[(f.measure == "fit") & f.feature.isin(FEAT)]
for r in f.itertuples():
    rows.append(dict(src="fit_feature", kind=r.kind, data=r.cell, library=r.library, group=r.group, feature=r.feature, value=r.value,
                     change=r.difference, perm_p=r.perm_p, welch_p=r.welch_p, separated=r.separated))
# HeLa, preliminary (user 2026-12-23: "Figures 5, S3, S4, S6 miss the preliminary HeLa data"): the same 11 features from the 294 complete
# random genes of the HeLa fits (2026-12-26; before: the 49 pilot genes), per library (0, 1, 8 h) and per time point against 0 h (HelaInterim294FittedFeatures_199.csv)
hf = pd.read_csv("HelaInterim294FittedFeatures_199.csv", low_memory=False)   # 294 of 300 mRNAs since 2026-12-26
hf = hf[(hf.measure == "fit") & hf.feature.isin(FEAT) & hf.kind.isin(["library", "test"])]   # filter was inside the comment above (fixed 2026-12-26, V05f rules)
for r in hf.itertuples():
    rows.append(dict(src="fit_feature", kind=r.kind, data="HeLa", hour=r.hour, library=r.library, group=r.group, feature=r.feature, value=r.value,
                     change=r.difference, perm_p=r.perm_p, welch_p=r.welch_p, separated=r.separated))

D = pd.DataFrame(rows); D.to_csv("DecodingAndEnzymesThreeTreatments_200.csv", index=False)
say("table", D.shape, D.src.value_counts().to_dict(), "genes", len(GENES))
say("below 10 counts:", D[(D.src == "rna") & (D.expressed == False)][["data", "hour", "gene"]].values.tolist())

HEAD = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "lines.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
cm = 1 / 2.54
D = pd.read_csv("DecodingAndEnzymesThreeTreatments_200.csv", low_memory=False)
HEK, U251 = "#2166ac", "#b2182b"; HOURS = ((1, "#a1d99b"), (8, "#006d2c"))
# four lanes, one per cell line and treatment (user 2026-12-26, V05f rules)
LANES = (("HEK293", None, HEK, "HEK293" + chr(10) + "Nox4 OE"), ("HeLa", 1, "#a1d99b", "HeLa" + chr(10) + "H\u2082O\u2082 1 h"),
         ("HeLa", 8, "#006d2c", "HeLa" + chr(10) + "H\u2082O\u2082 8 h"), ("U251", None, U251, "U251" + chr(10) + "5 Gy"))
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


def lane(S, data, hr):
    """rows of one lane: HEK293 / U251 without hour, HeLa at hour hr (user 2026-12-26, V05f rules)"""
    return S[(S.data == data) & ((S.hour == hr) if hr else S.hour.isna())]


def mark(ax, x, y, col, sig, xerr=None, yerr=None, ms=3.0):
    """summary mark: circle in the lane colour, filled = p < 0.05, open = not; light green gets a dark edge (user 2026-12-26, V05f rules)"""
    light = col == "#a1d99b"; ec = "0.3" if light else col
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=ec, lw=0.7, capsize=1)
    ax.plot(x, y, "o", ms=ms, mfc=col if sig else "white", mec="0.2" if light else col, mew=0.7)


def rows_panel(G, GL, name, h_cm):
    """One row per gene, four lanes HEK293 Nox4 OE | HeLa 1 h | HeLa 8 h | U251 5 Gy; filled = DESeq2 adjusted p < 0.05, open = not;
    "\u2013" = below 10 counts in that data set (user 2026-12-26, V05f rules)"""
    S = D[D.src == "rna"]
    hk = S[(S.data == "HEK293") & S.expressed.astype(bool)].set_index("gene").change
    G = sorted(G, key=lambda g: -hk.get(g, -99))
    fig, axs = plt.subplots(1, 4, figsize=(10 * cm, h_cm * cm), layout="constrained", sharey=True, sharex=True)
    for ax, (data, hr, col, title) in zip(axs, LANES):
        for k, g in enumerate(G):
            w = lane(S, data, hr); w = w[w.gene == g]
            if not len(w) or not bool(w.expressed.iloc[0]):
                ax.text(0.5, k, "\u2013", ha="center", va="center", fontsize=7, color="0.45", transform=ax.get_yaxis_transform()); continue
            r = w.iloc[0]; sig = bool(r.padj < 0.05) if pd.notna(r.padj) else False
            mark(ax, r.change, k, col, sig, xerr=r.se)
        ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_title(title, loc="left", fontsize=7)
    axs[0].set_yticks(range(len(G))); axs[0].set_yticklabels([GL[g] for g in G]); axs[0].invert_yaxis(); axs[0].tick_params(axis="y", length=0)
    fig.supxlabel("RNA, log2 \u2212 ctl", fontsize=7)
    finish(fig, name)


def finish(fig, name, maxw=10.0):
    for _ in range(12):
        fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
        if bb.width * 2.54 <= maxw: break
        fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - (maxw - 0.2)) / 2.54, fig.get_size_inches()[1])
    place_stars(fig); place_stars(fig); star_report(fig, name)   # * clear of points, bars and text (user 2026-12-26)
    fig.canvas.draw()
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
    assert not small, small
    fig.savefig(name + ".png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    bb = fig.get_tightbbox(fig.canvas.get_renderer()); print(f"{name}: {bb.width * 2.54:.1f} x {bb.height * 2.54:.1f} cm")
'''

FIGS = {
"a": ("Figure 3B. Change of the fitted elongation rate at the six serine codons, A site (top row) and P site (bottom row), four lanes: HEK293 Nox4 OE and U251 5 Gy from the 300 random mRNAs, HeLa 1 h and 8 h after H2O2 from the HeLa fits (analysis 199); filled = p < 0.05 (normal test of the mean change over all occurrences).", r"""
# four lanes, one per cell line and treatment; A and P site as two rows labelled directly; no key (user 2026-12-26, V05f rules)
v = D[D.src == "serine"]
order = ["AGC", "AGU", "UCA", "UCC", "UCG", "UCU"]
fig, axs = plt.subplots(2, 4, figsize=(9.6 * cm, 6.0 * cm), layout="constrained", sharey=True, sharex=True)
for j, (data, hr, col, title) in enumerate(LANES):
    for i, site in enumerate("AP"):
        a = axs[i, j]
        a.axvspan(-0.5, 1.5, color="0.9", lw=0); a.axhline(0, color="0.5", lw=0.5, ls="--")
        w = lane(v[v.site == site], data, hr).set_index("codon").reindex(order)
        for x_, r in enumerate(w.itertuples()):
            mark(a, x_, r.change, col, bool(r.p < 0.05), yerr=r.se, ms=2.8)
        a.set_xlim(-0.5, 5.5)
    axs[0, j].set_title(title, fontsize=7, loc="center")
    axs[1, j].set_xticks(range(6)); axs[1, j].set_xticklabels(order, rotation=90)
axs[0, 0].set_ylabel("A site"); axs[1, 0].set_ylabel("P site")
fig.supylabel("elongation rate (\u03bb), log2 \u2212 ctl", fontsize=7)
finish(fig, "DecodingAndEnzymesThreeTreatments_200a")"""),

"b": ("Figure 3C. RNA change of tRNA-modification enzymes (as 187c, plus METTL2A, METTL2B, METTL6), four lanes stacked: HEK293 Nox4 OE, HeLa H2O2 1 h, 8 h, U251 5 Gy; DESeq2; filled = adjusted p < 0.05; genes ordered by the change with Nox4 overexpression.", r"""
# four lanes stacked, one per cell line and treatment, genes once on the bottom axis, no key (user 2026-12-26, V05f rules)
v = D[(D.src == "rna") & D.panels.str.contains("4B", na=False)]
h = v[(v.data == "HEK293") & v.expressed.astype(bool)].set_index("gene").change
genes = sorted(dict.fromkeys(v.gene), key=lambda g: -h.get(g, -9)); x = np.arange(len(genes))
fig, axs = plt.subplots(4, 1, figsize=(9.8 * cm, 7.4 * cm), layout="constrained", sharex=True, sharey=True)
for a, (data, hr, col, title) in zip(axs, LANES):
    w = lane(v, data, hr).set_index("gene").reindex(genes)
    for k, g in enumerate(genes):
        r = w.loc[g]
        if pd.isna(r.expressed) or not bool(r.expressed):
            a.text(k, 0, "\u2013", ha="center", va="center", fontsize=7, color="0.45"); continue
        mark(a, k, r.change, col, bool(r.padj < 0.05) if pd.notna(r.padj) else False, yerr=r.se, ms=2.4)
    a.axhline(0, color="0.5", lw=0.5, ls="--"); a.set_ylabel(title, rotation=0, ha="right", va="center", fontsize=7)
axs[-1].set_xticks(x); axs[-1].set_xticklabels(genes, rotation=90, fontsize=7); axs[-1].set_xlim(-0.6, len(genes) - 0.4)
fig.supylabel("RNA, log2 \u2212 ctl", fontsize=7)
finish(fig, "DecodingAndEnzymesThreeTreatments_200b")"""),

"f": ("Figure 2C. RNA of the genes that control tRNA cleavage, rejoining and t\u2076A (CHOP moved to Figure 7 on 2026-12-22), three treatments side by side, DESeq2 in all three data sets (as 186j, which showed log2 CPM); genes ordered by the change with Nox4 overexpression.", r'''
G = ["RNH1", "ANG", "RTCB", "YRDC"]; GL = {"RNH1": "RNH1 (angiogenin inhibitor)", "ANG": "ANG (angiogenin)", "RTCB": "RTCB (tRNA ligase)",
                                     "YRDC": "YRDC (t\u2076A)"}   # DDIT3 (CHOP) moved to Figure 7 (user, comment in V05c, 2026-12-22)
rows_panel(G, GL, "DecodingAndEnzymesThreeTreatments_200f", 4.3)'''),

"g": ("Figure 2D. RNA of the candidate tRNA-cutting nucleases in the three data sets, DESeq2 in all three data sets (as 189a, which showed log2 CPM); genes ordered by the change with Nox4 overexpression.", r'''
G = ["ANG", "RNASE4", "RNASEL", "SLFN5", "SLFN11", "SLFN12", "SLFN12L", "SLFN13", "SLFN14"]; GL = {g: g for g in G}; GL["ANG"] = "ANG (angiogenin)"
rows_panel(G, GL, "DecodingAndEnzymesThreeTreatments_200g", 6.0)'''),

"e": ("Figure S4, second panel. The 11 decoding features of old Figure 4B that are not in S3A, from the fitted elongation rates, per library, four lanes HEK293 Nox4 OE | HeLa H2O2 1 h | HeLa H2O2 8 h | U251 5 Gy; * treated and ctl libraries do not overlap.", r"""
# four lanes, ctl open grey circles, treated filled squares, black bars mean +/- SE, * no overlap of treated and ctl libraries; no p values in the plot, no key (user 2026-12-26, V05f rules)
d = D[D.src == "fit_feature"]
FEAT = ["A site D", "A site E", "A site P", "A site G", "A site A", "A site S", "slope Asp + Glu ±5", "slope Pro ±5",
        "guanine: NNG − NNC", "guanine: most − fewest G synonym", "serine: AGY − UCN"]
Th = d[(d.kind == "test") & (d.data == "HEK293")].set_index("feature").change
GR = [[f for f in FEAT if f.startswith(p)] for p in ("A site", "slope", "guanine", "serine")]
GR = sorted(GR, key=lambda g: -max(Th[f] for f in g)); FEAT, SEPS = [], []
for g in GR: FEAT += sorted(g, key=lambda f: -Th[f]); SEPS.append(len(FEAT) - 0.5)
SEPS = SEPS[:-1]
LBL = {"A site D": "Asp in the A site", "A site E": "Glu in the A site", "A site P": "Pro in the A site", "A site G": "Gly in the A site",
       "A site A": "Ala in the A site", "A site S": "Ser in the A site", "slope Asp + Glu ±5": "Asp + Glu, slope over ±5 codons",
       "slope Pro ±5": "Pro, slope over ±5 codons"}
CTL = {"HEK293": "control", "HeLa": "0 h", "U251": "before"}
fig, ax = plt.subplots(1, 4, figsize=(10 * cm, 6.6 * cm), layout="constrained", sharey=True, sharex=True)
def mbar(a, vals, y):
    a.errorbar(np.mean(vals), y, xerr=np.std(vals, ddof=1) / np.sqrt(len(vals)), fmt="|", ms=5, color="k", lw=0.7, capsize=1)
for a, (cell, hr, cc, title) in zip(ax, LANES):
    Lb = d[(d.kind == "library") & (d.data == cell)]; Tt = d[(d.kind == "test") & (d.data == cell)]
    tg = f"{hr} h" if hr else None
    for k, f in enumerate(FEAT):
        w = Lb[Lb.feature == f]; c0 = w[w.group == CTL[cell]].value.values; mu = c0.mean()
        c1 = (w[w.group == tg] if tg else w[w.group != CTL[cell]]).value.values
        a.plot(c0 - mu, np.full(len(c0), k) - 0.17, "o", ms=2.6, mfc="white", mec="0.35", mew=0.6)
        a.plot(c1 - mu, np.full(len(c1), k) + 0.17, "s", ms=2.6, color=cc, mec="0.2" if cc == "#a1d99b" else cc, mew=0.4)
        mbar(a, c0 - mu, k - 0.17); mbar(a, c1 - mu, k + 0.17)
        r = (Tt[(Tt.hour == hr) & (Tt.feature == f)] if hr else Tt[Tt.feature == f]).iloc[0]
        if bool(r.separated): star_beside(   # * = treated and ctl libraries do not overlap (old rule kept, user 2026-12-26); 11 pt plain *, in the star column right of the lane
            a, c1 - mu, c0 - mu, k + 0.17)
    a.axvline(0, color="0.6", lw=0.5, ls="--")
    for y_ in SEPS: a.axhline(y_, color="0.85", lw=0.5)
    a.set_title(title, fontsize=7, loc="left")
ax[0].set_yticks(range(len(FEAT))); ax[0].set_yticklabels([LBL.get(f, f) for f in FEAT]); ax[0].invert_yaxis()
fig.supxlabel("feature (log2 \u03bb) \u2212 ctl", fontsize=7)
finish(fig, "DecodingAndEnzymesThreeTreatments_200e")"""),
}

for k, (title, code) in FIGS.items():
    if len(sys.argv) > 1 and k not in sys.argv[1]: continue
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(f"# DecodingAndEnzymesThreeTreatments_200{k}\n{title} Plots from `DecodingAndEnzymesThreeTreatments_200.csv` (analysis 200)."),
                nbf.v4.new_code_cell(HEAD + code)]
    fn = f"DecodingAndEnzymesThreeTreatments_200{k}.ipynb"; nbf.write(nb, fn)
    r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", fn],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = nbf.read(fn, as_version=4).cells[1].get("outputs", [])
    txt = " ".join(o.get("text", "") for o in out if o.get("output_type") == "stream").strip()
    err = [o for o in out if o.get("output_type") == "error"]
    say(fn, "OK" if r.returncode == 0 and not err else "FAILED", txt, (err[0]["evalue"] if err else r.stderr[-800:] if r.returncode else ""))
