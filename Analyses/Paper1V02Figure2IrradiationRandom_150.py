"""150 — Paper 1 version 02, Figure 2: local changes of the elongation rate in U251 cells 24 h after 5 Gy against before,
for the 300 random U251 mRNAs (local test with the variance between starts, 129).
Panels: (A) changed regions along the relative CDS position, mRNAs ordered by net direction, with net direction and footprints
per codon (129 regions; 128 gene table); (B) change of log2 λ over all tested codons by the number of Asp + Glu within ±5 codons,
mean ± SE (133); (C) residues within ±5 codons of faster and slower sites against all tested codons, mean ± SE, * FDR < 0.05
(132); (D) per-gene slope of the change per Asp + Glu against CDS length (134); (E) change of log2 λ per Asp + Glu and per
Lys + Arg in five windows relative to the P site, 95 % gene-bootstrap interval (135); (F) net direction of the local changes per
mRNA against its RNA change (141).
Outputs: Paper1V02Figure2IrradiationRandom_150.csv, .png (600 dpi), .ipynb (plots from the csv).
"""
import json, os
import numpy as np, pandas as pd
os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
rows = []
lc = pd.read_csv("LocalChangeRandomSet_129U251.csv", low_memory=False)
L = lc[lc.kind == "position"].groupby("gene").codons.first()
reg = lc[(lc.kind == "region") & (lc.counted.astype(str) == "True")]
rows += [dict(panel="a", gene=r.gene, relpos=r.site / L[r.gene], direction=r.direction) for r in reg.itertuples()]
g128 = pd.read_csv("RandomSetBothCellLines_128.csv", low_memory=False)
g128 = g128[(g128.kind == "gene") & (g128.cell_line == "U251") & (g128.drawn.astype(str) == "True")]
rows += [dict(panel="a_fp", gene=r.gene, fp_per_codon=r.fp_per_codon) for r in g128.itertuples()]
b = pd.read_csv("AcidicGradientRandom_133.csv"); b = b[(b.kind == "bin_codons") & (b.mrna_set == "Random") & (b.cell == "U251")]
rows += [dict(panel="b", bin=r.bin, n=r.n, mean_change=r.mean_change, se=r.se) for r in b.itertuples()]
t = pd.read_csv("AcidicGradientRandom_133.csv"); t = t[(t.kind == "test") & (t.mrna_set == "Random") & (t.cell == "U251")]
rows += [dict(panel="b_test", test=r.test, statistic=r.statistic, p=r.p, n=r.n) for r in t.itertuples()]
c = pd.read_csv("SiteSequenceRandom_132.csv", low_memory=False); c = c[(c.kind == "window") & (c.mrna_set == "Random") & (c.cell == "U251")]
rows += [dict(panel="c", sites=r.sites, feature=r.amino_acid, share=r.share, se=r.se, background=r.background_share, background_se=r.background_se, fdr=r.fdr, n=r.n) for r in c.itertuples()]
s = pd.read_csv("AcidicSlowingRandom_134.csv", low_memory=False); s = s[(s.mrna_set == "Random") & (s.cell == "U251")]
rows += [dict(panel="d", gene=r.gene, codons=r.codons, slope_de=r.slope_de) for r in s[s.kind == "gene"].itertuples()]
rows += [dict(panel="d_test", test=r.test, statistic=r.statistic, p=r.p, lo=r.lo, hi=r.hi) for r in s[s.kind == "test"].itertuples()]
w = pd.read_csv("AcidicPositionRandom_135.csv"); w = w[(w.kind == "position") & (w.mrna_set == "Random") & (w.cell == "U251") & w.model.isin(["D + E alone", "K + R alone"])]
rows += [dict(panel="e", residues=r.residues, window=r.window, slope=r.slope, lo=r.lo, hi=r.hi, p=r.p) for r in w.itertuples()]
e = pd.read_csv("ChangeExpressionRandom_141.csv"); g = e[(e.kind == "gene") & (e.cell == "U251")]
rows += [dict(panel="f", gene=r.gene, net_direction=r.net_direction, rna_log2FC=r.rna_log2FC, rna_padj=r.rna_padj) for r in g.itertuples()]
rows += [dict(panel="f_test", test=r.test, statistic=r.statistic, p=r.p, n=r.n) for r in e[(e.kind == "test") & e.test.astype(str).str.startswith("U251")].itertuples()]
D = pd.DataFrame(rows); D.to_csv("Paper1V02Figure2IrradiationRandom_150.csv", index=False)
print(D.panel.value_counts().to_dict())

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos (Office cloud font) if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "lines.linewidth": 0.8,
                     "mathtext.default": "regular", "legend.handlelength": 1.5, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2, "legend.columnspacing": 1.0, "legend.labelspacing": 0.25})
d = pd.read_csv("Paper1V02Figure2IrradiationRandom_150.csv", low_memory=False); cm = 1 / 2.54
W, H = 17.4, 19.4; fig = plt.figure(figsize=(W * cm, H * cm))
def sci(v):
    m_, e_ = f"{v:.0e}".split("e"); return f"{m_} × $10^{{{int(e_)}}}$"
def pfmt(v):
    return sci(v) if v < 0.001 else f"{v:.3f}" if v < 0.01 else f"{v:.2f}"
def ax_cm(x0, top, w, h, **kw):
    return fig.add_axes([x0 / W, 1 - (top + h) / H, w / W, h / H], **kw)
def lab(t, x0, top):
    fig.text(x0 / W, 1 - top / H, t, fontsize=10, fontweight="bold", va="top", ha="left")
FAST, SLOW, KR = "C0", "C3", "C2"
# A: regions along the CDS, net direction, footprints per codon
v = d[d.panel == "a"]; n = v.groupby("gene").direction.agg(f=lambda x: (x == "faster").sum(), s=lambda x: (x == "slower").sum())
n["net"] = (n.f - n.s) / (n.f + n.s); n["k"] = n.f + n.s; n = n.sort_values(["net", "k"], ascending=[False, False]); y = dict(zip(n.index, range(len(n))))
fp = d[d.panel == "a_fp"].set_index("gene").fp_per_codon.astype(float)
a = ax_cm(1.0, 1.0, 5.4, 11.6)
for dirn, c_, nm in (("faster", FAST, "faster at 24 h"), ("slower", SLOW, "slower at 24 h")):
    w = v[v.direction == dirn]; a.plot(w.relpos, w.gene.map(y), "|", ms=1.6, mew=0.5, color=c_, label=f"{nm} ({len(w)} regions)")
a.set_ylim(len(n) - 0.5, -0.5); a.set_xlim(0, 1); a.set_yticks([]); a.set_xticks([0, 0.5, 1]); a.set_xticklabels(["0", "0.5", "1"])
a.set_xlabel("position along the CDS" + chr(10) + "(start = 0, stop = 1)"); a.set_ylabel(f"{len(n)} of 300 mRNAs with local changes, ordered by net direction")
a.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.0), ncol=1, frameon=False, markerscale=2.5); lab("A", 0.0, 0.3)
an = ax_cm(6.85, 1.0, 1.35, 11.6, sharey=a); an.barh(range(len(n)), n.net, height=1.0, color=np.where(n.net > 0, FAST, np.where(n.net < 0, SLOW, "0.6")), lw=0)
an.axvline(0, color="k", lw=0.4); an.set_xlim(-1.05, 1.05); an.set_xticks([-1, 0, 1]); an.set_xlabel("net direction" + chr(10) + "(faster − slower)" + chr(10) + "/ all"); an.tick_params(labelleft=False)
af = ax_cm(8.65, 1.0, 1.7, 11.6, sharey=a); xf = n.index.map(fp).astype(float)
af.barh(range(len(n)), np.nan_to_num(xf), height=1.0, color="0.5", lw=0); af.set_xscale("log"); af.set_xlim(0.8, 1.15 * np.nanmax(xf))
af.set_xlabel("footprints" + chr(10) + "per codon" + chr(10) + "(log)"); af.tick_params(labelleft=False)
# B: change by Asp + Glu over all codons
b = ax_cm(12.4, 1.0, 4.6, 2.8); w = d[d.panel == "b"].set_index("bin").loc[["0-1", "2", "3", "4+"]]
b.errorbar(range(4), w.mean_change, yerr=w.se, fmt="o", ms=3.5, color=SLOW, capsize=1.5, lw=0.7); b.axhline(0, color="0.6", lw=0.5, ls="--")
b.set_xticks(range(4)); b.set_xticklabels(["0–1", "2", "3", "≥ 4"]); b.set_xlabel("Asp + Glu within ±5 codons"); b.set_xlim(-0.4, 3.4)
b.set_ylabel("log2 λ change" + chr(10) + "(24 h − before; ± SE)"); b.text(0.03, 0.05, f"all {int(w.n.sum()):,} tested codons", transform=b.transAxes, va="bottom", ha="left"); lab("B", 10.9, 0.3)
# C: residues around faster and slower sites
c = ax_cm(12.4, 6.45, 4.6, 2.6); feats = [("negative D E", "Asp +" + chr(10) + "Glu"), ("positive K R", "Lys +" + chr(10) + "Arg"), ("proline", "Pro"), ("aromatic F W Y", "Phe +" + chr(10) + "Trp + Tyr")]
x = np.arange(len(feats))
for k, (sn, col, nm) in enumerate((("faster", FAST, "faster sites"), ("slower", SLOW, "slower sites"))):
    w = d[(d.panel == "c") & (d.sites == sn)].set_index("feature")
    vals = [w.share.get(f_, np.nan) for f_, _ in feats]; ses = [w["se"].get(f_, np.nan) for f_, _ in feats]
    c.errorbar(x + (k - 0.5) * 0.3, vals, yerr=ses, fmt="o", ms=3.5, color=col, capsize=1.5, lw=0.7, label=f"{nm} (n = {int(w.n.iloc[0])})")
    for i, (f_, _) in enumerate(feats):
        if w.fdr.get(f_, 1) < 0.05:
            c.text(i + (k - 0.5) * 0.3, vals[i] + ses[i] + 0.04, "*", ha="center", va="bottom", fontsize=9, color=col)
bg = d[(d.panel == "c") & (d.sites == "faster")].set_index("feature")
for i, (f_, _) in enumerate(feats):
    c.plot([i - 0.32, i + 0.32], [bg.background.get(f_)] * 2, color="k", lw=0.9)
c.set_xticks(x); c.set_xticklabels([l for _, l in feats]); c.set_ylim(0.3, 2.25); c.set_ylabel("residues within ±5 codons" + chr(10) + "(mean ± SE)")
hh, ll = c.get_legend_handles_labels(); hh.append(Line2D([], [], color="k", lw=0.9)); ll.append("all tested codons (SE < 0.004)")
c.legend(hh, ll, loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=1, frameon=False)
c.text(0.98, 0.97, "* FDR < 0.05", transform=c.transAxes, va="top", ha="right"); lab("C", 10.9, 4.85)
# D: per-gene slopes against CDS length
k_ = ax_cm(12.4, 11.05, 4.6, 2.0); v = d[d.panel == "d"].dropna(subset=["slope_de"]); tt = d[d.panel == "d_test"].set_index("test")
k_.scatter(v.codons, v.slope_de, s=4, lw=0, color=SLOW); k_.axhline(0, color="0.5", lw=0.5, ls="--"); k_.set_xscale("log")
q1, q99 = v.slope_de.quantile([0.005, 0.995]); k_.set_ylim(q1 * 1.15, q99 * 1.15); k_.set_xlabel("CDS length (codons)")
k_.set_ylabel("per-gene slope: change" + chr(10) + "of log2 λ per Asp + Glu")
sh = tt.loc["gene slopes of change vs D + E: share negative (sign test)"]
k_.text(0.0, 1.03, f"{len(v)} mRNAs; {100 * sh.statistic:.0f} % negative" + chr(10) + f"(sign test p {pfmt(sh.p)})", transform=k_.transAxes, va="bottom", ha="left"); lab("D", 10.9, 10.1)
# E: per-residue effect in windows relative to the P site
m = ax_cm(1.6, 15.8, 7.3, 2.9)
WIN = ["tunnel far (i−30..i−11)", "tunnel near (i−10..i−1)", "P site (i)", "A site (i+1)", "downstream (i+2..i+6)"]
WL = ["chain" + chr(10) + "i−30 to i−11", "chain" + chr(10) + "i−10 to i−1", "P site" + chr(10) + "i", "A site" + chr(10) + "i+1", "after" + chr(10) + "i+2 to i+6"]
for k, (res, col, nm) in enumerate((("DE", SLOW, "Asp + Glu"), ("KR", KR, "Lys + Arg"))):
    w = d[(d.panel == "e") & (d.residues == res)].set_index("window").loc[WIN]
    m.errorbar(np.arange(5) + (k - 0.5) * 0.22, w.slope, yerr=[w.slope - w.lo, w.hi - w.slope], fmt="o", ms=3.5, color=col, capsize=1.5, lw=0.7, label=nm)
m.axhline(0, color="0.5", lw=0.5, ls="--"); m.set_xticks(range(5)); m.set_xticklabels(WL); m.set_xlim(-0.5, 4.5); m.set_xlabel("window relative to the P site (codon i); chain = nascent chain in the exit tunnel")
m.set_ylabel("change of log2 λ per residue" + chr(10) + "(95 % CI, gene bootstrap)"); m.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False); lab("E", 0.0, 14.45)
# F: net direction against the RNA change
g = d[d.panel == "f"].dropna(subset=["net_direction", "rna_log2FC"]); tf = d[d.panel == "f_test"].set_index("test"); sig = g.rna_padj < 0.05
h = ax_cm(11.75, 15.8, 5.25, 2.9)
h.scatter(g.rna_log2FC[~sig], g.net_direction[~sig], s=5, lw=0, color="0.55", label="RNA unchanged")
h.scatter(g.rna_log2FC[sig], g.net_direction[sig], s=5, lw=0, color="C1", label="changed (adj. p < 0.05)")
h.axhline(0, color="0.8", lw=0.4); h.axvline(0, color="0.8", lw=0.4); h.set_ylim(-1.15, 1.15)
r1 = tf.loc["U251: Spearman net direction vs RNA log2FC (082)"]; r2 = tf.loc["U251: partial Spearman net direction vs RNA log2FC, CDS GC held (106)"]
h.set_xlabel("RNA, log2 (24 h / before)"); h.set_ylabel("net direction of the" + chr(10) + "local changes")
h.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.36), ncol=2, frameon=False, markerscale=1.5, handletextpad=0.1, columnspacing=0.6)
h.text(0.0, 1.02, f"{len(g)} mRNAs; Spearman {r1.statistic:.2f} (p {pfmt(r1.p)})".replace("-", "−") + chr(10) + f"GC content held constant {r2.statistic:.2f} (p {pfmt(r2.p)})".replace("-", "−"),
       transform=h.transAxes, va="bottom", ha="left"); lab("F", 10.25, 14.45)
# checks
fig.canvas.draw(); rnd = fig.canvas.get_renderer()
ts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
small = [(t.get_text(), t.get_fontsize()) for t in ts if t.get_fontsize() < 7]; assert not small, small
print("minimum font size", min(t.get_fontsize() for t in ts))
def drawn_texts(ax):
    out = [t for tk in ax.xaxis._update_ticks() + ax.yaxis._update_ticks() for t in (tk.label1, tk.label2) if t.get_visible()]
    out += [ax.xaxis.label, ax.yaxis.label, ax.title] + list(ax.texts)
    if ax.get_legend():
        out += list(ax.get_legend().get_texts())
    return [t for t in out if t.get_visible() and t.get_text().strip()]
bb = [(i, t, t.get_window_extent(rnd)) for i, ax in enumerate(fig.axes) for t in drawn_texts(ax)] + [(-1, t, t.get_window_extent(rnd)) for t in fig.texts]
clash = [(t1.get_text()[:30], t2.get_text()[:30]) for k, (i1, t1, b1) in enumerate(bb) for i2, t2, b2 in bb[k + 1:] if (i1 != i2 or i1 == -1) and b1.overlaps(b2)]
print("text overlaps between panels:", clash if clash else "none")
for lg_ in [ax.get_legend() for ax in fig.axes if ax.get_legend()]:
    for ax in fig.axes:
        if lg_.get_window_extent(rnd).overlaps(ax.get_window_extent(rnd)):
            print("legend overlaps axes:", [t.get_text() for t in lg_.get_texts()][0])
fig.savefig("Paper1V02Figure2IrradiationRandom_150.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
tb = fig.get_tightbbox(rnd); print(f"saved size {tb.width * 2.54 + 0.1:.1f} x {tb.height * 2.54 + 0.1:.1f} cm")
'''
exec(compile(PA, "Paper1V02Figure2IrradiationRandom_150", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# Paper1V02Figure2IrradiationRandom_150\n", "Figure 2 of Paper 1 (version 02): local changes of the elongation rate in U251 cells 24 h after irradiation, 300 random mRNAs. Plots from `Paper1V02Figure2IrradiationRandom_150.csv` (made by `Paper1V02Figure2IrradiationRandom_150.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("Paper1V02Figure2IrradiationRandom_150.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
