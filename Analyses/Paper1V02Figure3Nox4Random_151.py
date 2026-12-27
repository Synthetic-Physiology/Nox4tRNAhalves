"""151 — Paper 1 version 02, Figure 3: local changes of the elongation rate with Nox4 in HEK293 cells (Nox4 against control),
for the 300 random HEK293 mRNAs (local test with the variance between starts, 129).
Panels: (A) changed regions along the relative CDS position, mRNAs ordered by net direction, with net direction and footprints per
codon (129, 128); (B) residues within ±5 codons of faster and slower sites against all tested codons, mean ± SE, * FDR < 0.05 (132);
(C) change of log2 λ at the A site per amino acid, minus the gene mean, 95 % gene-bootstrap interval (130); (D) per-gene slope of
the change per proline within ±5 codons against CDS length (134); (E) change of log2 λ per Asp + Glu and per Lys + Arg in five
windows relative to the P site, 95 % gene-bootstrap interval (135); (F) net direction of the local changes against the RNA and the
protein change (141).
Outputs: Paper1V02Figure3Nox4Random_151.csv, .png (600 dpi), .ipynb (plots from the csv).
"""
import json, os
import numpy as np, pandas as pd
os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
rows = []
lc = pd.read_csv("LocalChangeRandomSet_129Hek293.csv", low_memory=False)
L = lc[lc.kind == "position"].groupby("gene").codons.first()
reg = lc[(lc.kind == "region") & (lc.counted.astype(str) == "True")]
rows += [dict(panel="a", gene=r.gene, relpos=r.site / L[r.gene], direction=r.direction) for r in reg.itertuples()]
g128 = pd.read_csv("RandomSetBothCellLines_128.csv", low_memory=False)
g128 = g128[(g128.kind == "gene") & (g128.cell_line == "HEK293") & (g128.drawn.astype(str) == "True")]
rows += [dict(panel="a_fp", gene=r.gene, fp_per_codon=r.fp_per_codon) for r in g128.itertuples()]
c = pd.read_csv("SiteSequenceRandom_132.csv", low_memory=False); c = c[(c.kind == "window") & (c.mrna_set == "Random") & (c.cell == "HEK293")]
rows += [dict(panel="b", sites=r.sites, feature=r.amino_acid, share=r.share, se=r.se, background=r.background_share, fdr=r.fdr, n=r.n) for r in c.itertuples()]
a = pd.read_csv("AsiteRandomSet_130Hek293.csv"); a = a[a.kind == "aa"]
rows += [dict(panel="c", amino_acid=r.amino_acid, change=r.change_vs_gene_mean, lo=r.lo, hi=r.hi, p=r.p, n=r.n) for r in a.itertuples()]
s = pd.read_csv("AcidicSlowingRandom_134.csv", low_memory=False); s = s[(s.mrna_set == "Random") & (s.cell == "HEK293")]
rows += [dict(panel="d", gene=r.gene, codons=r.codons, slope_pro=r.slope_pro) for r in s[s.kind == "gene"].itertuples()]
rows += [dict(panel="d_test", test=r.test, statistic=r.statistic, p=r.p) for r in s[s.kind == "test"].itertuples()]
w = pd.read_csv("AcidicPositionRandom_135.csv"); w = w[(w.kind == "position") & (w.mrna_set == "Random") & (w.cell == "HEK293") & w.model.isin(["D + E alone", "K + R alone"])]
rows += [dict(panel="e", residues=r.residues, window=r.window, slope=r.slope, lo=r.lo, hi=r.hi, p=r.p) for r in w.itertuples()]
e = pd.read_csv("ChangeExpressionRandom_141.csv"); g = e[(e.kind == "gene") & (e.cell == "Hek293") & (e.regions > 0)].copy()
g["net_direction"] = (g.faster - g.slower) / (g.faster + g.slower)
rows += [dict(panel="f", gene=r.gene, net_direction=r.net_direction, rna_log2FC=r.rna_log2FC, protein_log2FC=r.protein_log2FC) for r in g.itertuples()]
rows += [dict(panel="f_test", test=r.test, statistic=r.statistic, p=r.p, n=r.n) for r in e[(e.kind == "test") & e.test.astype(str).str.startswith("HEK293")].itertuples()]
D = pd.DataFrame(rows); D.to_csv("Paper1V02Figure3Nox4Random_151.csv", index=False)
print(D.panel.value_counts().to_dict())

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos (Office cloud font) if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "lines.linewidth": 0.8,
                     "mathtext.default": "regular", "legend.handlelength": 1.5, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2, "legend.columnspacing": 1.0, "legend.labelspacing": 0.25})
d = pd.read_csv("Paper1V02Figure3Nox4Random_151.csv", low_memory=False); cm = 1 / 2.54
W, H = 17.4, 19.4; fig = plt.figure(figsize=(W * cm, H * cm))
def sci(v):
    m_, e_ = f"{v:.0e}".split("e"); return f"{m_} × $10^{{{int(e_)}}}$"
def pfmt(v):
    return sci(v) if v < 0.001 else f"{v:.3f}" if v < 0.01 else f"{v:.2f}"
def ax_cm(x0, top, w, h, **kw):
    return fig.add_axes([x0 / W, 1 - (top + h) / H, w / W, h / H], **kw)
def lab(t, x0, top):
    fig.text(x0 / W, 1 - top / H, t, fontsize=10, fontweight="bold", va="top", ha="left")
FAST, SLOW, KR, DE = "C0", "C3", "C2", "C3"
# A
v = d[d.panel == "a"]; n = v.groupby("gene").direction.agg(f=lambda x: (x == "faster").sum(), s=lambda x: (x == "slower").sum())
n["net"] = (n.f - n.s) / (n.f + n.s); n["k"] = n.f + n.s; n = n.sort_values(["net", "k"], ascending=[False, False]); y = dict(zip(n.index, range(len(n))))
fp = d[d.panel == "a_fp"].set_index("gene").fp_per_codon.astype(float)
a = ax_cm(1.0, 1.0, 5.4, 11.6)
for dirn, c_, nm in (("faster", FAST, "faster with Nox4"), ("slower", SLOW, "slower with Nox4")):
    w = v[v.direction == dirn]; a.plot(w.relpos, w.gene.map(y), "|", ms=2.2, mew=0.6, color=c_, label=f"{nm} ({len(w)} regions)")
a.set_ylim(len(n) - 0.5, -0.5); a.set_xlim(0, 1); a.set_yticks([]); a.set_xticks([0, 0.5, 1]); a.set_xticklabels(["0", "0.5", "1"])
a.set_xlabel("position along the CDS" + chr(10) + "(start = 0, stop = 1)"); a.set_ylabel(f"{len(n)} of 300 mRNAs with local changes, ordered by net direction")
a.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.0), ncol=1, frameon=False, markerscale=2.5); lab("A", 0.0, 0.3)
an = ax_cm(6.85, 1.0, 1.35, 11.6, sharey=a); an.barh(range(len(n)), n.net, height=1.0, color=np.where(n.net > 0, FAST, np.where(n.net < 0, SLOW, "0.6")), lw=0)
an.axvline(0, color="k", lw=0.4); an.set_xlim(-1.05, 1.05); an.set_xticks([-1, 0, 1]); an.set_xlabel("net direction" + chr(10) + "(faster − slower)" + chr(10) + "/ all"); an.tick_params(labelleft=False)
af = ax_cm(8.65, 1.0, 1.7, 11.6, sharey=a); xf = n.index.map(fp).astype(float)
af.barh(range(len(n)), np.nan_to_num(xf), height=1.0, color="0.5", lw=0); af.set_xscale("log"); af.set_xlim(0.8, 1.15 * np.nanmax(xf))
af.set_xlabel("footprints" + chr(10) + "per codon" + chr(10) + "(log)"); af.tick_params(labelleft=False)
# B residues around sites
b = ax_cm(12.4, 1.95, 4.6, 2.6); feats = [("negative D E", "Asp +" + chr(10) + "Glu"), ("positive K R", "Lys +" + chr(10) + "Arg"), ("proline", "Pro"), ("aromatic F W Y", "Phe +" + chr(10) + "Trp + Tyr")]
x = np.arange(len(feats))
for k, (sn, col, nm) in enumerate((("faster", FAST, "faster sites"), ("slower", SLOW, "slower sites"))):
    w = d[(d.panel == "b") & (d.sites == sn)].set_index("feature")
    vals = [w.share.get(f_, np.nan) for f_, _ in feats]; ses = [w["se"].get(f_, np.nan) for f_, _ in feats]
    b.errorbar(x + (k - 0.5) * 0.3, vals, yerr=ses, fmt="o", ms=3.5, color=col, capsize=1.5, lw=0.7, label=f"{nm} (n = {int(w.n.iloc[0])})")
    for i, (f_, _) in enumerate(feats):
        if w.fdr.get(f_, 1) < 0.05:
            b.text(i + (k - 0.5) * 0.3, vals[i] + ses[i] + 0.04, "*", ha="center", va="bottom", fontsize=9, color=col)
bg = d[(d.panel == "b") & (d.sites == "faster")].set_index("feature")
for i, (f_, _) in enumerate(feats):
    b.plot([i - 0.32, i + 0.32], [bg.background.get(f_)] * 2, color="k", lw=0.9)
b.set_xticks(x); b.set_xticklabels([l for _, l in feats]); b.set_ylim(0.2, 2.3); b.set_ylabel("residues within ±5 codons" + chr(10) + "(mean ± SE)")
hh, ll = b.get_legend_handles_labels(); hh.append(Line2D([], [], color="k", lw=0.9)); ll.append("all tested codons (SE < 0.005)")
b.legend(hh, ll, loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=1, frameon=False)
b.text(0.98, 0.97, "* FDR < 0.05", transform=b.transAxes, va="top", ha="right"); lab("B", 10.9, 0.3)
# C amino acids at the A site
c = ax_cm(12.4, 5.85, 4.6, 2.6); w = d[d.panel == "c"].sort_values("change").reset_index(drop=True)
cols = [("C1" if a_ in ("D", "E") else "C4" if a_ == "P" else "0.35") for a_ in w.amino_acid]
for i, r in w.iterrows():
    c.errorbar(i, r.change, yerr=[[r.change - r.lo], [r.hi - r.change]], fmt="o", ms=3, color=cols[i], capsize=1.0, lw=0.6)
c.axhline(0, color="0.5", lw=0.5, ls="--"); c.set_xticks(range(len(w))); c.set_xticklabels(w.amino_acid); c.set_xlim(-0.7, len(w) - 0.3)
c.set_ylabel("log2 λ change at the A site" + chr(10) + "minus gene mean (95 % CI)"); c.set_xlabel("amino acid in the A site")
lab("C", 10.9, 5.2)
# D proline gene slopes
k_ = ax_cm(12.4, 10.6, 4.6, 2.0); v = d[d.panel == "d"].dropna(subset=["slope_pro"]); tt = d[d.panel == "d_test"].set_index("test")
k_.scatter(v.codons, v.slope_pro, s=4, lw=0, color="C4"); k_.axhline(0, color="0.5", lw=0.5, ls="--"); k_.set_xscale("log")
q1, q99 = v.slope_pro.quantile([0.005, 0.995]); k_.set_ylim(q1 * 1.15, q99 * 1.15); k_.set_xlabel("CDS length (codons)")
k_.set_ylabel("per-gene slope: change" + chr(10) + "of log2 λ per proline")
sh = tt.loc["proline: gene slopes, share negative (sign test)"]
k_.text(0.0, 1.03, f"{len(v)} mRNAs; {100 * sh.statistic:.0f} % negative" + chr(10) + f"(sign test p {pfmt(sh.p)})", transform=k_.transAxes, va="bottom", ha="left"); lab("D", 10.9, 9.65)
# E windows
m = ax_cm(1.6, 15.8, 7.3, 2.9)
WIN = ["tunnel far (i−30..i−11)", "tunnel near (i−10..i−1)", "P site (i)", "A site (i+1)", "downstream (i+2..i+6)"]
WL = ["chain" + chr(10) + "i−30 to i−11", "chain" + chr(10) + "i−10 to i−1", "P site" + chr(10) + "i", "A site" + chr(10) + "i+1", "after" + chr(10) + "i+2 to i+6"]
for k, (res, col, nm) in enumerate((("DE", "C1", "Asp + Glu"), ("KR", KR, "Lys + Arg"))):
    w = d[(d.panel == "e") & (d.residues == res)].set_index("window").loc[WIN]
    m.errorbar(np.arange(5) + (k - 0.5) * 0.22, w.slope, yerr=[w.slope - w.lo, w.hi - w.slope], fmt="o", ms=3.5, color=col, capsize=1.5, lw=0.7, label=nm)
m.axhline(0, color="0.5", lw=0.5, ls="--"); m.set_xticks(range(5)); m.set_xticklabels(WL); m.set_xlim(-0.5, 4.5)
m.set_xlabel("window relative to the P site (codon i); chain = nascent chain in the exit tunnel")
m.set_ylabel("change of log2 λ per residue" + chr(10) + "(95 % CI, gene bootstrap)"); m.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False); lab("E", 0.0, 14.45)
# F net direction vs RNA and protein
g = d[d.panel == "f"].dropna(subset=["net_direction"]); tf = d[d.panel == "f_test"].set_index("test")
h = ax_cm(11.75, 15.8, 5.25, 2.9)
gr = g.dropna(subset=["rna_log2FC"]); gp = g.dropna(subset=["protein_log2FC"])
h.scatter(gr.rna_log2FC, gr.net_direction + 0.04, s=5, lw=0, color="0.45", label="RNA")
h.scatter(gp.protein_log2FC, gp.net_direction - 0.04, s=6, marker="^", lw=0, color="C1", label="protein")
h.axhline(0, color="0.8", lw=0.4); h.axvline(0, color="0.8", lw=0.4); h.set_ylim(-1.2, 1.2); h.set_xlim(-0.8, 0.8)
nx = g[g.rna_log2FC > 0.8]
for r in nx.itertuples():
    h.annotate(f"{r.gene}" + chr(10) + f"RNA {r.rna_log2FC:+.1f}", xy=(0.8, r.net_direction), xytext=(0.6, 0.02), fontsize=7, color="0.3", ha="center", va="center",
               arrowprops=dict(arrowstyle="->", lw=0.5, color="0.3"))
r1 = tf.loc["HEK293: Spearman net direction vs RNA log2FC (088)"]; r2 = tf.loc["HEK293: Spearman net direction vs protein log2FC (088)"]
h.set_xlabel("log2 (Nox4 / control)"); h.set_ylabel("net direction of the" + chr(10) + "local changes")
h.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.22), ncol=2, frameon=False, markerscale=1.5, handletextpad=0.1, columnspacing=0.8)
h.text(0.0, 1.02, f"RNA: Spearman {r1.statistic:.2f} (p {pfmt(r1.p)}; {int(r1.n)} mRNAs)".replace("-", "−") + chr(10) + f"protein: Spearman {r2.statistic:.2f} (p {pfmt(r2.p)}; {int(r2.n)} mRNAs)".replace("-", "−"),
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
for i, ax in enumerate(fig.axes):
    tb_ = ax.get_tightbbox(rnd)
    if tb_.x0 < 0 or tb_.x1 / fig.dpi * 2.54 > W: print("panel outside the 17.4 cm:", i, round(tb_.x0 / fig.dpi * 2.54, 2), round(tb_.x1 / fig.dpi * 2.54, 2))
fig.savefig("Paper1V02Figure3Nox4Random_151.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
tb = fig.get_tightbbox(rnd); print(f"saved size {tb.width * 2.54 + 0.1:.1f} x {tb.height * 2.54 + 0.1:.1f} cm")
'''
exec(compile(PA, "Paper1V02Figure3Nox4Random_151", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# Paper1V02Figure3Nox4Random_151\n", "Figure 3 of Paper 1 (version 02): local changes of the elongation rate with Nox4 in HEK293 cells, 300 random mRNAs. Plots from `Paper1V02Figure3Nox4Random_151.csv` (made by `Paper1V02Figure3Nox4Random_151.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("Paper1V02Figure3Nox4Random_151.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
