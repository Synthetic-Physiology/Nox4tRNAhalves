"""152 — Paper 1 version 02, Figure 5: codon-level changes, the tRNA machinery and short footprints, for the 300 + 300 random mRNAs.
Plotting code taken over from the NAR-style codon/tRNA figure script. Data: (A) serine codons at the A and P site after irradiation and
(B) synonymous-codon tests per amino acid (CodonTestsRandom_136); (C, D) RNA and protein of tRNA-modification enzymes and aminoacyl-tRNA
synthetases (103 part d, 058 / KS2059 DESeq2, protein SE 126; independent of the mRNAs analysed); (E) ratio of short to normal reads per
library (104, 105; independent of the mRNAs analysed); (F) each codon's change of its share among short and among normal footprints
(105, all reads) against its fitted change of log2 λ at the A site in the 300 random HEK293 mRNAs (136), Spearman recomputed here;
(G) codon groups by tRNA modification (TrnaModificationRandom_137).
Outputs: Paper1V02Figure5CodonRandom_152.csv, .png (600 dpi), .ipynb.
"""
import json, os
import numpy as np, pandas as pd
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); rows = []
c136 = pd.read_csv("CodonTestsRandom_136.csv", low_memory=False)
c103 = pd.read_csv("CodonTrnaTestsSelected_103.csv", low_memory=False)   # part (d) only: expression of the gene sets
for r in c136[(c136.kind == "codon") & (c136.data == "GSE141013") & (c136.amino_acid == "S")].itertuples():
    rows.append(dict(panel="a", site=r.site, codon=r.codon, mean_change=r.mean_change, se=r.se, n=r.n))
for r in c136[c136.kind == "aa_test"].itertuples():
    rows.append(dict(panel="b", data=r.data, site=r.site, amino_acid=r.amino_acid, fdr=r.fdr, fdr_gene_means=r.fdr_gene_means))
from scipy.stats import norm
RS_ = "Ribomodel/RiboSeq"; SE_C = {}
_k = pd.read_csv(f"{RS_}/KS2059RNASeq/results/DE_TvsE_paired.csv").dropna(subset=["SYMBOL"]).drop_duplicates("SYMBOL")
SE_C.update({("KS2059 RNA", g): v for g, v in zip(_k.SYMBOL, _k.lfcSE)})
_g = pd.read_csv("Gse141013ExpressionChange_058.csv", low_memory=False); _g = _g[_g.contrast.astype(str).str.contains("U251_T24vsT0") & (_g.layer == "rna")].drop_duplicates("gene")
SE_C.update({("GSE141013 RNA", g): v for g, v in zip(_g.gene, _g.lfcSE)})
_p = pd.read_csv(f"{RS_}/KS2059RiboSeq/results/KS2064ProteinDE.csv").dropna(subset=["Genes", "log2FC_limma", "p_limma"]); _p["g"] = _p.Genes.astype(str).str.split(";").str[0]
# protein SE (2026-10-09, main session): Welch SE from the per-sample DIA-NN MaxLFQ values, 3 vs 3 (Hek293ProteinSe_126.csv), shared with
# Figure 5; matched on the first gene symbol; the point stays the limma estimate, the rings the limma adjusted p
_w = pd.read_csv("Hek293ProteinSe_126.csv").dropna(subset=["Genes", "se"]); _w["g"] = _w.Genes.astype(str).str.split(";").str[0]
SE_C.update({("KS2064 protein", g): v for g, v in zip(_w.drop_duplicates("g").g, _w.drop_duplicates("g").se)})
for r in c103[c103.kind == "gene_set_gene"].itertuples():
    rows.append(dict(panel="c", data=r.data, gene_set=r.gene_set, gene=r.gene, log2FC=r.log2FC, padj=r.padj, se=SE_C.get((r.data, r.gene), np.nan)))
for r in c103[c103.kind == "gene_set"].itertuples():
    rows.append(dict(panel="c_set", data=r.data, gene_set=r.gene_set, median_log2FC=r.median_log2FC, median_all=r.median_all, p=r.p))
s105 = pd.read_csv("KS2059ShortFootprintStats_105.csv", low_memory=False); raw105 = pd.read_csv("KS2059ShortFootprints_105.csv", low_memory=False)
for r in s105[s105.kind == "lengthshare"].itertuples():
    _L = raw105[(raw105.kind == "length") & (raw105.run == r.run)].set_index("length").reads
    _sh, _no = _L.reindex([20, 21, 22]).sum(), _L.reindex([28, 29, 30, 31]).sum()
    rows.append(dict(panel="d", data="KS2059", group=r.condition, library=r.run, ratio=r.ratio, se=r.ratio * np.sqrt(1 / _sh + 1 / _no)))
gs = pd.read_csv("Gse141013ShortFootprintShare_104.tsv", sep="\t", header=None, names=["run", "short", "normal", "ratio"])
mp = pd.read_csv("Ribomodel/RiboSeq/GSE141013/results/ribo_sample_map.tsv", sep="\t").set_index("run_accession")
for r in gs.itertuples():
    if mp.cell_line.get(r.run) == "U251" and mp.timepoint.get(r.run) in ("T0", "T24"):
        rows.append(dict(panel="d", data="GSE141013", group=f"U251 {mp.timepoint[r.run]}", library=f"{r.run} rep {mp.replicate[r.run]}", ratio=r.ratio, se=r.ratio * np.sqrt(1 / max(r.short, 1) + 1 / max(r.normal, 1))))
from scipy.stats import spearmanr
fit136 = c136[(c136.kind == "codon") & (c136.data == "KS2059") & (c136.site == "A")].set_index("codon")
ecod = []
for r in s105[s105.kind == "codon_short_only"].itertuples():
    cu = str(r.codon).replace("T", "U")
    if cu in fit136.index:
        ecod.append(dict(panel="e", codon=cu, short_only_change=r.short_only_change, normal_only_change=r.normal_only_change, fitted=fit136.loc[cu, "mean_change"],
                         short_only_se=r.short_only_se, normal_only_se=r.normal_only_se, fitted_se=fit136.loc[cu, "se"]))
rows += ecod; E_ = pd.DataFrame(ecod)
k1 = "codons: change of the codon's share among short footprints only (Nox4 − control) vs fitted change of log2 λ (Spearman; independent of the normal footprints)"
k2 = "codons: change of the codon's share among normal footprints (Nox4 − control) vs fitted change of log2 λ (Spearman; reference)"
for k_, col in ((k1, "short_only_change"), (k2, "normal_only_change")):
    rr = spearmanr(E_[col], E_.fitted); rows.append(dict(panel="e_test", test=k_, statistic=rr[0], p=rr[1]))
for r in s105[(s105.kind == "test") & s105.test.astype(str).str.startswith("libraries")].itertuples():
    rows.append(dict(panel="e_test", test=r.test, statistic=r.statistic, p=r.p))
t137 = pd.read_csv("TrnaModificationRandom_137.csv")
for r in t137[t137.kind == "codon_group"].itertuples():
    rows.append(dict(panel="f", data=r.data, test=r.test, diff=r.diff, gene_median_diff=r.gene_median_diff, gene_median_se=r.gene_median_se, p=r.p, p_genes=r.p_genes, n_genes=r.n_genes))
pd.DataFrame(rows).to_csv("Paper1V02Figure5CodonRandom_152.csv", index=False)

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos (Office cloud font) if present, else Arial
plt.rcParams.update({"mathtext.default": "regular", "font.family": ["Aptos", "Arial"], "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "lines.linewidth": 0.8,
                     "legend.handletextpad": 0.3, "legend.columnspacing": 0.8, "legend.borderaxespad": 0.2, "legend.handlelength": 1.2})
d = pd.read_csv("Paper1V02Figure5CodonRandom_152.csv", low_memory=False); cm = 1 / 2.54; W, H = 17.4, 17.0
fig = plt.figure(figsize=(W * cm, H * cm))
def ax_cm(l, t, w, h, **kw):                          # axes placed in cm from the top left of the figure
    return fig.add_axes([l / W, 1 - (t + h) / H, w / W, h / H], **kw)
LET = []
def lab(a, t, dx=-1.25, dy=0.12):
    tr = matplotlib.transforms.offset_copy(a.transAxes, fig=fig, x=dx * cm, y=dy * cm, units="inches")
    LET.append(a.text(0, 1, t, transform=tr, fontsize=10, fontweight="bold", va="bottom", ha="left"))
IRR, NOX, PROT = "C3", "C0", "C1"
DS = {"GSE141013": "U251, irradiation", "KS2059": "HEK293, Nox4"}
# A: serine codons after irradiation, A and P site
a = ax_cm(1.55, 1.2, 3.85, 3.6); v = d[d.panel == "a"]; order = ["AGC", "AGU", "UCA", "UCC", "UCG", "UCU"]
for k, (site, mk, col) in enumerate((("A", "o", IRR), ("P", "s", "0.35"))):
    w = v[v.site == site].set_index("codon").reindex(order)
    a.errorbar(np.arange(6) + (k - 0.5) * 0.24, w.mean_change, yerr=w.se, fmt=mk, ms=3, lw=0.7, capsize=1.2, color=col, label=f"{site} site")
a.axvspan(-0.5, 1.5, color="0.9", lw=0); a.axhline(0, color="0.5", lw=0.5, ls="--"); a.set_xticks(range(6)); a.set_xticklabels(order, rotation=90); a.set_xlim(-0.5, 5.5)
a.set_ylabel("change of log2 elongation" + chr(10) + "rate (λ), 24 h − before (± SE)")
hd, lb = a.get_legend_handles_labels(); hd.append(Patch(color="0.9")); lb.append("AGY, tRNA-Ser(GCU)")
a.legend(hd, lb, loc="lower left", bbox_to_anchor=(-0.03, 1.0), ncol=2, frameon=False); lab(a, "A", -1.35)
# B: synonymous-codon test per amino acid, A site
b = ax_cm(7.2, 1.2, 10.0, 3.6); v = d[(d.panel == "b") & (d.site == "A")]; aas = sorted(v.amino_acid.unique()); x = np.arange(len(aas))
for k, n in enumerate(("GSE141013", "KS2059")):
    w = v[v.data == n].set_index("amino_acid").reindex(aas)
    b.bar(x + (k - 0.5) * 0.36, -np.log10(w.fdr), 0.36, color=IRR if n == "GSE141013" else NOX, label=DS[n])
    b.plot(x + (k - 0.5) * 0.36, -np.log10(w.fdr_gene_means), "_", ms=5, mew=1.0, color="k")
b.axhline(1, color="0.4", lw=0.6, ls="--"); b.set_xticks(x); b.set_xticklabels(aas); b.set_xlim(-0.6, len(aas) - 0.4)
b.set_ylabel("synonymous codons differ," + chr(10) + "−log10 FDR (A site)")
hd, lb = b.get_legend_handles_labels(); hd += [Line2D([], [], marker="_", ls="", ms=5, mew=1.0, color="k"), Line2D([], [], ls="--", lw=0.6, color="0.4")]; lb += ["one value per gene", "FDR 0.1"]
b.legend(hd, lb, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=4, frameon=False); lab(b, "B", -1.35)
# C, D: tRNA-modification enzymes and aminoacyl-tRNA synthetases, RNA and protein change
v = d[d.panel == "c"]; sm = d[d.panel == "c_set"].set_index(["data", "gene_set"])
SRC = (("GSE141013 RNA", IRR, "o", "U251, irradiation: RNA"), ("KS2059 RNA", NOX, "s", "HEK293, Nox4: RNA"), ("KS2064 protein", PROT, "^", "HEK293, Nox4: protein"))
lo_ = v.log2FC - v.se.astype(float); hi_ = v.log2FC + v.se.astype(float)
for j, (gset, letter, short) in enumerate((("tRNA-modification enzymes", "C", "modification enzymes"), ("aminoacyl-tRNA synthetases", "D", "aminoacyl-tRNA synthetases"))):
    genes = list(dict.fromkeys(v[(v.data == "GSE141013 RNA") & (v.gene_set == gset)].gene)); x = np.arange(len(genes))
    c = ax_cm(1.4 + j * 8.6, 7.15, 7.2, 3.2)
    for k, (src, col, mk, lbl) in enumerate(SRC):
        w = v[v.data == src].drop_duplicates("gene").set_index("gene").reindex(genes)
        c.errorbar(x + (k - 1) * 0.26, w.log2FC, yerr=w["se"].astype(float), fmt=mk, ms=2.6, lw=0.5, capsize=0.8, color=col, label=lbl)
        sig = (w.padj < 0.05).values; c.plot((x + (k - 1) * 0.26)[sig], w.log2FC[sig], mk, ms=5, mfc="none", mec="k", mew=0.6)
    c.axhline(0, color="0.5", lw=0.5, ls="--"); c.set_xticks(x); c.set_xticklabels(genes, rotation=90); c.set_xlim(-0.6, len(genes) - 0.4)
    c.set_ylim(np.nanmin(lo_) - 0.15, np.nanmax(hi_) + 0.08)
    r_ = sm.loc[("GSE141013 RNA", gset)]
    c.set_title(f"{short}" + chr(10) + (f"U251 RNA: median {r_.median_log2FC:+.2f} (all genes {r_.median_all:+.2f}), p " + (f"{r_.p:.2f}" if r_.p >= 0.01 else "{} × $10^{{{}}}$".format(*f"{r_.p:.0e}".split("e")).replace("{-0", "{-").replace("$10^{-", "$10^{−"))).replace("-0.", "−0.").replace("+", "+"), loc="left", pad=3)
    if j == 0:
        c.set_ylabel("log2 fold change (± SE)")
        hd, lb = c.get_legend_handles_labels(); hd.append(Line2D([], [], marker="o", ls="", ms=5, mfc="none", mec="k", mew=0.6)); lb.append("adjusted p < 0.05")
        LEGC = fig.legend(hd, lb, loc="lower left", bbox_to_anchor=(0.8 / W, 1 - 6.4 / H), ncol=4, frameon=False)
    else:
        c.tick_params(labelleft=False)
    lab(c, letter, -1.35 if j == 0 else -0.45, 0.12)
# E: short (empty A site) against normal footprints per library
TR, HR = 12.95, 3.3
e = ax_cm(1.4, TR, 3.5, HR); v = d[d.panel == "d"]
groups = [("KS2059", "control", "control"), ("KS2059", "Nox4", "Nox4"), ("GSE141013", "U251 T0", "before"), ("GSE141013", "U251 T24", "24 h")]
for i, (ds, gr, _) in enumerate(groups):
    w = v[(v.data == ds) & (v.group == gr)]; col = NOX if ds == "KS2059" else IRR
    e.errorbar(i - 0.12 + np.linspace(-0.08, 0.08, len(w)), 100 * w.ratio, yerr=100 * w["se"].astype(float), fmt="o", ms=2.6, lw=0.5, capsize=0.8, color=col, mfc="white", mew=0.6)
    m_, se_ = 100 * w.ratio.mean(), 100 * w.ratio.std(ddof=1) / np.sqrt(len(w))
    e.errorbar(i + 0.2, m_, yerr=se_, fmt="_", ms=7, mew=1.2, lw=0.8, capsize=1.5, color="k")
e.set_xticks(range(4)); e.set_xticklabels([z[2] for z in groups], rotation=90); e.set_xlim(-0.5, 3.5)
e.set_ylabel("20–22 nt / 28–31 nt reads, %")
for xx, t_ in ((0.5, "HEK293"), (2.5, "U251")):
    e.text(xx, -0.36, t_, transform=e.get_xaxis_transform(), ha="center", va="top")
hd = [Line2D([], [], marker="o", ls="", ms=2.6, mfc="white", mew=0.6, color="0.3"), Line2D([], [], marker="_", ls="", ms=7, mew=1.2, color="k")]
e.legend(hd, ["library", "mean ± SE"], loc="lower left", bbox_to_anchor=(-0.04, 1.0), ncol=1, frameon=False); lab(e, "E", -1.35)
t = d[d.panel == "e_test"].set_index("test")
# F: per A-site codon, change of its share among short or normal footprints against the fitted change of log2 λ (Nox4)
f_ = ax_cm(6.6, TR, 3.4, HR); v = d[d.panel == "e"]
k1 = "codons: change of the codon's share among short footprints only (Nox4 − control) vs fitted change of log2 λ (Spearman; independent of the normal footprints)"
k2 = "codons: change of the codon's share among normal footprints (Nox4 − control) vs fitted change of log2 λ (Spearman; reference)"
f_.errorbar(v.short_only_change, v.fitted, xerr=v.short_only_se, yerr=v.fitted_se, fmt="o", ms=2.2, lw=0.3, color=NOX, label=f"20–22 nt: ρ {t.loc[k1, 'statistic']:.2f}, p {t.loc[k1, 'p']:.2f}")
f_.errorbar(v.normal_only_change, v.fitted, xerr=v.normal_only_se, yerr=v.fitted_se, fmt="o", ms=2.2, lw=0.3, color="0.55", label=f"28–31 nt: ρ {t.loc[k2, 'statistic']:.2f}, p {t.loc[k2, 'p']:.0e}")
f_.axhline(0, color="0.85", lw=0.4); f_.axvline(0, color="0.85", lw=0.4)
f_.set_xlabel("codon share among footprints," + chr(10) + "log2 Nox4 − control (± SE)"); f_.set_ylabel("fitted change of log2 λ" + chr(10) + "at the A-site codon (± SE)")
f_.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.0), frameon=False, title="Spearman (ρ), 61 codons", title_fontsize=7, alignment="left"); lab(f_, "F", -1.35)
# G: codon groups by the anticodon modification of the decoding tRNA
g = ax_cm(13.1, TR, 2.6, HR); v = d[d.panel == "f"]; tests = list(dict.fromkeys(v.test)); y = np.arange(len(tests))
SHORT = {'t6A37: ANN codons vs all other codons': 't6A37: ANN vs' + chr(10) + 'other codons', 't6A37 vs i6A37 within Ser: AGY vs UCN': 'Ser: AGY (t6A37)' + chr(10) + 'vs UCN (i6A37)',
         't6A37 within Arg: AGR vs CGN': 'Arg: AGR (t6A37)' + chr(10) + 'vs CGN', 't6A37 excluding Ser and Arg: ANN vs other codons': 't6A37 without' + chr(10) + 'Ser and Arg',
         'mcm5s2U34: AAA, CAA, GAA vs AAG, CAG, GAG': 'mcm5s2U34: AAA, CAA,' + chr(10) + 'GAA vs G-ending', 'queuosine Q34: GAY, AAY, CAY, UAY vs all other codons': 'queuosine Q34:' + chr(10) + 'GAY, AAY, CAY, UAY'}
for j, n in enumerate(("GSE141013", "KS2059")):
    w = v[v.data == n].set_index("test").reindex(tests); col = IRR if n == "GSE141013" else NOX
    g.errorbar(w.gene_median_diff, y + (j - 0.5) * 0.3, xerr=w.gene_median_se, fmt="o", ms=2.6, lw=0.7, capsize=1.2, color=col, label=DS[n])
    for yy, pg in zip(y, w.p_genes):
        g.text(1.04 + 0.33 * j, yy, f"{pg:.0e}".replace("e-0", "e−") if pg < 0.01 else f"{pg:.2f}", transform=g.get_yaxis_transform(), color=col, va="center")
g.axvline(0, color="0.6", lw=0.5, ls="--"); g.set_yticks(y); g.set_yticklabels([SHORT.get(t_, t_) for t_ in tests]); g.set_ylim(len(tests) - 0.5, -0.5)
g.text(1.04, 1.01, "p (Wilcoxon)", transform=g.transAxes, va="bottom")
g.set_xlabel("group − comparison codons," + chr(10) + "change of log2 λ (median ± SE)")
g.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.0), ncol=1, frameon=False); lab(g, "G", -2.75, 0.12)
# checks: every visible text >= 7 pt; panels do not overlap
fig.canvas.draw(); rr = fig.canvas.get_renderer()
small = [(t_.get_text()[:30], t_.get_fontsize()) for t_ in fig.findobj(matplotlib.text.Text) if t_.get_visible() and t_.get_text().strip() and t_.get_fontsize() < 7]
assert not small, small
print("minimum font size", min(t_.get_fontsize() for t_ in fig.findobj(matplotlib.text.Text) if t_.get_visible() and t_.get_text().strip()))
PANELS = dict(zip("ABCDEFG", [[x_] for x_ in fig.axes]))
bb = {n: matplotlib.transforms.Bbox.union([x_.get_tightbbox(rr) for x_ in axs] + [l_.get_window_extent(rr) for l_ in LET if l_.get_text() == n]) for n, axs in PANELS.items()}
bb["legend C, D"] = LEGC.get_window_extent(rr)
hits = [(p1, p2) for i_, p1 in enumerate(bb) for p2 in list(bb)[i_ + 1:] if bb[p1].overlaps(bb[p2])]
assert not hits, hits
fig.savefig("Paper1V02Figure5CodonRandom_152.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
tb = fig.get_tightbbox(rr); print(f"size {tb.width * 2.54:.1f} x {tb.height * 2.54:.1f} cm")
'''
exec(compile(PA, "a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# Paper1V02Figure5CodonRandom_152\n", "Figure 5 of Paper 1 (version 02, 300 + 300 random mRNAs): codon-level (tRNA) effects — synonymous codons, the tRNA machinery and ribosomes with an empty A site. Plots from `Paper1V02Figure5CodonRandom_152.csv` (made by `Paper1V02Figure5CodonRandom_152.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("Paper1V02Figure5CodonRandom_152.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
