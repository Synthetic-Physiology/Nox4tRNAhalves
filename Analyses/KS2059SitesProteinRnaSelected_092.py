"""092: do the local changes of the elongation rate with Nox4 go with a change of the protein made per mRNA (KS2064 protein /
KS2059 RNA)?

Why (user 2026-10-06: how do "faster" and "slower" translate into the protein/mRNA ratio?): 088 compared the net direction of the
local changes of a gene only with its RNA change and its protein change separately. Here the change of the protein per mRNA is
tested: delta log2 (protein / mRNA) = log2 fold change of the protein (KS2064, limma of the facility, log2FC_limma) minus log2 fold
change of the RNA (KS2059 RNA-seq, DESeq2 paired on the collection date, log2FoldChange), both Nox4 against control. Direction
check: the two fold changes correlate positively genome-wide (printed), so both are Nox4 / control.
Per gene of the KS2059 fit set (321 genes, 087 final): counted local-change regions (087), faster and slower with Nox4, net
direction (faster - slower) / all, share of tested codons that are changed. Tests: Spearman of delta log2 (protein / mRNA) with the
net direction and with the number of faster and of slower regions; Mann-Whitney between genes with more faster and genes with more
slower regions, and between genes with and without local changes.
Outputs: KS2059SitesProteinRnaSelected_092.csv (kind gene, kind test), figure _092a (net direction against delta log2 (protein / mRNA);
right: by gene class) with notebook.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
RS = "Ribomodel/RiboSeq"
rna = pd.read_csv(f"{RS}/KS2059RNASeq/results/DE_TvsE_paired.csv").dropna(subset=["SYMBOL"]).drop_duplicates("SYMBOL").set_index("SYMBOL")
pro = pd.read_csv(f"{RS}/KS2059RiboSeq/results/KS2064ProteinDE.csv").dropna(subset=["Genes", "log2FC_limma"])
pro = pro.assign(gene=pro.Genes.astype(str).str.split(";").str[0]).drop_duplicates("gene").set_index("gene")
both = pro.index.intersection(rna.dropna(subset=["log2FoldChange"]).index)
rho0, p0 = spearmanr(pro.loc[both, "log2FC_limma"], rna.loc[both, "log2FoldChange"])
print(f"direction check: protein vs RNA log2 fold change genome-wide Spearman {rho0:.2f} (p {p0:.1e}, {len(both)} genes)")
d = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False)
reg = d[(d.kind == "region") & (d.counted.astype(str) == "True")]; gk = d[d.kind == "gene"]
pos = d[(d.kind == "position") & (d.determinant == "log2 lambda") & (d.resolution == 1)]
G = []
for g in gk.gene:
    r = reg[reg.gene == g]; fa, sl = int((r.direction == "faster with Nox4").sum()), int((r.direction == "slower with Nox4").sum())
    pg = pos[pos.gene == g]
    G.append(dict(kind="gene", gene=g, er=str(gk[gk.gene == g].er.iloc[0]) == "True", faster=fa, slower=sl, regions=fa + sl,
                  net_direction=(fa - sl) / (fa + sl) if fa + sl else np.nan, changed_share=float((pg.fdr < 0.1).mean()) if len(pg) else np.nan,
                  protein_log2FC=pro.log2FC_limma.get(g, np.nan), rna_log2FC=rna.log2FoldChange.get(g, np.nan)))
G = pd.DataFrame(G); G["dlog2_protein_per_mrna"] = G.protein_log2FC - G.rna_log2FC
# 2026-10-06 (user): footprints per codon (depth, mean over the 6 profiles, 083) and the protein per ribosome: protein / (mRNA x ribosomes
# per mRNA); ribosomes per mRNA = ribosome load per RNA coverage (RpfRNA_cov, GC3-corrected, 083), mean per condition
fi = pd.read_csv("KS2059FitInputs_083.csv", low_memory=False); fi = fi[fi.kind == "profile"]
G["fp_per_codon"] = G.gene.map(fi.groupby("gene").per_codon.mean())
rl = fi.groupby(["gene", "group"]).RpfRNA_cov.mean().unstack()
G["rpf_log2FC"] = G.gene.map(np.log2(rl["HEK_Nox4"] / rl["HEK_control"]))
G["dlog2_protein_per_ribosome"] = G.protein_log2FC - G.rna_log2FC - G.rpf_log2FC
G["cls"] = np.select([G.regions == 0, G.net_direction > 0, G.net_direction < 0], ["no local change", "more faster", "more slower"], "balanced")
T = []; v = G.dropna(subset=["dlog2_protein_per_mrna"])
for x in ("net_direction", "faster", "slower", "changed_share"):
    w = v.dropna(subset=[x]); rho, p = spearmanr(w[x], w.dlog2_protein_per_mrna)
    T.append(dict(kind="test", test=f"Spearman {x} vs delta log2 (protein / mRNA)", n=len(w), statistic=rho, p=p))
for a_, b_ in (("more faster", "more slower"), ("no local change", "more faster"), ("no local change", "more slower")):
    a, b = v[v.cls == a_].dlog2_protein_per_mrna, v[v.cls == b_].dlog2_protein_per_mrna
    T.append(dict(kind="test", test=f"Mann-Whitney delta log2 (protein / mRNA): {a_} vs {b_}", n=len(a) + len(b), statistic=a.median() - b.median(),
                  p=mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan, detail=f"medians {a.median():.3f} ({len(a)}) vs {b.median():.3f} ({len(b)})"))
for x in ("net_direction", "faster", "slower"):
    w = G.dropna(subset=[x, "dlog2_protein_per_ribosome"]); rho, p = spearmanr(w[x], w.dlog2_protein_per_ribosome)
    T.append(dict(kind="test", test=f"Spearman {x} vs delta log2 (protein per ribosome)", n=len(w), statistic=rho, p=p))
w = G.dropna(subset=["dlog2_protein_per_ribosome"]); a, b = w[w.cls == "more faster"].dlog2_protein_per_ribosome, w[w.cls == "more slower"].dlog2_protein_per_ribosome
T.append(dict(kind="test", test="Mann-Whitney delta log2 (protein per ribosome): more faster vs more slower", n=len(a) + len(b), statistic=a.median() - b.median(),
              p=mannwhitneyu(a, b).pvalue, detail=f"medians {a.median():.3f} ({len(a)}) vs {b.median():.3f} ({len(b)})"))
w = G.dropna(subset=["net_direction", "fp_per_codon"]); rho, p = spearmanr(w.net_direction, w.fp_per_codon)
T.append(dict(kind="test", test="Spearman net_direction vs footprints per codon", n=len(w), statistic=rho, p=p))
T.append(dict(kind="test", test="direction check: Spearman protein vs RNA log2 fold change, all genes", n=len(both), statistic=rho0, p=p0))
T = pd.DataFrame(T)
S = reg.assign(kind="site", relpos=reg.site.astype(float) / reg.gene.map(gk.set_index("gene").codons.astype(float)))[["kind", "gene", "site", "relpos", "direction"]]
pd.concat([G, T, S], ignore_index=True).to_csv("KS2059SitesProteinRnaSelected_092.csv", index=False)
# table (user, 2026-10-06): the 15 genes of 092b (genes with a counted local change) with the most footprints per codon
top = G[G.regions > 0].assign(codons=G.gene.map(gk.set_index("gene").codons.astype(int))).sort_values("fp_per_codon", ascending=False).head(15)
top = top[["gene", "codons", "fp_per_codon", "faster", "slower", "net_direction", "rna_log2FC", "protein_log2FC", "dlog2_protein_per_mrna", "rpf_log2FC", "dlog2_protein_per_ribosome", "er"]]
top.round(3).to_csv("KS2059SitesProteinRnaSelected_092TopFootprints.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)
print(top.round(2).to_string(index=False))
print(G.cls.value_counts().to_dict(), "| with protein and RNA:", len(v))
print(T.round(4).to_string(index=False))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("KS2059SitesProteinRnaSelected_092.csv", low_memory=False); g = d[d.kind == "gene"].dropna(subset=["dlog2_protein_per_mrna"]); t = d[d.kind == "test"].set_index("test")
cm = 1 / 2.54; fig, ax = plt.subplots(1, 2, figsize=(10 * cm, 5.5 * cm), gridspec_kw=dict(width_ratios=[1.6, 1]), sharey=True)
w = g.dropna(subset=["net_direction"]); er = w.er.astype(str) == "True"
ax[0].scatter(w.net_direction[~er], w.dlog2_protein_per_mrna[~er], s=5, lw=0, color="0.45", label="other genes")
ax[0].scatter(w.net_direction[er], w.dlog2_protein_per_mrna[er], s=5, lw=0, color="C1", label="ER genes")
ax[0].axhline(0, color="0.8", lw=0.4); ax[0].axvline(0, color="0.8", lw=0.4)
rho, p = t.loc["Spearman net_direction vs delta log2 (protein / mRNA)", ["statistic", "p"]]
ax[0].set_title(f"Spearman {rho:.2f}, p {p:.2g}, {len(w)} genes", fontsize=6)
ax[0].set_xlabel("local changes with Nox4:\n(faster − slower) / all"); ax[0].set_ylabel("change of protein per mRNA,\nlog2 (Nox4 / control)")
cls = ["no local change", "more faster", "balanced", "more slower"]; data = [g[g.cls == c].dlog2_protein_per_mrna for c in cls]
ax[1].boxplot(data, widths=0.6, showfliers=False, medianprops=dict(color="k", lw=0.8), boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
for i, x in enumerate(data):
    ax[1].scatter(np.full(len(x), i + 1) + np.random.default_rng(i).uniform(-0.18, 0.18, len(x)), x, s=2, lw=0, color="0.6")
ax[1].set_xticks(range(1, 5)); ax[1].set_xticklabels([f"{c.replace(' ', chr(10), 1)}\n({len(x)})" for c, x in zip(cls, data)], fontsize=5.5)
ax[1].axhline(0, color="0.8", lw=0.4)
ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=2, frameon=False, fontsize=5.5, borderaxespad=0.2, markerscale=2)
plt.tight_layout(pad=0.3); fig.savefig("KS2059SitesProteinRnaSelected_092a.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
PB = r"""
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("KS2059SitesProteinRnaSelected_092.csv", low_memory=False)
g = d[(d.kind == "gene") & (d.regions.astype(float) > 0)].copy(); s = d[d.kind == "site"]
g = g.sort_values(["net_direction", "regions"], ascending=[False, False]).reset_index(drop=True); y = dict(zip(g.gene, range(len(g))))
empty = int(((d.kind == "gene") & (d.regions.astype(float) == 0)).sum()); er = g.er.astype(str) == "True"
cols = [("net_direction", "net direction\n(faster − slower) / all", (-1.05, 1.05)), ("fp_per_codon", "footprints\nper codon", None),
        ("dlog2_protein_per_mrna", "protein per mRNA,\nlog2 Nox4 / control", None), ("dlog2_protein_per_ribosome", "protein per ribosome,\nlog2 Nox4 / control", None)]
cm = 1 / 2.54; fig, ax = plt.subplots(1, 5, figsize=(17 * cm, 12 * cm), sharey=True, gridspec_kw=dict(width_ratios=[3.2, 1, 1, 1, 1], wspace=0.12))
for direction, c in (("faster with Nox4", "C0"), ("slower with Nox4", "C3")):
    v = s[(s.direction == direction) & s.gene.isin(y)]
    ax[0].plot(v.relpos, v.gene.map(y), "|", ms=2.2, mew=0.6, color=c, label=f"{direction} ({len(v)} regions)")
e = [y[x] for x in g.gene[er]]; ax[0].plot(np.full(len(e), -0.035), e, "s", ms=1.2, color="C1", clip_on=False, label="ER gene")
ax[0].set_xlim(0, 1); ax[0].set_ylim(len(g) - 0.5, -0.5); ax[0].set_yticks([]); ax[0].set_xlabel("position along the CDS\n(start = 0, stop = 1)")
ax[0].set_ylabel(f"{len(g)} genes with local changes, ordered by net direction\n(not shown: {empty} genes without a counted change)", fontsize=6)
for a, (c, lab, lim) in zip(ax[1:], cols):
    x = g[c].astype(float); col = np.where(x > 0, "C0", np.where(x < 0, "C3", "0.6")) if c != "fp_per_codon" else "0.5"
    a.barh(range(len(g)), x.fillna(0), height=1.0, color=col, lw=0); a.axvline(0, color="k", lw=0.4)
    a.set_xlabel(lab, fontsize=6); a.tick_params(axis="x", labelsize=6)
    if lim:
        a.set_xlim(*lim)
    else:
        q = np.nanpercentile(np.abs(x), 99); a.set_xlim((0, 1.05 * np.nanmax(x)) if c == "fp_per_codon" else (-1.05 * q, 1.05 * q))
ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=6, borderaxespad=0.2, markerscale=2)
fig.savefig("KS2059SitesProteinRnaSelected_092b.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
"""
for lab, code, desc in (("a", PA, "Net direction of the local elongation-rate changes with Nox4 per gene against the change of protein per mRNA (KS2064 protein log2 fold change minus KS2059 RNA log2 fold change)"),
                        ("b", PB, "Local elongation-rate changes with Nox4 along the CDS for the KS2059 genes with local changes, ordered by net direction, with per gene the net direction, footprints per codon, the change of protein per mRNA and the change of protein per ribosome; ER genes marked")):
    exec(compile(code, lab, "exec"), {})
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
              cells=[dict(cell_type="markdown", id="m", metadata={}, source=[f"# KS2059SitesProteinRnaSelected_092{lab}\n", f"{desc}. Plots from `KS2059SitesProteinRnaSelected_092.csv` (made by `KS2059SitesProteinRnaSelected_092.py`)."]),
                     dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in code.strip("\n").split("\n")])])
    json.dump(nb, open(f"KS2059SitesProteinRnaSelected_092{lab}.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figures and notebooks written")
