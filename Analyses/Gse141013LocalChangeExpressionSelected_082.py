"""082: link of the local changes of the elongation rate (080/081) to the RNA expression changes of the same cells (U251 T24 vs T0).

Why (goal of Paper 1, user 2026-10-01): find or postulate the reason for the local changes and see whether the RNA expression
profile confirms it. First step: per gene, the local changes (counted regions of 080, capture artefacts excluded) against the
gene's RNA expression change.
Per gene (genes with all 10 production fits): number of counted regions, faster and slower at T24, the net direction
(faster - slower) / (faster + slower), the number of slower sites with an acidic window (at least 3 D or E within +-5 codons, the
081 feature); RNA expression change U251 T24 vs T0 from 058 (DESeq2, layer rna: log2 fold change, adjusted p), and where present
the footprint (rpf) and translational efficiency (te) layers.
Tests: Spearman correlation of the net direction and of the number of regions with the RNA log2 fold change; Mann-Whitney of the RNA
log2 fold change between genes with more faster and genes with more slower sites.
Outputs: Gse141013LocalChangeExpressionSelected_082.csv (one row per gene, kind gene; kind test), figure _082a (net direction of the local
changes against the RNA expression change per gene) with its notebook.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
reg = pd.read_csv("Gse141013LocalChangeSelected_080Regions.csv"); reg = reg[reg.counted]
pos = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False)
genes = sorted(pos[pos.kind == "position"].gene.unique())
site = pd.read_csv("Gse141013SiteSequenceSelected_081.csv", low_memory=False); site = site[site.kind == "site"]
site["acidic"] = site.window.astype(str).map(lambda w: sum(c in "DE" for c in w)) >= 3
ex = pd.read_csv("Gse141013ExpressionChange_058.csv", low_memory=False)
ex = ex[ex.contrast == "U251_T24vsT0"]
rows = []
for g in genes:
    r = reg[reg.gene == g]; f, s = int((r.direction == "faster at T24").sum()), int((r.direction == "slower at T24").sum())
    st = site[(site.gene == g) & (site.direction == "slower at T24")]
    row = dict(kind="gene", gene=g, regions=f + s, faster=f, slower=s, net_direction=(f - s) / (f + s) if f + s else np.nan,
               slower_acidic=int(st.acidic.sum()))
    for layer in ("rna", "rpf", "te"):
        e = ex[(ex.gene == g) & (ex.layer == layer)]
        row[f"{layer}_log2FC"] = float(e.log2FC.iloc[0]) if len(e) else np.nan
        row[f"{layer}_padj"] = float(e.padj.iloc[0]) if len(e) else np.nan
    rows.append(row)
G = pd.DataFrame(rows)
tests = []
for x in ("net_direction", "regions"):
    v = G[[x, "rna_log2FC"]].dropna()
    rho, p = spearmanr(v[x], v.rna_log2FC) if len(v) > 3 else (np.nan, np.nan)
    tests.append(dict(kind="test", test=f"Spearman {x} vs RNA log2FC", n=len(v), statistic=rho, p=p))
a, b = G[G.net_direction > 0].rna_log2FC.dropna(), G[G.net_direction < 0].rna_log2FC.dropna()
p = mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan
tests.append(dict(kind="test", test="RNA log2FC: more faster vs more slower sites (Mann-Whitney)", n=len(a) + len(b), statistic=a.median() - b.median(), p=p))
out = pd.concat([G, pd.DataFrame(tests)], ignore_index=True); out.to_csv("Gse141013LocalChangeExpressionSelected_082.csv", index=False)
pd.set_option("display.width", 220)
print(G[["gene", "regions", "faster", "slower", "net_direction", "slower_acidic", "rna_log2FC", "rna_padj", "te_log2FC", "te_padj"]].round(3).to_string(index=False))
print(pd.DataFrame(tests).round(3).to_string(index=False))
print("genes with significant RNA change (padj < 0.05):", int((G.rna_padj < 0.05).sum()), "of", len(G), "| up:", int(((G.rna_padj < 0.05) & (G.rna_log2FC > 0)).sum()), "down:", int(((G.rna_padj < 0.05) & (G.rna_log2FC < 0)).sum()))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("Gse141013LocalChangeExpressionSelected_082.csv", low_memory=False); g = d[d.kind == "gene"].dropna(subset=["net_direction", "rna_log2FC"])
sig = g.rna_padj < 0.05; cm = 1 / 2.54
fig, ax = plt.subplots(figsize=(9 * cm, 6.5 * cm))
ax.axhline(0, color="0.7", lw=0.5); ax.axvline(0, color="0.7", lw=0.5)
ax.scatter(g.rna_log2FC[~sig], g.net_direction[~sig], s=6 + 2 * g.regions[~sig], color="0.55", lw=0, label="RNA change not significant")
ax.scatter(g.rna_log2FC[sig], g.net_direction[sig], s=6 + 2 * g.regions[sig], color="C3", lw=0, label="RNA change, padj < 0.05")
for r in g.itertuples():
    ax.annotate(r.gene, (r.rna_log2FC, r.net_direction), fontsize=4.5, xytext=(2, 1), textcoords="offset points", color="0.3")
ax.set_xlabel("RNA expression change T24 vs T0 (log2 fold change, DESeq2)")
ax.set_ylabel("local changes: (faster - slower)\n/ all regions at T24")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=5.5, borderaxespad=0.2, handletextpad=0.2)
plt.tight_layout(pad=0.3); fig.savefig("Gse141013LocalChangeExpressionSelected_082a.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(PA, "a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# Gse141013LocalChangeExpressionSelected_082a\n", "Net direction of the local elongation-rate changes per gene against its RNA expression change (U251 T24 vs T0). Plots from `Gse141013LocalChangeExpressionSelected_082.csv` (made by `Gse141013LocalChangeExpressionSelected_082.py`); point size = number of local-change regions."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("Gse141013LocalChangeExpressionSelected_082a.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
