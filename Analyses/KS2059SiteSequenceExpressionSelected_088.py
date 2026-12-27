"""088: sequence features of the local Nox4 changes in KS2059 (as 081 for GSE141013) and their link to the RNA and protein changes
(as 082).

Why (goal of Paper 1: collect the local changes over the population of mRNAs, postulate a reason, and see whether the RNA expression
profile confirms it; user 2026-10-04: Nox4 / ER H2O2 hypothesis).
Sites: every counted region of 087 (capture regions excluded) gives one site, its lowest-FDR codon (P site); E = codon before,
A = codon after. Background: every codon of the same genes tested in 087 at single-codon resolution and outside any region.
Features and tests as 081: amino acid at E, P, A (Fisher's exact test, odds ratio) and counts of proline, positive (K, R), negative
(D, E) and aromatic (F, W, Y) residues within +-5 codons (Mann-Whitney), BH FDR per site class (faster / slower with Nox4).
Sequence: CDS of the principal transcript (047 export) from GENCODE v46 pc_transcripts.
Per gene (as 082): counted regions, faster and slower with Nox4, net direction (faster - slower) / all; RNA change Nox4 vs control
from the paired DESeq2 of the KS2059 RNA pipeline (KS2059RNASeq/results/DE_TvsE_paired.csv: log2FoldChange, padj, blocked on
collection date); protein change from KS2064 (KS2059RiboSeq/results/KS2064ProteinDE.csv: log2FC_limma of the facility, else
log2FC, FDR_limma); ER gene (location ER, Golgi or secreted). Tests: Spearman of the net direction with the RNA and the protein
log2 fold change; Mann-Whitney of RNA and protein change between genes with more faster and genes with more slower sites.
Outputs: KS2059SiteSequenceExpressionSelected_088.csv (kind site, aa, window, gene, test), figures _088a (amino-acid enrichment) and _088b
(net direction against RNA and protein change), notebooks.
"""
import gzip, json, os
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
RS = "Ribomodel/RiboSeq"
FA = f"{RS}/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
CODE = {a + b + c: aa for (a, b, c), aa in zip([(x, y, z) for x in "TCAG" for y in "TCAG" for z in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
AAS = "ACDEFGHIKLMNPQRSTVWY"


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


d87 = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False)
reg = d87[d87.kind == "region"]; cnt = reg[reg.counted.astype(str) == "True"]
pos = d87[(d87.kind == "position") & (d87.determinant == "log2 lambda") & (d87.resolution == 1)]
gk = d87[d87.kind == "gene"]
tx = pd.read_csv("KS2059GenomeProfiles_047.csv", usecols=["gene", "principal_ENST", "principal_complete"]).query("principal_complete").drop_duplicates("gene").set_index("gene").principal_ENST.to_dict()
need = {tx[g].split(".")[0]: g for g in set(pos.gene)}; cds = {}
with gzip.open(FA, "rt") as h:
    name, seq = None, []
    for line in h:
        if line.startswith(">"):
            if name:
                cds[name[0]] = "".join(seq)[name[1]:name[2]]
            f = line[1:].split("|"); e = f[0].split(".")[0]; name = None; seq = []
            if e in need:
                c = [x for x in f if x.startswith("CDS:")][0][4:].split("-"); name = (need[e], int(c[0]) - 1, int(c[1]))
        elif name:
            seq.append(line.strip())
    if name:
        cds[name[0]] = "".join(seq)[name[1]:name[2]]
aa = {g: [CODE.get(s[i:i + 3], "X") for i in range(0, len(s) - 2, 3)] for g, s in cds.items()}
S = pd.DataFrame([dict(kind="site", gene=r.gene, codon=int(r.site), direction=r.direction, E=aa[r.gene][int(r.site) - 1], P=aa[r.gene][int(r.site)],
                       A=aa[r.gene][int(r.site) + 1], window="".join(aa[r.gene][int(r.site) - 5:int(r.site) + 6])) for r in cnt.itertuples() if r.gene in aa])
inreg = {(r.gene, c) for r in reg.itertuples() for c in range(int(r.start), int(r.end) + 1)}
bg = [(g, int(i)) for g, i in zip(pos.gene, pos.start) if g in aa and (g, int(i)) not in inreg and 6 <= int(i) < len(aa[g]) - 6]
B = pd.DataFrame([dict(E=aa[g][i - 1], P=aa[g][i], A=aa[g][i + 1], window="".join(aa[g][i - 5:i + 6])) for g, i in bg])
rows = []
for cls in ("faster with Nox4", "slower with Nox4"):
    s = S[S.direction == cls]; tests = []
    for site in ("E", "P", "A"):
        for x in AAS:
            a_, b_ = int((s[site] == x).sum()), int((s[site] != x).sum()); c_, d_ = int((B[site] == x).sum()), int((B[site] != x).sum())
            tests.append(dict(kind="aa", sites=cls, site=site, amino_acid=x, count=a_, n=len(s), share=a_ / max(len(s), 1), background_share=c_ / max(len(B), 1),
                              odds_ratio=(a_ + 0.5) * (d_ + 0.5) / ((b_ + 0.5) * (c_ + 0.5)), p=fisher_exact([[a_, b_], [c_, d_]])[1]))
    for nm, grp in (("proline", "P"), ("positive K R", "KR"), ("negative D E", "DE"), ("aromatic F W Y", "FWY")):
        f = lambda w: sum(ch in grp for ch in w); xs, xb = s.window.map(f), B.window.map(f)
        tests.append(dict(kind="window", sites=cls, site="window -5..+5", amino_acid=nm, n=len(s), share=xs.mean(), background_share=xb.mean(),
                          odds_ratio=(xs.mean() + 0.05) / (xb.mean() + 0.05), p=mannwhitneyu(xs, xb).pvalue if len(xs) else 1.0))
    for t, q in zip(tests, bh([t["p"] for t in tests])):
        t["fdr"] = q; rows.append(t)
R = pd.DataFrame(rows)
# per gene: RNA and protein
rna = pd.read_csv(f"{RS}/KS2059RNASeq/results/DE_TvsE_paired.csv").dropna(subset=["SYMBOL"]).drop_duplicates("SYMBOL").set_index("SYMBOL")
pro = pd.read_csv(f"{RS}/KS2059RiboSeq/results/KS2064ProteinDE.csv").dropna(subset=["Genes"])
pro = pro.assign(gene=pro.Genes.astype(str).str.split(";").str[0]).drop_duplicates("gene").set_index("gene")
G = []
for g in gk.gene:
    r = cnt[cnt.gene == g]; fa, sl = int((r.direction == "faster with Nox4").sum()), int((r.direction == "slower with Nox4").sum())
    pl = pro.log2FC_limma.get(g, np.nan) if "log2FC_limma" in pro else np.nan
    if not np.isfinite(pl):
        pl = pro.log2FC.get(g, np.nan)
    G.append(dict(kind="gene", gene=g, er=str(gk[gk.gene == g].er.iloc[0]) == "True", regions=fa + sl, faster=fa, slower=sl,
                  net_direction=(fa - sl) / (fa + sl) if fa + sl else np.nan, rna_log2FC=rna.log2FoldChange.get(g, np.nan), rna_padj=rna.padj.get(g, np.nan),
                  protein_log2FC=pl, protein_fdr=pro.FDR_limma.get(g, np.nan) if "FDR_limma" in pro else np.nan))
G = pd.DataFrame(G); T = []
for y in ("rna_log2FC", "protein_log2FC"):
    v = G[["net_direction", y]].dropna()
    rho, p = spearmanr(v.net_direction, v[y]) if len(v) > 3 else (np.nan, np.nan)
    T.append(dict(kind="test", test=f"Spearman net direction vs {y}", n=len(v), statistic=rho, p=p))
    a, b = G[G.net_direction > 0][y].dropna(), G[G.net_direction < 0][y].dropna()
    T.append(dict(kind="test", test=f"{y}: more faster vs more slower sites (Mann-Whitney)", n=len(a) + len(b), statistic=a.median() - b.median(),
                  p=mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan))
v = G[["regions", "er"]]; a, b = v[v.er].regions, v[~v.er].regions
T.append(dict(kind="test", test="regions per gene: ER vs other (Mann-Whitney)", n=len(v), statistic=a.median() - b.median(), p=mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan))
pd.concat([S, R, G, pd.DataFrame(T)], ignore_index=True).to_csv("KS2059SiteSequenceExpressionSelected_088.csv", index=False)
pd.set_option("display.width", 220)
print(f"genes {len(G)}; sites faster {int((S.direction == 'faster with Nox4').sum())}, slower {int((S.direction == 'slower with Nox4').sum())}; background {len(B)}")
print(R[R.p < 0.05].sort_values("p")[["sites", "site", "amino_acid", "count", "share", "background_share", "odds_ratio", "p", "fdr"]].round(3).to_string(index=False))
print(pd.DataFrame(T).round(3).to_string(index=False))
print(f"RNA changed (padj < 0.05): {int((G.rna_padj < 0.05).sum())} of {int(G.rna_padj.notna().sum())}; protein measured: {int(G.protein_log2FC.notna().sum())}")

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("KS2059SiteSequenceExpressionSelected_088.csv", low_memory=False); r = d[d.kind == "aa"]; AAS = "ACDEFGHIKLMNPQRSTVWY"
cm = 1 / 2.54; fig, ax = plt.subplots(1, 2, figsize=(9.3 * cm, 6.5 * cm), sharey=True)
for a, cls in zip(ax, ["faster with Nox4", "slower with Nox4"]):
    v = r[r.sites == cls]; M = np.full((20, 3), np.nan); Q = np.ones((20, 3))
    for j, site in enumerate("EPA"):
        w = v[v.site == site].set_index("amino_acid"); M[:, j] = np.log2(w.loc[list(AAS), "odds_ratio"]); Q[:, j] = w.loc[list(AAS), "fdr"]
    im = a.imshow(M, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    for i in range(20):
        for j in range(3):
            if Q[i, j] < 0.1:
                a.text(j, i, "*", ha="center", va="center", fontsize=7)
    a.set_title(f"{cls} ({int(v.n.iloc[0])} sites)", fontsize=6.5); a.set_xticks(range(3)); a.set_xticklabels(["E", "P", "A"])
    a.set_yticks(range(20)); a.set_yticklabels(list(AAS), fontsize=6)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("log2 odds ratio\nagainst background", fontsize=6); cb.ax.tick_params(labelsize=6)
fig.text(0.01, -0.01, "* FDR < 0.1 (Fisher's exact test, Benjamini-Hochberg)", fontsize=5.5)
fig.savefig("KS2059SiteSequenceExpressionSelected_088a.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
PB = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("KS2059SiteSequenceExpressionSelected_088.csv", low_memory=False); g = d[d.kind == "gene"]; t = d[d.kind == "test"].set_index("test")
cm = 1 / 2.54; fig, ax = plt.subplots(1, 2, figsize=(10 * cm, 5.5 * cm), sharey=True)
for a, y, lab in zip(ax, ["rna_log2FC", "protein_log2FC"], ["RNA, log2 Nox4 / control", "protein (KS2064), log2 Nox4 / control"]):
    v = g.dropna(subset=["net_direction", y]); er = v.er.astype(str) == "True"
    a.scatter(v[y][~er], v.net_direction[~er], s=5, color="0.5", lw=0, label="other genes"); a.scatter(v[y][er], v.net_direction[er], s=5, color="C1", lw=0, label="ER genes")
    a.axhline(0, color="0.8", lw=0.4); a.axvline(0, color="0.8", lw=0.4); a.set_xlabel(lab, fontsize=6)
    rho, p = t.loc[f"Spearman net direction vs {y}", ["statistic", "p"]]
    a.set_title(f"Spearman {rho:.2f}, p {p:.2g}, {len(v)} genes", fontsize=6)
ax[0].set_ylabel("local changes with Nox4:\n(faster - slower) / all")
ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=2, frameon=False, fontsize=5.5, borderaxespad=0.2, markerscale=2)
plt.tight_layout(pad=0.3); fig.savefig("KS2059SiteSequenceExpressionSelected_088b.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
for lab, code, desc in (("a", PA, "Amino-acid enrichment at the E, P and A sites of the local changes with Nox4 (KS2059)"),
                        ("b", PB, "Net direction of the local changes with Nox4 per gene against its RNA and protein change")):
    exec(compile(code, lab, "exec"), {})
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
              cells=[dict(cell_type="markdown", id="m", metadata={}, source=[f"# KS2059SiteSequenceExpressionSelected_088{lab}\n", f"{desc}. Plots from `KS2059SiteSequenceExpressionSelected_088.csv` (made by `KS2059SiteSequenceExpressionSelected_088.py`)."]),
                     dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in code.strip("\n").split("\n")])])
    json.dump(nb, open(f"KS2059SiteSequenceExpressionSelected_088{lab}.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figures and notebooks written")
