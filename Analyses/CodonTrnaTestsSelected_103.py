"""103: codon-level (tRNA) effects on the local elongation rate after irradiation and with Nox4, and the RNA/protein of the tRNA
machinery.

Why (user 2026-10-08: the tRNA and amino-acid perturbations vanished from the Results; Ma et al. 2025 bioRxiv
10.1101/2025.04.17.648825: growth-factor withdrawal stalls ribosomes at specific rare codons through tRNA supply): an effect of
tRNA supply or tRNA modification acts on single codons, so synonymous codons of one amino acid differ; an amino-acid (nascent
chain, peptidyl transfer) effect does not.
Data: per codon the change of the log2 elongation rate (λ), T24 − T0 (080) and Nox4 − control (087), mean of starts, codons 16 to the
last 6, capture regions left out; the codon at the P site (i) and the A site (i + 1).
(a) Synonymous codons: for each amino acid with >= 2 codons, Kruskal-Wallis test of the change between its codons at the A site and
    at the P site; Benjamini-Hochberg false discovery rate (FDR) over amino acids; gene-level check: per gene the mean change per codon
    centred on its amino-acid mean, codons compared by Friedman-free sign counts are not used — instead the Kruskal-Wallis is repeated
    on gene means (one value per gene and codon) to remove the weight of long genes.
(b) Codon rarity: relative synonymous codon usage (RSCU) over all protein-coding genes (longest CDS per gene, GENCODE v46); Spearman
    of the change with the RSCU of the A-site and the P-site codon, pooled and as the median of per-gene Spearman (Wilcoxon).
(c) The stalling codons of Ma et al. (AGA, AAU, AAC, UGU, UGC, CAA, CAG, AAA, AAG, UUC, CCC, AGU, ACA, ACC, ACU) at the A site against
    the other codons of the same amino acids and against all other codons (Mann-Whitney; per-gene paired difference, Wilcoxon).
(d) RNA (058 U251 T24 vs T0; KS2059 DESeq2 paired) and protein (KS2064 limma) of the cytoplasmic aminoacyl-tRNA synthetases and of
    tRNA-modification enzymes; group median against all genes (Mann-Whitney) and genes with adjusted p < 0.05.
Outputs: CodonTrnaTestsSelected_103.csv (kind codon, aa_test, test, gene_set), figure _103a with notebook.
"""
import gzip, json, os
import numpy as np, pandas as pd
from scipy.stats import kruskal, spearmanr, mannwhitneyu, wilcoxon
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); RS = "Ribomodel/RiboSeq"
FA = f"{RS}/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
CODE = {a + b + c: x for (a, b, c), x in zip([(p, q, r) for p in "TCAG" for q in "TCAG" for r in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
MA = {"AGA", "AAT", "AAC", "TGT", "TGC", "CAA", "CAG", "AAA", "AAG", "TTC", "CCC", "AGT", "ACA", "ACC", "ACT"}


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


sel = lambda d: d[(d.kind == "position") & (d.determinant == "log2 lambda") & (d.resolution == 1)][["gene", "start", "difference"]].assign(start=lambda x: x.start.astype(int))
g80 = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False); k87 = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False)
pos = {"GSE141013": sel(g80), "KS2059": sel(k87)}
reg80 = pd.read_csv("Gse141013LocalChangeSelected_080Regions.csv"); reg87 = k87[k87.kind == "region"]
cap = {"GSE141013": reg80[reg80.counted.astype(str) != "True"], "KS2059": reg87[reg87.counted.astype(str) != "True"]}
txg = pd.read_csv("Retired001To035/Gse141013GenomeProfiles_006.csv", usecols=["gene", "principal_ENST", "principal_complete"])
txk = pd.read_csv("KS2059GenomeProfiles_047.csv", usecols=["gene", "principal_ENST", "principal_complete"])
tx = {n: t[t.principal_complete].drop_duplicates("gene").set_index("gene").principal_ENST.to_dict() for n, t in (("GSE141013", txg), ("KS2059", txk))}
need = {}
for n in pos:
    for g in set(pos[n].gene):
        need.setdefault(tx[n][g].split(".")[0], []).append((n, g))
cod = {}; usage = {}; longest = {}
with gzip.open(FA, "rt") as h:
    name, seq, gname, cds = None, [], None, None
    def done():
        if seq and cds:
            s = "".join(seq)[cds[0]:cds[1]]; cs = [s[i:i + 3] for i in range(0, len(s) - 2, 3)]
            if name:
                for k in name:
                    cod[k] = np.array(cs)
            if gname and len(cs) >= 50 and (gname not in longest or len(cs) > len(longest[gname])):
                longest[gname] = cs
    for line in h:
        if line.startswith(">"):
            done(); f = line[1:].split("|"); e = f[0].split(".")[0]; seq = []; name = need.get(e); gname = f[5] if len(f) > 5 else None
            c = [x for x in f if x.startswith("CDS:")]; cds = (int(c[0][4:].split("-")[0]) - 1, int(c[0][4:].split("-")[1])) if c else None
        else:
            seq.append(line.strip())
    done()
for cs in longest.values():
    for c in cs:
        usage[c] = usage.get(c, 0) + 1
aa_cods = {}
for c, a in CODE.items():
    if a != "*":
        aa_cods.setdefault(a, []).append(c)
RSCU = {c: usage.get(c, 0) / (sum(usage.get(x, 0) for x in aa_cods[CODE[c]]) / len(aa_cods[CODE[c]])) for c in CODE if CODE[c] != "*"}
rows = []; P = {}
for n, p in pos.items():
    cs_ = {(r.gene, c) for r in cap[n].itertuples() for c in range(int(r.start), int(r.end) + 1)}
    p = p[p.gene.map(lambda g: (n, g) in cod)].copy()
    p = p[[(g, i) not in cs_ and 16 <= i < len(cod[(n, g)]) - 6 for g, i in zip(p.gene, p.start)]]
    p["cP"] = [cod[(n, g)][i] for g, i in zip(p.gene, p.start)]; p["cA"] = [cod[(n, g)][i + 1] for g, i in zip(p.gene, p.start)]
    p = p[p.cP.map(lambda c: CODE.get(c, "*") != "*") & p.cA.map(lambda c: CODE.get(c, "*") != "*")]
    p["aA"] = p.cA.map(CODE); p["aP"] = p.cP.map(CODE); p["rA"] = p.cA.map(RSCU); p["rP"] = p.cP.map(RSCU); P[n] = p
    for site, cc, ac in (("A", "cA", "aA"), ("P", "cP", "aP")):
        for c, v in p.groupby(cc):
            rows.append(dict(kind="codon", data=n, site=site, codon=c.replace("T", "U"), amino_acid=CODE[c], rscu=RSCU[c], n=len(v), mean_change=v.difference.mean(),
                             se=v.difference.std() / np.sqrt(len(v)), ma_stall=c in MA))
        tests = []
        for a, cl in aa_cods.items():
            if len(cl) < 2:
                continue
            groups = [p.loc[p[cc] == c, "difference"].values for c in cl if (p[cc] == c).sum() > 20]
            gm = p[p[ac] == a].groupby(["gene", cc]).difference.mean().reset_index()
            ggroups = [gm.loc[gm[cc] == c, "difference"].values for c in cl if (gm[cc] == c).sum() > 10]
            tests.append(dict(kind="aa_test", data=n, site=site, amino_acid=a, codons=len(cl), n=int((p[ac] == a).sum()),
                              p=kruskal(*groups).pvalue if len(groups) > 1 else np.nan, p_gene_means=kruskal(*ggroups).pvalue if len(ggroups) > 1 else np.nan))
        for t, q, qg in zip(tests, bh([t["p"] for t in tests]), bh([t["p_gene_means"] for t in tests])):
            t["fdr"] = q; t["fdr_gene_means"] = qg; rows.append(t)
        r_, pp = spearmanr(p[f"r{site}"], p.difference)
        per = [spearmanr(v[f"r{site}"], v.difference)[0] for g, v in p.groupby("gene") if len(v) > 50 and v[f"r{site}"].nunique() > 3]
        per = np.array([x for x in per if np.isfinite(x)])
        rows.append(dict(kind="test", data=n, test=f"codon rarity: Spearman change vs RSCU of the {site}-site codon, pooled", n=len(p), statistic=r_, p=pp))
        rows.append(dict(kind="test", data=n, test=f"codon rarity: per-gene Spearman vs RSCU of the {site}-site codon, median (Wilcoxon)", n=len(per), statistic=np.median(per), p=wilcoxon(per).pvalue))
    inma = p.cA.isin(MA); same_aa = p.aA.isin({CODE[c] for c in MA})
    a1, a2 = p[inma].difference, p[same_aa & ~inma].difference; a3 = p[~inma].difference
    rows.append(dict(kind="test", data=n, test="Ma et al. stalling codons at the A site vs other codons of the same amino acids (Mann-Whitney)", n=len(a1) + len(a2), statistic=a1.mean() - a2.mean(), p=mannwhitneyu(a1, a2).pvalue))
    rows.append(dict(kind="test", data=n, test="Ma et al. stalling codons at the A site vs all other codons (Mann-Whitney)", n=len(a1) + len(a3), statistic=a1.mean() - a3.mean(), p=mannwhitneyu(a1, a3).pvalue))
    gd = p.assign(ma=inma).groupby(["gene", "ma"]).difference.mean().unstack().dropna()
    rows.append(dict(kind="test", data=n, test="Ma et al. stalling codons: per-gene mean difference (stall − other), median (Wilcoxon)", n=len(gd), statistic=(gd[True] - gd[False]).median(), p=wilcoxon(gd[True] - gd[False]).pvalue))
# (d) tRNA machinery
AARS = ["AARS1", "CARS1", "DARS1", "EPRS1", "FARSA", "FARSB", "GARS1", "HARS1", "IARS1", "KARS1", "LARS1", "MARS1", "NARS1", "QARS1", "RARS1", "SARS1", "TARS1", "VARS1", "WARS1", "YARS1"]
MOD = ["ELP1", "ELP2", "ELP3", "ELP4", "ELP5", "ELP6", "CTU1", "CTU2", "URM1", "ALKBH8", "TRMT112", "QTRT1", "QTRT2", "NSUN2", "METTL1", "WDR4", "PUS1", "PUS3", "PUS7", "TRMT1", "TRIT1", "ADAT2", "ADAT3", "TYW1", "TRMT5", "TRMT61A", "TRMT6", "DUS1L", "DUS3L", "TRMT10A", "FTSJ1", "MTO1", "GTPBP3"]
rn = pd.read_csv("Gse141013ExpressionChange_058.csv", low_memory=False); rn = rn[rn.contrast.astype(str).str.contains("U251_T24vsT0") & (rn.layer == "rna")].drop_duplicates("gene").set_index("gene")
ksr = pd.read_csv(f"{RS}/KS2059RNASeq/results/DE_TvsE_paired.csv").dropna(subset=["SYMBOL"]).drop_duplicates("SYMBOL").set_index("SYMBOL")
pro = pd.read_csv(f"{RS}/KS2059RiboSeq/results/KS2064ProteinDE.csv").dropna(subset=["Genes", "log2FC_limma"]); pro = pro.assign(gene=pro.Genes.astype(str).str.split(";").str[0]).drop_duplicates("gene").set_index("gene")
src = {"GSE141013 RNA": (rn.log2FC, rn.padj), "KS2059 RNA": (ksr.log2FoldChange, ksr.padj), "KS2064 protein": (pro.log2FC_limma, pro.FDR_limma)}
for setname, genes in (("aminoacyl-tRNA synthetases", AARS), ("tRNA-modification enzymes", MOD)):
    for sname, (fc, pa) in src.items():
        fc = fc.dropna(); ins = fc.reindex([g for g in genes if g in fc.index]); out = fc.drop(ins.index, errors="ignore")
        sig = [f"{g} {fc[g]:+.2f}" for g in ins.index if pa.get(g, 1) < 0.05]
        rows.append(dict(kind="gene_set", data=sname, gene_set=setname, n=len(ins), median_log2FC=ins.median(), median_all=out.median(),
                         p=mannwhitneyu(ins, out).pvalue if len(ins) > 2 else np.nan, significant=", ".join(sig)))
        for g in ins.index:
            rows.append(dict(kind="gene_set_gene", data=sname, gene_set=setname, gene=g, log2FC=fc[g], padj=pa.get(g, np.nan)))
R = pd.DataFrame(rows); R.to_csv("CodonTrnaTestsSelected_103.csv", index=False)
pd.set_option("display.width", 230); pd.set_option("display.max_colwidth", 120)
print(R[R.kind == "test"][["data", "test", "n", "statistic", "p"]].to_string(index=False))
a = R[R.kind == "aa_test"]; print(a[a.fdr < 0.1][["data", "site", "amino_acid", "n", "p", "fdr", "p_gene_means", "fdr_gene_means"]].to_string(index=False))
print(R[R.kind == "gene_set"][["data", "gene_set", "n", "median_log2FC", "median_all", "p", "significant"]].to_string(index=False))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.titlesize": 7})
d = pd.read_csv("CodonTrnaTestsSelected_103.csv", low_memory=False); cm = 1 / 2.54
fig, ax = plt.subplots(2, 1, figsize=(17 * cm, 11 * cm), sharex=True); col = {"GSE141013": "C3", "KS2059": "C0"}
c = d[(d.kind == "codon") & (d.site == "A")].copy(); order = c[c.data == "GSE141013"].sort_values(["amino_acid", "codon"])[["amino_acid", "codon"]].drop_duplicates()
x = {k: i for i, k in enumerate(order.codon)}
for a, n in zip(ax, ("GSE141013", "KS2059")):
    v = c[c.data == n]; xs = v.codon.map(x)
    a.errorbar(xs, v.mean_change, yerr=v.se, fmt="o", ms=2.5, lw=0.6, capsize=0, color=col[n])
    mm = v[v.ma_stall.astype(str) == "True"]; a.plot(mm.codon.map(x), mm.mean_change, "o", ms=4.5, mfc="none", mec="k", mew=0.6, label="stalling codon in Ma et al. 2025")
    a.axhline(0, color="0.6", lw=0.5, ls="--"); a.set_ylabel(f"{n}\nmean change of log2 λ"); a.legend(loc="lower right", frameon=False, fontsize=6)
    prev = None
    for i, aa in enumerate(order.amino_acid):
        if aa != prev and i > 0:
            a.axvline(i - 0.5, color="0.9", lw=0.4)
        prev = aa
ax[1].set_xticks(range(len(order))); ax[1].set_xticklabels([f"{a_} {c_}" for a_, c_ in zip(order.amino_acid, order.codon)], rotation=90, fontsize=5)
ax[1].set_xlabel("codon in the A site (amino acid, codon)")
plt.tight_layout(pad=0.3); fig.savefig("CodonTrnaTestsSelected_103a.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
'''
exec(compile(PA, "a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# CodonTrnaTestsSelected_103a\n", "Mean change of the log2 elongation rate by the codon in the A site, both data sets, with the stalling codons of Ma et al. 2025 marked. Plots from `CodonTrnaTestsSelected_103.csv` (made by `CodonTrnaTestsSelected_103.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("CodonTrnaTestsSelected_103a.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
