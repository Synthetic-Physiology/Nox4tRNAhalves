"""137 — Codon groups by tRNA anticodon modification (108), rerun on the random mRNA sets (128/129).

Same test as 108 (A site, change of log2 λ, perturbed − control): t6A37 ANN codons vs all others; Ser AGY vs UCN; Arg AGR vs CGN; t6A37 without
Ser and Arg; mcm5s2U34 NAA (AAA, CAA, GAA) vs NAG; queuosine Q34 GAY/AAY/CAY/UAY vs all other codons. Pooled Mann-Whitney and per-gene paired
difference (Wilcoxon, genes with >= 3 positions in each group), gene-median difference with bootstrap SE (1,000 resamples of genes).
The enzyme RNA part of 108 is gene expression, independent of the mRNA set, and is not rerun.
Positions from the shared preparation in CodonTestsRandom_136.py (exec of its first part, as 108 did with 103). Output: TrnaModificationRandom_137.csv/.log.
"""
import os
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
exec(open("CodonTestsRandom_136.py", encoding="utf-8").read().split("# ---- end of shared preparation")[0])
log = open("TrnaModificationRandom_137.log", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()
OUT = []
GROUPS = {
    "t6A37: ANN codons vs all other codons": (lambda c: c[0] == "A", lambda c: c[0] != "A"),
    "t6A37 vs i6A37 within Ser: AGY vs UCN": (lambda c: c in ("AGT", "AGC"), lambda c: c.startswith("TC")),
    "t6A37 within Arg: AGR vs CGN": (lambda c: c in ("AGA", "AGG"), lambda c: c.startswith("CG")),
    "t6A37 excluding Ser and Arg: ANN vs other codons": (lambda c: c[0] == "A" and CODE[c] not in "SR", lambda c: c[0] != "A" and CODE[c] not in "SR"),
    "mcm5s2U34: AAA, CAA, GAA vs AAG, CAG, GAG": (lambda c: c in ("AAA", "CAA", "GAA"), lambda c: c in ("AAG", "CAG", "GAG")),
    "queuosine Q34: GAY, AAY, CAY, UAY vs all other codons": (lambda c: c[1] == "A" and c[2] in "TC" and c[0] in "GACT" and CODE[c] in "DNHY", lambda c: not (CODE[c] in "DNHY")),
}
for n, p in P.items():
    for name, (fa, fb) in GROUPS.items():
        a = p[p.cA.map(fa)]; b = p[p.cA.map(fb)]
        gd = pd.concat([a.groupby("gene").difference.mean().rename("a"), b.groupby("gene").difference.mean().rename("b")], axis=1).dropna()
        gd = gd[(a.groupby("gene").size().reindex(gd.index) >= 3) & (b.groupby("gene").size().reindex(gd.index) >= 3)]
        OUT.append(dict(kind="codon_group", data=n, test=name, n_a=len(a), n_b=len(b), mean_a=a.difference.mean(), mean_b=b.difference.mean(),
                        diff=a.difference.mean() - b.difference.mean(), diff_se=np.sqrt(a.difference.var() / len(a) + b.difference.var() / len(b)), p=mannwhitneyu(a.difference, b.difference).pvalue,
                        n_genes=len(gd), gene_median_diff=(gd.a - gd.b).median(), p_genes=wilcoxon(gd.a - gd.b).pvalue,
                        gene_median_se=np.std([np.median(np.random.default_rng(108 + b_).choice((gd.a - gd.b).values, len(gd))) for b_ in range(1000)], ddof=1)))
R = pd.DataFrame(OUT)
old = pd.read_csv("TrnaModificationCodonTestSelected_108.csv"); old = old[old.kind == "codon_group"].set_index(["data", "test"])
for c in ("diff", "p", "gene_median_diff", "gene_median_se", "p_genes", "n_genes"):
    R[f"selected_{c}"] = [old[c].get((d, t), np.nan) for d, t in zip(R.data, R.test)]
R.to_csv("TrnaModificationRandom_137.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 60)
say("Selected (108) -> Random (137); diff = pooled mean difference group a − group b of the change of log2 λ; gene = per-gene paired difference")
say(R[["data", "test", "selected_diff", "diff", "diff_se", "selected_p", "p", "selected_gene_median_diff", "selected_gene_median_se", "gene_median_diff", "gene_median_se", "selected_p_genes", "p_genes", "n_genes"]].round(5).to_string(index=False))
log.close()
