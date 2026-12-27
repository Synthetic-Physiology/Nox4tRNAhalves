"""199 interim (2026-12-26) — Codon groups by tRNA anticodon modification for HeLa, 1 h and 8 h after 60 µM H2O2 against 0 h, for Figure 3D.

User 2026-12-26: "Please use what we have and prepare the new figure.pptx". Figure 3D shows the codon-group tests of 137 for HEK293 (Nox4
overexpression) and U251 (irradiation); the author note of the deck said HeLa would be added once the HeLa fits (analysis 199) are in.
5,360 of 5,400 fits are done; 294 of the 300 random HeLa mRNAs have all 18 fits (AKAP12, MSH6, NUP160, SMC4, SPTAN1, TOP2A still running).
Test, copied from TrnaModificationRandom_137.py: A-site codon, change of log2 elongation rate (λ) per position, treated − control; group
against comparison codons; pooled Mann-Whitney; per gene the mean of each group (genes with >= 3 positions in each), Wilcoxon on the per-gene
differences, gene-median difference with bootstrap SE (1,000 resamples of genes, seeds 108 + b).
Positions: HelaInterim294Serine_199Positions.csv.gz (local test of 129, capture-only regions left out, 16 <= i < L - 6; as 136).
Output: HelaInterim294CodonGroups_199.csv (kind codon_group; data HeLa_1h, HeLa_8h) and .log; stops if the csv exists.
Run: python TablesAndScripts/HelaInterim294CodonGroups_199.py (in Nox4tRNAAnalyses).
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
OUT = "HelaInterim294CodonGroups_199"
if os.path.exists(f"{OUT}.csv"): sys.exit(f"STOP: {OUT}.csv exists; nothing written.")
CODE = {a + b + c: x for (a, b, c), x in zip([(p, q, r) for p in "TCAG" for q in "TCAG" for r in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
log = open(f"{OUT}.log", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()
GROUPS = {
    "t6A37: ANN codons vs all other codons": (lambda c: c[0] == "A", lambda c: c[0] != "A"),
    "t6A37 vs i6A37 within Ser: AGY vs UCN": (lambda c: c in ("AGT", "AGC"), lambda c: c.startswith("TC")),
    "t6A37 within Arg: AGR vs CGN": (lambda c: c in ("AGA", "AGG"), lambda c: c.startswith("CG")),
    "t6A37 excluding Ser and Arg: ANN vs other codons": (lambda c: c[0] == "A" and CODE[c] not in "SR", lambda c: c[0] != "A" and CODE[c] not in "SR"),
    "mcm5s2U34: AAA, CAA, GAA vs AAG, CAG, GAG": (lambda c: c in ("AAA", "CAA", "GAA"), lambda c: c in ("AAG", "CAG", "GAG")),
    "queuosine Q34: GAY, AAY, CAY, UAY vs all other codons": (lambda c: c[1] == "A" and c[2] in "TC" and c[0] in "GACT" and CODE[c] in "DNHY", lambda c: not (CODE[c] in "DNHY")),
}
pos = pd.read_csv("HelaInterim294Serine_199Positions.csv.gz")
pos = pos[pos.cP.map(lambda c: CODE.get(c, "*") != "*") & pos.cA.map(lambda c: CODE.get(c, "*") != "*")]
rows = []
for n, p in pos.groupby("data"):
    say(f"{n}: {p.gene.nunique()} genes, {len(p)} positions")
    for name, (fa, fb) in GROUPS.items():
        a = p[p.cA.map(fa)]; b = p[p.cA.map(fb)]
        gd = pd.concat([a.groupby("gene").difference.mean().rename("a"), b.groupby("gene").difference.mean().rename("b")], axis=1).dropna()
        gd = gd[(a.groupby("gene").size().reindex(gd.index) >= 3) & (b.groupby("gene").size().reindex(gd.index) >= 3)]
        r = dict(kind="codon_group", data=n, test=name, n_a=len(a), n_b=len(b), mean_a=a.difference.mean(), mean_b=b.difference.mean(),
                 diff=a.difference.mean() - b.difference.mean(), diff_se=np.sqrt(a.difference.var() / len(a) + b.difference.var() / len(b)), p=mannwhitneyu(a.difference, b.difference).pvalue,
                 n_genes=len(gd), gene_median_diff=(gd.a - gd.b).median(), p_genes=wilcoxon(gd.a - gd.b).pvalue,
                 gene_median_se=np.std([np.median(np.random.default_rng(108 + b_).choice((gd.a - gd.b).values, len(gd))) for b_ in range(1000)], ddof=1))
        rows.append(r)
        say(f"  {name}: gene median {r['gene_median_diff']:+.3f} ± {r['gene_median_se']:.3f} (n {r['n_genes']} genes), Wilcoxon p {r['p_genes']:.2g}; pooled {r['diff']:+.3f}, Mann-Whitney p {r['p']:.2g}")
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
say(f"written {OUT}.csv {len(rows)} rows")
