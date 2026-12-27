"""204 — Queuosine codons split by the third base: C-ending (NAC) against U-ending (NAU), in all three data sets (2026-12-26).

User 2026-12-26: literature reports that in human cells lacking queuosine (Q) "Q accelerates the translation elongation speed of U-ending codons
but slows down C-ending codons" — do Nox4 overexpression and irradiation slow codons that end on C?
Analysis 137 / 199 tested the Q34 codons (GAY, AAY, CAY, UAY) pooled against all other codons. Here the four Q amino acids (Asp, Asn, His, Tyr)
are split by the third codon base. Same positions and measure as 137 / 199: change of the log2 elongation rate (λ) per position, treated − ctl
(positive = faster), at the A site and the P site.
Tests per data set and site, per gene (genes with >= 3 positions in each group; per amino acid >= 2), Wilcoxon on the per-gene differences,
gene median with bootstrap SE (1,000 resamples of genes, seeds 204 + b):
  NAC (GAC, AAC, CAC, UAC) against all non-Q codons; NAU (GAU, AAU, CAU, UAU) against all non-Q codons; NAC against NAU (all four amino acids);
  NAC against NAU within Asp, Asn, His and Tyr.
Data: HEK293 Nox4 overexpression and U251 24 h after 5 Gy from the shared preparation of CodonTestsRandom_136.py; HeLa 1 h and 8 h after
60 µM H2O2 from HelaInterim294Serine_199Positions.csv.gz (294 of 300 mRNAs, preliminary).
Output: QueuosineCodonEnding_204.csv and .log; stops if the csv exists.
Run: python TablesAndScripts/QueuosineCodonEnding_204.py (in Nox4tRNAAnalyses).
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
OUT = "QueuosineCodonEnding_204"
if os.path.exists(f"{OUT}.csv"): sys.exit(f"STOP: {OUT}.csv exists; nothing written.")
# the 129 tables now sit in TablesAndScripts/; the path is patched in the copied preparation, the file itself is not changed
exec(open("TablesAndScripts/CodonTestsRandom_136.py", encoding="utf-8").read().split("# ---- end of shared preparation")[0]
     .replace('"LocalChangeRandomSet_129', '"TablesAndScripts/LocalChangeRandomSet_129'))
log = open(f"{OUT}.log", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()

DATA = {"HEK293 Nox4 OE": P["KS2059"], "U251 24 h": P["GSE141013"]}
hela = pd.read_csv("HelaInterim294Serine_199Positions.csv.gz")
hela = hela[hela.cP.map(lambda c: CODE.get(c, "*") != "*") & hela.cA.map(lambda c: CODE.get(c, "*") != "*")]
DATA["HeLa H2O2 1 h"] = hela[hela.data == "HeLa_1h"]; DATA["HeLa H2O2 8 h"] = hela[hela.data == "HeLa_8h"]

Q = "DNHY"
isQ = lambda c: CODE[c] in Q
nac = lambda c: isQ(c) and c[2] == "C"
nau = lambda c: isQ(c) and c[2] == "T"
other = lambda c: not isQ(c)
TESTS = [("NAC vs non-Q codons", nac, other, 3), ("NAU vs non-Q codons", nau, other, 3), ("NAC vs NAU (D, N, H, Y)", nac, nau, 3)]
for a, nm in (("D", "Asp GAC vs GAU"), ("N", "Asn AAC vs AAU"), ("H", "His CAC vs CAU"), ("Y", "Tyr UAC vs UAU")):
    TESTS.append((nm, (lambda c, a=a: CODE[c] == a and c[2] == "C"), (lambda c, a=a: CODE[c] == a and c[2] == "T"), 2))

rows = []
for n, p in DATA.items():
    say(f"{n}: {p.gene.nunique()} genes, {len(p)} positions")
    for site, col in (("A", "cA"), ("P", "cP")):
        for name, fa, fb, mn in TESTS:
            a = p[p[col].map(fa)]; b = p[p[col].map(fb)]
            gd = pd.concat([a.groupby("gene").difference.mean().rename("a"), b.groupby("gene").difference.mean().rename("b")], axis=1).dropna()
            gd = gd[(a.groupby("gene").size().reindex(gd.index) >= mn) & (b.groupby("gene").size().reindex(gd.index) >= mn)]
            d = (gd.a - gd.b).values
            r = dict(data=n, site=site, test=name, n_genes=len(d), n_a=len(a), n_b=len(b), mean_a=a.difference.mean(), mean_b=b.difference.mean(),
                     gene_median_diff=np.median(d), gene_median_se=np.std([np.median(np.random.default_rng(204 + k).choice(d, len(d))) for k in range(1000)], ddof=1),
                     gene_mean_diff=d.mean(), gene_mean_se=d.std(ddof=1) / np.sqrt(len(d)), share_higher=(d > 0).mean(), p_genes=wilcoxon(d).pvalue)
            rows.append(r)
            say(f"  {site} site  {name:26s} median {r['gene_median_diff']:+.3f} ± {r['gene_median_se']:.3f}  mean {r['gene_mean_diff']:+.3f} ± {r['gene_mean_se']:.3f}  "
                f"{100 * r['share_higher']:.0f} % higher  n {r['n_genes']}  p {r['p_genes']:.2g}")
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
say(f"written {OUT}.csv {len(rows)} rows")
log.close()
