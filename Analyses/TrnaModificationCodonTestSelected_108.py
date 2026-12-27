"""108 — Codon groups defined by tRNA anticodon modifications, after the RNA changes of the modification enzymes (103).

Post hoc test, defined after 103 showed Ser AGY slower than Ser UCN and YRDC (t6A37 pathway) RNA down after irradiation.
Codon groups (A site), by the modification of the decoding tRNA:
  t6A37: tRNAs reading ANN codons (Ile, Met, Thr, Asn, Lys, Ser AGY, Arg AGR). Within amino acid: Ser AGY vs UCN (i6A37, TRIT1), Arg AGR vs CGN.
  mcm5s2U34: tRNA-Lys(UUU), Gln(UUG), Glu(UUC) read AAA, CAA, GAA; compared with AAG, CAG, GAG (tRNAs with C34).
  queuosine Q34: tRNA-Asp, Asn, His, Tyr (GUN) read GAY, AAY, CAY, UAY; compared with all other codons.
Per data set: pooled Mann-Whitney on the per-codon change of log2 λ (T24 − T0, Nox4 − control) and per-gene paired difference (Wilcoxon).
Enzyme RNA: log2FC of the t6A (YRDC, KEOPS), i6A (TRIT1), m3C32 (METTL2A/B, METTL6), mcm5s2U and Q enzymes, both data sets.
"""
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

src = open("CodonTrnaTestsSelected_103.py", encoding="utf-8").read().split("# (d) tRNA machinery")[0]
exec(src)
exec(chr(10).join(l for l in open("CodonTrnaTestsSelected_103.py", encoding="utf-8").read().splitlines() if l.startswith(("rn = ", "ksr = "))))
OUT = []
GROUPS = {
    "t6A37: ANN codons vs all other codons": (lambda c: c[0] == "A", lambda c: c[0] != "A", False),
    "t6A37 vs i6A37 within Ser: AGY vs UCN": (lambda c: c in ("AGT", "AGC"), lambda c: c.startswith("TC"), True),
    "t6A37 within Arg: AGR vs CGN": (lambda c: c in ("AGA", "AGG"), lambda c: c.startswith("CG"), True),
    "t6A37 excluding Ser and Arg: ANN vs other codons": (lambda c: c[0] == "A" and CODE[c] not in "SR", lambda c: c[0] != "A" and CODE[c] not in "SR", False),
    "mcm5s2U34: AAA, CAA, GAA vs AAG, CAG, GAG": (lambda c: c in ("AAA", "CAA", "GAA"), lambda c: c in ("AAG", "CAG", "GAG"), True),
    "queuosine Q34: GAY, AAY, CAY, UAY vs all other codons": (lambda c: c[1] == "A" and c[2] in "TC" and c[0] in "GACT" and CODE[c] in "DNHY", lambda c: not (CODE[c] in "DNHY"), False),
}
for n, p in P.items():
    for name, (fa, fb, _) in GROUPS.items():
        a = p[p.cA.map(fa)]; b = p[p.cA.map(fb)]
        gd = pd.concat([a.groupby("gene").difference.mean().rename("a"), b.groupby("gene").difference.mean().rename("b")], axis=1).dropna()
        gd = gd[(a.groupby("gene").size().reindex(gd.index) >= 3) & (b.groupby("gene").size().reindex(gd.index) >= 3)]
        OUT.append(dict(kind="codon_group", data=n, test=name, n_a=len(a), n_b=len(b), mean_a=a.difference.mean(), mean_b=b.difference.mean(),
                        diff=a.difference.mean() - b.difference.mean(), p=mannwhitneyu(a.difference, b.difference).pvalue,
                        n_genes=len(gd), gene_median_diff=(gd.a - gd.b).median(), p_genes=wilcoxon(gd.a - gd.b).pvalue,
                        gene_median_se=np.std([np.median(np.random.default_rng(108 + b_).choice((gd.a - gd.b).values, len(gd))) for b_ in range(1000)], ddof=1)))  # bootstrap SE added 2026-10-09
ENZ = {"t6A37": ["YRDC", "OSGEP", "TP53RK", "TPRKB", "LAGE3", "GON7"], "i6A37": ["TRIT1"], "m3C32": ["METTL2A", "METTL2B", "METTL6"],
       "mcm5s2U34": ["ELP1", "ELP3", "ELP6", "CTU1", "CTU2", "URM1", "ALKBH8"], "Q34": ["QTRT1", "QTRT2"]}
for n, t, col, pc in (("GSE141013", rn, "log2FC", "padj"), ("KS2059", ksr, "log2FoldChange", "padj")):
    for path, gs in ENZ.items():
        for g in gs:
            if g in t.index:
                OUT.append(dict(kind="enzyme_rna", data=n, test=path, gene=g, log2FC=t.loc[g, col], padj=t.loc[g, pc]))
R = pd.DataFrame(OUT); R.to_csv("TrnaModificationCodonTestSelected_108.csv", index=False)
pd.set_option("display.width", 250)
print(R[R.kind == "codon_group"][["data", "test", "n_a", "n_b", "mean_a", "mean_b", "diff", "p", "n_genes", "gene_median_diff", "p_genes"]].to_string())
print(R[R.kind == "enzyme_rna"][["data", "test", "gene", "log2FC", "padj"]].to_string())
