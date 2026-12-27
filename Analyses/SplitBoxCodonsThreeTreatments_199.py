"""199 — The three amino acids whose codons lie in two unrelated codon boxes, from the fitted elongation rates, in all three data sets.

User 2026-12-23: "What says the fitting about the other two amino acids with codons in unrelated boxes?" Serine, leucine and arginine each
have codons in two boxes that are read by different tRNAs:
  serine    AGY (AGC, AGU; tRNA-Ser(GCU))          against UCN (UCA, UCC, UCG, UCU)
  leucine   UUR (UUA, UUG; tRNA-Leu(UAA), (CAA))   against CUN (CUA, CUC, CUG, CUU)
  arginine  AGR (AGA, AGG; tRNA-Arg(UCU), (CCU))   against CGN (CGA, CGC, CGG, CGU)
Measure, as the serine contrast of 136 (code copied): change of log2 elongation rate (lambda) per codon position from the local test of
129, positions in capture-only regions left out, 16 <= i < L - 6; contrast = mean change of the first group minus the second, at the A
site (codon at i + 1) and the P site (codon at i); gene-bootstrap SE (1,000 resamples, seed 136), Mann-Whitney p over positions, per-gene
difference with median and Wilcoxon p. Per codon: mean change +- SE over occurrences.
Data: HEK293 and U251, the 300 random mRNAs (positions prepared by 136, LocalChangeRandomSet_129); HeLa 1 h and 8 h against 0 h, the
49 complete random pilot mRNAs of the HeLa fits (HelaPilotSerine_199Positions.csv.gz, preliminary).
2026-12-26 rerun with HeLa from the 294 complete genes: python TablesAndScripts/SplitBoxCodonsThreeTreatments_199.py HelaInterim294Serine_199Positions.csv.gz SplitBoxCodonsThreeTreatments294_199.
Output: SplitBoxCodonsThreeTreatments_199.csv (kind contrast, codon), .log. Run: python TablesAndScripts/SplitBoxCodonsThreeTreatments_199.py
"""
import os
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A + "/TablesAndScripts")
_src = open("CodonTestsRandom_136.py", encoding="utf-8").read().split("# ---- end of shared preparation")[0]
# the 129 tables now sit in TablesAndScripts; 136 reads them by bare name from Nox4tRNAAnalyses
_src = _src.replace('"LocalChangeRandomSet_129U251.csv"', '"TablesAndScripts/LocalChangeRandomSet_129U251.csv"').replace('"LocalChangeRandomSet_129Hek293.csv"', '"TablesAndScripts/LocalChangeRandomSet_129Hek293.csv"')
exec(_src)   # gives P (HEK293, U251 positions)
os.chdir(A)
import sys; OUT = sys.argv[2] if len(sys.argv) > 2 else "SplitBoxCodonsThreeTreatments_199"   # 2026-12-26: SplitBoxCodonsThreeTreatments294_199 = HeLa from 294 genes
if os.path.exists(f"{OUT}.csv"): sys.exit(f"STOP: {OUT}.csv exists")
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


DATA = {"HEK293, Nox4 overexpression (300 mRNAs)": P["KS2059"], "U251, 24 h after 5 Gy (300 mRNAs)": P["GSE141013"]}
import sys; HPOS = sys.argv[1] if len(sys.argv) > 1 else "HelaPilotSerine_199Positions.csv.gz"   # 2026-12-26: HeLa positions as argument
h = pd.read_csv(HPOS)
for tp, lab in (("HeLa_1h", f"HeLa, 1 h after H2O2 ({h.gene.nunique()} mRNAs, preliminary)"), ("HeLa_8h", f"HeLa, 8 h after H2O2 ({h.gene.nunique()} mRNAs, preliminary)")):
    DATA[lab] = h[h.data == tp].reset_index(drop=True)
CON = [("serine AGY - UCN", ("AGT", "AGC"), ("TCA", "TCC", "TCG", "TCT")),
       ("leucine UUR - CUN", ("TTA", "TTG"), ("CTA", "CTC", "CTG", "CTT")),
       ("arginine AGR - CGN", ("AGA", "AGG"), ("CGA", "CGC", "CGG", "CGT"))]
rows = []
for lab, p in DATA.items():
    rng = np.random.default_rng(136); genes = p.gene.unique(); gidx = {g: np.where(p.gene.values == g)[0] for g in genes}
    d_ = p.difference.values
    for name, ga_, gb_ in CON:
        for site in ("A", "P"):
            cc = "cA" if site == "A" else "cP"; ma_ = p[cc].isin(ga_).values; mb_ = p[cc].isin(gb_).values
            obs = d_[ma_].mean() - d_[mb_].mean(); bs = []
            for _ in range(1000):
                ix = np.concatenate([gidx[g] for g in rng.choice(genes, len(genes))]); bs.append(d_[ix][ma_[ix]].mean() - d_[ix][mb_[ix]].mean())
            gA = p[ma_].groupby("gene").difference.mean(); gB = p[mb_].groupby("gene").difference.mean(); gg = (gA - gB).dropna()
            rows.append(dict(kind="contrast", data=lab, test=name, site=site, n_a=int(ma_.sum()), n_b=int(mb_.sum()), effect=obs, se=np.std(bs, ddof=1),
                             p=mannwhitneyu(d_[ma_], d_[mb_]).pvalue, n_genes=len(gg), gene_median=gg.median(), p_genes=wilcoxon(gg).pvalue))
            for c in ga_ + gb_:
                v = d_[p[cc].values == c]
                rows.append(dict(kind="codon", data=lab, test=name, site=site, codon=c.replace("T", "U"), n_a=len(v), effect=v.mean(), se=v.std() / np.sqrt(len(v))))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}.csv", index=False)
for r in R[R.kind == "contrast"].itertuples():
    say(f"{r.data:48s} {r.test:20s} {r.site}: {r.effect:+.3f} ± {r.se:.3f}  p {r.p:.2g}  (n {r.n_a}/{r.n_b}; per gene median {r.gene_median:+.3f}, Wilcoxon p {r.p_genes:.2g}, {r.n_genes} genes)")
for (lab, name, site), v in R[R.kind == "codon"].groupby(["data", "test", "site"], sort=False):
    if site == "A":
        say(f"{lab:48s} {name:20s} A per codon: " + ", ".join(f"{x.codon} {x.effect:+.3f}±{x.se:.3f} (n {x.n_a})" for x in v.itertuples()))
log.close()
