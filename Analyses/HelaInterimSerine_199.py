"""199 interim (2026-12-25): the same code as HelaPilotSerine_199.py, run on every HeLa gene with all 18 fits done (5,291 of 5,400
fits on 2026-12-25; 8 long genes still running). User 2026-12-25: "look at the fits we have so far to see where the results point to".
Outputs HelaInterimSerine_199.*. Original description follows.

199 — Preliminary HeLa values for the serine panel (Figure 3B of V05): change of the fitted elongation rate at the six serine
codons, A site and P site, 1 h and 8 h after H2O2 against 0 h, from the 50 random pilot genes of the HeLa fits.

User 2026-12-23: "Can we use any of the hela fits that are in at the moment for new figure panels/results?" -> "Yes" to computing the
serine panel from the pilot genes as a test. Only the pilot genes are used: they are a random draw from the 300 HeLa genes (197), so they
were chosen by the same rule as the HEK293 and U251 sets (128). The other finished fits are the longest genes (the task list runs longest
gene first) and are not used. Preliminary: the full run (5,400 fits, 300 genes) is still going.

Measure, unchanged from HEK293 and U251:
  local test of 129 (LocalChangeRandomSet_129.py, code copied): per measured profile the two starts are averaged, with variance
    se^2 + sigma_r^2 / 2; per codon the inverse-variance weighted mean per time point; difference d = mean treated - mean 0 h of log2 lambda;
    variance times max(1, Q / df), df = profiles - 2 = 4; Benjamini-Hochberg FDR per gene; changed codon at FDR < 0.1. Codons 16 to the
    last sense codon. Changed codons merged into regions; a region made only of capture codons is "not counted".
  codon step of 136 (CodonTestsRandom_136.py, code copied): positions in not-counted regions are left out, positions 16 <= i < L - 6;
    the P-site codon is the codon at i, the A-site codon the codon at i + 1; per codon the mean difference over all its positions +- SE
    (standard deviation / sqrt(n)).
CDS: principal transcript of the HeLa profiles (183) in GENCODE v46, as 136.
  contrast Ser AGY - UCN of 136 (code copied): pooled difference of the mean changes, gene-bootstrap SE (1,000 resamples, seed 136),
    Mann-Whitney p over positions, and the per-gene difference with its median and Wilcoxon p.
Output: HelaPilotSerine_199Positions.csv.gz (every tested position: time point, gene, codon index, P- and A-site codon, change), HelaPilotSerine_199.csv (kind codon: data, site, codon, n, mean_change, se; kind contrast; kind summary), HelaPilotSerine_199.log.
2026-12-26: rerun on 5,360 of 5,400 fits (294 complete genes) as HelaInterim294Serine_199.*: python TablesAndScripts/HelaInterimSerine_199.py HelaInterim294Serine_199.
Run: python TablesAndScripts/HelaInterimSerine_199.py (in Nox4tRNAAnalyses).
"""
import glob, gzip, os, re
import numpy as np, pandas as pd
from scipy.stats import norm, mannwhitneyu, wilcoxon

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); RS = "Ribomodel/RiboSeq"
FA = f"{RS}/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
import sys; OUT = sys.argv[1] if len(sys.argv) > 1 else "HelaInterimSerine_199"   # 2026-12-26: output name as argument (HelaInterim294Serine_199 = 5,360 fits, 294 genes)
if os.path.exists(f"{OUT}.csv"): sys.exit(f"STOP: {OUT}.csv exists; nothing written.")
LN2 = np.log(2); DF = 4
CODE = {a + b + c: x for (a, b, c), x in zip([(p, q, r) for p in "TCAG" for q in "TCAG" for r in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
GENES = open("HelaPerCodonFit_199Genes.txt").read().split()   # interim 2026-12-25: all 300 genes of 197, those with 18 fits
PAT = r"(.+)_(HeLa_\d+h)_rep(\d)_s(\d)$"
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


fits = {}
for f in sorted(glob.glob("HelaPerCodonFit_199Fits/*.csv")):
    g, grp, rep, s = re.match(PAT, os.path.basename(f)[:-4]).groups()
    if g in GENES:
        d = pd.read_csv(f, low_memory=False, usecols=["kind", "codon", "lam", "se_log_lam", "capture_peak"])
        fits.setdefault((g, grp, int(rep)), []).append(d[d.kind == "params"].sort_values("codon").reset_index(drop=True))
TPS = ("HeLa_0h", "HeLa_1h", "HeLa_8h")
genes = sorted(g for g in GENES if all(len(fits.get((g, t, r), [])) == 2 for t in TPS for r in (1, 2, 3)))
say(f"pilot genes {len(GENES)}; complete (18 fits) {len(genes)}; missing: {sorted(set(GENES) - set(genes))}")


def startpair(ps):   # 129: two starts of one profile -> mean and SE with the start variance
    l2 = [np.log2(p.lam.to_numpy()) for p in ps]; se = np.mean([p.se_log_lam.to_numpy() / LN2 for p in ps], axis=0)
    d2 = (l2[0] - l2[1]) ** 2; s2 = np.nanmean(d2[16:-1]) / 2
    return (l2[0] + l2[1]) / 2, np.sqrt(se ** 2 + s2 / 2), ps[0].capture_peak.astype(str).to_numpy() == "True"


def test(x0, s0, x1, s1):   # 129 unchanged
    w0, w1 = 1 / s0 ** 2, 1 / s1 ** 2
    m0 = (w0 * x0).sum(0) / w0.sum(0); m1 = (w1 * x1).sum(0) / w1.sum(0); v = 1 / w0.sum(0) + 1 / w1.sum(0)
    Q = (w0 * (x0 - m0) ** 2).sum(0) + (w1 * (x1 - m1) ** 2).sum(0); phi = np.maximum(1, Q / DF)
    d = m1 - m0; z = d / np.sqrt(v * phi); return d, 2 * norm.sf(np.abs(z))


# CDS of the principal transcripts
pr = pd.read_csv("HelaH2o2Profiles_183.csv", usecols=["gene", "principal_ENST", "principal_complete"]).drop_duplicates("gene")
tx = {e.split(".")[0]: g for g, e, c in zip(pr.gene, pr.principal_ENST, pr.principal_complete) if c and g in genes}
cod = {}
with gzip.open(FA, "rt") as h:
    name, seq, cds = None, [], None
    def done():
        if name and seq and cds:
            s = "".join(seq)[cds[0]:cds[1]]; cod[name] = np.array([s[i:i + 3] for i in range(0, len(s) - 2, 3)])
    for line in h:
        if line.startswith(">"):
            done(); f = line[1:].split("|"); name = tx.get(f[0].split(".")[0]); seq = []
            c = [x for x in f if x.startswith("CDS:")]; cds = (int(c[0][4:].split("-")[0]) - 1, int(c[0][4:].split("-")[1])) if c else None
        else:
            seq.append(line.strip())
    done()
say(f"CDS found for {len(cod)} of {len(genes)} genes")

rows, summ, allpos = [], [], []
for tp in ("HeLa_1h", "HeLa_8h"):
    pos = []
    for g in genes:
        if g not in cod:
            continue
        P0 = [startpair(fits[(g, "HeLa_0h", r)]) for r in (1, 2, 3)]; P1 = [startpair(fits[(g, tp, r)]) for r in (1, 2, 3)]
        L = len(P0[0][0]); lo, hi = 16, L - 1; idx = np.arange(lo, hi)
        x0 = np.array([p[0][idx] for p in P0]); s0 = np.array([p[1][idx] for p in P0]); x1 = np.array([p[0][idx] for p in P1]); s1 = np.array([p[1][idx] for p in P1])
        d, p_ = test(x0, s0, x1, s1); q = bh(p_); capc = set(np.where(P0[0][2])[0])
        # changed codons -> regions; a region of capture codons only is not counted (136 leaves its positions out)
        ch = idx[q < 0.1]; excl = set()
        if len(ch):
            brk = np.r_[0, np.where(np.diff(ch) > 1)[0] + 1, len(ch)]
            for a, b in zip(brk[:-1], brk[1:]):
                reg = range(int(ch[a]), int(ch[b - 1]) + 1)
                if all(k in capc for k in reg):
                    excl |= set(reg)
        cs = cod[g]
        for i, di in zip(idx, d):
            if i in excl or not (16 <= i < len(cs) - 6):
                continue
            cP, cA = cs[i], cs[i + 1]
            if CODE.get(cP, "*") != "*" and CODE.get(cA, "*") != "*":
                pos.append((g, i, cP, cA, di, i in set(ch)))
    p = pd.DataFrame(pos, columns=["gene", "start", "cP", "cA", "difference", "changed"])
    allpos.append(p.assign(data=tp))
    summ.append(dict(kind="summary", data=tp, genes=p.gene.nunique(), positions=len(p), changed_codons=int(p.changed.sum())))
    say(f"{tp} vs 0 h: {p.gene.nunique()} genes, {len(p)} positions, changed codons (FDR < 0.1) {int(p.changed.sum())}")
    for site, cc in (("A", "cA"), ("P", "cP")):
        for c, v in p[p[cc].map(CODE) == "S"].groupby(cc):
            rows.append(dict(kind="codon", data=tp, site=site, codon=c.replace("T", "U"), n=len(v), mean_change=v.difference.mean(),
                             se=v.difference.std() / np.sqrt(len(v))))
    rng = np.random.default_rng(136); gl = p.gene.unique(); gidx = {g: np.where(p.gene.values == g)[0] for g in gl}
    for site in ("A", "P"):
        cc = "cA" if site == "A" else "cP"; ma_ = p[cc].isin(["AGT", "AGC"]).values; mb_ = p[cc].str.startswith("TC").values; d_ = p.difference.values
        obs = d_[ma_].mean() - d_[mb_].mean(); bs = []
        for _ in range(1000):
            ix = np.concatenate([gidx[g] for g in rng.choice(gl, len(gl))]); bs.append(d_[ix][ma_[ix]].mean() - d_[ix][mb_[ix]].mean())
        ga = p[ma_].groupby("gene").difference.mean(); gb = p[mb_].groupby("gene").difference.mean(); gg = (ga - gb).dropna()
        rows.append(dict(kind="contrast", data=tp, site=site, test="Ser AGY - UCN", n=int(ma_.sum() + mb_.sum()), statistic=obs, se=np.std(bs, ddof=1),
                         p=mannwhitneyu(d_[ma_], d_[mb_]).pvalue, n_genes=len(gg), gene_median_diff=gg.median(), p_genes=wilcoxon(gg).pvalue))
R = pd.DataFrame(rows)
for r in R[R.kind == "contrast"].itertuples():
    say(f"{r.data} {r.site} site, Ser AGY - UCN: {r.statistic:+.3f} ± {r.se:.3f} (gene bootstrap), Mann-Whitney p {r.p:.2g}; "
        f"per gene ({r.n_genes} genes) median {r.gene_median_diff:+.3f}, Wilcoxon p {r.p_genes:.2g}")

for (tp, site), v in R[R.kind == "codon"].groupby(["data", "site"]):
    say(f"{tp} {site} site: " + ", ".join(f"{r.codon} {r.mean_change:+.3f} ± {r.se:.3f} (n {r.n})" for r in v.itertuples()))
pd.concat([R, pd.DataFrame(summ)], ignore_index=True).to_csv(f"{OUT}.csv", index=False)
pd.concat(allpos).to_csv(f"{OUT}Positions.csv.gz", index=False)   # every tested position, for the other codon tests (2026-12-23)
log.close()
