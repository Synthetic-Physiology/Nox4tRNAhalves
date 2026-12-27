"""132 — Random counterpart of 081 (U251) and 088 sequence part (HEK293): sequence context of the sites that become faster or slower.

Why (version 02, 2026-10-10): the Selected mRNA sets of the two cell lines were not chosen by the identical rule; the random sets (128) are.
Same test as 081/088: one site per counted region (its lowest-FDR non-capture codon = P site; E = codon before, A = codon after);
background = every codon tested at single-codon resolution, outside any region, 6 codons from both CDS ends. Fisher's exact test per amino
acid at E, P and A (odds ratio with +0.5); Mann-Whitney for the counts of Pro, Lys + Arg, Asp + Glu and Phe + Trp + Tyr within ±5 codons of
the P site; Benjamini-Hochberg FDR per site class (faster / slower). Run on the Random sets (129) and, as a check of the copied code, on the
Selected sets (080/087), which must reproduce 081.csv and 088.csv.
Usage: python SiteSequenceRandom_132.py. Output: SiteSequenceRandom_132.csv (kind site, aa, window, compare), SiteSequenceRandom_132.log.
"""
from scipy.stats import fisher_exact, mannwhitneyu
# ---- shared loader (same block in 132-135; copied from 081/088/089/101/110/130, no import of the old scripts) ----
import gzip, os
import numpy as np, pandas as pd
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
FA = "Ribomodel/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
CODE = {a + b + c: x for (a, b, c), x in zip([(p, q, r) for p in "TCAG" for q in "TCAG" for r in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
AAS = "ACDEFGHIKLMNPQRSTVWY"
DATA = {"U251": "GSE141013", "HEK293": "KS2059"}
SETS = [("U251", "Selected"), ("U251", "Random"), ("HEK293", "Selected"), ("HEK293", "Random")]
_TX = {}


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def transcripts(cell):
    if cell not in _TX:
        f = "KS2059GenomeProfiles_047.csv.gz" if cell == "HEK293" else "Retired001To035/Gse141013GenomeProfiles_006.csv.gz"
        t = pd.read_csv(f, usecols=["gene", "principal_ENST", "principal_complete"])
        _TX[cell] = t[t.principal_complete].drop_duplicates("gene").set_index("gene").principal_ENST.str.split(".").str[0].to_dict()
    return _TX[cell]


def load(cell, which):
    """Per-codon change of log2 λ (resolution 1), drop-off blocks, all regions (direction faster/slower, counted, site) and amino-acid
    sequences of one cell line and one mRNA set. Selected: 080 (U251, t0/t24) or 087 (HEK293, control/nox4); Random: 129."""
    if which == "Random":
        d = pd.read_csv(f"LocalChangeRandomSet_129{'Hek293' if cell == 'HEK293' else 'U251'}.csv", low_memory=False); c0, c1 = "control", "perturbed"
        reg = d[d.kind == "region"].copy()
    elif cell == "U251":
        d = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False); c0, c1 = "t0", "t24"
        reg = pd.read_csv("Gse141013LocalChangeSelected_080Regions.csv")
    else:
        d = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False); c0, c1 = "control", "nox4"
        reg = d[d.kind == "region"].copy()
    pos = d[(d.kind == "position") & (d.determinant == "log2 lambda") & (d.resolution == 1)][["gene", "start", "difference", "z", "fdr"]].copy()
    pos["start"] = pos.start.astype(int)
    drop = d[(d.kind == "position") & (d.determinant == "drop-off")][["gene", "start", "end", c0, c1]].rename(columns={c0: "control", c1: "perturbed"}).copy()
    reg["counted"] = reg.counted.astype(str) == "True"
    reg["direction"] = reg.direction.astype(str).str.split().str[0]  # "faster at T24" / "faster with Nox4" / "faster" -> "faster"
    reg[["start", "end", "site"]] = reg[["start", "end", "site"]].astype(int)
    tx = transcripts(cell); need = {tx[g]: g for g in pos.gene.unique() if g in tx}; aa = {}
    with gzip.open(FA, "rt") as h:
        name, seq, cds = None, [], None
        def done():
            if name and seq and cds:
                s = "".join(seq)[cds[0]:cds[1]]; aa[name] = np.array([CODE.get(s[i:i + 3], "X") for i in range(0, len(s) - 2, 3)])
        for line in h:
            if line.startswith(">"):
                done(); f = line[1:].split("|"); name = need.get(f[0].split(".")[0]); seq = []
                c = [x for x in f if x.startswith("CDS:")]; cds = (int(c[0][4:].split("-")[0]) - 1, int(c[0][4:].split("-")[1])) if c else None
            elif name:
                seq.append(line.strip())
        done()
    pos = pos[pos.gene.isin(aa.keys())].reset_index(drop=True)
    return dict(pos=pos, drop=drop[drop.gene.isin(aa.keys())].reset_index(drop=True), reg=reg[reg.gene.isin(aa.keys())].reset_index(drop=True), aa=aa, tx=tx)


def capture_codons(reg):
    return {(r.gene, c) for r in reg[~reg.counted].itertuples() for c in range(int(r.start), int(r.end) + 1)}


def all_region_codons(reg):
    return {(r.gene, c) for r in reg.itertuples() for c in range(int(r.start), int(r.end) + 1)}


class Log:
    def __init__(self, path):
        self.h = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s); self.h.write(s + "\n"); self.h.flush()


def verdict(sel, sel_p, ran, ran_p, alpha=0.05, ran_raw_p=None):
    """Both significant (p or FDR < alpha), same sign: holds, or holds weaker if |Random| < half |Selected|; Selected significant and Random
    only nominally (raw p < 0.05, same sign; for FDR-based claims): holds weaker; Selected significant, Random not: not reproduced; opposite
    sign, both significant: reversed; Random significant only: new in Random; neither: neither significant."""
    if not np.isfinite(sel) or not np.isfinite(ran):
        return "n/a"
    s_sig, r_sig = sel_p < alpha, ran_p < alpha
    if s_sig and r_sig:
        if np.sign(sel) != np.sign(ran):
            return "reversed"
        return "holds weaker" if abs(ran) < 0.5 * abs(sel) else "holds"
    if s_sig and ran_raw_p is not None and ran_raw_p < 0.05 and np.sign(sel) == np.sign(ran):
        return "holds weaker"
    if s_sig and not r_sig:
        return "not reproduced" + (" (opposite sign)" if np.sign(sel) != np.sign(ran) else " (same sign)")
    if r_sig and not s_sig:
        return "new in Random"
    return "neither significant"
# ---- end of shared loader ----
log = Log("SiteSequenceRandom_132.log")
WG = (("proline", "P"), ("positive K R", "KR"), ("negative D E", "DE"), ("aromatic F W Y", "FWY"))


def site_test(D):
    aa, reg, pos = D["aa"], D["reg"], D["pos"]; cnt = reg[reg.counted]
    S = pd.DataFrame([dict(kind="site", gene=r.gene, codon=r.site, direction=r.direction, E=aa[r.gene][r.site - 1], P=aa[r.gene][r.site], A=aa[r.gene][r.site + 1],
                           window="".join(aa[r.gene][r.site - 5:r.site + 6])) for r in cnt.itertuples()])
    inreg = all_region_codons(reg)
    bg = [(g, i) for g, i in zip(pos.gene, pos.start) if (g, i) not in inreg and 6 <= i < len(aa[g]) - 6]
    B = pd.DataFrame([dict(E=aa[g][i - 1], P=aa[g][i], A=aa[g][i + 1], window="".join(aa[g][i - 5:i + 6])) for g, i in bg])
    rows = []
    for cls in ("faster", "slower"):
        s = S[S.direction == cls]; tests = []
        for site in ("E", "P", "A"):
            for x in AAS:
                a_, b_ = int((s[site] == x).sum()), int((s[site] != x).sum()); c_, d_ = int((B[site] == x).sum()), int((B[site] != x).sum())
                tests.append(dict(kind="aa", sites=cls, site=site, amino_acid=x, count=a_, n=len(s), share=a_ / max(len(s), 1), background_share=c_ / max(len(B), 1),
                                  odds_ratio=(a_ + 0.5) * (d_ + 0.5) / ((b_ + 0.5) * (c_ + 0.5)), p=fisher_exact([[a_, b_], [c_, d_]])[1]))
        for nm, grp in WG:
            f = lambda w: sum(ch in grp for ch in w); xs, xb = s.window.map(f), B.window.map(f)
            tests.append(dict(kind="window", sites=cls, site="window -5..+5", amino_acid=nm, n=len(s), share=xs.mean(), background_share=xb.mean(),
                              se=xs.std() / np.sqrt(len(xs)), background_se=xb.std() / np.sqrt(len(xb)),
                              odds_ratio=(xs.mean() + 0.05) / (xb.mean() + 0.05), p=mannwhitneyu(xs, xb).pvalue if len(xs) else 1.0))
        for t, q in zip(tests, bh([t["p"] for t in tests])):
            t["fdr"] = q; rows.append(t)
    return S, pd.DataFrame(rows), len(B)


out = []; res = {}
for cell, w in SETS:
    D = load(cell, w); S, R, nb = site_test(D)
    log(f"{cell} {w}: {len(D['aa'])} genes; sites faster {int((S.direction == 'faster').sum())}, slower {int((S.direction == 'slower').sum())}; background codons {nb}")
    res[(cell, w)] = R
    out.append(S.assign(cell=cell, mrna_set=w)); out.append(R.assign(cell=cell, mrna_set=w))
# check of the copied code against the stored version-01 tables
for cell, f in (("U251", "Gse141013SiteSequenceSelected_081.csv"), ("HEK293", "KS2059SiteSequenceExpressionSelected_088.csv")):
    o = pd.read_csv(f, low_memory=False); o = o[o.kind.isin(["aa", "window"])].copy(); o["sites"] = o.sites.str.split().str[0]
    m = o.merge(res[(cell, "Selected")], on=["sites", "site", "amino_acid"], suffixes=("_old", "_new"))
    log(f"check {cell}: {len(m)} tests matched with {f}; max |p old − p new| {np.abs(m.p_old - m.p_new).max():.2e}, max |FDR| diff {np.abs(m.fdr_old - m.fdr_new).max():.2e}")
# comparison Selected -> Random
C = []
for cell in ("U251", "HEK293"):
    m = res[(cell, "Selected")].merge(res[(cell, "Random")], on=["kind", "sites", "site", "amino_acid"], suffixes=("_sel", "_ran"))
    for r in m.itertuples():
        if r.fdr_sel < 0.1 or r.fdr_ran < 0.1 or r.kind == "window":
            C.append(dict(kind="compare", cell=cell, test=r.kind, sites=r.sites, site=r.site, amino_acid=r.amino_acid,
                          share_sel=r.share_sel, background_sel=r.background_share_sel, odds_ratio_sel=r.odds_ratio_sel, p_sel=r.p_sel, fdr_sel=r.fdr_sel, n_sel=r.n_sel,
                          share_ran=r.share_ran, background_ran=r.background_share_ran, odds_ratio_ran=r.odds_ratio_ran, p_ran=r.p_ran, fdr_ran=r.fdr_ran, n_ran=r.n_ran,
                          verdict=verdict(np.log(r.odds_ratio_sel), r.fdr_sel, np.log(r.odds_ratio_ran), r.fdr_ran, alpha=0.1, ran_raw_p=r.p_ran)))
C = pd.DataFrame(C); out.append(C)
pd.concat(out, ignore_index=True).to_csv("SiteSequenceRandom_132.csv", index=False)
pd.set_option("display.width", 260)
log("Comparison (significance = FDR < 0.1, as in 081/088; odds ratio for amino acids, ratio of means (+0.05) for windows; verdict on log odds ratio):")
log(C.drop(columns="kind").round(4).to_string(index=False))
log("Random, all tests with p < 0.05:")
for cell in ("U251", "HEK293"):
    R = res[(cell, "Random")]; log(cell); log(R[R.p < 0.05][["sites", "site", "amino_acid", "count", "n", "share", "background_share", "odds_ratio", "p", "fdr"]].round(4).to_string(index=False))
