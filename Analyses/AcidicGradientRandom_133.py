"""133 — Random counterpart of 089: does the change of the elongation rate depend on the number of Asp + Glu nearby, in the random sets?

Why (version 02, 2026-10-10): 089 was run on the Selected sets, which were not chosen by the identical rule in both cell lines (127/128).
Same tests as 089, on the Random sets (129) and, as a check of the copied code, on the Selected sets (080/087; must reproduce 089.csv):
(a) counted sites (one per counted region, lowest-FDR non-capture codon = P site, as 081/088/132): share of slower sites by the number of
    Asp + Glu within ±5 codons (0-1, 2, 3, 4+), Wilson 95 % interval; Fisher's exact test of direction against an acidic window (>= 3 D/E);
    the log odds ratios of the two cell lines compared by a z test.
(b) all tested codons (change of log2 λ, resolution 1, outside capture regions, 6 codons from both ends): mean change ± SE by the same bins;
    Spearman of the change with the Asp + Glu count.
(c) genes in both sets with the same principal transcript: Spearman of the per-codon z of the two cell lines; sites within ±2 codons
    against 1,000 permutations.
Usage: python AcidicGradientRandom_133.py. Output: AcidicGradientRandom_133.csv (kind bin_sites, bin_codons, test, pair, compare), .log.
"""
from scipy.stats import fisher_exact, spearmanr, norm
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
log = Log("AcidicGradientRandom_133.log"); rng = np.random.default_rng(89)
BINS = ["0-1", "2", "3", "4+"]
binof = lambda n: BINS[min(max(n - 1, 0), 3)]
rows = []
for w in ("Selected", "Random"):
    lor = {}; codt = {}; sites = {}; tx = {}
    for cell in ("U251", "HEK293"):
        D = load(cell, w); aa, reg, pos = D["aa"], D["reg"], D["pos"]; n = DATA[cell]; tx[cell] = D["tx"]
        cnt = reg[reg.counted]
        s = pd.DataFrame(dict(gene=cnt.gene.values, codon=cnt.site.values, slower=(cnt.direction == "slower").values,
                              de=[int(np.isin(aa[g][i - 5:i + 6], ["D", "E"]).sum()) for g, i in zip(cnt.gene, cnt.site)])); sites[cell] = s
        s["bin"] = s.de.map(binof)
        for b in BINS:
            v = s[s.bin == b]; k_, m_ = int(v.slower.sum()), len(v); p_ = k_ / m_ if m_ else np.nan; zq = 1.96
            den = 1 + zq ** 2 / m_ if m_ else np.nan; c_ = (p_ + zq ** 2 / (2 * m_)) / den if m_ else np.nan
            hw = zq * np.sqrt(p_ * (1 - p_) / m_ + zq ** 2 / (4 * m_ ** 2)) / den if m_ else np.nan
            rows.append(dict(kind="bin_sites", mrna_set=w, cell=cell, data=n, bin=b, n=m_, slower=k_, share_slower=p_, lo=c_ - hw, hi=c_ + hw))
        t = [[int((s.slower & (s.de >= 3)).sum()), int((~s.slower & (s.de >= 3)).sum())], [int((s.slower & (s.de < 3)).sum()), int((~s.slower & (s.de < 3)).sum())]]
        l = np.log((t[0][0] + .5) * (t[1][1] + .5) / ((t[0][1] + .5) * (t[1][0] + .5))); se = np.sqrt(sum(1 / (x + .5) for r in t for x in r)); lor[cell] = (l, se)
        rows.append(dict(kind="test", mrna_set=w, cell=cell, data=n, test="sites: slower vs faster, acidic window (>= 3 D/E) (Fisher)", n=len(s), statistic=np.exp(l), se=se,
                         lo=np.exp(l - 1.96 * se), hi=np.exp(l + 1.96 * se), p=fisher_exact(t)[1],
                         detail=f"acidic slower {t[0][0]}, acidic faster {t[0][1]}, other slower {t[1][0]}, other faster {t[1][1]}"))
        cap = capture_codons(reg)
        p = pos[[(g, i) not in cap and 6 <= i < len(aa[g]) - 6 for g, i in zip(pos.gene, pos.start)]].copy()
        p["de"] = [int(np.isin(aa[g][i - 5:i + 6], ["D", "E"]).sum()) for g, i in zip(p.gene, p.start)]; p["bin"] = p.de.map(binof); codt[cell] = p
        for b in BINS:
            v = p[p.bin == b].difference
            rows.append(dict(kind="bin_codons", mrna_set=w, cell=cell, data=n, bin=b, n=len(v), mean_change=v.mean(), se=v.std() / np.sqrt(len(v))))
        rho, pv = spearmanr(p.de, p.difference)
        rows.append(dict(kind="test", mrna_set=w, cell=cell, data=n, test="all tested codons: change of log2 lambda vs D+E count (Spearman)", n=len(p), statistic=rho, p=pv,
                         detail=f"{p.gene.nunique()} genes"))
        log(f"{w} {cell}: {p.gene.nunique()} genes, {len(p)} codons, {len(s)} sites")
    dz = (lor["U251"][0] - lor["HEK293"][0]) / np.hypot(lor["U251"][1], lor["HEK293"][1])
    rows.append(dict(kind="test", mrna_set=w, cell="both", data="both", test="log odds ratio GSE141013 - KS2059 (z test)", statistic=lor["U251"][0] - lor["HEK293"][0],
                     se=np.hypot(lor["U251"][1], lor["HEK293"][1]), p=2 * norm.sf(abs(dz))))
    shared = sorted(g for g in set(codt["U251"].gene) & set(codt["HEK293"].gene) if tx["U251"].get(g) == tx["HEK293"].get(g))
    m = codt["U251"][codt["U251"].gene.isin(shared)].merge(codt["HEK293"][codt["HEK293"].gene.isin(shared)], on=["gene", "start"], suffixes=("_g", "_k"))
    for lab, v in (("all codons", m), ("codons with acidic window (>= 3 D/E)", m[m.de_g >= 3])):
        rho, pv = spearmanr(v.z_g, v.z_k) if len(v) > 3 else (np.nan, np.nan)
        rows.append(dict(kind="test", mrna_set=w, cell="both", data="both", test=f"shared genes: z GSE141013 vs z KS2059, {lab} (Spearman)", n=len(v), statistic=rho, p=pv,
                         detail=f"{len(shared)} genes: {', '.join(shared)}"))
    sg = sites["U251"][sites["U251"].gene.isin(shared)]; sk = sites["HEK293"][sites["HEK293"].gene.isin(shared)]
    tested = {g: v.start.to_numpy() for g, v in m.groupby("gene")}

    def npairs(kpos):
        return sum(int((np.abs(np.asarray(kpos.get(g, []))[:, None] - v.codon.to_numpy()[None, :]) <= 2).any(axis=0).sum()) if len(kpos.get(g, [])) else 0 for g, v in sg.groupby("gene"))
    kp = {g: v.codon.to_numpy() for g, v in sk.groupby("gene")}
    obs = npairs(kp); perm = np.array([npairs({g: rng.choice(tested[g], len(v), replace=False) if g in tested and len(tested[g]) >= len(v) else v for g, v in kp.items()}) for _ in range(1000)])
    rows.append(dict(kind="test", mrna_set=w, cell="both", data="both", test="shared genes: GSE141013 sites with a KS2059 site within +-2 codons (permutation)", n=len(sg), statistic=obs,
                     p=(1 + (perm >= obs).sum()) / 1001, detail=f"expected {perm.mean():.1f} (95 % {np.percentile(perm, 2.5):.0f}-{np.percentile(perm, 97.5):.0f}); KS2059 sites {len(sk)}"))
    for r in sg.itertuples():
        for q in sk[(sk.gene == r.gene) & ((sk.codon - r.codon).abs() <= 2)].itertuples():
            rows.append(dict(kind="pair", mrna_set=w, data="both", gene=r.gene, codon_gse=int(r.codon), codon_ks=int(q.codon), slower_gse=r.slower, slower_ks=q.slower))
R = pd.DataFrame(rows)
# check of the copied code against 089 (Selected)
o = pd.read_csv("Gse141013KS2059SiteComparisonSelected_089.csv", low_memory=False); s_ = R[R.mrna_set == "Selected"]
for k, col in (("bin_codons", "mean_change"), ("bin_sites", "share_slower")):
    m = o[o.kind == k].merge(s_[s_.kind == k], on=["data", "bin"]); log(f"check {k}: {len(m)} rows, max |old − new| {np.abs(m[col + '_x'] - m[col + '_y']).max():.2e}")
m = o[o.kind == "test"].merge(s_[s_.kind == "test"], on=["data", "test"]); log(f"check tests: {len(m)} rows, max |statistic old − new| {np.abs(m.statistic_x - m.statistic_y).max():.2e}")
C = []
for (cell, test), v in R[(R.kind == "test")].groupby(["cell", "test"], sort=False):
    a, b = v[v.mrna_set == "Selected"].iloc[0], v[v.mrna_set == "Random"]
    if not len(b):
        continue
    b = b.iloc[0]; lg = "Fisher" in test
    eff = (lambda x: np.log(x)) if lg else (lambda x: x)
    C.append(dict(kind="compare", cell=cell, test=test, n_sel=a.n, statistic_sel=a.statistic, p_sel=a.p, n_ran=b.n, statistic_ran=b.statistic, p_ran=b.p,
                  verdict=verdict(eff(a.statistic), a.p, eff(b.statistic), b.p) if "permutation" not in test else "-"))
C = pd.DataFrame(C); R = pd.concat([R, C], ignore_index=True); R.to_csv("AcidicGradientRandom_133.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 90)
log(C.drop(columns="kind").to_string(index=False))
log(R[R.kind == "bin_codons"][["mrna_set", "cell", "bin", "n", "mean_change", "se"]].round(4).to_string(index=False))
log(R[R.kind == "bin_sites"][["mrna_set", "cell", "bin", "n", "slower", "share_slower", "lo", "hi"]].round(3).to_string(index=False))
log(R[(R.kind == "test") & (R.cell == "both")][["mrna_set", "test", "n", "statistic", "p", "detail"]].to_string(index=False))
log(R[R.kind == "pair"].dropna(axis=1, how="all").to_string(index=False))
