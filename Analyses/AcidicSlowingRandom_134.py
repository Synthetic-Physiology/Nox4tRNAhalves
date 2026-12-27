"""134 — Random counterpart of 101: is the change of elongation with Asp + Glu a property of most genes, where does it act, and are prolines involved?

Why (version 02, 2026-10-10): 101 was run on the Selected sets, which were not chosen by the identical rule in both cell lines (127/128).
130 already gave the gene-slope sign tests with its own filters; here the full 101 test set with the 101 filters, on the Random sets (129)
and, as a check of the copied code, on the Selected sets (080/087; must reproduce 101.csv; same random-number order).
Data: per codon the change of log2 λ (perturbed − control; U251 T24 − T0, HEK293 Nox4 − control), resolution 1, codons 6 to the last 6,
capture regions left out.
(0) Gene by gene: slope of the change against the Asp + Glu count within ±5 codons (genes with >= 30 tested codons), sign test and
    Wilcoxon; per-gene mean change at >= 4 minus 0-1 Asp + Glu (Wilcoxon); pooled >= 4 minus 0-1 with a gene bootstrap (2,000); pooled
    Spearman without the 0/5/15/30 longest genes; leave-one-gene-out largest p; without the 10 most influential genes.
(1) Position: change ~ Asp + Glu upstream (i−5..i) + downstream (i+1..i+5), gene mean removed, gene bootstrap (500).
(2) N-terminal: slope in codons 16-115 against codons from 116 on, and their difference with a gene bootstrap (500).
(3) Queue: measured footprint density log2 (perturbed / control) of the profile-normalised density, mean over replicates, around slowed
    and faster sites, offsets −15..+10; −10..−4 minus −15..−11, Wilcoxon (101 ran this for U251 only; here both cell lines).
(4) Proline: pooled Spearman with prolines within ±5 codons and gene slopes (Wilcoxon); mean change ± SE by Asp + Glu and proline bins.
(5) The RNA part of 101 (EIF5A etc.) does not depend on the mRNA set and is not rerun.
Usage: python AcidicSlowingRandom_134.py. Output: AcidicSlowingRandom_134.csv (kind gene, test, bin, metagene, compare), .log.
"""
from scipy.stats import spearmanr, wilcoxon, binomtest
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
log = Log("AcidicSlowingRandom_134.log"); rng = np.random.default_rng(101)
rows = []; SITES = {}
for cell, w in SETS[0:1] + SETS[2:3] + SETS[1:2] + SETS[3:4]:  # Selected U251, Selected HEK293 (101 order), then Random
    D = load(cell, w); aa, reg, pos = D["aa"], D["reg"], D["pos"]; n = DATA[cell]; tag = dict(mrna_set=w, cell=cell, data=n)
    cs = capture_codons(reg)
    p = pos[[(g, i) not in cs and 6 <= i < len(aa[g]) - 6 for g, i in zip(pos.gene, pos.start)]][["gene", "start", "difference"]].copy()
    feats = {"de": [], "de_up": [], "de_down": [], "pro": [], "L": []}
    for g, i in zip(p.gene, p.start):
        a = aa[g]
        feats["de"].append(np.isin(a[i - 5:i + 6], ["D", "E"]).sum()); feats["de_up"].append(np.isin(a[i - 5:i + 1], ["D", "E"]).sum())
        feats["de_down"].append(np.isin(a[i + 1:i + 6], ["D", "E"]).sum()); feats["pro"].append((a[i - 5:i + 6] == "P").sum()); feats["L"].append(len(a))
    for k, v in feats.items():
        p[k] = v
    p = p.reset_index(drop=True)
    log(f"{w} {cell}: {p.gene.nunique()} genes, {len(p)} codons")
    # (0) gene level
    G = []
    for g, v in p.groupby("gene"):
        if v.de.nunique() < 2 or len(v) < 30:
            continue
        sl = np.polyfit(v.de, v.difference, 1)[0]; hi_, lo_ = v[v.de >= 4].difference, v[v.de <= 1].difference
        slp = np.polyfit(v.pro, v.difference, 1)[0] if v.pro.nunique() > 1 else np.nan
        G.append(dict(kind="gene", **tag, gene=g, codons=int(v.L.iloc[0]), tested=len(v), slope_de=sl, diff_4_vs_01=hi_.mean() - lo_.mean() if len(hi_) and len(lo_) else np.nan,
                      n_de4=len(hi_), slope_pro=slp))
    G = pd.DataFrame(G); rows += G.to_dict("records")
    s = G.slope_de.dropna()
    rows.append(dict(kind="test", **tag, test="gene slopes of change vs D + E: share negative (sign test)", n=len(s), statistic=(s < 0).mean(), se=np.sqrt((s < 0).mean() * (s >= 0).mean() / len(s)),
                     p=binomtest(int((s < 0).sum()), len(s)).pvalue))
    rows.append(dict(kind="test", **tag, test="gene slopes of change vs D + E: median (Wilcoxon signed-rank)", n=len(s), statistic=s.median(), p=wilcoxon(s).pvalue))
    dd = G.diff_4_vs_01.dropna(); rows.append(dict(kind="test", **tag, test="gene mean change at >= 4 minus 0-1 D + E: median (Wilcoxon)", n=len(dd), statistic=dd.median(), p=wilcoxon(dd).pvalue))
    genes = p.gene.unique()
    # pooled >= 4 minus 0-1 with a gene bootstrap; per-gene sums and counts give the identical pooled means as 101's concatenation
    agg = p.assign(h=(p.de >= 4), l=(p.de <= 1)).groupby("gene").apply(lambda v: pd.Series(dict(sh=v.difference[v.h].sum(), nh=v.h.sum(), sl=v.difference[v.l].sum(), nl=v.l.sum())),
                                                                       include_groups=False).loc[genes]
    SH, NH, SL, NL = (agg[c].to_numpy(float) for c in ("sh", "nh", "sl", "nl")); gpos = {g: k for k, g in enumerate(genes)}
    def pooled_diff(gs):
        k = np.array([gpos[g] for g in gs]); return SH[k].sum() / NH[k].sum() - SL[k].sum() / NL[k].sum()
    obs = pooled_diff(genes); boot = np.array([pooled_diff(rng.choice(genes, len(genes), replace=True)) for _ in range(2000)])
    rows.append(dict(kind="test", **tag, test="pooled change at >= 4 minus 0-1 D + E, gene bootstrap 95 % interval", n=len(genes), statistic=obs, se=boot.std(), lo=np.percentile(boot, 2.5),
                     hi=np.percentile(boot, 97.5), p=2 * min((boot >= 0).mean(), (boot <= 0).mean())))
    longest = G.sort_values("codons", ascending=False).gene.tolist()
    for drop in (0, 5, 15, 30):
        v = p[~p.gene.isin(longest[:drop])]; r_, pp = spearmanr(v.de, v.difference)
        rows.append(dict(kind="test", **tag, test=f"pooled Spearman change vs D + E without the {drop} longest genes", n=len(v), statistic=r_, p=pp,
                         detail=f"longest dropped from {min(G.sort_values('codons', ascending=False).codons.iloc[:drop])} codons" if drop else ""))
    loo = []
    gv = p.gene.values
    for g in genes:
        m_ = gv != g; loo.append(spearmanr(p.de.values[m_], p.difference.values[m_])[1])
    rows.append(dict(kind="test", **tag, test="leave-one-gene-out Spearman change vs D + E: largest p", n=len(genes), statistic=np.nan, p=max(loo), detail=f"gene {genes[int(np.argmax(loo))]}"))
    G["contrib"] = (G.slope_de - G.slope_de.mean()).abs() * G.tested
    top = G.sort_values("contrib", ascending=False).head(10)
    v = p[~p.gene.isin(top.gene)]; r_, pp = spearmanr(v.de, v.difference)
    rows.append(dict(kind="test", **tag, test="pooled Spearman without the 10 most influential genes (|slope − mean| × codons)", n=len(v), statistic=r_, p=pp, detail=", ".join(top.gene)))
    # (1) position
    X = p[["de_up", "de_down"]].astype(float); y = p.difference
    Xc = X - X.groupby(p.gene).transform("mean"); yc = y - y.groupby(p.gene).transform("mean")
    beta = np.linalg.lstsq(Xc.values, yc.values, rcond=None)[0]
    gi = {g: np.where(gv == g)[0] for g in genes}; bb = []
    for _ in range(500):
        idx = np.concatenate([gi[g] for g in rng.choice(genes, len(genes), replace=True)])
        bb.append(np.linalg.lstsq(Xc.values[idx], yc.values[idx], rcond=None)[0])
    bb = np.array(bb)
    for k, lab in enumerate(("D + E upstream (codons i−5..i: P site, E site, upstream)", "D + E downstream (codons i+1..i+5: A site and downstream)")):
        rows.append(dict(kind="test", **tag, test=f"position: slope per residue, {lab}", n=len(p), statistic=beta[k], se=bb[:, k].std(), lo=np.percentile(bb[:, k], 2.5), hi=np.percentile(bb[:, k], 97.5),
                         p=2 * min((bb[:, k] >= 0).mean(), (bb[:, k] <= 0).mean())))
    # (2) N-terminal
    for lab, m in (("codons 16-115", p.start < 116), ("codons 116 to the end", p.start >= 116)):
        v = p[m]; b_ = np.polyfit(v.de, v.difference, 1)[0]; r_, pp = spearmanr(v.de, v.difference)
        rows.append(dict(kind="test", **tag, test=f"N-terminal: slope of change vs D + E, {lab}", n=len(v), statistic=b_, p=pp, detail=f"Spearman {r_:.4f}"))
    DEa, DIF, ST = p.de.values, p.difference.values, p.start.values
    def sl_diff(idx):
        a_ = idx[ST[idx] < 116]; b2 = idx[ST[idx] >= 116]
        return np.polyfit(DEa[a_], DIF[a_], 1)[0] - np.polyfit(DEa[b2], DIF[b2], 1)[0]
    obs = sl_diff(np.arange(len(p))); bd = np.array([sl_diff(np.concatenate([gi[g] for g in rng.choice(genes, len(genes), replace=True)])) for _ in range(500)])
    rows.append(dict(kind="test", **tag, test="N-terminal: slope difference (codons 16-115 minus 116 to the end), gene bootstrap", n=len(p), statistic=obs, se=bd.std(),
                     lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), p=2 * min((bd >= 0).mean(), (bd <= 0).mean())))
    # (4) proline
    r_, pp = spearmanr(p.pro, p.difference); rows.append(dict(kind="test", **tag, test="proline: pooled Spearman change vs prolines within ±5 codons", n=len(p), statistic=r_, p=pp))
    sp = G.slope_pro.dropna(); rows.append(dict(kind="test", **tag, test="proline: gene slopes, median (Wilcoxon)", n=len(sp), statistic=sp.median(), p=wilcoxon(sp).pvalue))
    rows.append(dict(kind="test", **tag, test="proline: gene slopes, share negative (sign test)", n=len(sp), statistic=(sp < 0).mean(), se=np.sqrt((sp < 0).mean() * (sp >= 0).mean() / len(sp)),
                     p=binomtest(int((sp < 0).sum()), len(sp)).pvalue))
    for b in range(0, 6):
        v = p[p.de == b] if b < 5 else p[p.de >= 5]
        rows.append(dict(kind="bin", **tag, feature="D + E", value=f"{b}" if b < 5 else ">= 5", n=len(v), mean_change=v.difference.mean(), se=v.difference.std() / np.sqrt(max(len(v), 1))))
    for b in range(0, 4):
        v = p[p.pro == b] if b < 3 else p[p.pro >= 3]
        rows.append(dict(kind="bin", **tag, feature="proline", value=f"{b}" if b < 3 else ">= 3", n=len(v), mean_change=v.difference.mean(), se=v.difference.std() / np.sqrt(max(len(v), 1))))
    cnt = reg[reg.counted]; SITES[(cell, w)] = cnt[["gene", "site", "direction"]]

# (3) queue upstream of slowed sites, both cell lines
OFF = np.arange(-15, 11)
for cell in ("U251", "HEK293"):
    allg = set(SITES[(cell, "Selected")].gene) | set(SITES[(cell, "Random")].gene)
    if cell == "U251":
        pr = pd.read_csv("Retired001To035/Gse141013GenomeProfiles_006.csv.gz", usecols=["gene", "principal_complete", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
        pr = pr[pr.principal_complete & (pr.cell_line == "U251") & pr.timepoint.isin(["T0", "T24"]) & pr.gene.isin(allg)]; t0, t1 = "T0", "T24"
    else:
        pr = pd.read_csv("KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "timepoint", "replicate", "rawRPF_codon_profile"])
        pr = pr[pr.principal_complete & pr.gene.isin(allg)]; t0, t1 = "control", "Nox4"
    prof = {}
    for g, t, r, v in zip(pr.gene, pr.timepoint, pr.replicate, pr.rawRPF_codon_profile):
        x = np.asarray(str(v).split(","), float)[:-1]; prof.setdefault((g, t), []).append(x / max(x[16:len(x) - 1].mean(), 1e-9))
    for w in ("Selected", "Random"):
        s = SITES[(cell, w)]
        for cls in ("slower", "faster"):
            M = []
            for r in s[s.direction == cls].itertuples():
                a0, a1 = prof.get((r.gene, t0)), prof.get((r.gene, t1))
                if not a0 or not a1:
                    continue
                i = int(r.site); L = len(a0[0])
                if i + OFF[0] < 16 or i + OFF[-1] >= L - 1:
                    continue
                m0 = np.mean([x[i + OFF] for x in a0], axis=0); m1 = np.mean([x[i + OFF] for x in a1], axis=0)
                M.append(np.log2((m1 + 0.05) / (m0 + 0.05)))
            M = np.array(M)
            for k, o in enumerate(OFF):
                rows.append(dict(kind="metagene", mrna_set=w, cell=cell, data=DATA[cell], sites=cls, offset=int(o), mean_log2_density_change=M[:, k].mean(), se=M[:, k].std() / np.sqrt(len(M)), n=len(M)))
            up = M[:, (OFF >= -10) & (OFF <= -4)].mean(axis=1); far = M[:, (OFF >= -15) & (OFF <= -11)].mean(axis=1)
            rows.append(dict(kind="test", mrna_set=w, cell=cell, data=DATA[cell], test=f"collisions: density change at −10..−4 minus −15..−11, {cls} sites (Wilcoxon)", n=len(M),
                             statistic=np.median(up - far), se=(up - far).std() / np.sqrt(len(M)), p=wilcoxon(up - far).pvalue))
R = pd.DataFrame(rows)
# check of the copied code against 101 (Selected)
o = pd.read_csv("AcidicSlowingTestsSelected_101.csv", low_memory=False); o = o[o.kind == "test"].copy()
o["test"] = o.test.str.replace("slower at T24", "slower sites").str.replace("faster at T24", "faster sites")
m = o.merge(R[(R.kind == "test") & (R.mrna_set == "Selected")], on=["data", "test"])
log(f"check against 101: {len(m)} tests matched; max |statistic old − new| {np.nanmax(np.abs(m.statistic_x - m.statistic_y)):.2e}; max |p old − p new| {np.nanmax(np.abs(m.p_x - m.p_y)):.2e}")
C = []
for (cell, test), v in R[R.kind == "test"].groupby(["cell", "test"], sort=False):
    a, b = v[v.mrna_set == "Selected"].iloc[0], v[v.mrna_set == "Random"].iloc[0]
    eff = (lambda x: x - 0.5) if "share negative" in test else (lambda x: x)
    C.append(dict(kind="compare", cell=cell, test=test, n_sel=a.n, statistic_sel=a.statistic, lo_sel=a.get("lo"), hi_sel=a.get("hi"), p_sel=a.p,
                  n_ran=b.n, statistic_ran=b.statistic, lo_ran=b.get("lo"), hi_ran=b.get("hi"), p_ran=b.p,
                  verdict=verdict(eff(a.statistic), a.p, eff(b.statistic), b.p) if "largest p" not in test else ("holds" if a.p < 0.05 and b.p < 0.05 else "not reproduced" if a.p < 0.05 else "neither significant")))
C = pd.DataFrame(C); R = pd.concat([R, C], ignore_index=True); R.to_csv("AcidicSlowingRandom_134.csv", index=False)
pd.set_option("display.width", 280); pd.set_option("display.max_colwidth", 95)
log(C.drop(columns="kind").to_string(index=False))
log(R[R.kind == "bin"][["mrna_set", "cell", "feature", "value", "n", "mean_change", "se"]].round(4).to_string(index=False))
