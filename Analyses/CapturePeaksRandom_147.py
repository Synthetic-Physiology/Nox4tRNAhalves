"""147: capture peaks in the random mRNA sets (128): peak check of 074 and capture-region test of 090, against the selected sets.

Why (Paper 1 version 02, rerun of Figure 1E and the capture-peak claims of Results section 1 on the random sets). Version 01:
074 (U251 selected, 292 genes) found 87 % of single-codon peaks reproduced in all other libraries of the same condition, and no
queue of ribosomes upstream of reproduced peaks (Figure 1E, 8,933 peaks); 090 found that local changes in regions with a capture
codon agree with the measured density on their other codons as often as the counted regions.
(a) Peak check, code copied from 074 (nothing imported), applied to four sets: U251 Selected (Gse141013PerCodonFit_067Genes.txt,
    recomputed as a check of the copy), U251 Random (RandomSetBothCellLines_128U251.txt), HEK293 Selected (the 327 genes of the
    k 8.9 fits) and HEK293 Random (RandomSetBothCellLines_128Hek293.txt). Peaks per measured RPF profile (raw footprint counts
    (rawRPF); U251 T0 reps 1-2, T24 reps 1-3 from the 006 export; HEK293 control/Nox4 reps 1-3 from the 047 export), codons
    16..n-2 (n = codons), >= 10 footprints, height >= 5 x the profile mean; reproduced in another library of the same condition
    if height >= 2.5 and >= 3 footprints at the codon +-1. Classes: true pause (all other libraries), partial, jackpot candidate
    (none). HEK293 was not peak-checked in version 01 (its common capture set came from 083); here it is checked the same way.
(b) Metagene around reproduced peaks of height >= 10 (074): offsets -60..+60, peak codon and other codons with >= 10 footprints
    left out, mean height (profile mean 1) +- SE per offset, band means. Queue test (new, the window marked in Figure 1E): per peak
    the mean height at -11..-8 minus the mean at -30..-12 (local upstream level); mean difference +- SE over peaks, one-sample t
    test; split into -11..-9 and -8 alone (the metagene rises monotonically from -8 to the peak); also the band means with a bootstrap over genes (1,000 resamples, seed 147) for the 95 % CI.
(c) Capture-region test (090) on the regions of the random-set local test (129): capture codons per gene = union of the capture
    peaks of all fits of the gene (as 090 for U251; for HEK293 the common capture set, identical in all fits). Per region the
    footprint density relative to the profile mean, mean over the replicates of a condition; agrees when the density falls where
    the elongation rate (lambda) rises (faster) and rises where it falls. Shares (95 % Wilson CI, binomial test against 50 %): capture
    regions on all codons, on their other codons, on the capture codons only; counted regions (129 counted, measured on non-capture
    codons); unchanged single codons (FDR > 0.5, 40,000 sampled, seed 90) with and without a capture codon; replicates fully
    separated against chance (U251 2 vs 3 profiles 20 %, HEK293 3 vs 3 10 %); Fisher test capture regions (other codons) vs counted
    regions. Selected values read from CaptureRegionTestSelected_090.csv.
Outputs: CapturePeaksRandom_147.csv (kind peaksummary, metagene, band, queue, region, test, compare), CapturePeaksRandom_147.log.
"""
import glob, os, re
import numpy as np, pandas as pd
from scipy.stats import binomtest, fisher_exact, ttest_1samp, norm
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
MINC, MINH, REPH, REPC, SKIP, W = 10, 5.0, 2.5, 3, 16, 60
log = open("CapturePeaksRandom_147.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


# profiles
pu = pd.read_csv("Retired001To035/Gse141013GenomeProfiles_006.csv.gz", usecols=["gene", "principal_complete", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
pu = pu[pu.principal_complete & (pu.cell_line == "U251") & pu.timepoint.isin(["T0", "T24"])]
PROF = {"U251": {(g, t, int(r)): np.asarray(v.split(","), float)[:-1] for g, t, r, v in zip(pu.gene, pu.timepoint, pu.replicate, pu.rawRPF_codon_profile)}}
ph = pd.read_csv("KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "timepoint", "replicate", "rawRPF_codon_profile"])
ph = ph[ph.principal_complete & ph.timepoint.isin(["control", "Nox4"])]
PROF["HEK293"] = {(g, t, int(r)): np.asarray(v.split(","), float)[:-1] for g, t, r, v in zip(ph.gene, ph.timepoint, ph.replicate, ph.rawRPF_codon_profile)}
del pu, ph
COND = {"U251": ("T0", "T24"), "HEK293": ("control", "Nox4")}
hek_sel = sorted({re.match(r"(.+)_HEK_", os.path.basename(f)).group(1) for f in glob.glob("KS2059PerCodonFit_085ProductionK89Fits/*.csv")})
GENESETS = {("U251", "Selected"): [l.strip() for l in open("Gse141013PerCodonFit_067Genes.txt") if l.strip()],
            ("U251", "Random"): open("RandomSetBothCellLines_128U251.txt").read().split(),
            ("HEK293", "Selected"): hek_sel, ("HEK293", "Random"): open("RandomSetBothCellLines_128Hek293.txt").read().split()}

rows, rng = [], np.random.default_rng(147)
for (cell, sel), genes in GENESETS.items():
    gs = set(genes); prof = {k: v for k, v in PROF[cell].items() if k[0] in gs}; pk = []
    for (g, t, r), x in prof.items():                                     # 074 peak loop
        L = len(x); mean = x[SKIP:L - 1].mean()
        if mean <= 0:
            continue
        h = x / mean
        same = [(g, t, r2) for r2 in (1, 2, 3) if r2 != r and (g, t, r2) in prof]
        for i in np.where((x >= MINC) & (h >= MINH))[0]:
            if i < SKIP or i >= L - 1:
                continue
            def height(key):
                y = prof[key]; m = y[SKIP:L - 1].mean()
                if m <= 0:
                    return np.nan, 0
                w = slice(max(i - 1, 0), min(i + 2, L)); j = max(range(w.start, w.stop), key=lambda k: y[k])
                return y[j] / m, y[j]
            hs = [height(k) for k in same]; rep = [hh >= REPH and cc >= REPC for hh, cc in hs]
            cls = "true pause" if same and all(rep) else ("jackpot candidate" if same and not any(rep) else ("partial" if same else "no other library"))
            pk.append(dict(gene=g, timepoint=t, replicate=r, codon=int(i), height=h[i], cls=cls))
    df = pd.DataFrame(pk); n = len(df)
    say(f"{cell} {sel}: profiles {len(prof)} of {len({k[0] for k in prof})} genes; peaks {n} in {df.gene.nunique()} genes; "
        + ", ".join(f"{c} {k} ({k / n:.1%})" for c, k in df.cls.value_counts().items()))
    gfp = {}                                                               # footprints per codon per gene (mean over profiles), for context
    for (g, t, r), x in prof.items():
        gfp.setdefault(g, []).append(x[SKIP:len(x) - 1].mean())
    for c in ("true pause", "partial", "jackpot candidate"):
        k = int((df.cls == c).sum()); p_, lo, hi = wilson(k, n)
        rows.append(dict(kind="peaksummary", cell=cell, set=sel, cls=c, peaks=k, total=n, share=p_, lo=lo, hi=hi, genes=len({k_[0] for k_ in prof}),
                         genes_with_peaks=df.gene.nunique(), fp_per_codon_median=np.median([np.mean(v) for v in gfp.values()]),
                         peaks_per_profile_median=df.groupby(["gene", "timepoint", "replicate"]).size().reindex(list(prof), fill_value=0).median()))
    # metagene (074) + queue test
    acc, gid, qd = [], [], []
    for r in df[(df.cls == "true pause") & (df.height >= 10)].itertuples():
        x = prof[(r.gene, r.timepoint, int(r.replicate))]; L = len(x); i = int(r.codon)
        if i - W < SKIP or i + W >= L - 1:
            continue
        seg = x[i - W:i + W + 1].copy(); seg[W] = np.nan; o = np.arange(len(seg)); seg[(seg >= MINC) & (o != W)] = np.nan
        seg = seg / x[SKIP:L - 1].mean(); acc.append(seg); gid.append(r.gene)
        win, base = np.nanmean(seg[W - 11:W - 7]), np.nanmean(seg[W - 30:W - 11])
        qd.append(dict(win=win, base=base, diff=win - base, diff_119=np.nanmean(seg[W - 11:W - 8]) - base, diff_8=seg[W - 8] - base))
    Aa = np.array(acc); off = np.arange(-W, W + 1); gid = np.array(gid)
    mg = np.nanmean(Aa, axis=0); se = np.nanstd(Aa, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(Aa), axis=0))
    rows += [dict(kind="metagene", cell=cell, set=sel, offset=int(o_), mean_height=m_, se=s_, peaks=len(Aa)) for o_, m_, s_ in zip(off, mg, se)]
    BANDS = [(-60, -31), (-30, -11), (-11, -8), (-10, -1), (1, 10), (11, 30), (31, 60)]
    ug = np.unique(gid); idx = {g: np.where(gid == g)[0] for g in ug}
    boot = []
    for _ in range(1000):
        sel_i = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))]); m_ = np.nanmean(Aa[sel_i], axis=0)
        boot.append([np.nanmean(m_[(off >= a) & (off <= b)]) for a, b in BANDS])
    boot = np.array(boot)
    for j, (a, b) in enumerate(BANDS):
        rows.append(dict(kind="band", cell=cell, set=sel, band=f"{a}..{b}", value=float(np.nanmean(mg[(off >= a) & (off <= b)])),
                         lo=np.percentile(boot[:, j], 2.5), hi=np.percentile(boot[:, j], 97.5), peaks=len(Aa), genes=len(ug)))
    Q = pd.DataFrame(qd).dropna(subset=["diff"]); t = ttest_1samp(Q["diff"], 0)
    rows.append(dict(kind="queue", cell=cell, set=sel, peaks=len(Q), window_mean=Q.win.mean(), window_se=Q.win.std(ddof=1) / np.sqrt(len(Q)),
                     base_mean=Q.base.mean(), base_se=Q.base.std(ddof=1) / np.sqrt(len(Q)), diff_mean=Q["diff"].mean(), diff_se=Q["diff"].std(ddof=1) / np.sqrt(len(Q)),
                     p_t=t.pvalue, diff_m11_m9_mean=Q.diff_119.mean(), diff_m11_m9_se=Q.diff_119.std(ddof=1) / np.sqrt(len(Q)), p_t_m11_m9=ttest_1samp(Q.diff_119.dropna(), 0).pvalue,
                     diff_m8_mean=Q.diff_8.mean(), diff_m8_se=Q.diff_8.std(ddof=1) / np.sqrt(Q.diff_8.notna().sum()), p_t_m8=ttest_1samp(Q.diff_8.dropna(), 0).pvalue))
    say(f"  metagene around {len(Aa)} reproduced peaks (height >= 10) in {len(ug)} genes: "
        + ", ".join(f"{a}..{b} {np.nanmean(mg[(off >= a) & (off <= b)]):.2f}" for a, b in BANDS)
        + f"; max SE {np.nanmax(se):.3f}; queue window -11..-8 {Q.win.mean():.3f} ± {Q.win.std(ddof=1) / np.sqrt(len(Q)):.3f} vs -30..-12 "
          f"{Q.base.mean():.3f} ± {Q.base.std(ddof=1) / np.sqrt(len(Q)):.3f}, difference {Q['diff'].mean():+.3f} ± {Q['diff'].std(ddof=1) / np.sqrt(len(Q)):.3f} (t test p {t.pvalue:.2g})")

# (c) capture-region test (090) on the 129 regions
FITS = {"U251": (["RandomSetBothCellLines_128U251Fits", "Gse141013PerCodonFit_073ProductionFits"], r"(.+)_U251_(T0|T24)_rep(\d)_s(\d)$", "LocalChangeRandomSet_129U251.csv",
                 (("T0", (1, 2)), ("T24", (1, 2, 3))), 0.2, "GSE141013"),
        "HEK293": (["RandomSetBothCellLines_128Hek293Fits", "KS2059PerCodonFit_085ProductionK89Fits"], r"(.+)_HEK_(control|Nox4)_rep(\d)_s(\d)$", "LocalChangeRandomSet_129Hek293.csv",
                   (("control", (1, 2, 3)), ("Nox4", (1, 2, 3))), 0.1, "KS2059")}


def rel(x, cods):
    cods = [c for c in cods if 16 <= c < len(x) - 1]
    return np.nan if not cods else x[cods].mean() / x[16:len(x) - 1].mean()


rng90 = np.random.default_rng(90); T = []
for cell, (folds, pat, f129, groups, chance, selname) in FITS.items():
    G = set(GENESETS[(cell, "Random")]); cap, seen = {}, set()
    for fo in folds:
        for f in glob.glob(f"{fo}/*.csv"):
            m = re.match(pat, os.path.basename(f)[:-4])
            if not m or m.group(1) not in G or m.groups() in seen:
                continue
            seen.add(m.groups()); p = pd.read_csv(f, low_memory=False, usecols=["kind", "codon", "capture_peak"]); p = p[p.kind == "params"]
            cap.setdefault(m.group(1), set()).update(p.codon[p.capture_peak.astype(str) == "True"].astype(int))
    d = pd.read_csv(f129, low_memory=False); reg = d[d.kind == "region"]; P = PROF[cell]; (g0, r0), (g1, r1) = groups
    R = []
    for r in reg.itertuples():
        g, st, en = r.gene, int(r.start), int(r.end); cods = list(range(st, en + 1)); capc = [c for c in cods if c in cap.get(g, set())]
        nonc = [c for c in cods if c not in capc]; faster = r.direction == "faster"
        def agree(cs):
            if not cs:
                return np.nan
            a = np.mean([rel(P[(g, g0, k)], cs) for k in r0]); b = np.mean([rel(P[(g, g1, k)], cs) for k in r1])
            return float((b < a) if faster else (b > a)) if np.isfinite(a) and np.isfinite(b) else np.nan
        R.append(dict(kind="region", cell=cell, set="Random", gene=g, start=st, end=en, direction=r.direction, cap=bool(capc), counted=str(r.counted) == "True",
                      agree_all=agree(cods), agree_noncap=agree(nonc), agree_capcodon=agree(capc), agree_129=float(str(r.measured_agrees) == "True"),
                      separated=float(str(r.replicates_separate) == "True")))
    R = pd.DataFrame(R); rows += R.to_dict("records")
    pos = d[(d.kind == "position") & (d.determinant == "log2 lambda") & (d.resolution == 1) & (d.fdr > 0.5)]
    pos = pos.iloc[rng90.choice(len(pos), min(len(pos), 40000), replace=False)]; B = []
    for g, i, dd in zip(pos.gene, pos.start.astype(int), pos.difference):
        a = np.mean([rel(P[(g, g0, k)], [i]) for k in r0]); b = np.mean([rel(P[(g, g1, k)], [i]) for k in r1])
        B.append(dict(cap=i in cap.get(g, set()), agree=float((b < a) if dd > 0 else (b > a))))
    B = pd.DataFrame(B); c_, k_ = R[R.cap], R[R.counted]
    for lab, col, sub in (("capture regions, all codons", "agree_all", c_), ("capture regions, without the capture codons", "agree_noncap", c_),
                          ("capture regions, capture codons only", "agree_capcodon", c_), ("counted regions", "agree_129", k_),
                          ("regions without a capture codon", "agree_all", R[~R.cap])):
        s = sub[col].dropna(); n, kk = len(s), int(s.sum()); p_, lo, hi = wilson(kk, n)
        T.append(dict(kind="test", cell=cell, set="Random", category=lab, n=n, agree=kk, share=p_, lo=lo, hi=hi, p_vs_50=binomtest(kk, n, 0.5).pvalue if n else np.nan))
    s = c_.separated; p_, lo, hi = wilson(int(s.sum()), len(s))
    T.append(dict(kind="test", cell=cell, set="Random", category="capture regions, replicates fully separated", n=len(s), agree=int(s.sum()), share=p_, lo=lo, hi=hi,
                  chance=chance, p_vs_chance=binomtest(int(s.sum()), len(s), chance).pvalue if len(s) else np.nan))
    for flag in (True, False):
        b = B[B.cap == flag].agree; p_, lo, hi = wilson(int(b.sum()), len(b))
        T.append(dict(kind="test", cell=cell, set="Random", category=f"unchanged codons (FDR > 0.5), {'capture codon' if flag else 'no capture codon'}", n=len(b),
                      agree=int(b.sum()), share=p_, lo=lo, hi=hi, p_vs_50=binomtest(int(b.sum()), len(b), 0.5).pvalue))
    a1, a2 = c_.agree_noncap.dropna(), k_.agree_129
    T.append(dict(kind="test", cell=cell, set="Random", category="Fisher: capture regions without capture codons vs counted regions", n=len(a1) + len(a2),
                  p_vs_50=fisher_exact([[int(a1.sum()), len(a1) - int(a1.sum())], [int(a2.sum()), len(a2) - int(a2.sum())]])[1]))
    say(f"{cell} Random: regions {len(R)}, with a capture codon {int(R.cap.sum())}, counted {int(R.counted.sum())}; capture regions without a non-capture codon "
        f"{int((R.cap & R.agree_noncap.isna()).sum())}")
T = pd.DataFrame(T)
# Selected (090) side by side
S90 = pd.read_csv("CaptureRegionTestSelected_090.csv", low_memory=False); S90 = S90[S90.kind == "test"]; CMP = []
for cell, (*_, selname) in FITS.items():
    for r in T[T.cell == cell].itertuples():
        s = S90[(S90.data == selname) & (S90.category == r.category)]
        if not len(s) or not np.isfinite(r.share if pd.notna(r.share) else np.nan):
            continue
        s = s.iloc[0]; n1, k1, n2, k2 = int(s.n), int(s.agree), int(r.n), int(r.agree)
        CMP.append(dict(kind="compare", cell=cell, category=r.category, sel_n=n1, sel_share=s.share, sel_lo=s.lo, sel_hi=s.hi, rnd_n=n2, rnd_share=r.share, rnd_lo=r.lo, rnd_hi=r.hi,
                        p_fisher_sel_vs_rnd=fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]))
    for cat in ("Fisher: capture regions without capture codons vs counted regions",):
        s = S90[(S90.data == selname) & (S90.category == cat)]; r = T[(T.cell == cell) & (T.category == cat)]
        CMP.append(dict(kind="compare", cell=cell, category=cat, sel_p=float(s.p_vs_50.iloc[0]) if len(s) else np.nan, rnd_p=float(r.p_vs_50.iloc[0])))
C = pd.DataFrame(CMP)
# peak check: Selected vs Random (Fisher on the true-pause share), queue difference Selected vs Random (z)
PS = pd.DataFrame([r for r in rows if r["kind"] == "peaksummary"]); QQ = pd.DataFrame([r for r in rows if r["kind"] == "queue"]); CP = []
for cell in ("U251", "HEK293"):
    a = PS[(PS.cell == cell) & (PS.set == "Selected") & (PS.cls == "true pause")].iloc[0]; b = PS[(PS.cell == cell) & (PS.set == "Random") & (PS.cls == "true pause")].iloc[0]
    qa = QQ[(QQ.cell == cell) & (QQ.set == "Selected")].iloc[0]; qb = QQ[(QQ.cell == cell) & (QQ.set == "Random")].iloc[0]
    CP.append(dict(kind="compare", cell=cell, category="peaks reproduced in all other libraries (true pause)", sel_n=int(a.total), sel_share=a.share, sel_lo=a.lo, sel_hi=a.hi,
                   rnd_n=int(b.total), rnd_share=b.share, rnd_lo=b.lo, rnd_hi=b.hi,
                   p_fisher_sel_vs_rnd=fisher_exact([[int(a.peaks), int(a.total - a.peaks)], [int(b.peaks), int(b.total - b.peaks)]])[1]))
    CP.append(dict(kind="compare", cell=cell, category="queue: height -11..-8 minus -30..-12", sel_n=int(qa.peaks), sel_share=qa.diff_mean, sel_lo=qa.diff_mean - 1.96 * qa.diff_se,
                   sel_hi=qa.diff_mean + 1.96 * qa.diff_se, sel_p=qa.p_t, rnd_n=int(qb.peaks), rnd_share=qb.diff_mean, rnd_lo=qb.diff_mean - 1.96 * qb.diff_se,
                   rnd_hi=qb.diff_mean + 1.96 * qb.diff_se, rnd_p=qb.p_t, p_z_sel_vs_rnd=2 * norm.sf(abs(qb.diff_mean - qa.diff_mean) / np.hypot(qa.diff_se, qb.diff_se))))
C = pd.concat([pd.DataFrame(CP), C], ignore_index=True)
pd.concat([pd.DataFrame(rows), T, C], ignore_index=True).to_csv("CapturePeaksRandom_147.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
say(PS.drop(columns="kind").round(4).to_string(index=False))
say(pd.DataFrame([r for r in rows if r["kind"] == "band"]).drop(columns="kind").round(3).to_string(index=False))
say(QQ.drop(columns="kind").round(4).to_string(index=False))
say(T.drop(columns="kind").round(4).to_string(index=False))
say(C.drop(columns="kind").round(4).to_string(index=False))
log.close()
