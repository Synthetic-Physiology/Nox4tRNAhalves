"""145: fit quality of the random mRNA sets (128) against the selected sets of version 01 (078 U251, 085/095/098 HEK293).

Why (Paper 1 version 02, rerun of Results section 1 / Figure 1 on the random sets): the same per-fit measures as 078, computed with
078's code on every fit csv, for four fit sets:
  U251 Selected   all fits in Gse141013PerCodonFit_073ProductionFits (292 genes x 5 profiles x 2 starts),
  HEK293 Selected all fits in KS2059PerCodonFit_085ProductionK89Fits (327 genes x 6 x 2, k 8.9),
  U251 Random     the 300 genes of RandomSetBothCellLines_128U251.txt (128 fit folder, else the production folder for reused genes),
  HEK293 Random   the 300 genes of RandomSetBothCellLines_128Hek293.txt (likewise).
Per fit (as 078): held-out log-likelihood gain per codon against a flat profile on the replicates not fitted (mean over the
held-out replicates of score.gain_per_codon_without_peaks); the same from the last trace round (as 098 panel C for HEK293);
ribosome ratio (monosome ribosomes N_mono / target N_target); collided share (1 - sim_mono / sim_total); correlation (r) of
measured and simulated 10-codon sums without capture peaks; start loss (protein-based start loss set: dv_start_source without
"none"; share with loss_start > 0 and its median there), end loss (D_end, loss_end). Per profile: the two starts agree within 2x and within +-20 % (share of codons
16..n-2, n = codons), r of log elongation rate (lambda).
Uncertainty: 95 % CI from a bootstrap over genes (1,000 resamples, seed 145). Selected vs Random: Mann-Whitney test on the
per-gene medians (share statistics: on the per-gene shares) and the bootstrap CI of the difference.
Outputs: FitQualityRandom_145.csv (kind fit, starts, stat), FitQualityRandom_145.log.
"""
import glob, os, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
PAT = r"(.+)_(U251_T\d+|HEK_\w+?)_rep(\d)_s(\d)$"


def one(f):
    tag = os.path.basename(f)[:-4]
    g, grp, rep, s = re.match(PAT, tag).groups()
    d = pd.read_csv(f, low_memory=False); p = d[d.kind == "params"].sort_values("codon"); sm = d[d.kind == "summary"].iloc[0]
    sc = d[d.kind == "score"]; tr = d[d.kind == "trace"]
    y = p.measured.to_numpy(); m = p.sim_mono.to_numpy() / p.sim_mono.sum(); c = p.capture_factor.to_numpy(); mu = y.sum() * m * c / (m * c).sum()
    k = p.capture_peak.astype(str).to_numpy() != "True"
    w = lambda v: np.convolve(v[k], np.ones(10), "valid")
    src = str(sm.dv_start_source)
    return dict(tag=tag, gene=g, group=grp, replicate=int(rep), start=int(s), codons=len(p), footprints=y.sum(),
                ribosome_ratio=sm.N_mono / sm.N_target, collided=1 - p.sim_mono.sum() / p.sim_total.sum(),
                held_out_gain=sc.gain_per_codon_without_peaks.dropna().mean(),
                held_out_gain_trace=float(tr.held_out_gain_per_codon.iloc[-1]) if len(tr) else np.nan,
                r_10codon=np.corrcoef(w(y), w(mu))[0, 1], start_loss_set=float("none" not in src), loss_start=sm.dv_loss_start,
                D_start=sm.dv_D_start, loss_end=sm.dv_loss_end, D_end=sm.dv_D_end), np.log(p.lam.to_numpy())


def files(fold_main, fold_prod, genes):
    out = {}
    for fo in ([fold_main, fold_prod] if fold_prod else [fold_main]):
        for f in sorted(glob.glob(f"{A}/{fo}/*.csv")):
            t = os.path.basename(f)[:-4]; m = re.match(PAT, t)
            if not m or (genes is not None and m.group(1) not in genes) or t in out:
                continue
            out[t] = f
    return list(out.values())


SETS = {("U251", "Selected"): ("Gse141013PerCodonFit_073ProductionFits", None, None),
        ("HEK293", "Selected"): ("KS2059PerCodonFit_085ProductionK89Fits", None, None),
        ("U251", "Random"): ("RandomSetBothCellLines_128U251Fits", "Gse141013PerCodonFit_073ProductionFits", "RandomSetBothCellLines_128U251.txt"),
        ("HEK293", "Random"): ("RandomSetBothCellLines_128Hek293Fits", "KS2059PerCodonFit_085ProductionK89Fits", "RandomSetBothCellLines_128Hek293.txt")}

if __name__ == "__main__":
    os.chdir(A); log = open("FitQualityRandom_145.log", "w", encoding="utf-8")
    def say(*a):
        s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()
    FIT, ST = [], []
    with Pool(12) as pool:
        for (cell, sel), (fm, fp, gl) in SETS.items():
            genes = set(open(gl).read().split()) if gl else None
            fl = files(fm, fp, genes); res = pool.map(one, fl, chunksize=8)
            fits = pd.DataFrame([r for r, _ in res]).assign(cell=cell, set=sel); lam = {r["tag"]: l for r, l in res}
            for t in fits.tag[fits.start == 0]:
                t1 = t[:-1] + "1"
                if t1 in lam:
                    a, b = lam[t], lam[t1]; lr = a[16:-1] - b[16:-1]; f0 = fits.set_index("tag").loc[t]
                    ST.append(dict(kind="starts", cell=cell, set=sel, tag=t[:-3], gene=f0.gene, group=f0.group, replicate=f0.replicate,
                                   lam_within2x=np.mean(np.abs(lr) <= np.log(2)), lam_within20=np.mean(np.abs(lr) <= np.log(1.2)),
                                   r_log_lam=np.corrcoef(a[16:-1], b[16:-1])[0, 1]))
            FIT.append(fits.assign(kind="fit")); say(f"{cell} {sel}: {len(fits)} fits of {fits.gene.nunique()} genes")
    F = pd.concat(FIT, ignore_index=True); S = pd.DataFrame(ST)
    rng = np.random.default_rng(145)
    MEAS = [("held-out gain per codon, median", F, "held_out_gain", np.nanmedian),
            ("held-out gain per codon > 0, share of fits", F, "held_out_gain", lambda x: np.mean(x[np.isfinite(x)] > 0)),
            ("held-out gain (last trace round, as 098 C) > 0, share of fits", F, "held_out_gain_trace", lambda x: np.mean(x[np.isfinite(x)] > 0)),
            ("held-out gain (last trace round), median", F, "held_out_gain_trace", np.nanmedian),
            ("ribosome ratio (simulated / target), median", F, "ribosome_ratio", np.nanmedian),
            ("collided share, median", F, "collided", np.nanmedian),
            ("r of 10-codon sums without peaks, median", F, "r_10codon", np.nanmedian),
            ("start loss from the protein (072) applied, share of fits", F, "start_loss_set", np.nanmean),
            ("start loss > 0, share of fits", F, "loss_start", lambda x: np.mean(x[np.isfinite(x)] > 0)),
            ("start loss where > 0, median", F, "loss_start", None),
            ("end loss D_end, median", F, "D_end", np.nanmedian),
            ("end loss > 0, share of fits", F, "loss_end", lambda x: np.mean(x[np.isfinite(x)] > 0)),
            ("starts agree within 2x, median share of codons", S, "lam_within2x", np.nanmedian),
            ("starts agree within +-20 %, median share of codons", S, "lam_within20", np.nanmedian),
            ("r of log lambda between starts, median", S, "r_log_lam", np.nanmedian)]
    rows = []
    for name, T, col, fn in MEAS:
        if name == "start loss where > 0, median":
            T = T[T.loss_start > 0]; fn = np.nanmedian
        per = {}
        for cell in ("U251", "HEK293"):
            for sel in ("Selected", "Random"):
                v = T[(T.cell == cell) & (T.set == sel)]
                if not len(v):
                    continue
                gv = {g: x[col].to_numpy(float) for g, x in v.groupby("gene")}; gl = list(gv)
                est = fn(np.concatenate([gv[g] for g in gl]))
                bs = [fn(np.concatenate([gv[gl[i]] for i in rng.integers(0, len(gl), len(gl))])) for _ in range(1000)]
                per[(cell, sel)] = (est, np.array(bs), np.array([fn(gv[g]) if np.isfinite(gv[g]).any() else np.nan for g in gl]))
                rows.append(dict(kind="stat", measure=name, cell=cell, set=sel, n=len(v), genes=len(gl), value=est, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
            if (cell, "Selected") in per and (cell, "Random") in per:
                (e0, b0, g0), (e1, b1, g1) = per[(cell, "Selected")], per[(cell, "Random")]; dd = b1 - b0
                g0, g1 = g0[np.isfinite(g0)], g1[np.isfinite(g1)]
                try:
                    pmw = mannwhitneyu(g0, g1).pvalue
                except ValueError:
                    pmw = np.nan
                rows.append(dict(kind="stat", measure=name, cell=cell, set="Random - Selected", value=e1 - e0, lo=np.nanpercentile(dd, 2.5), hi=np.nanpercentile(dd, 97.5),
                                 p_mannwhitney_genes=pmw))
    R = pd.DataFrame(rows)
    pd.concat([F, S, R], ignore_index=True).to_csv("FitQualityRandom_145.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70); pd.set_option("display.max_rows", 200)
    say(R[["measure", "cell", "set", "n", "genes", "value", "lo", "hi", "p_mannwhitney_genes"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log.close()
