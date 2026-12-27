"""199: first look at the HeLa per-codon pilot fits (50 genes x 3 time points x 3 replicates x 2 starts = 900 fits, Trillium 2026-12-21).

Why (user 2026-12-21): the full run of 5,400 fits starts only after a look at the pilot. The look uses the per-fit quality measures of
145 (code of 078), so the HeLa fits sit next to the HEK293 and U251 random-set fits of 128 that the paper already uses:
held-out log-likelihood gain per codon against a flat profile (replicates not fitted), its share > 0, ribosome ratio (simulated /
target), collided share, r of measured vs simulated 10-codon sums without capture peaks, start and end loss, and per profile the
agreement of the two starts (share of codons within 2x and within +-20 %, r of log elongation rate lambda).
Per time point (HeLa_0h, HeLa_1h, HeLa_8h) and pooled; 95 % CI from a bootstrap over genes (1,000 resamples, seed 199). The HEK293 and
U251 reference values are read from FitQualityRandom_145.csv (Random set), not recomputed.
Inputs: HelaPerCodonFit_199Fits/*.csv (fetched from Trillium). Outputs: HelaPilotFitQuality_199.csv, HelaPilotFitQuality_199.log.
"""
import glob, os, re
from multiprocessing import Pool
import numpy as np, pandas as pd
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
PAT = r"(.+)_(HeLa_\d+h)_rep(\d)_s(\d)$"


def one(f):                                                          # = 145 one(), HeLa tag pattern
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


if __name__ == "__main__":
    os.chdir(A); log = open("HelaPilotFitQuality_199.log", "w", encoding="utf-8")
    def say(*a):
        s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()
    genes = [g.strip() for g in open("HelaPerCodonFit_199Genes.txt") if g.strip()]   # the folder also holds full-run fits since the layout test
    pilot = {genes[int(l.split()[0])] for l in open("HelaPerCodonFit_199PilotTasks.txt") if l.strip()}
    fl = sorted(f for f in glob.glob(f"{A}/HelaPerCodonFit_199Fits/*.csv")
                if re.match(PAT, os.path.basename(f)[:-4]) and re.match(PAT, os.path.basename(f)[:-4]).group(1) in pilot)
    with Pool(12) as pool:
        res = pool.map(one, fl, chunksize=8)
    F = pd.DataFrame([r for r, _ in res]); lam = {r["tag"]: l for r, l in res}
    say(f"HeLa pilot: {len(F)} fits of {F.gene.nunique()} genes; per time point: {F.group.value_counts().sort_index().to_dict()}")
    ST = []
    for t in F.tag[F.start == 0]:
        t1 = t[:-1] + "1"
        if t1 in lam:
            a, b = lam[t], lam[t1]; lr = a[16:-1] - b[16:-1]; f0 = F.set_index("tag").loc[t]
            ST.append(dict(tag=t[:-3], gene=f0.gene, group=f0.group, replicate=f0.replicate, lam_within2x=np.mean(np.abs(lr) <= np.log(2)),
                           lam_within20=np.mean(np.abs(lr) <= np.log(1.2)), r_log_lam=np.corrcoef(a[16:-1], b[16:-1])[0, 1]))
    S = pd.DataFrame(ST); say(f"profiles with both starts: {len(S)}")
    MEAS = [("held-out gain per codon, median", F, "held_out_gain", np.nanmedian),
            ("held-out gain per codon > 0, share of fits", F, "held_out_gain", lambda x: np.mean(x[np.isfinite(x)] > 0)),
            ("ribosome ratio (simulated / target), median", F, "ribosome_ratio", np.nanmedian),
            ("collided share, median", F, "collided", np.nanmedian),
            ("r of 10-codon sums without peaks, median", F, "r_10codon", np.nanmedian),
            ("start loss > 0, share of fits", F, "loss_start", lambda x: np.mean(x[np.isfinite(x)] > 0)),
            ("end loss > 0, share of fits", F, "loss_end", lambda x: np.mean(x[np.isfinite(x)] > 0)),
            ("starts agree within 2x, median share of codons", S, "lam_within2x", np.nanmedian),
            ("starts agree within +-20 %, median share of codons", S, "lam_within20", np.nanmedian),
            ("r of log lambda between starts, median", S, "r_log_lam", np.nanmedian)]
    ref = pd.read_csv("TablesAndScripts/FitQualityRandom_145.csv", low_memory=False)
    ref = ref[(ref.kind == "stat") & (ref.set == "Random")].set_index(["measure", "cell"])
    rng = np.random.default_rng(199); rows = []
    for name, T, col, fn in MEAS:
        for grp in ("HeLa_0h", "HeLa_1h", "HeLa_8h", "HeLa all"):
            v = T if grp == "HeLa all" else T[T.group == grp]
            gv = {g: x[col].to_numpy(float) for g, x in v.groupby("gene")}; gl = list(gv)
            est = fn(np.concatenate([gv[g] for g in gl]))
            bs = [fn(np.concatenate([gv[gl[i]] for i in rng.integers(0, len(gl), len(gl))])) for _ in range(1000)]
            rows.append(dict(measure=name, cell="HeLa", group=grp, n=len(v), genes=len(gl), value=est, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
        for cell in ("HEK293", "U251"):
            if (name, cell) in ref.index:
                r = ref.loc[(name, cell)]
                rows.append(dict(measure=name, cell=cell, group="Random (145)", n=r.n, genes=r.genes, value=r.value, lo=r.lo, hi=r.hi))
    R = pd.DataFrame(rows)
    pd.concat([F.assign(kind="fit"), S.assign(kind="starts"), R.assign(kind="stat")], ignore_index=True).to_csv("HelaPilotFitQuality_199.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 200)
    say(R[["measure", "cell", "group", "n", "genes", "value", "lo", "hi"]].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    log.close()
