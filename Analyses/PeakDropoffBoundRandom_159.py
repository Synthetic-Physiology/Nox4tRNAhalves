"""159 — Are ribosomes lost at strong footprint peaks? A drop-off bound per peak, random mRNA sets (128).

Question (user 2026-10-12): strong single-codon peaks recur in about 90 % of libraries but have no queue of ribosomes upstream
(147). If a peak were a pause whose ribosomes are released by drop-off instead of queuing, the footprint density downstream of the
peak would be lower than upstream. Drop-off is fitted only in blocks of 10 codons, so it is tested here directly on the profiles.
Method: peaks as in 147 (raw footprint counts per measured RPF profile; codons 16..n-2; >= 10 footprints and >= 5 x the profile
mean; reproduced in all other libraries of the same condition; metagene peaks of height >= 10 with 60 codons on both sides).
Per peak: mean density at +11..+60 (downstream, beyond the footprint of the peak ribosome) over the mean at -60..-11
(upstream), codons with >= 10 footprints left out on both sides (as in the 147 metagene); log2 ratio. Control: the same ratio at
up to 5 random positions per peak in the same profile (seed 159), at least 70 codons from any peak and not themselves >= 10
footprints, because density also changes along the CDS without peaks. Excess loss at peaks = mean log2 ratio (peaks) minus mean
log2 ratio (control); 95 % CI from a bootstrap over genes (1,000 resamples). Loss fraction = 1 - 2^(excess), with its upper 95 %
bound. Dose test: Spearman correlation of the per-peak log2 ratio with the log2 peak height (a pause released by drop-off should
lose more ribosomes behind higher peaks).
Outputs: PeakDropoffBoundRandom_159.csv (kind peak, summary, height_bin), .log, figure PeakDropoffBoundRandom_159.png + .ipynb.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
MINC, MINH, REPH, REPC, SKIP, W, IN = 10, 5.0, 2.5, 3, 16, 60, 11
log = open("PeakDropoffBoundRandom_159.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


pu = pd.read_csv("Retired001To035/Gse141013GenomeProfiles_006.csv.gz", usecols=["gene", "principal_complete", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
pu = pu[pu.principal_complete & (pu.cell_line == "U251") & pu.timepoint.isin(["T0", "T24"])]
PROF = {"U251": {(g, t, int(r)): np.asarray(v.split(","), float)[:-1] for g, t, r, v in zip(pu.gene, pu.timepoint, pu.replicate, pu.rawRPF_codon_profile)}}
ph = pd.read_csv("KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "timepoint", "replicate", "rawRPF_codon_profile"])
ph = ph[ph.principal_complete & ph.timepoint.isin(["control", "Nox4"])]
PROF["HEK293"] = {(g, t, int(r)): np.asarray(v.split(","), float)[:-1] for g, t, r, v in zip(ph.gene, ph.timepoint, ph.replicate, ph.rawRPF_codon_profile)}
del pu, ph
GENES = {"U251": open("RandomSetBothCellLines_128U251.txt").read().split(), "HEK293": open("RandomSetBothCellLines_128Hek293.txt").read().split()}
rng = np.random.default_rng(159)


def ratio(x, i, mean):
    """log2 of mean density downstream (+11..+60) over upstream (-60..-11); codons >= MINC left out."""
    up = x[i - W:i - IN + 1].astype(float); dn = x[i + IN:i + W + 1].astype(float)
    up = up[up < MINC]; dn = dn[dn < MINC]
    if len(up) < 25 or len(dn) < 25 or up.mean() <= 0 or dn.mean() <= 0:
        return np.nan
    return np.log2(dn.mean() / up.mean())


rows = []
for cell, genes in GENES.items():
    gs = set(genes); prof = {k: v for k, v in PROF[cell].items() if k[0] in gs}
    pk = []
    for (g, t, r), x in prof.items():
        L = len(x); mean = x[SKIP:L - 1].mean()
        if mean <= 0:
            continue
        h = x / mean; same = [(g, t, r2) for r2 in (1, 2, 3) if r2 != r and (g, t, r2) in prof]
        peaks_here = [i for i in np.where((x >= MINC) & (h >= MINH))[0] if SKIP <= i < L - 1]
        for i in peaks_here:
            def height(key):
                y = prof[key]; m = y[SKIP:L - 1].mean()
                if m <= 0:
                    return np.nan, 0
                w = range(max(i - 1, 0), min(i + 2, L)); j = max(w, key=lambda k: y[k]); return y[j] / m, y[j]
            hs = [height(k) for k in same]
            if not (same and all(hh >= REPH and cc >= REPC for hh, cc in hs)) or h[i] < 10 or i - W < SKIP or i + W >= L - 1:
                continue
            rp = ratio(x, i, mean)
            # control positions in the same profile, >= 70 codons from any peak
            far = [j for j in range(SKIP + W, L - 1 - W) if x[j] < MINC and all(abs(j - p) >= 70 for p in peaks_here)]
            ctl = [ratio(x, j, mean) for j in rng.choice(far, min(5, len(far)), replace=False)] if far else []
            ctl = [c for c in ctl if np.isfinite(c)]
            if np.isfinite(rp) and ctl:
                pk.append(dict(kind="peak", cell=cell, gene=g, timepoint=t, replicate=r, codon=int(i), height=float(h[i]), log2_ratio=rp, log2_ratio_control=float(np.mean(ctl))))
    P = pd.DataFrame(pk); rows += pk
    ug = P.gene.unique(); idx = {g: np.where(P.gene.values == g)[0] for g in ug}
    ex = P.log2_ratio.mean() - P.log2_ratio_control.mean(); boot = []
    for _ in range(1000):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))]); boot.append(P.log2_ratio.values[s].mean() - P.log2_ratio_control.values[s].mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rho, prho = spearmanr(np.log2(P.height), P.log2_ratio)
    rows.append(dict(kind="summary", cell=cell, peaks=len(P), genes=len(ug), log2_ratio_peaks=P.log2_ratio.mean(), log2_ratio_control=P.log2_ratio_control.mean(),
                     excess=ex, excess_lo=lo, excess_hi=hi, loss=1 - 2 ** ex, loss_upper=1 - 2 ** lo, rho_height=rho, p_height=prho))
    say(f"{cell}: {len(P)} peaks in {len(ug)} genes; log2 downstream/upstream at peaks {P.log2_ratio.mean():+.3f}, at control positions {P.log2_ratio_control.mean():+.3f}; "
        f"excess {ex:+.3f} (95 % CI {lo:+.3f} to {hi:+.3f}) -> loss at a peak {100 * (1 - 2 ** ex):.1f} %, upper 95 % bound {100 * (1 - 2 ** lo):.1f} %; "
        f"Spearman with log2 peak height {rho:+.3f} (p {prho:.2g})")
    P["bin"] = pd.qcut(P.height, 4, labels=False)
    for b, w in P.groupby("bin"):
        d = w.log2_ratio - w.log2_ratio_control
        rows.append(dict(kind="height_bin", cell=cell, bin=int(b), height_median=w.height.median(), peaks=len(w), excess=d.mean(), excess_se=d.std(ddof=1) / np.sqrt(len(w))))
pd.DataFrame(rows).to_csv("PeakDropoffBoundRandom_159.csv", index=False)

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False})
d = pd.read_csv("PeakDropoffBoundRandom_159.csv", low_memory=False); cm = 1 / 2.54
COL = {"U251": "#b2182b", "HEK293": "#2166ac"}
fig, ax = plt.subplots(1, 2, figsize=(10 * cm, 4.6 * cm), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.5]))
s = d[d.kind == "summary"].set_index("cell")
for k, c in enumerate(COL):
    r = s.loc[c]
    ax[0].errorbar(k, r.excess, yerr=[[r.excess - r.excess_lo], [r.excess_hi - r.excess]], fmt="o", ms=4, color=COL[c], capsize=2, lw=0.8)
    ax[0].text(k, r.excess_hi + 0.01, f"{int(r.peaks):,} peaks", ha="center", va="bottom", fontsize=7)
ax[0].axhline(0, color="0.6", lw=0.5, ls="--"); ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(list(COL)); ax[0].set_xlim(-0.6, 1.6)
ax[0].set_ylabel("log2 downstream / upstream density," + chr(10) + "peaks minus control positions (95 % CI)")
hb = d[d.kind == "height_bin"]
for k, c in enumerate(COL):
    w = hb[hb.cell == c].sort_values("bin")
    ax[1].errorbar(w.height_median * (1 + 0.04 * (k - 0.5)), w.excess, yerr=w.excess_se, fmt="o", ms=3.2, color=COL[c], capsize=1.5, lw=0.7,
                   label=f"{c}: Spearman {s.loc[c].rho_height:+.2f} (p {s.loc[c].p_height:.2g})")
ax[1].axhline(0, color="0.6", lw=0.5, ls="--"); ax[1].set_xscale("log")
ax[1].set_xlabel("peak height (median of quarter, × profile mean)"); ax[1].set_ylabel("same difference, ± SE")
ax[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7)
for a_, L in zip(ax, "AB"):
    a_.text(-0.25 if L == "A" else -0.2, 1.02, L, transform=a_.transAxes, fontsize=10, fontweight="bold", va="bottom")
fig.canvas.draw()
txt = [x for x in fig.findobj(matplotlib.text.Text) if x.get_visible() and x.get_text().strip()]
assert not [x for x in txt if x.get_fontsize() < 7]
fig.savefig("PeakDropoffBoundRandom_159.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(PA, "159", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# PeakDropoffBoundRandom_159" + chr(10), "Are ribosomes lost at strong footprint peaks? Plots from `PeakDropoffBoundRandom_159.csv`."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + chr(10) for l in PA.strip(chr(10)).split(chr(10))])])
json.dump(nb, open("PeakDropoffBoundRandom_159.ipynb", "w", encoding="utf-8", newline=chr(10)), indent=1)
say("figure and notebook written")
