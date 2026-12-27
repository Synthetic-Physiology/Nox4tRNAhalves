"""080: LOCAL differences of the determinants between U251 T0 and T24, per codon and in blocks of 5 and 10 codons.

Why (user, 2026-10-03): the goal of Paper 1 is to find where along the coding sequence irradiation changes the determinants
that make the measured RPF profile; gene-level values and pooled shares (079) hide local changes, because the determinants are
distributed very unequally along the CDS. Every position is therefore tested on its own and located.
Input: the production fits (073) of the genes with all 10 fits (5 profiles x 2 starts); the two starts of a profile are averaged.
Positions: codons 16 to the last sense codon; resolution 1 codon (lambda), blocks of 5 and 10 codons (lambda), blocks of 10 codons
(drop-off, its fitted resolution), single codons where restart is determinable in every profile (restart excess rho).
Value and uncertainty per profile and position:
  lambda      mean log2 lambda(i) over the block; standard error = mean over the block of se_log_lam / ln 2 (the counting noise of
              the elongation-rate unit; codons of one unit share their value, so the mean of the se is used, not se / sqrt(n))
  drop-off    D of the 10-codon block (sum of dL), standard error dropoff_block_se
  restart     rho(i) (restart excess, 0 = none), standard error restart_se
Variance between starts (2026-10-08, 097): the two starts of a profile differ only in their random numbers and place the
elongation rate differently over stretches of 10 codons and more; per gene, profile, determinant and resolution sigma_r^2 = mean
over the tested positions of (x_s0 - x_s1)^2 / 2, and the variance of the start mean is se^2 + sigma_r^2 / 2 (before: se^2 only).
Test per position: per group the inverse-variance weighted mean (T0: 2 profiles, T24: 3); difference d = mean T24 - mean T0 with
variance v = v_T0 + v_T24. Replicates of one group can differ more than their counting noise (biological or technical): the
heterogeneity Q = sum over both groups of (x - group mean)^2 / se^2 with 3 degrees of freedom; v is multiplied by max(1, Q/3).
z = d / sqrt(v), two-sided p from the normal distribution, false discovery rate (Benjamini-Hochberg) per gene, determinant and
resolution. A position is a local change at FDR < 0.1.
Why not a replicate-label permutation: with 2 against 3 profiles there are only 10 labelings, so no single position can reach
p < 0.2; the counting noise of each fit carries the per-position information.
The footprint has evidence but no standard error; its T0 and T24 means are recorded (kind footprint) and not tested.
Outputs: Gse141013LocalChangeSelected_080.csv (kind position: every tested position; kind change: positions at FDR < 0.1; kind gene;
kind footprint), figures _080a (example gene along the CDS) and _080b (local changes of all genes along the relative CDS
position), each with its notebook.
"""
import glob, json, os, re
import numpy as np, pandas as pd
from scipy.stats import norm
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
FITS = "Gse141013PerCodonFit_073ProductionFits"; OUT = "Gse141013LocalChangeSelected_080"; LN2 = np.log(2)
GROUPS = [("U251_T0", (1, 2)), ("U251_T24", (1, 2, 3))]


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


fits = {}
for f in sorted(glob.glob(f"{FITS}/*.csv")):
    g, grp, rep, s = re.match(r"(.+)_(U251_T\d+)_rep(\d)_s(\d)$", os.path.basename(f)[:-4]).groups()
    d = pd.read_csv(f, low_memory=False); fits.setdefault((g, grp, int(rep)), []).append(d[d.kind == "params"].sort_values("codon").reset_index(drop=True))
genes = sorted({k[0] for k in fits if all(len(fits.get((k[0], grp, r), [])) == 2 for grp, reps in GROUPS for r in reps)})
print("complete genes:", len(genes))


def profile_values(ps, L):
    """average the two starts of one profile; per codon: log2 lambda, its se, dL, block D and se, rho, rho se, footprint"""
    o = {}
    o["l2"] = np.mean([np.log2(p.lam.to_numpy()) for p in ps], axis=0)
    o["l2se"] = np.mean([p.se_log_lam.to_numpy() / LN2 for p in ps], axis=0)
    o["dblk"] = np.mean([p.dropoff_block_total.to_numpy(float) for p in ps], axis=0)
    o["dblkse"] = np.mean([p.dropoff_block_se.to_numpy(float) for p in ps], axis=0)
    o["blk"] = ps[0].dropoff_block.to_numpy(int)
    det = np.all([p.restart_determinable.astype(str).to_numpy() == "True" for p in ps], axis=0)
    o["rho"] = np.where(det, np.mean([p.rho.fillna(0).to_numpy(float) for p in ps], axis=0), np.nan)
    o["rhose"] = np.where(det, np.mean([p.restart_se.to_numpy(float) for p in ps], axis=0), np.nan)
    o["fp"] = np.mean([p.footprint.to_numpy(float) for p in ps], axis=0)
    o["l2_s"] = [np.log2(p.lam.to_numpy()) for p in ps]; o["dblk_s"] = [p.dropoff_block_total.to_numpy(float) for p in ps]
    o["rho_s"] = [np.where(det, p.rho.fillna(0).to_numpy(float), np.nan) for p in ps]
    return o


def sv(P, key, keyse, pick, floor=0.0):
    """2026-10-08 (097): per profile the mean of the two starts and its standard error including the variance between starts:
    sigma_r^2 = mean over the tested positions of (x_s0 - x_s1)^2 / 2 (the starts differ only in their random numbers);
    variance of the start mean = se^2 + sigma_r^2 / 2. Returns (values, standard errors), profiles x positions."""
    X, S = [], []
    for p in P:
        v0, v1 = pick(p[key + "_s"][0]), pick(p[key + "_s"][1]); se = np.maximum(pick(p[keyse]), floor)
        d2 = (v0 - v1) ** 2; s2 = np.nanmean(d2) / 2 if np.isfinite(d2).any() else 0.0
        X.append((v0 + v1) / 2); S.append(np.sqrt(se ** 2 + s2 / 2))
    return np.array(X), np.array(S)


def test(x0, s0, x1, s1):
    """x0, s0: arrays (profiles x positions) of group T0; x1, s1 of T24 -> d, z, p, phi"""
    w0, w1 = 1 / s0 ** 2, 1 / s1 ** 2
    m0 = (w0 * x0).sum(0) / w0.sum(0); m1 = (w1 * x1).sum(0) / w1.sum(0)
    v = 1 / w0.sum(0) + 1 / w1.sum(0)
    Q = (w0 * (x0 - m0) ** 2).sum(0) + (w1 * (x1 - m1) ** 2).sum(0); phi = np.maximum(1, Q / 3)
    d = m1 - m0; z = d / np.sqrt(v * phi); return m0, m1, d, z, 2 * norm.sf(np.abs(z)), phi


rows = []
for g in genes:
    vals = {(grp, r): profile_values(fits[(g, grp, r)], None) for grp, reps in GROUPS for r in reps}
    L = len(vals[("U251_T0", 1)]["l2"]); lo, hi = 16, L - 1                     # codons 16 .. last sense codon (L-2)
    P0 = [vals[("U251_T0", r)] for r in (1, 2)]; P1 = [vals[("U251_T24", r)] for r in (1, 2, 3)]
    for res in (1, 5, 10):                                                       # elongation rate
        starts = np.arange(lo, hi - res + 1, res)
        agg = lambda P, k: np.array([[p[k][a:a + res].mean() for a in starts] for p in P])
        pick = lambda a: np.array([a[s_:s_ + res].mean() for s_ in starts])
        X0, S0 = sv(P0, "l2", "l2se", pick); X1, S1 = sv(P1, "l2", "l2se", pick)
        m0, m1, d, z, pv, phi = test(X0, S0, X1, S1)
        q = bh(pv)
        for a, *x in zip(starts, m0, m1, d, z, pv, q, phi):
            rows.append(dict(kind="position", gene=g, codons=L, determinant="log2 lambda", resolution=res, start=int(a), end=int(a + res - 1),
                             t0=x[0], t24=x[1], difference=x[2], z=x[3], p=x[4], fdr=x[5], phi=x[6]))
    blk = P0[0]["blk"]; bstart = np.array([np.where(blk == b)[0][0] for b in np.unique(blk)]); keep = (bstart >= 10) & (bstart + 10 <= hi)
    bs = bstart[keep]
    pick = lambda a: np.array([a[x] for x in bs])
    X0, S0 = sv(P0, "dblk", "dblkse", pick, 1e-6); X1, S1 = sv(P1, "dblk", "dblkse", pick, 1e-6)
    m0, m1, d, z, pv, phi = test(X0, S0, X1, S1)
    q = bh(pv)
    for a, *x in zip(bs, m0, m1, d, z, pv, q, phi):
        rows.append(dict(kind="position", gene=g, codons=L, determinant="drop-off", resolution=10, start=int(a), end=int(a + 9),
                         t0=x[0], t24=x[1], difference=x[2], z=x[3], p=x[4], fdr=x[5], phi=x[6]))
    ok = np.all([np.isfinite(p["rho"]) & np.isfinite(p["rhose"]) & (p["rhose"] > 0) for p in P0 + P1], axis=0); ok[:lo] = False; ok[hi:] = False
    cs = np.where(ok)[0]
    if len(cs):
        pick = lambda a: np.asarray(a)[cs]
        X0, S0 = sv(P0, "rho", "rhose", pick); X1, S1 = sv(P1, "rho", "rhose", pick)
        m0, m1, d, z, pv, phi = test(X0, S0, X1, S1)
        q = bh(pv)
        for a, *x in zip(cs, m0, m1, d, z, pv, q, phi):
            rows.append(dict(kind="position", gene=g, codons=L, determinant="restart", resolution=1, start=int(a), end=int(a),
                             t0=x[0], t24=x[1], difference=x[2], z=x[3], p=x[4], fdr=x[5], phi=x[6]))
    fp0 = np.mean([p["fp"] for p in P0], axis=0); fp1 = np.mean([p["fp"] for p in P1], axis=0)
    for a in np.where(np.abs(fp1 - fp0) > 0)[0]:
        if lo <= a < hi:
            rows.append(dict(kind="footprint", gene=g, codons=L, determinant="footprint", resolution=1, start=int(a), end=int(a), t0=fp0[a], t24=fp1[a], difference=fp1[a] - fp0[a]))
df = pd.DataFrame(rows)
pos = df[df.kind == "position"]; ch = pos[pos.fdr < 0.1].copy(); ch["kind"] = "change"
gs = pos.groupby(["gene", "determinant", "resolution"]).agg(positions=("start", "size"), changes=("fdr", lambda x: int((x < 0.1).sum())),
                                                             min_fdr=("fdr", "min"), phi_median=("phi", "median")).reset_index().assign(kind="gene")
pd.concat([df, ch, gs], ignore_index=True).to_csv(f"{OUT}.csv", index=False)
pd.set_option("display.width", 230)
print(gs.groupby(["determinant", "resolution"]).agg(genes=("gene", "size"), positions=("positions", "sum"), changes=("changes", "sum"),
                                                     genes_with_change=("changes", lambda x: int((x > 0).sum())), phi_median=("phi_median", "median")).to_string())
print(ch.sort_values("fdr")[["gene", "determinant", "resolution", "start", "end", "t0", "t24", "difference", "z", "fdr", "phi"]].head(40).round(3).to_string(index=False))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False)
ch = d[d.kind == "change"]
g = ch.gene.value_counts().index[0] if len(ch) else d[d.kind == "position"].gene.iloc[0]          # gene with most local changes
p = d[(d.kind == "position") & (d.gene == g)]
cm = 1 / 2.54; fig, ax = plt.subplots(3, 1, figsize=(10 * cm, 9 * cm), sharex=True)
for a, (det, res, lab) in zip(ax, [("log2 lambda", 5, "log2 elongation\nrate, 5 codons"), ("drop-off", 10, "drop-off D,\n10 codons"), ("restart", 1, "restart\nexcess rho")]):
    v = p[(p.determinant == det) & (p.resolution == res)]
    if len(v) == 0:
        a.text(0.5, 0.5, "not determinable", transform=a.transAxes, ha="center", fontsize=6); a.set_ylabel(lab); continue
    x = (v.start + v.end) / 2
    a.plot(x, v.t0, "-" if res > 1 else ".", color="C0", lw=0.7, ms=1.5, label="T0 (2 replicates)")
    a.plot(x, v.t24, "-" if res > 1 else ".", color="C3", lw=0.7, ms=1.5, label="T24 (3 replicates)")
    c = v[v.fdr < 0.1]
    for _, r in c.iterrows():
        a.axvspan(r.start, r.end + 1, color="C2", alpha=0.35, lw=0)
    a.set_ylabel(lab)
ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=6, borderaxespad=0.2)
ax[0].set_title(f"{g}: local changes T0 vs T24 (green, FDR < 0.1)", fontsize=6.5, loc="left", pad=12)
ax[-1].set_xlabel("codon")
fig.align_ylabels(ax); plt.tight_layout(h_pad=0.3, pad=0.3)
fig.savefig("Gse141013LocalChangeSelected_080a.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
PB = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False)
ch = d[d.kind == "change"].copy(); pos = d[d.kind == "position"]
genes = sorted(pos.gene.unique()); y = {g: i for i, g in enumerate(genes)}
cols = {("log2 lambda", 1): "C0", ("log2 lambda", 5): "C1", ("log2 lambda", 10): "C4", ("drop-off", 10): "C2", ("restart", 1): "C3"}
cm = 1 / 2.54; fig, ax = plt.subplots(figsize=(10 * cm, 7.5 * cm))
for (det, res), c in cols.items():
    v = ch[(ch.determinant == det) & (ch.resolution == res)]
    off = list(cols).index((det, res)) * 0.12 - 0.24
    ax.plot((v.start + v.end) / 2 / v.codons, [y[g] + off for g in v.gene], "|", ms=4, mew=0.8, color=c,
            label=f"{'lambda' if det == 'log2 lambda' else det}, {res} codon{'s' if res > 1 else ''} ({len(v)})")
ax.set_yticks(range(len(genes))); ax.set_yticklabels(genes, fontsize=5.5); ax.set_ylim(-0.6, len(genes) - 0.4); ax.invert_yaxis()
ax.set_xlim(0, 1); ax.set_xlabel("position along the CDS (start = 0, stop = 1)")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=5.5, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)
plt.tight_layout(pad=0.3); fig.savefig("Gse141013LocalChangeSelected_080b.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
for lab, code in (("a", PA), ("b", PB)):
    exec(compile(code, lab, "exec"), {})
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
              cells=[dict(cell_type="markdown", id="m", metadata={}, source=[f"# Gse141013LocalChangeSelected_080{lab}\n", "Local T0 vs T24 changes of the determinants (U251, 073 production fits). Plots from `Gse141013LocalChangeSelected_080.csv` (made by `Gse141013LocalChangeSelected_080.py`)."]),
                     dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in code.strip("\n").split("\n")])])
    json.dump(nb, open(f"{OUT}{lab}.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figures and notebooks written")
