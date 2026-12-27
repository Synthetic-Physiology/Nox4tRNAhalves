"""087: LOCAL differences of the determinants between KS2059 Nox4 and control (HEK293), per codon and in blocks of 5 and 10 codons,
and their position relative to the ER-targeting elements.

Why (goal of Paper 1; user 2026-10-03: local differences; user 2026-10-04: Nox4 is an ER enzyme producing H2O2 microdomains that
may act on the translation of ER-targeted mRNAs): the same test as 080 for GSE141013, applied to the KS2059 production fits (085)
of the genes with all 12 fits; then where the local changes lie relative to signal peptides and transmembrane segments.
Variance between starts (2026-10-08, 097): as 080, the variance of the start mean is se^2 + sigma_r^2 / 2 with sigma_r^2 = mean over
the tested positions of (x_s0 - x_s1)^2 / 2 per gene, profile, determinant and resolution (before: se^2 only).
Test (as 080; same pipeline, user 2026-10-04): per measured RPF profile the two starts are averaged; per position the
inverse-variance weighted mean per condition (control: 3 profiles, Nox4: 3; unpaired, the KS2059 libraries show no usable date
pairing, 066, user 2026-09-25); difference d = mean Nox4 - mean control, variance v = v_control + v_Nox4, multiplied by max(1, Q/4)
for replicate heterogeneity (Q over both conditions, 4 degrees of freedom); z, two-sided p, Benjamini-Hochberg FDR per gene,
determinant and resolution; local change at FDR < 0.1. Determinants: log2 lambda per codon and in blocks of 5 and 10 codons;
drop-off in its blocks of 10 codons; restart excess where determinable in every profile. Codons 16 to the last sense codon.
Regions: neighbouring changed codons (log2 lambda, single codons) merged; regions with a capture codon of the common set are
excluded as in 080 (same pipeline); check against the measured profiles: the relative footprint density per region (mean over
the replicates of a condition) should fall where elongation becomes faster with Nox4 and rise where it becomes slower.
ER-targeting elements (UniProt, reviewed human, downloaded 2026-10-05: Literature/UniProtHumanSignalTransmem20261005.tsv.gz):
codon i (P site, codon 0 = start) decodes amino acid i + 1. Zones: signal peptide (SP, amino acids 1..SP end); SRP window (the 40
codons after the SP end, while the signal peptide leaves the exit tunnel, about 30-40 residues long, and SRP binds); TM (amino
acids of transmembrane segments); TM window (the 40 codons after each TM segment). ER genes: neXtProt/UniProt location ER, Golgi
or secreted (084). Enrichment: share of counted local-change sites (one per region, lowest-FDR codon) in a zone against the share of
all tested codons of the same genes in that zone, Fisher's exact test, separately for faster and slower sites with Nox4.
Outputs: KS2059LocalChangeSelected_087.csv (kind position, change, gene, region, zone), figures _087a (local changes along the relative CDS
position for every complete gene, ER genes marked) and _087b (enrichment of local changes in the ER-targeting zones), notebooks.
"""
import glob, gzip, json, os, re
import numpy as np, pandas as pd
from scipy.stats import norm, fisher_exact
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
FITS = "KS2059PerCodonFit_085ProductionK89Fits"; OUT = "KS2059LocalChangeSelected_087"; LN2 = np.log(2)
GROUPS = [("HEK_control", (1, 2, 3)), ("HEK_Nox4", (1, 2, 3))]; DF = 4; WIN = 40


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


fits = {}
for f in sorted(glob.glob(f"{FITS}/*.csv")):
    g, grp, rep, s = re.match(r"(.+)_(HEK_\w+?)_rep(\d)_s(\d)$", os.path.basename(f)[:-4]).groups()
    d = pd.read_csv(f, low_memory=False); fits.setdefault((g, grp, int(rep)), []).append(d[d.kind == "params"].sort_values("codon").reset_index(drop=True))
genes = sorted({k[0] for k in fits if all(len(fits.get((k[0], grp, r), [])) == 2 for grp, reps in GROUPS for r in reps)})
print("complete genes:", len(genes))


def pv(ps):
    o = {"l2": np.mean([np.log2(p.lam.to_numpy()) for p in ps], axis=0), "l2se": np.mean([p.se_log_lam.to_numpy() / LN2 for p in ps], axis=0),
         "dblk": np.mean([p.dropoff_block_total.to_numpy(float) for p in ps], axis=0), "dblkse": np.mean([p.dropoff_block_se.to_numpy(float) for p in ps], axis=0),
         "blk": ps[0].dropoff_block.to_numpy(int), "cap": ps[0].capture_peak.astype(str).to_numpy() == "True"}
    det = np.all([p.restart_determinable.astype(str).to_numpy() == "True" for p in ps], axis=0)
    o["rho"] = np.where(det, np.mean([p.rho.fillna(0).to_numpy(float) for p in ps], axis=0), np.nan)
    o["rhose"] = np.where(det, np.mean([p.restart_se.to_numpy(float) for p in ps], axis=0), np.nan)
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
    w0, w1 = 1 / s0 ** 2, 1 / s1 ** 2
    m0 = (w0 * x0).sum(0) / w0.sum(0); m1 = (w1 * x1).sum(0) / w1.sum(0); v = 1 / w0.sum(0) + 1 / w1.sum(0)
    Q = (w0 * (x0 - m0) ** 2).sum(0) + (w1 * (x1 - m1) ** 2).sum(0); phi = np.maximum(1, Q / DF)
    d = m1 - m0; z = d / np.sqrt(v * phi); return m0, m1, d, z, 2 * norm.sf(np.abs(z)), phi


rows, capset = [], {}
for g in genes:
    V = {(grp, r): pv(fits[(g, grp, r)]) for grp, reps in GROUPS for r in reps}
    L = len(V[("HEK_control", 1)]["l2"]); lo, hi = 16, L - 1
    P0 = [V[("HEK_control", r)] for r in (1, 2, 3)]; P1 = [V[("HEK_Nox4", r)] for r in (1, 2, 3)]
    capset[g] = set(np.where(P0[0]["cap"])[0])
    for res in (1, 5, 10):
        st = np.arange(lo, hi - res + 1, res); pick = lambda a: np.array([a[s_:s_ + res].mean() for s_ in st])
        X0, S0 = sv(P0, "l2", "l2se", pick); X1, S1 = sv(P1, "l2", "l2se", pick)
        m0, m1, d, z, p_, phi = test(X0, S0, X1, S1); q = bh(p_)
        for a, *x in zip(st, m0, m1, d, z, p_, q, phi):
            rows.append(dict(kind="position", gene=g, codons=L, determinant="log2 lambda", resolution=res, start=int(a), end=int(a + res - 1),
                             control=x[0], nox4=x[1], difference=x[2], z=x[3], p=x[4], fdr=x[5], phi=x[6]))
    blk = P0[0]["blk"]; bst = np.array([np.where(blk == b)[0][0] for b in np.unique(blk)]); bs = bst[(bst >= 10) & (bst + 10 <= hi)]
    pick = lambda a: np.array([a[x] for x in bs])
    X0, S0 = sv(P0, "dblk", "dblkse", pick, 1e-6); X1, S1 = sv(P1, "dblk", "dblkse", pick, 1e-6)
    m0, m1, d, z, p_, phi = test(X0, S0, X1, S1); q = bh(p_)
    for a, *x in zip(bs, m0, m1, d, z, p_, q, phi):
        rows.append(dict(kind="position", gene=g, codons=L, determinant="drop-off", resolution=10, start=int(a), end=int(a + 9),
                         control=x[0], nox4=x[1], difference=x[2], z=x[3], p=x[4], fdr=x[5], phi=x[6]))
    ok = np.all([np.isfinite(p["rho"]) & np.isfinite(p["rhose"]) & (p["rhose"] > 0) for p in P0 + P1], axis=0); ok[:lo] = False; ok[hi:] = False
    cs = np.where(ok)[0]
    if len(cs):
        pick = lambda a: np.asarray(a)[cs]
        X0, S0 = sv(P0, "rho", "rhose", pick); X1, S1 = sv(P1, "rho", "rhose", pick)
        m0, m1, d, z, p_, phi = test(X0, S0, X1, S1); q = bh(p_)
        for a, *x in zip(cs, m0, m1, d, z, p_, q, phi):
            rows.append(dict(kind="position", gene=g, codons=L, determinant="restart", resolution=1, start=int(a), end=int(a),
                             control=x[0], nox4=x[1], difference=x[2], z=x[3], p=x[4], fdr=x[5], phi=x[6]))
D = pd.DataFrame(rows); pos = D[D.kind == "position"]; ch = pos[pos.fdr < 0.1].copy(); ch["kind"] = "change"
summ = pos.groupby(["determinant", "resolution"]).agg(genes=("gene", "nunique"), positions=("start", "size"), changes=("fdr", lambda x: int((x < 0.1).sum())))
summ["genes_with_change"] = [ch[(ch.determinant == a) & (ch.resolution == b)].gene.nunique() for a, b in summ.index]
print(summ.to_string())

# regions, capture, check against the measured profiles
pr = pd.read_csv("KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "timepoint", "replicate", "rawRPF_codon_profile"])
pr = pr[pr.principal_complete & pr.gene.isin(genes)]
prof = {(g, t, int(r)): np.asarray(v.split(","), float)[:-1] for g, t, r, v in zip(pr.gene, pr.timepoint, pr.replicate, pr.rawRPF_codon_profile)}
c1 = ch[(ch.determinant == "log2 lambda") & (ch.resolution == 1)]; reg = []
for g, v in c1.sort_values("start").groupby("gene"):
    s_ = v.start.to_numpy().astype(int); brk = np.r_[0, np.where(np.diff(s_) > 1)[0] + 1, len(s_)]
    for a, b in zip(brk[:-1], brk[1:]):
        w = v.iloc[a:b]; st, en = int(w.start.min()), int(w.start.max()); faster = w.difference.mean() > 0
        # 2026-10-06 (090, user): a region counts by its non-capture codons; the capture codons are left out of the site and the check
        capc = [k for k in range(st, en + 1) if k in capset[g]]; nonc = [k for k in range(st, en + 1) if k not in capc]; cap = bool(capc)
        wn = w[w.start.astype(int).isin(nonc)]; cc = nonc if nonc else list(range(st, en + 1))
        rel = {t: [prof[(g, t, k)][cc].mean() / prof[(g, t, k)][16:len(prof[(g, t, k)]) - 1].mean() for k in (1, 2, 3)] for t in ("control", "Nox4")}
        c0, c1_ = np.mean(rel["control"]), np.mean(rel["Nox4"])
        reg.append(dict(kind="region", gene=g, start=st, end=en, codons=b - a, direction="faster with Nox4" if faster else "slower with Nox4",
                        log2_lambda_change=w.difference.mean(), min_fdr=w.fdr.min(), site=int(wn.sort_values("fdr").start.iloc[0]) if len(wn) else -1, cap=cap,
                        density_control=c0, density_nox4=c1_, measured_agrees=bool((c1_ < c0) if faster else (c1_ > c0)),
                        replicates_separate=bool(min(rel["Nox4"]) > max(rel["control"]) or max(rel["Nox4"]) < min(rel["control"])), counted=bool(nonc),
                        capture_codons=len(capc)))
R = pd.DataFrame(reg)
if len(R):
    k = R[R.counted]
    print(f"regions {len(R)} in {R.gene.nunique()} genes; with capture codon {int(R.cap.sum())}, of which {int((R.cap & R.counted).sum())} counted by their non-capture codons "
          f"(measured agrees {R[R.cap & R.counted].measured_agrees.mean() if (R.cap & R.counted).any() else float('nan'):.0%}) and {int((R.cap & ~R.counted).sum())} excluded; "
          f"counted {len(k)} in {k.gene.nunique()} genes: faster with Nox4 {int((k.direction == 'faster with Nox4').sum())}, slower {int((k.direction == 'slower with Nox4').sum())}; "
          f"measured density agrees {k.measured_agrees.mean():.0%}, replicates fully separated {k.replicates_separate.mean():.0%} (chance 10 %)")

# ER-targeting zones
up = pd.read_csv(f"{A}/Literature/UniProtHumanSignalTransmem20261005.tsv.gz", sep="\t").dropna(subset=["Gene Names (primary)"])
up = up.drop_duplicates("Gene Names (primary)").set_index("Gene Names (primary)")
iv = lambda s, tag: [(int(a), int(b)) for a, b in re.findall(tag + r" (\d+)\.\.(\d+)", s)] if isinstance(s, str) else []
loc = pd.read_csv("Ribomodel/RiboSeq/PeptidesAndProteomics/nextprot_peff_with_localisation.csv", usecols=["GName", "Subcellular_Location"]).dropna()
loc["GName"] = loc.GName.str.strip(); loc = loc.groupby("GName").Subcellular_Location.apply(lambda x: " ".join(x).lower())
er = {g for g, s in loc.items() if any(w in s for w in ("endoplasmic reticulum", "golgi", "secreted", "extracellular"))}


def zones(g, L):
    z = np.array(["other"] * L, dtype=object)
    if g not in up.index:
        return z
    sp, tm = iv(up.loc[g, "Signal peptide"], "SIGNAL"), iv(up.loc[g, "Transmembrane"], "TRANSMEM")
    for a, b in tm:                                                          # amino acid k is decoded at codon k - 1
        z[max(b, 0):min(b + WIN, L)] = np.where(z[max(b, 0):min(b + WIN, L)] == "other", "TM window", z[max(b, 0):min(b + WIN, L)])
        z[a - 1:b] = "TM"
    for a, b in sp:
        z[b:min(b + WIN, L)] = "SRP window"; z[a - 1:b] = "signal peptide"
    return z


zrows, Z = [], {}
for g in genes:
    L = len(fits[(g, "HEK_control", 1)][0]); Z[g] = zones(g, L)
bg = pos[(pos.determinant == "log2 lambda") & (pos.resolution == 1)]
bgz = pd.Series([Z[g][int(i)] for g, i in zip(bg.gene, bg.start)]); bger = pd.Series([g in er for g in bg.gene])
if len(R):
    k = R[R.counted].copy(); k["zone"] = [Z[g][int(i)] for g, i in zip(k.gene, k.site)]; k["er"] = k.gene.isin(er)
    for subset, sel_k, sel_b in (("all genes", np.ones(len(k), bool), np.ones(len(bg), bool)), ("ER genes", k.er.to_numpy(), bger.to_numpy())):
        for direction in ("faster with Nox4", "slower with Nox4"):
            kk = k[sel_k & (k.direction == direction).to_numpy()]; bb = bgz[sel_b]
            for zn in ("signal peptide", "SRP window", "TM", "TM window"):
                a1, a2 = int((kk.zone == zn).sum()), int((kk.zone != zn).sum()); b1, b2 = int((bb == zn).sum()), int((bb != zn).sum())
                p_ = fisher_exact([[a1, a2], [b1, b2]])[1] if a1 + a2 and b1 else 1.0
                zrows.append(dict(kind="zone", subset=subset, direction=direction, zone=zn, sites=a1, n_sites=a1 + a2, share=a1 / max(a1 + a2, 1),
                                  background_share=b1 / max(b1 + b2, 1), odds_ratio=(a1 + 0.5) * (b2 + 0.5) / ((a2 + 0.5) * (b1 + 0.5)), p=p_))
    R = R.merge(k[["gene", "start", "zone", "er"]], on=["gene", "start"], how="left")
ZD = pd.DataFrame(zrows)
gene_rows = pd.DataFrame([dict(kind="gene", gene=g, codons=len(Z[g]), er=g in er, signal_peptide=bool((Z[g] == "signal peptide").any()), tm=bool((Z[g] == "TM").any()),
                               regions=int(((R.gene == g) & R.counted).sum()) if len(R) else 0) for g in genes])
pd.concat([D, ch, R, ZD, gene_rows], ignore_index=True).to_csv(f"{OUT}.csv", index=False)
pd.set_option("display.width", 220)
print(f"genes: {len(genes)}, ER {int(gene_rows.er.sum())}, with signal peptide {int(gene_rows.signal_peptide.sum())}, with TM {int(gene_rows.tm.sum())}")
if len(ZD):
    print(ZD.round(3).to_string(index=False))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False)
r = d[(d.kind == "region") & (d.counted.astype(str) == "True")]; g = d[d.kind == "gene"].set_index("gene")
n = r.groupby("gene").direction.agg(faster=lambda x: (x == "faster with Nox4").sum(), slower=lambda x: (x == "slower with Nox4").sum())
n["net"] = (n.faster - n.slower) / (n.faster + n.slower); n["regions"] = n.faster + n.slower
n = n.sort_values(["net", "regions"], ascending=[False, False]); genes = list(n.index); y = {x: i for i, x in enumerate(genes)}
L = g.codons.to_dict(); er = (g.er.astype(str) == "True").to_dict(); empty = len(g) - len(genes)
cm = 1 / 2.54; fig, ax = plt.subplots(1, 2, figsize=(10 * cm, 11 * cm), sharey=True, gridspec_kw=dict(width_ratios=[4, 1], wspace=0.05))
for direction, c in (("faster with Nox4", "C0"), ("slower with Nox4", "C3")):
    v = r[r.direction == direction]
    ax[0].plot(v.site / v.gene.map(L), [y[x] for x in v.gene], "|", ms=2.2, mew=0.6, color=c, label=f"{direction} ({len(v)} regions)")
e = [y[x] for x in genes if er[x]]; ax[0].plot(np.full(len(e), -0.03), e, "s", ms=1.2, color="C1", clip_on=False, label="ER gene")
ax[1].barh(range(len(genes)), n.net, height=1.0, color=np.where(n.net > 0, "C0", np.where(n.net < 0, "C3", "0.6")), lw=0)
ax[1].axvline(0, color="k", lw=0.4); ax[1].set_xlim(-1.05, 1.05); ax[1].set_xticks([-1, 0, 1]); ax[1].set_xlabel("net direction\n(faster − slower) / all", fontsize=6)
ax[0].set_xlim(0, 1); ax[0].set_ylim(len(genes) - 0.5, -0.5); ax[0].set_yticks([])
ax[0].set_ylabel(f"{len(genes)} genes with local changes, ordered by net direction\n(not shown: {empty} genes without a counted change)", fontsize=6)
ax[0].set_xlabel("position along the CDS (start = 0, stop = 1)")
ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=5.5, borderaxespad=0.2, markerscale=2)
fig.savefig("KS2059LocalChangeSelected_087a.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
PB = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False); z = d[d.kind == "zone"]
zones = ["signal peptide", "SRP window", "TM", "TM window"]; cm = 1 / 2.54
fig, ax = plt.subplots(1, 2, figsize=(9.4 * cm, 5.5 * cm), sharey=True)
for a, subset in zip(ax, ["all genes", "ER genes"]):
    x = np.arange(len(zones))
    for k, (direction, c) in enumerate((("faster with Nox4", "C0"), ("slower with Nox4", "C3"))):
        v = z[(z.subset == subset) & (z.direction == direction)].set_index("zone").reindex(zones)
        a.bar(x + (k - 0.5) * 0.35, 100 * v.share, 0.35, color=c, label=direction)
        for i, (s, p) in enumerate(zip(v.share, v.p)):
            if p < 0.05:
                a.text(i + (k - 0.5) * 0.35, 100 * s + 0.5, "*", ha="center", fontsize=7)
    bgv = z[(z.subset == subset) & (z.direction == "faster with Nox4")].set_index("zone").reindex(zones).background_share
    a.plot(x, 100 * bgv, "_", ms=14, mew=1.2, color="k", label="all tested codons")
    a.set_xticks(x); a.set_xticklabels(["signal\npeptide", "SRP\nwindow", "TM", "TM\nwindow"], fontsize=6); a.set_title(subset, fontsize=6.5)
ax[0].set_ylabel("share of local changes, %")
ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, frameon=False, fontsize=5.5, borderaxespad=0.2, handlelength=1.0)
plt.tight_layout(pad=0.3); fig.savefig("KS2059LocalChangeSelected_087b.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
for lab, code, desc in (("a", PA, "Local changes of the elongation rate with Nox4 (counted regions) along the relative CDS position of the KS2059 genes with local changes, ordered by net direction (faster − slower) / all; ER genes marked; genes without a counted change are counted in the axis label"),
                        ("b", PB, "Share of the local changes with Nox4 that lie in the signal peptide, the SRP window, transmembrane segments and the window after them, against the share of all tested codons (* p < 0.05, Fisher)")):
    exec(compile(code, lab, "exec"), {})
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
              cells=[dict(cell_type="markdown", id="m", metadata={}, source=[f"# KS2059LocalChangeSelected_087{lab}\n", f"{desc}. Plots from `KS2059LocalChangeSelected_087.csv` (made by `KS2059LocalChangeSelected_087.py`)."]),
                     dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in code.strip("\n").split("\n")])])
    json.dump(nb, open(f"{OUT}{lab}.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figures and notebooks written")
