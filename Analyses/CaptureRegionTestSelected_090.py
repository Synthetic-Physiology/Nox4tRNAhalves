"""090: are the local changes in regions with a capture codon real? Test in KS2059 (common capture set) against GSE141013
(capture set per profile).

Why (user 2026-10-06, "test that"): 080 and 087 exclude every region of changed elongation rate (lambda) that contains a capture
codon, because in GSE141013 these regions agreed with the measured footprint density only at chance (47 %). In KS2059 the excluded
regions agree in 65 %. Claim to test: in KS2059 many of these regions are real changes, because KS2059 uses one common capture set
for all six profiles of a gene (083), so a capture codon cannot differ between replicates and create a false rate change; in
GSE141013 each profile had its own capture set (074).
Measure (as 080Sites/087): per region the footprint density relative to the profile mean (codons 16 to the last sense codon), mean
over the replicates of a group; the region agrees when the density falls where lambda rises (faster) and rises where lambda falls.
Tests per data set:
(a) agreement of the capture regions against 50 % (two-sided binomial test) and the share of regions whose replicates are fully
    separated against its chance level (GSE141013 2 vs 3 profiles: 2/10 = 20 %; KS2059 3 vs 3: 2/20 = 10 %);
(b) the same agreement measured on the codons of the region without the capture codons (the capture codons removed from the
    density), and on the capture codons alone;
(c) baseline: single codons tested at single-codon resolution and NOT changed (FDR > 0.5): agreement of the sign of the measured
    density change with the sign of the fitted lambda difference, for codons with and without a capture codon (shows how much
    agreement the fit produces by itself, without a real local change); ties (equal measured density) count as not agreeing;
(d) GSE141013 only: capture regions whose capture codons are captured in all 5 profiles against those captured only in some.
Fisher's exact test for (b) and (d) against the counted regions where stated.
Outputs: CaptureRegionTestSelected_090.csv (kind region: every region with the agreement measures; kind baseline; kind test), figure
CaptureRegionTestSelected_090a (share of agreeing regions per category, 95 % Wilson interval, both data sets) with notebook.
"""
import glob, json, os, re
import numpy as np, pandas as pd
from scipy.stats import binomtest, fisher_exact
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
rng = np.random.default_rng(90)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def rel(x, cods):
    cods = [c for c in cods if 16 <= c < len(x) - 1]
    return np.nan if not cods else x[cods].mean() / x[16:len(x) - 1].mean()


DATA = {}
# GSE141013: regions of 080Sites, per-profile capture codons from the production fits, profiles of the 006 export
reg = pd.read_csv("Gse141013LocalChangeSelected_080Regions.csv")
capp = {}
for f in glob.glob("Gse141013PerCodonFit_073ProductionFits/*.csv"):
    m = re.match(r"(.+)_U251_(T0|T24)_rep(\d)_s(\d)$", os.path.basename(f)[:-4])
    if not m:
        continue
    g, t, r, s = m.groups()
    p = pd.read_csv(f, low_memory=False, usecols=["kind", "codon", "capture_peak"]); p = p[p.kind == "params"]
    capp.setdefault((g, t, int(r)), set()).update(p.codon[p.capture_peak.astype(str) == "True"].astype(int))
pr = pd.read_csv("Retired001To035/Gse141013GenomeProfiles_006.csv.gz", usecols=["gene", "principal_complete", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
pr = pr[pr.principal_complete & (pr.cell_line == "U251") & pr.timepoint.isin(["T0", "T24"]) & pr.gene.isin(set(reg.gene))]
prof = {(g, t, int(r)): np.asarray(v.split(","), float)[:-1] for g, t, r, v in zip(pr.gene, pr.timepoint, pr.replicate, pr.rawRPF_codon_profile)}
pos = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False)
pos = pos[(pos.kind == "position") & (pos.determinant == "log2 lambda") & (pos.resolution == 1)]
DATA["GSE141013"] = dict(reg=reg.rename(columns={"direction": "dir"}), groups=(("T0", (1, 2)), ("T24", (1, 2, 3))), prof=prof, pos=pos,
                         capall={g: set().union(*[capp.get((g, t, r), set()) for t, rs in (("T0", (1, 2)), ("T24", (1, 2, 3))) for r in rs]) for g in set(reg.gene)},
                         capprof=capp, faster="faster at T24", chance_sep=0.2)
# KS2059: regions of 087, common capture set (083), profiles of the 047 export
k87 = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False)
reg = k87[k87.kind == "region"].copy(); reg["counted"] = reg.counted.astype(str) == "True"
pk = pd.read_csv("KS2059PeakSet_083.csv", low_memory=False); pk = pk[pk.kind == "peak"]
capk = pk.groupby("gene").codon.apply(lambda s: set(s.astype(int))).to_dict()
pr = pd.read_csv("KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "timepoint", "replicate", "rawRPF_codon_profile"])
pr = pr[pr.principal_complete & pr.gene.isin(set(reg.gene))]
prof = {(g, t, int(r)): np.asarray(v.split(","), float)[:-1] for g, t, r, v in zip(pr.gene, pr.timepoint, pr.replicate, pr.rawRPF_codon_profile)}
pos = k87[(k87.kind == "position") & (k87.determinant == "log2 lambda") & (k87.resolution == 1)]
DATA["KS2059"] = dict(reg=reg.rename(columns={"direction": "dir"}), groups=(("control", (1, 2, 3)), ("Nox4", (1, 2, 3))), prof=prof, pos=pos,
                      capall=capk, capprof=None, faster="faster with Nox4", chance_sep=0.1)

rows = []
for name, D in DATA.items():
    (g0, r0), (g1, r1) = D["groups"]; P = D["prof"]
    for r in D["reg"].itertuples():
        g, st, en = r.gene, int(r.start), int(r.end); cods = list(range(st, en + 1)); capc = [c for c in cods if c in D["capall"].get(g, set())]
        nonc = [c for c in cods if c not in capc]; faster = r.dir == D["faster"]
        def agree(cs):
            if not cs:
                return np.nan
            a = np.mean([rel(P[(g, g0, k)], cs) for k in r0]); b = np.mean([rel(P[(g, g1, k)], cs) for k in r1])
            return float((b < a) if faster else (b > a)) if np.isfinite(a) and np.isfinite(b) else np.nan
        consistent = np.nan
        if D["capprof"] is not None and capc:
            consistent = float(all(all(c in D["capprof"].get((g, t, k), set()) for c in capc) for t, rs in D["groups"] for k in rs))
        rows.append(dict(kind="region", data=name, gene=g, start=st, end=en, direction=r.dir, cap=bool(capc), counted=bool(r.counted),
                         agree_all=float(str(r.measured_agrees) == "True"), separated=float(str(r.replicates_separate) == "True"),
                         agree_noncap=agree(nonc), agree_capcodon=agree(capc), capture_consistent=consistent))
    # baseline: unchanged single codons
    v = D["pos"][D["pos"].fdr > 0.5]; v = v.iloc[rng.choice(len(v), min(len(v), 40000), replace=False)]
    for g, i, d in zip(v.gene, v.start.astype(int), v.difference):
        if (g, g0, r0[0]) not in P:
            continue
        a = np.mean([rel(P[(g, g0, k)], [i]) for k in r0]); b = np.mean([rel(P[(g, g1, k)], [i]) for k in r1])
        rows.append(dict(kind="baseline", data=name, gene=g, start=i, cap=i in D["capall"].get(g, set()),
                         agree_all=float((b < a) if d > 0 else (b > a))))
R = pd.DataFrame(rows); T = []
for name in DATA:
    x = R[(R.kind == "region") & (R.data == name)]; c, k = x[x.cap], x[x.counted]
    for lab, col, sub in (("capture regions, all codons", "agree_all", c), ("capture regions, without the capture codons", "agree_noncap", c),
                          ("capture regions, capture codons only", "agree_capcodon", c), ("counted regions", "agree_all", k)):
        s = sub[col].dropna(); n, kk = len(s), int(s.sum()); p_, lo, hi = wilson(kk, n)
        T.append(dict(kind="test", data=name, category=lab, n=n, agree=kk, share=p_, lo=lo, hi=hi, p_vs_50=binomtest(kk, n, 0.5).pvalue if n else np.nan))
    s = c.separated; T.append(dict(kind="test", data=name, category="capture regions, replicates fully separated", n=len(s), agree=int(s.sum()), share=s.mean(),
                                   chance=DATA[name]["chance_sep"], p_vs_chance=binomtest(int(s.sum()), len(s), DATA[name]["chance_sep"]).pvalue))
    for capflag in (True, False):
        b = R[(R.kind == "baseline") & (R.data == name) & (R.cap == capflag)].agree_all; p_, lo, hi = wilson(int(b.sum()), len(b))
        T.append(dict(kind="test", data=name, category=f"unchanged codons (FDR > 0.5), {'capture codon' if capflag else 'no capture codon'}", n=len(b),
                      agree=int(b.sum()), share=p_, lo=lo, hi=hi, p_vs_50=binomtest(int(b.sum()), len(b), 0.5).pvalue))
    a1 = c.agree_noncap.dropna(); a2 = k.agree_all
    T.append(dict(kind="test", data=name, category="Fisher: capture regions without capture codons vs counted regions", n=len(a1) + len(a2),
                  p_vs_50=fisher_exact([[int(a1.sum()), len(a1) - int(a1.sum())], [int(a2.sum()), len(a2) - int(a2.sum())]])[1]))
    if name == "GSE141013":
        for flag, lab in ((1.0, "captured in all 5 profiles"), (0.0, "captured in only some profiles")):
            s = c[c.capture_consistent == flag].agree_all; p_, lo, hi = wilson(int(s.sum()), len(s))
            T.append(dict(kind="test", data=name, category=f"capture regions, {lab}", n=len(s), agree=int(s.sum()), share=p_, lo=lo, hi=hi,
                          p_vs_50=binomtest(int(s.sum()), len(s), 0.5).pvalue if len(s) else np.nan))
        s1, s0 = c[c.capture_consistent == 1.0].agree_all, c[c.capture_consistent == 0.0].agree_all
        T.append(dict(kind="test", data=name, category="Fisher: captured in all vs only some profiles", n=len(s1) + len(s0),
                      p_vs_50=fisher_exact([[int(s1.sum()), len(s1) - int(s1.sum())], [int(s0.sum()), len(s0) - int(s0.sum())]])[1]))
T = pd.DataFrame(T)
pd.concat([R[R.kind == "region"], R[R.kind == "baseline"], T], ignore_index=True).to_csv("CaptureRegionTestSelected_090.csv", index=False)
pd.set_option("display.width", 230); pd.set_option("display.max_colwidth", 80)
print(T[["data", "category", "n", "agree", "share", "lo", "hi", "chance", "p_vs_50", "p_vs_chance"]].round(4).to_string(index=False))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("CaptureRegionTestSelected_090.csv", low_memory=False); t = d[d.kind == "test"]
cats = [("counted regions", "counted regions (no capture codon)"), ("capture regions, all codons", "capture regions, all codons"),
        ("capture regions, without the capture codons", "capture regions, other codons only"), ("capture regions, capture codons only", "capture regions, capture codon only"),
        ("unchanged codons (FDR > 0.5), no capture codon", "unchanged codons (no call)"), ("unchanged codons (FDR > 0.5), capture codon", "unchanged capture codons (no call)")]
col = {"GSE141013": "C3", "KS2059": "C0"}; lab = {"GSE141013": "irradiation (GSE141013)", "KS2059": "Nox4 (KS2059)"}
cm = 1 / 2.54; fig, ax = plt.subplots(figsize=(10 * cm, 6 * cm)); y = np.arange(len(cats))
for k, n in enumerate(["GSE141013", "KS2059"]):
    v = t[t.data == n].set_index("category")
    s = np.array([v.share.get(c, np.nan) for c, _ in cats]); lo = np.array([v.lo.get(c, np.nan) for c, _ in cats]); hi = np.array([v.hi.get(c, np.nan) for c, _ in cats])
    ax.errorbar(s, y + (k - 0.5) * 0.3, xerr=[s - lo, hi - s], fmt="o", ms=3, lw=0.7, capsize=1.5, color=col[n], label=lab[n])
ax.axvline(0.5, color="0.6", lw=0.5, ls="--"); ax.set_yticks(y); ax.set_yticklabels([b for _, b in cats], fontsize=6); ax.invert_yaxis()
ax.set_xlabel("share where the measured footprint density\nmoves as the fitted rate change predicts (95 % CI)"); ax.set_xlim(0.3, 1.0)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=6, borderaxespad=0.2)
plt.tight_layout(pad=0.3); fig.savefig("CaptureRegionTestSelected_090a.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(PA, "a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# CaptureRegionTestSelected_090a\n", "Do local rate changes in regions with a capture codon agree with the measured footprint density? Irradiation (GSE141013, capture set per profile) against Nox4 (KS2059, one capture set per gene). Plots from `CaptureRegionTestSelected_090.csv` (made by `CaptureRegionTestSelected_090.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("CaptureRegionTestSelected_090a.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
