"""175 — Do housekeeping genes have similar ribosome-protected fragment (RPF) profile shapes across the six KS2059 libraries?

Question (user 2026-10-15): check whether the RPF profile shape of housekeeping genes is similar across the samples of KS2059 (HEK293, control 1-3,
Nox4 overexpression 1-3). Each library is analysed on its own; libraries are compared pairwise (no pooling).
Genes: the 121 housekeeping proteins of 071 (lowest variation of copy number across cell lines, chosen without KS2064), principal transcript
complete, coding sequence >= 100 codons, >= 1 footprint per codon on average in every library. Reference genes: for every housekeeping gene the 5
non-housekeeping genes closest in mean footprints per codon (geometric mean over the six libraries), same filters.
Shape per library: footprint counts per codon (rawRPF_codon_profile) from codon 16 to the codon before the stop, summed in windows of 5 codons,
divided by the gene mean, log2(x + 0.1). Similarity: Pearson correlation (r) of the two shapes for each pair of libraries (15 pairs), per gene.
Counting-noise ceiling: for each gene and pair, both libraries are redrawn 20 times as Poisson counts from the same shape (the mean of the six
normalised profiles) at each library's own depth, and r is recomputed; the mean is the r expected if the true shapes were identical.
Summaries per pair: median r over genes with a bootstrap 95 % confidence interval (CI) over genes (1,000); r divided by its ceiling per gene.
Group structure: mean r of the 3 control-control pairs, 3 Nox4-Nox4 pairs and 9 between pairs, per gene, for housekeeping and reference genes.
Outputs: HousekeepingProfileShapeKS2059_175.csv (kind gene_pair, pair_summary, group_summary, example), .log, .png and .ipynb (plots from the csv).
"""
import itertools, json, os
import numpy as np, pandas as pd
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
log = open("HousekeepingProfileShapeKS2059_175.log", "w", encoding="utf-8"); rng = np.random.default_rng(175)


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


HK = set(pd.read_csv("TablesAndScripts/ProteinScaleRibosomeCount_071.csv", low_memory=False).query("kind == 'housekeeping'").gene)
p = pd.read_csv("KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "timepoint", "replicate", "rawRPF_codon_profile"])
p = p[p.principal_complete & p.timepoint.isin(["control", "Nox4"])]
LIBS = [("control", 1), ("control", 2), ("control", 3), ("Nox4", 1), ("Nox4", 2), ("Nox4", 3)]
LAB = {("control", r): f"control {r}" for r in (1, 2, 3)} | {("Nox4", r): f"Nox4 OE {r}" for r in (1, 2, 3)}
prof = {}
for g, t, r, v in zip(p.gene, p.timepoint, p.replicate, p.rawRPF_codon_profile):
    prof.setdefault(g, {})[(t, int(r))] = np.asarray(v.split(","), float)[:-1]
W, SKIP = 5, 16


def windows(x):
    x = x[SKIP:len(x) - 1]; n = len(x) // W
    return x[:n * W].reshape(n, W).sum(1)


ok = {}
for g, d in prof.items():
    if len(d) < 6:
        continue
    X = [windows(d[k]) for k in LIBS]
    if min(len(x) for x in X) < 20 or len({len(x) for x in X}) > 1:
        continue
    depth = np.array([x.sum() / (len(x) * W) for x in X])  # footprints per codon
    if depth.min() >= 1:
        ok[g] = (np.vstack(X), depth)
hk = sorted(g for g in ok if g in HK)
non = [g for g in ok if g not in HK]; gm = {g: np.exp(np.log(ok[g][1]).mean()) for g in ok}
ref = set()
for g in hk:
    cand = sorted((x for x in non if x not in ref), key=lambda x: abs(np.log(gm[x]) - np.log(gm[g])))[:5]; ref.update(cand)
ref = sorted(ref)
say(f"housekeeping genes of 071: {len(HK)}; passing filters: {len(hk)}; depth-matched reference genes: {len(ref)}")
say(f"median footprints per codon: housekeeping {np.median([gm[g] for g in hk]):.1f}, reference {np.median([gm[g] for g in ref]):.1f}")

shape = lambda c: np.log2(c / c.mean() + 0.1)
PAIRS = list(itertools.combinations(range(6), 2)); rows = []
for setname, genes in (("housekeeping", hk), ("reference", ref)):
    for g in genes:
        X, depth = ok[g]; S = [shape(x) for x in X]
        mu = np.mean([x / x.mean() for x in X], axis=0)  # common shape
        for i, j in PAIRS:
            r = np.corrcoef(S[i], S[j])[0, 1]
            ceil = np.mean([np.corrcoef(shape(rng.poisson(mu * X[i].mean()) + 1e-9), shape(rng.poisson(mu * X[j].mean()) + 1e-9))[0, 1] for _ in range(20)])
            grp = "control-control" if i < 3 and j < 3 else ("Nox4-Nox4" if i >= 3 and j >= 3 else "between")
            rows.append(dict(kind="gene_pair", set=setname, gene=g, lib1=LAB[LIBS[i]], lib2=LAB[LIBS[j]], pair_group=grp, r=r, ceiling=ceil,
                             r_over_ceiling=r / ceil if ceil > 0 else np.nan, depth1=depth[i], depth2=depth[j]))
G = pd.DataFrame(rows)


def boot_ci(v, f=np.median, n=1000):
    v = np.asarray(v); b = [f(rng.choice(v, len(v))) for _ in range(n)]; return np.percentile(b, [2.5, 97.5])


for (setname, a, b), w in G.groupby(["set", "lib1", "lib2"], sort=False):
    lo, hi = boot_ci(w.r); lo2, hi2 = boot_ci(w.ceiling)
    rows.append(dict(kind="pair_summary", set=setname, lib1=a, lib2=b, pair_group=w.pair_group.iloc[0], median_r=w.r.median(), r_ci_low=lo, r_ci_high=hi,
                     median_ceiling=w.ceiling.median(), ceiling_ci_low=lo2, ceiling_ci_high=hi2, median_r_over_ceiling=w.r_over_ceiling.median(), genes=len(w)))
P = pd.DataFrame([r for r in rows if r["kind"] == "pair_summary"])
pd.set_option("display.width", 220)
for s_ in ("housekeeping", "reference"):
    say(f"== {s_}: median r per library pair (95 % CI), counting-noise ceiling, r / ceiling")
    say(P[P.set == s_][["lib1", "lib2", "pair_group", "median_r", "r_ci_low", "r_ci_high", "median_ceiling", "median_r_over_ceiling"]].round(3).to_string(index=False))
# group structure per gene
for s_ in ("housekeeping", "reference"):
    w = G[G.set == s_].groupby(["gene", "pair_group"]).r.mean().unstack()
    for grp in ("control-control", "Nox4-Nox4", "between"):
        lo, hi = boot_ci(w[grp], np.mean)
        rows.append(dict(kind="group_summary", set=s_, pair_group=grp, mean_r=w[grp].mean(), ci_low=lo, ci_high=hi, genes=len(w)))
    within_ctrl_minus_nox = (w["control-control"] - w["Nox4-Nox4"]); d2 = (w[["control-control", "Nox4-Nox4"]].mean(1) - w["between"])
    lo, hi = boot_ci(within_ctrl_minus_nox, np.mean); lo2, hi2 = boot_ci(d2, np.mean)
    rows.append(dict(kind="group_summary", set=s_, pair_group="control-control minus Nox4-Nox4", mean_r=within_ctrl_minus_nox.mean(), ci_low=lo, ci_high=hi, genes=len(w)))
    rows.append(dict(kind="group_summary", set=s_, pair_group="within minus between", mean_r=d2.mean(), ci_low=lo2, ci_high=hi2, genes=len(w)))
Q = pd.DataFrame([r for r in rows if r["kind"] == "group_summary"])
say("== group structure (mean over genes of the per-gene mean r, bootstrap 95 % CI over genes)"); say(Q.round(3).to_string(index=False))
hkv = G[G.set == "housekeeping"].groupby("gene").r.mean(); rfv = G[G.set == "reference"].groupby("gene").r.mean()
say(f"mean r over all pairs: housekeeping {hkv.mean():.3f} (median {hkv.median():.3f}), reference {rfv.mean():.3f} (median {rfv.median():.3f}); "
    f"r / ceiling: housekeeping {G[G.set == 'housekeeping'].r_over_ceiling.median():.3f}, reference {G[G.set == 'reference'].r_over_ceiling.median():.3f}")
# example: the best-covered housekeeping gene
ex = max(hk, key=lambda g: gm[g]); X, depth = ok[ex]
for k, lib in enumerate(LIBS):
    for i_, v in enumerate(X[k] / X[k].mean()):
        rows.append(dict(kind="example", gene=ex, library=LAB[lib], window=i_, codon_start=SKIP + i_ * W, value=v))
say(f"example gene: {ex}, {gm[ex]:.1f} footprints per codon, {X.shape[1]} windows")
pd.DataFrame(rows).to_csv("HousekeepingProfileShapeKS2059_175.csv", index=False)

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
d = pd.read_csv("HousekeepingProfileShapeKS2059_175.csv", low_memory=False); cm = 1 / 2.54
LIBS = ["control 1", "control 2", "control 3", "Nox4 OE 1", "Nox4 OE 2", "Nox4 OE 3"]
fig = plt.figure(figsize=(17.4 * cm, 21 * cm), layout="constrained"); gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 0.8])
P = d[d.kind == "pair_summary"]
for k, (s_, letter) in enumerate((("housekeeping", "A"), ("reference", "B"))):
    a = fig.add_subplot(gs[0, k]); M = np.full((6, 6), np.nan)
    for _, r in P[P.set == s_].iterrows():
        i, j = LIBS.index(r.lib1), LIBS.index(r.lib2); M[i, j] = M[j, i] = r.median_r
    vmin, vmax = np.nanmin(P.median_r), np.nanmax(P.median_r)
    im = a.imshow(M, cmap="viridis", vmin=vmin, vmax=vmax)
    for i in range(6):
        for j in range(6):
            if i != j:
                a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] < (vmin + vmax) / 2 else "black")
    a.set_xticks(range(6)); a.set_yticks(range(6)); a.set_xticklabels(LIBS, rotation=90); a.set_yticklabels(LIBS)
    a.spines[:].set_visible(False)
    n = int(P[P.set == s_].genes.iloc[0])
    a.set_title(("housekeeping genes" if s_ == "housekeeping" else "depth-matched reference genes") + f" (n = {n})" + chr(10) + "median r of profile shapes", loc="left", fontsize=7)
    a.text(-0.42, 1.12, letter, transform=a.transAxes, fontweight="bold")
cb = fig.colorbar(im, ax=a, shrink=0.8, location="right"); cb.set_label("median r over genes (same scale in A and B)")
# C observed vs ceiling per pair
c = fig.add_subplot(gs[1, 0]); H = P[P.set == "housekeeping"].reset_index(drop=True)
col = {"control-control": "0.35", "Nox4-Nox4": "#2166ac", "between": "#b8b8b8"}
for g_, w in H.groupby("pair_group"):
    c.errorbar(w.median_ceiling, w.median_r, xerr=[w.median_ceiling - w.ceiling_ci_low, w.ceiling_ci_high - w.median_ceiling],
               yerr=[w.median_r - w.r_ci_low, w.r_ci_high - w.median_r], fmt="o", ms=3, color=col[g_], lw=0.6, capsize=1.5, label=g_)
lo = min(H.r_ci_low.min(), H.ceiling_ci_low.min()) - 0.02; hi = max(H.r_ci_high.max(), H.ceiling_ci_high.max()) + 0.02
c.plot([lo, hi], [lo, hi], ls="--", color="0.6", lw=0.5); c.set_xlim(lo, hi); c.set_ylim(lo, hi)
c.set_xlabel("counting-noise ceiling of r" + chr(10) + "(median, 95 % CI)"); c.set_ylabel("observed r (median, 95 % CI)")
c.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7, title="housekeeping genes, library pairs", title_fontsize=7, alignment="left")
c.text(-0.3, 1.35, "C", transform=c.transAxes, fontweight="bold")
# D group structure
e = fig.add_subplot(gs[1, 1]); Q = d[(d.kind == "group_summary") & d.pair_group.isin(["control-control", "Nox4-Nox4", "between"])]
for k, (s_, off, mk) in enumerate((("housekeeping", -0.12, "o"), ("reference", 0.12, "s"))):
    w = Q[Q.set == s_].set_index("pair_group").loc[["control-control", "Nox4-Nox4", "between"]]
    e.errorbar(np.arange(3) + off, w.mean_r, yerr=[w.mean_r - w.ci_low, w.ci_high - w.mean_r], fmt=mk, ms=3.5, color="k" if s_ == "housekeeping" else "0.55",
               mfc="k" if s_ == "housekeeping" else "white", lw=0.7, capsize=2, label=s_ + " genes")
e.set_xticks(range(3)); e.set_xticklabels(["control–\ncontrol".replace("\n", chr(10)), "Nox4 OE–" + chr(10) + "Nox4 OE", "between"]); e.set_xlim(-0.5, 2.5)
e.set_ylabel("mean r over genes (95 % CI)"); e.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7)
e.text(-0.3, 1.35, "D", transform=e.transAxes, fontweight="bold")
# E example profiles
f_ = fig.add_subplot(gs[2, :]); X = d[d.kind == "example"]; gname = X.gene.iloc[0]
for lib, w in X.groupby("library", sort=False):
    f_.plot(w.codon_start, w.value, lw=0.6, color="#2166ac" if lib.startswith("Nox4") else "0.35", ls="-" if lib.startswith("Nox4") else "--", alpha=0.8)
f_.set_yscale("log"); f_.set_xlabel("codon (start of 5-codon window)"); f_.set_ylabel("footprints / gene mean (log)")
f_.set_title(f"{gname}, best-covered housekeeping gene; one line per library: grey dashed control, blue Nox4 OE", loc="left", fontsize=7)
f_.set_xlim(X.codon_start.min(), X.codon_start.max()); f_.text(-0.08, 1.08, "E", transform=f_.transAxes, fontweight="bold")
for _ in range(10):
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
    if bb.width * 2.54 <= 17.3: break
    fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - 17.1) / 2.54, fig.get_size_inches()[1])
fig.canvas.draw()
rend = fig.canvas.get_renderer(); tx = []
for x in fig.axes:
    for axis, lim in ((x.xaxis, x.get_xlim()), (x.yaxis, x.get_ylim())):
        lo_, hi_ = min(lim), max(lim)
        tx += [tk.label1 for tk in axis.get_major_ticks() if lo_ - 1e-9 <= tk.get_loc() <= hi_ + 1e-9 and tk.label1.get_visible() and tk.label1.get_text().strip()]
    tx += list(x.texts) + [x._left_title, x.xaxis.label, x.yaxis.label]
    if x.get_legend(): tx += [x.get_legend()]
bbs = [t.get_window_extent(rend) for t in tx if t.get_visible() and (not hasattr(t, "get_text") or t.get_text().strip())]
ov = sum(1 for i_ in range(len(bbs)) for j_ in range(i_ + 1, len(bbs)) if (lambda q: q is not None and q.width * q.height > 6)(bbs[i_].intersection(bbs[i_], bbs[j_])))
print("OVERLAPS", ov)
assert not [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
fig.savefig("HousekeepingProfileShapeKS2059_175.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(PA, "175", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# HousekeepingProfileShapeKS2059_175" + chr(10), "Profile-shape similarity of housekeeping genes across the six KS2059 libraries. Plots from `HousekeepingProfileShapeKS2059_175.csv`."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + chr(10) for l in PA.strip(chr(10)).split(chr(10))])])
json.dump(nb, open("HousekeepingProfileShapeKS2059_175.ipynb", "w", encoding="utf-8", newline=chr(10)), indent=1)
say("figure and notebook written")
