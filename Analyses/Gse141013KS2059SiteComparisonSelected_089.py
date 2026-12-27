"""089: direct comparison of the local changes of GSE141013 (irradiation, U251 T24 vs T0) and KS2059 (Nox4 vs control, HEK293).

Why (goal of Paper 1: population view of the local changes, postulate a reason): 081 and 088 found the local changes of both
perturbations in acidic, proline-poor stretches, but slower after irradiation and faster with Nox4. Question: is the direction
really opposite for the same sequence context, and do the two perturbations change the same codons of the same genes?
Tests:
(a) Counted sites (one per counted region; 081 and 088): share of slower sites by the number of D and E within +-5 codons of the
    P site (0-1, 2, 3, 4+), Wilson 95 % interval; per data set Fisher's exact test of direction against an acidic window (>= 3 D/E);
    the two log odds ratios compared by a z test.
(b) All tested codons (log2 lambda, single-codon resolution, outside capture regions, 6 codons from both ends): mean change of
    log2 lambda (T24 - T0, Nox4 - control) with its standard error by the same D+E bins; Spearman of the change with the D+E count.
(c) Genes complete in both data sets with the same principal transcript: Spearman of the per-codon z values of the two data sets
    (all codons and codons with an acidic window); counted sites of the two data sets within +-2 codons of each other against
    1,000 permutations of the KS2059 site positions within the tested codons of each gene; direction of the matched pairs.
Outputs: Gse141013KS2059SiteComparisonSelected_089.csv (kind bin_sites, bin_codons, test, pair; (c) as table), figure _089a (a and b)
with its notebook.
"""
import gzip, json, os
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, spearmanr, norm
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
FA = "Ribomodel/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
CODE = {a + b + c: aa for (a, b, c), aa in zip([(x, y, z) for x in "TCAG" for y in "TCAG" for z in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
BINS = ["0-1", "2", "3", "4+"]
binof = lambda n: BINS[min(max(n - 1, 0), 3)]
rng = np.random.default_rng(89)

# data sets: positions, counted sites, capture regions, principal transcripts
g80 = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False)
k87 = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False)
sel = lambda d: d[(d.kind == "position") & (d.determinant == "log2 lambda") & (d.resolution == 1)][["gene", "start", "difference", "z", "fdr"]].assign(start=lambda x: x.start.astype(int))
pos = {"GSE141013": sel(g80), "KS2059": sel(k87)}
reg80 = pd.read_csv("Gse141013LocalChangeSelected_080Regions.csv"); reg87 = k87[k87.kind == "region"]
capreg = {"GSE141013": reg80[reg80.counted.astype(str) != "True"], "KS2059": reg87[reg87.counted.astype(str) != "True"]}
s81 = pd.read_csv("Gse141013SiteSequenceSelected_081.csv", low_memory=False); s81 = s81[s81.kind == "site"]
s88 = pd.read_csv("KS2059SiteSequenceExpressionSelected_088.csv", low_memory=False); s88 = s88[s88.kind == "site"]
sites = {"GSE141013": s81.assign(slower=s81.direction.str.startswith("slower")), "KS2059": s88.assign(slower=s88.direction.str.startswith("slower"))}
txg = pd.read_csv("Retired001To035/Gse141013GenomeProfiles_006.csv", usecols=["gene", "principal_ENST", "principal_complete"])
txk = pd.read_csv("KS2059GenomeProfiles_047.csv", usecols=["gene", "principal_ENST", "principal_complete"])
tx = {n: t[t.principal_complete].drop_duplicates("gene").set_index("gene").principal_ENST.to_dict() for n, t in (("GSE141013", txg), ("KS2059", txk))}
need = {}
for n in pos:
    for g in set(pos[n].gene):
        need.setdefault(tx[n][g].split(".")[0], []).append((n, g))
aa = {}
with gzip.open(FA, "rt") as h:
    name, seq = None, []
    def done():
        if name:
            s = "".join(seq)[name[1]:name[2]]
            for k in name[0]:
                aa[k] = [CODE.get(s[i:i + 3], "X") for i in range(0, len(s) - 2, 3)]
    for line in h:
        if line.startswith(">"):
            done()
            f = line[1:].split("|"); e = f[0].split(".")[0]; name = None; seq = []
            if e in need:
                c = [x for x in f if x.startswith("CDS:")][0][4:].split("-"); name = (need[e], int(c[0]) - 1, int(c[1]))
        elif name:
            seq.append(line.strip())
    done()
de = lambda a, i: sum(x in "DE" for x in a[i - 5:i + 6])

rows = []
# (a) counted sites
lor = {}
for n, s in sites.items():
    s = s.assign(de=s.window.astype(str).map(lambda w: sum(c in "DE" for c in w)))
    s["bin"] = s.de.map(binof)
    for b in BINS:
        v = s[s.bin == b]; k_, m_ = int(v.slower.sum()), len(v); p_ = k_ / m_ if m_ else np.nan; zq = 1.96
        den = 1 + zq ** 2 / m_ if m_ else np.nan; c_ = (p_ + zq ** 2 / (2 * m_)) / den if m_ else np.nan
        hw = zq * np.sqrt(p_ * (1 - p_) / m_ + zq ** 2 / (4 * m_ ** 2)) / den if m_ else np.nan
        rows.append(dict(kind="bin_sites", data=n, bin=b, n=m_, slower=k_, share_slower=p_, lo=c_ - hw, hi=c_ + hw))
    t = [[int((s.slower & (s.de >= 3)).sum()), int((~s.slower & (s.de >= 3)).sum())], [int((s.slower & (s.de < 3)).sum()), int((~s.slower & (s.de < 3)).sum())]]
    l = np.log((t[0][0] + .5) * (t[1][1] + .5) / ((t[0][1] + .5) * (t[1][0] + .5))); se = np.sqrt(sum(1 / (x + .5) for r in t for x in r)); lor[n] = (l, se)
    rows.append(dict(kind="test", data=n, test="sites: slower vs faster, acidic window (>= 3 D/E) (Fisher)", n=len(s), statistic=np.exp(l), se=se, p=fisher_exact(t)[1],
                     detail=f"acidic slower {t[0][0]}, acidic faster {t[0][1]}, other slower {t[1][0]}, other faster {t[1][1]}"))
dz = (lor["GSE141013"][0] - lor["KS2059"][0]) / np.hypot(lor["GSE141013"][1], lor["KS2059"][1])
rows.append(dict(kind="test", data="both", test="log odds ratio GSE141013 - KS2059 (z test)", statistic=lor["GSE141013"][0] - lor["KS2059"][0], p=2 * norm.sf(abs(dz))))
# (b) all tested codons
codt = {}
for n, p in pos.items():
    cap = {(r.gene, c) for r in capreg[n].itertuples() for c in range(int(r.start), int(r.end) + 1)}
    p = p[p.gene.map(lambda g: (n, g) in aa)]
    p = p[[(g, i) not in cap and 6 <= i < len(aa[(n, g)]) - 6 for g, i in zip(p.gene, p.start)]].copy()
    p["de"] = [de(aa[(n, g)], i) for g, i in zip(p.gene, p.start)]; p["bin"] = p.de.map(binof); codt[n] = p
    for b in BINS:
        v = p[p.bin == b].difference
        rows.append(dict(kind="bin_codons", data=n, bin=b, n=len(v), mean_change=v.mean(), se=v.std() / np.sqrt(len(v))))
    rho, pv = spearmanr(p.de, p.difference)
    rows.append(dict(kind="test", data=n, test="all tested codons: change of log2 lambda vs D+E count (Spearman)", n=len(p), statistic=rho, p=pv))
# (c) shared genes, same transcript
shared = sorted(g for g in set(codt["GSE141013"].gene) & set(codt["KS2059"].gene) if tx["GSE141013"][g].split(".")[0] == tx["KS2059"][g].split(".")[0])
m = codt["GSE141013"][codt["GSE141013"].gene.isin(shared)].merge(codt["KS2059"][codt["KS2059"].gene.isin(shared)], on=["gene", "start"], suffixes=("_g", "_k"))
for lab, v in (("all codons", m), ("codons with acidic window (>= 3 D/E)", m[m.de_g >= 3])):
    rho, pv = spearmanr(v.z_g, v.z_k)
    rows.append(dict(kind="test", data="both", test=f"shared genes: z GSE141013 vs z KS2059, {lab} (Spearman)", n=len(v), statistic=rho, p=pv, detail=f"{len(shared)} genes"))
sg = sites["GSE141013"][sites["GSE141013"].gene.isin(shared)]; sk = sites["KS2059"][sites["KS2059"].gene.isin(shared)]
tested = {g: v.start.to_numpy() for g, v in m.groupby("gene")}
def npairs(kpos):
    return sum(int((np.abs(np.asarray(kpos.get(g, []))[:, None] - v.codon.to_numpy()[None, :]) <= 2).any(axis=0).sum()) if len(kpos.get(g, [])) else 0 for g, v in sg.groupby("gene"))
kp = {g: v.codon.to_numpy() for g, v in sk.groupby("gene")}
obs = npairs(kp); perm = np.array([npairs({g: rng.choice(tested[g], len(v), replace=False) if g in tested and len(tested[g]) >= len(v) else v for g, v in kp.items()}) for _ in range(1000)])
rows.append(dict(kind="test", data="both", test="shared genes: GSE141013 sites with a KS2059 site within +-2 codons (permutation)", n=len(sg), statistic=obs,
                 p=(1 + (perm >= obs).sum()) / 1001, detail=f"expected {perm.mean():.1f} (95 % {np.percentile(perm, 2.5):.0f}-{np.percentile(perm, 97.5):.0f}); KS2059 sites {len(sk)}"))
for r in sg.itertuples():
    for q in sk[(sk.gene == r.gene) & ((sk.codon - r.codon).abs() <= 2)].itertuples():
        rows.append(dict(kind="pair", data="both", gene=r.gene, codon_gse=int(r.codon), codon_ks=int(q.codon), direction_gse=r.direction, direction_ks=q.direction,
                         window_gse=r.window, window_ks=q.window))
R = pd.DataFrame(rows); R.to_csv("Gse141013KS2059SiteComparisonSelected_089.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 120)
print(R[R.kind == "bin_sites"][["data", "bin", "n", "slower", "share_slower", "lo", "hi"]].round(3).to_string(index=False))
print(R[R.kind == "bin_codons"][["data", "bin", "n", "mean_change", "se"]].round(4).to_string(index=False))
print(R[R.kind == "test"][["data", "test", "n", "statistic", "p", "detail"]].round(4).to_string(index=False))
pr = R[R.kind == "pair"]
if len(pr):
    print(pr[["gene", "codon_gse", "codon_ks", "direction_gse", "direction_ks"]].to_string(index=False))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("Gse141013KS2059SiteComparisonSelected_089.csv", low_memory=False); BINS = ["0-1", "2", "3", "4+"]
lab = {"GSE141013": "irradiation (GSE141013, T24 vs T0)", "KS2059": "Nox4 (KS2059, Nox4 vs control)"}; col = {"GSE141013": "C3", "KS2059": "C0"}
cm = 1 / 2.54; fig, ax = plt.subplots(1, 2, figsize=(10 * cm, 5.2 * cm))
x = np.arange(4)
for k, n in enumerate(["GSE141013", "KS2059"]):
    v = d[(d.kind == "bin_sites") & (d.data == n)].set_index("bin").loc[BINS]
    ax[0].errorbar(x + (k - 0.5) * 0.15, v.share_slower, yerr=[v.share_slower - v.lo, v.hi - v.share_slower], fmt="o", ms=3, lw=0.7, capsize=1.5, color=col[n], label=lab[n])
    w = d[(d.kind == "bin_codons") & (d.data == n)].set_index("bin").loc[BINS]
    ax[1].errorbar(x + (k - 0.5) * 0.15, w.mean_change, yerr=w.se, fmt="o", ms=3, lw=0.7, capsize=1.5, color=col[n])
ax[0].axhline(0.5, color="0.8", lw=0.4); ax[1].axhline(0, color="0.8", lw=0.4)
for a in ax:
    a.set_xticks(x); a.set_xticklabels(BINS); a.set_xlabel("D + E within ±5 codons")
ax[0].set_ylabel("share of local changes\nthat are slower"); ax[0].set_title("counted sites (95 % CI)", fontsize=6.5)
ax[1].set_ylabel("mean change of log2 λ\n(perturbed − reference)"); ax[1].set_title("all tested codons (± se)", fontsize=6.5)
fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False, fontsize=5.5)
plt.tight_layout(pad=0.3); fig.savefig("Gse141013KS2059SiteComparisonSelected_089a.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
for lab, code, desc in (("a", PA, "Direction of the local changes of the elongation rate by the acidity of the sequence window, irradiation (GSE141013) against Nox4 (KS2059)"),):
    exec(compile(code, lab, "exec"), {})
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
              cells=[dict(cell_type="markdown", id="m", metadata={}, source=[f"# Gse141013KS2059SiteComparisonSelected_089{lab}\n", f"{desc}. Plots from `Gse141013KS2059SiteComparisonSelected_089.csv` (made by `Gse141013KS2059SiteComparisonSelected_089.py`)."]),
                     dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in code.strip("\n").split("\n")])])
    json.dump(nb, open(f"Gse141013KS2059SiteComparisonSelected_089{lab}.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
