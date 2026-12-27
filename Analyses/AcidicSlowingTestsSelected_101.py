"""101: is the slowing of elongation with acidity after irradiation robust, and do the predictions of the postulated mechanism hold?

Why (user 2026-10-08): (0) make sure that the all-codon result "elongation slows with the number of aspartate and glutamate (D + E)
nearby" (089: −0.001 to −0.054 log2, Spearman −0.017, p 1.5e-21 over 322,392 codons) is not an artefact of one or two outlier genes,
in particular the extremely long ones; then (1)-(5) the tests the postulate predicts (literature in
Literature/ElongationSequenceContextLiterature20261008.md: irradiation removes the assistance that makes acidic peptidyl donors fast,
at the ribosome or through eIF5A).
Data: per codon the change of the log2 elongation rate (λ), T24 − T0 (mean of starts, 080), codons 6 to the last 6 of the CDS,
GSE141013 (292 genes), KS2059 (Nox4 − control, 327 genes, k 8.9) for contrast; codons in capture regions left out (as 089).
(0) Robustness: per gene the slope of the change against the D + E count within ±5 codons (least squares) and the difference of the
    mean change at >= 4 and at 0-1 D + E; sign test and Wilcoxon signed-rank test over genes; the pooled difference with a gene
    bootstrap (2,000 resamples of genes); the pooled Spearman without the 5, 15 (all over 2,500 codons) and 30 longest genes; the
    largest p of the leave-one-gene-out Spearman; the share of the pooled effect carried by the 10 most influential genes.
(1) Position: change ~ D + E upstream (codons i−5..i, E and P site and upstream; i = P site) + D + E downstream (i+1..i+5, A site
    and downstream), least squares with the gene mean removed, standard errors from a gene bootstrap.
(2) N-terminal: the slope of the change against D + E in codons 16-115 against codons from 116 on.
(3) Collisions: measured footprint density, log2 (T24 / T0) of the profile-normalised density, mean over replicates, around the
    sites that slow down (081 sites) against the sites that become faster, offsets −15..+10; a queue would raise the density
    about 5-10 codons upstream of slowed sites.
(4) Proline: the same all-codon and gene-level test with the number of prolines within ±5 codons (eIF5A also serves proline).
(5) RNA: the RNA change after irradiation (058 DESeq2, U251 T24 vs T0) of eIF5A, its hypusine enzymes (DHPS, DOHH), eEF2 and its
    kinase, and the collision sensors and responders (ZNF598, EDF1, GCN1, MAP3K20 = ZAK, EIF2AK4 = GCN2, RACK1, ASCC3).
Outputs: AcidicSlowingTestsSelected_101.csv (kind gene, test, bin, metagene, rna), figure _101a with notebook.
"""
import gzip, json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon, binomtest
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); rng = np.random.default_rng(101)
FA = "Ribomodel/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
CODE = {a + b + c: x for (a, b, c), x in zip([(p, q, r) for p in "TCAG" for q in "TCAG" for r in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
sel = lambda d: d[(d.kind == "position") & (d.determinant == "log2 lambda") & (d.resolution == 1)][["gene", "start", "difference"]].assign(start=lambda x: x.start.astype(int))
g80 = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False); k87 = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False)
pos = {"GSE141013": sel(g80), "KS2059": sel(k87)}
reg80 = pd.read_csv("Gse141013LocalChangeSelected_080Regions.csv"); reg87 = k87[k87.kind == "region"]
cap = {"GSE141013": reg80[reg80.counted.astype(str) != "True"], "KS2059": reg87[reg87.counted.astype(str) != "True"]}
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
                aa[k] = np.array([CODE.get(s[i:i + 3], "X") for i in range(0, len(s) - 2, 3)])
    for line in h:
        if line.startswith(">"):
            done(); f = line[1:].split("|"); e = f[0].split(".")[0]; name = None; seq = []
            if e in need:
                c = [x for x in f if x.startswith("CDS:")][0][4:].split("-"); name = (need[e], int(c[0]) - 1, int(c[1]))
        elif name:
            seq.append(line.strip())
    done()

rows = []; T = {}
for n, p in pos.items():
    cs = {(r.gene, c) for r in cap[n].itertuples() for c in range(int(r.start), int(r.end) + 1)}
    p = p[p.gene.map(lambda g: (n, g) in aa)].copy()
    p = p[[(g, i) not in cs and 6 <= i < len(aa[(n, g)]) - 6 for g, i in zip(p.gene, p.start)]]
    feats = {"de": [], "de_up": [], "de_down": [], "pro": [], "L": []}
    for g, i in zip(p.gene, p.start):
        a = aa[(n, g)]
        feats["de"].append(np.isin(a[i - 5:i + 6], ["D", "E"]).sum()); feats["de_up"].append(np.isin(a[i - 5:i + 1], ["D", "E"]).sum())
        feats["de_down"].append(np.isin(a[i + 1:i + 6], ["D", "E"]).sum()); feats["pro"].append((a[i - 5:i + 6] == "P").sum()); feats["L"].append(len(a))
    for k, v in feats.items():
        p[k] = v
    T[n] = p
    # (0) gene level
    G = []
    for g, v in p.groupby("gene"):
        if v.de.nunique() < 2 or len(v) < 30:
            continue
        sl = np.polyfit(v.de, v.difference, 1)[0]; hi_, lo_ = v[v.de >= 4].difference, v[v.de <= 1].difference
        slp = np.polyfit(v.pro, v.difference, 1)[0] if v.pro.nunique() > 1 else np.nan
        G.append(dict(kind="gene", data=n, gene=g, codons=int(v.L.iloc[0]), tested=len(v), slope_de=sl, diff_4_vs_01=hi_.mean() - lo_.mean() if len(hi_) and len(lo_) else np.nan,
                      n_de4=len(hi_), slope_pro=slp))
    G = pd.DataFrame(G); rows += G.to_dict("records")
    s = G.slope_de.dropna()
    rows.append(dict(kind="test", data=n, test="gene slopes of change vs D + E: share negative (sign test)", n=len(s), statistic=(s < 0).mean(), p=binomtest(int((s < 0).sum()), len(s)).pvalue))
    rows.append(dict(kind="test", data=n, test="gene slopes of change vs D + E: median (Wilcoxon signed-rank)", n=len(s), statistic=s.median(), p=wilcoxon(s).pvalue))
    dd = G.diff_4_vs_01.dropna(); rows.append(dict(kind="test", data=n, test="gene mean change at >= 4 minus 0-1 D + E: median (Wilcoxon)", n=len(dd), statistic=dd.median(), p=wilcoxon(dd).pvalue))
    genes = p.gene.unique(); by = {g: v for g, v in p.groupby("gene")}
    def pooled_diff(gs):
        v = pd.concat([by[g] for g in gs]); return v[v.de >= 4].difference.mean() - v[v.de <= 1].difference.mean()
    obs = pooled_diff(genes); boot = np.array([pooled_diff(rng.choice(genes, len(genes), replace=True)) for _ in range(2000)])
    rows.append(dict(kind="test", data=n, test="pooled change at >= 4 minus 0-1 D + E, gene bootstrap 95 % interval", n=len(genes), statistic=obs, lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), p=2 * min((boot >= 0).mean(), (boot <= 0).mean())))
    longest = G.sort_values("codons", ascending=False).gene.tolist()
    for drop in (0, 5, 15, 30):
        v = p[~p.gene.isin(longest[:drop])]; r_, pp = spearmanr(v.de, v.difference)
        rows.append(dict(kind="test", data=n, test=f"pooled Spearman change vs D + E without the {drop} longest genes", n=len(v), statistic=r_, p=pp,
                         detail=f"longest dropped from {G.codons.max() if drop == 0 else min(G.sort_values('codons', ascending=False).codons.iloc[:drop])} codons" if drop else ""))
    loo = []
    for g in genes:
        v = p[p.gene != g]; loo.append(spearmanr(v.de, v.difference)[1])
    rows.append(dict(kind="test", data=n, test="leave-one-gene-out Spearman change vs D + E: largest p", n=len(genes), statistic=np.nan, p=max(loo), detail=f"gene {genes[int(np.argmax(loo))]}"))
    G["contrib"] = (G.slope_de - G.slope_de.mean()).abs() * G.tested
    top = G.sort_values("contrib", ascending=False).head(10)
    v = p[~p.gene.isin(top.gene)]; r_, pp = spearmanr(v.de, v.difference)
    rows.append(dict(kind="test", data=n, test="pooled Spearman without the 10 most influential genes (|slope − mean| × codons)", n=len(v), statistic=r_, p=pp, detail=", ".join(top.gene)))
    # (1) position
    X = p[["de_up", "de_down"]].astype(float); y = p.difference
    Xc = X - X.groupby(p.gene).transform("mean"); yc = y - y.groupby(p.gene).transform("mean")
    beta = np.linalg.lstsq(Xc.values, yc.values, rcond=None)[0]
    bb = []
    gi = {g: np.where(p.gene.values == g)[0] for g in genes}
    for _ in range(500):
        idx = np.concatenate([gi[g] for g in rng.choice(genes, len(genes), replace=True)])
        bb.append(np.linalg.lstsq(Xc.values[idx], yc.values[idx], rcond=None)[0])
    bb = np.array(bb)
    for k, lab in enumerate(("D + E upstream (codons i−5..i: P site, E site, upstream)", "D + E downstream (codons i+1..i+5: A site and downstream)")):
        rows.append(dict(kind="test", data=n, test=f"position: slope per residue, {lab}", n=len(p), statistic=beta[k], lo=np.percentile(bb[:, k], 2.5), hi=np.percentile(bb[:, k], 97.5),
                         p=2 * min((bb[:, k] >= 0).mean(), (bb[:, k] <= 0).mean())))
    # (2) N-terminal
    for lab, m in (("codons 16-115", p.start < 116), ("codons 116 to the end", p.start >= 116)):
        v = p[m]; b_ = np.polyfit(v.de, v.difference, 1)[0]; r_, pp = spearmanr(v.de, v.difference)
        rows.append(dict(kind="test", data=n, test=f"N-terminal: slope of change vs D + E, {lab}", n=len(v), statistic=b_, p=pp, detail=f"Spearman {r_:.4f}"))
    # (2b, 2026-10-08) the difference of the slopes, N-terminal minus the rest, with a gene bootstrap (500 resamples)
    def sl_diff(idx):
        v = p.iloc[idx]; a_ = v[v.start < 116]; b2 = v[v.start >= 116]
        return np.polyfit(a_.de, a_.difference, 1)[0] - np.polyfit(b2.de, b2.difference, 1)[0]
    obs = sl_diff(np.arange(len(p))); bd = np.array([sl_diff(np.concatenate([gi[g] for g in rng.choice(genes, len(genes), replace=True)])) for _ in range(500)])
    rows.append(dict(kind="test", data=n, test="N-terminal: slope difference (codons 16-115 minus 116 to the end), gene bootstrap", n=len(p), statistic=obs,
                     lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), p=2 * min((bd >= 0).mean(), (bd <= 0).mean())))
    # (4) proline
    r_, pp = spearmanr(p.pro, p.difference); rows.append(dict(kind="test", data=n, test="proline: pooled Spearman change vs prolines within ±5 codons", n=len(p), statistic=r_, p=pp))
    sp = G.slope_pro.dropna(); rows.append(dict(kind="test", data=n, test="proline: gene slopes, median (Wilcoxon)", n=len(sp), statistic=sp.median(), p=wilcoxon(sp).pvalue))
    for b in range(0, 6):
        v = p[p.de == b] if b < 5 else p[p.de >= 5]
        rows.append(dict(kind="bin", data=n, feature="D + E", value=f"{b}" if b < 5 else ">= 5", n=len(v), mean_change=v.difference.mean(), se=v.difference.std() / np.sqrt(max(len(v), 1))))
    for b in range(0, 4):
        v = p[p.pro == b] if b < 3 else p[p.pro >= 3]
        rows.append(dict(kind="bin", data=n, feature="proline", value=f"{b}" if b < 3 else ">= 3", n=len(v), mean_change=v.difference.mean(), se=v.difference.std() / np.sqrt(max(len(v), 1))))

# (3) collisions, GSE141013
s81 = pd.read_csv("Gse141013SiteSequenceSelected_081.csv", low_memory=False); s81 = s81[s81.kind == "site"]
pr = pd.read_csv("Retired001To035/Gse141013GenomeProfiles_006.csv.gz", usecols=["gene", "principal_complete", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
pr = pr[pr.principal_complete & (pr.cell_line == "U251") & pr.timepoint.isin(["T0", "T24"]) & pr.gene.isin(set(s81.gene))]
prof = {}
for g, t, r, v in zip(pr.gene, pr.timepoint, pr.replicate, pr.rawRPF_codon_profile):
    x = np.asarray(v.split(","), float)[:-1]; prof.setdefault((g, t), []).append(x / max(x[16:len(x) - 1].mean(), 1e-9))
OFF = np.arange(-15, 11)
for cls in ("slower at T24", "faster at T24"):
    M = []
    for r in s81[s81.direction == cls].itertuples():
        a0, a1 = prof.get((r.gene, "T0")), prof.get((r.gene, "T24"))
        if not a0 or not a1:
            continue
        i = int(r.codon); L = len(a0[0])
        if i + OFF[0] < 16 or i + OFF[-1] >= L - 1:
            continue
        m0 = np.mean([x[i + OFF] for x in a0], axis=0); m1 = np.mean([x[i + OFF] for x in a1], axis=0)
        M.append(np.log2((m1 + 0.05) / (m0 + 0.05)))
    M = np.array(M)
    for k, o in enumerate(OFF):
        rows.append(dict(kind="metagene", data="GSE141013", sites=cls, offset=int(o), mean_log2_density_change=M[:, k].mean(), se=M[:, k].std() / np.sqrt(len(M)), n=len(M)))
    up = M[:, (OFF >= -10) & (OFF <= -4)].mean(axis=1); far = M[:, (OFF >= -15) & (OFF <= -11)].mean(axis=1)
    rows.append(dict(kind="test", data="GSE141013", test=f"collisions: density change at −10..−4 minus −15..−11, {cls} (Wilcoxon)", n=len(M), statistic=np.median(up - far), p=wilcoxon(up - far).pvalue))

# (5) RNA
rn = pd.read_csv("Gse141013ExpressionChange_058.csv", low_memory=False)
rn = rn[(rn.contrast.astype(str).str.contains("U251_T24vsT0")) & (rn.layer == "rna")]
for gname in ("EIF5A", "EIF5A2", "DHPS", "DOHH", "EEF2", "EEF2K", "ZNF598", "EDF1", "GCN1", "MAP3K20", "EIF2AK4", "RACK1", "ASCC3"):
    v = rn[rn.gene == gname]
    rows.append(dict(kind="rna", data="GSE141013", gene=gname, log2FC=float(v.log2FC.iloc[0]) if len(v) else np.nan, padj=float(v.padj.iloc[0]) if len(v) else np.nan,
                     baseMean=float(v.baseMean.iloc[0]) if len(v) else np.nan))
R = pd.DataFrame(rows); R.to_csv("AcidicSlowingTestsSelected_101.csv", index=False)
pd.set_option("display.width", 240); pd.set_option("display.max_colwidth", 110)
print(R[R.kind == "test"][["data", "test", "n", "statistic", "lo", "hi", "p", "detail"]].to_string(index=False))
print(R[R.kind == "rna"][["gene", "log2FC", "padj", "baseMean"]].round(3).to_string(index=False))
print(R[R.kind == "bin"][["data", "feature", "value", "n", "mean_change", "se"]].round(4).to_string(index=False))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.titlesize": 7})
d = pd.read_csv("AcidicSlowingTestsSelected_101.csv", low_memory=False); cm = 1 / 2.54
fig, ax = plt.subplots(2, 2, figsize=(17 * cm, 11 * cm)); ax = ax.ravel(); col = {"GSE141013": "C3", "KS2059": "C0"}
g = d[(d.kind == "gene")]
for n in ("GSE141013", "KS2059"):
    v = g[g.data == n]; ax[0].scatter(v.codons, v.slope_de, s=4, lw=0, color=col[n], label=n)
ax[0].axhline(0, color="0.5", lw=0.5, ls="--"); ax[0].set_xscale("log"); ax[0].set_xlabel("CDS length (codons)"); ax[0].set_ylabel("per-gene slope of the change\nof log2 λ per D + E residue")
ax[0].set_ylim(np.nanpercentile(g.slope_de, 1), np.nanpercentile(g.slope_de, 99)); ax[0].legend(frameon=False, fontsize=6); ax[0].set_title("each gene on its own", loc="left")
for k, (feat, a) in enumerate((("D + E", ax[1]), ("proline", ax[2]))):
    for j, n in enumerate(("GSE141013", "KS2059")):
        v = d[(d.kind == "bin") & (d.data == n) & (d.feature == feat)]
        a.errorbar(np.arange(len(v)) + (j - 0.5) * 0.15, v.mean_change, yerr=v.se, fmt="o", ms=3, color=col[n], capsize=1.5, lw=0.7, label=n)
        a.set_xticks(range(len(v))); a.set_xticklabels(v.value)
    a.axhline(0, color="0.5", lw=0.5, ls="--"); a.set_xlabel(f"{feat} within ±5 codons"); a.set_ylabel("mean change of log2 λ")
ax[1].set_title("all tested codons", loc="left"); ax[2].set_title("all tested codons", loc="left"); ax[1].legend(frameon=False, fontsize=6)
m = d[d.kind == "metagene"]
for cls, c in (("slower at T24", "C3"), ("faster at T24", "C0")):
    v = m[m.sites == cls]; ax[3].errorbar(v.offset, v.mean_log2_density_change, yerr=v.se, fmt="o", ms=2.5, color=c, lw=0.6, capsize=1, label=cls)
ax[3].axvspan(-10, -4, color="0.9", lw=0); ax[3].axhline(0, color="0.5", lw=0.5, ls="--"); ax[3].set_xlabel("codons from the site (P site = 0)")
ax[3].set_ylabel("measured footprint density,\nlog2 (T24 / T0)"); ax[3].legend(frameon=False, fontsize=6); ax[3].set_title("GSE141013 sites; grey: where a queue would show", loc="left")
for a, t in zip(ax, "abcd"):
    a.text(-0.12, 1.04, t, transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom")
plt.tight_layout(pad=0.4); fig.savefig("AcidicSlowingTestsSelected_101a.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
'''
exec(compile(PA, "a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# AcidicSlowingTestsSelected_101a\n", "Robustness of the slowing with D + E (per-gene slopes against CDS length), change of log2 λ by D + E and by proline over all codons, and the measured density around slowed and faster sites. Plots from `AcidicSlowingTestsSelected_101.csv` (made by `AcidicSlowingTestsSelected_101.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("AcidicSlowingTestsSelected_101a.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
