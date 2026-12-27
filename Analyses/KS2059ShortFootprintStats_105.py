"""105 (statistics and figure): short footprints (20-22 nt, empty A site) in KS2059, Nox4 against control, from
KS2059ShortFootprints_105.csv (made in WSL by KS2059ShortFootprints_105.py from the alignments of KS2059ShortFootprints_104.sh).
(1) Are they footprints? Read-length histogram per library; share of P sites in frame 0 per length.
(2) Per library the short share per A-site codon type, log2 [short(codon)/normal(codon)] − log2 [short(all)/normal(all)]; Nox4 against
    control: mean difference over the 3 against 3 libraries, Welch t test per codon, Benjamini-Hochberg false discovery rate (FDR).
(3) Comparison with the fits: Spearman over the 61 sense codons of the Nox4-vs-control change of the short share with the mean change
    of the fitted log2 elongation rate (λ) at that A-site codon (103); a codon with more empty-A-site ribosomes with Nox4 should be
    slower. Per gene (genes of the fit set with >= 20 short reads in every library): change of the short share against the gene's
    mean change of log2 λ (087) and its net direction (092).
(4) Irradiation for contrast: share of 20-22-nt against 28-30-nt reads in the raw GSE141013 Ribo reads (Gse141013ShortFootprintShare_104.tsv).
Outputs: KS2059ShortFootprintStats_105.csv (kind lengthshare, frame, codon, test, gene), figure KS2059ShortFootprintStats_105a with notebook.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import ttest_ind, spearmanr
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
CODE = {a + b + c: x for (a, b, c), x in zip([(p, q, r) for p in "UCAG" for q in "UCAG" for r in "UCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


d = pd.read_csv("KS2059ShortFootprints_105.csv", low_memory=False); rows = []
L = d[d.kind == "length"]
for run, v in L.groupby("run"):
    v = v.set_index("length").reads; tot = v.sum()
    rows.append(dict(kind="lengthshare", run=run, condition=d[d.run == run].condition.iloc[0], short_20_22=v.reindex([20, 21, 22]).sum() / tot,
                     normal_28_31=v.reindex([28, 29, 30, 31]).sum() / tot, ratio=v.reindex([20, 21, 22]).sum() / v.reindex([28, 29, 30, 31]).sum()))
for r in d[d.kind == "frame"].itertuples():
    rows.append(dict(kind="frame", run=r.run, condition=r.condition, library=r.library, length=int(r.length), reads=int(r.reads), frame0=r.frame0, frame1=r.frame1, frame2=r.frame2))
c = d[d.kind == "codon"].pivot_table(index=["run", "condition"], columns=["library", "codon"], values="count", aggfunc="sum").fillna(0)
sense = [x for x in CODE if CODE[x] != "*"]
S = {}
for (run, cond), r in c.iterrows():
    sh, no = r["short"].reindex(sense).fillna(0), r["normal"].reindex(sense).fillna(0)
    S[(run, cond)] = np.log2((sh + 0.5) / (no + 0.5)) - np.log2(sh.sum() / no.sum())
S = pd.DataFrame(S).T
nox = S[[k[1] == "Nox4" for k in S.index]]; ctl = S[[k[1] == "control" for k in S.index]]
tt = [ttest_ind(nox[x], ctl[x], equal_var=False).pvalue for x in sense]; q = bh(tt)
f103 = pd.read_csv("CodonTrnaTestsSelected_103.csv", low_memory=False); fc = f103[(f103.kind == "codon") & (f103.data == "KS2059") & (f103.site == "A")].set_index("codon").mean_change
for x, p_, q_ in zip(sense, tt, q):
    rows.append(dict(kind="codon", codon=x, amino_acid=CODE[x], short_share_nox4=nox[x].mean(), short_share_control=ctl[x].mean(), difference=nox[x].mean() - ctl[x].mean(), p=p_, fdr=q_,
                     fitted_change_log2_lambda=fc.get(x, np.nan)))
cr = pd.DataFrame([r for r in rows if r["kind"] == "codon"])
r_, p_ = spearmanr(cr.difference, cr.fitted_change_log2_lambda); rows.append(dict(kind="test", test="codons: change of short share (Nox4 − control) vs fitted change of log2 λ at the A-site codon (Spearman; circular, the share divides by the normal footprints the fits use)", n=len(cr), statistic=r_, p=p_))
# independent of the fits: each codon's share among the short footprints only, log2, Nox4 − control
SO = {}
for (run, cond_), r in c.iterrows():
    sh = r["short"].reindex(sense).fillna(0); SO[(run, cond_)] = np.log2((sh + 0.5) / sh.sum())
SO = pd.DataFrame(SO).T; dso = SO[[k[1] == "Nox4" for k in SO.index]].mean() - SO[[k[1] == "control" for k in SO.index]].mean()
NO = {}
for (run, cond_), r in c.iterrows():
    no = r["normal"].reindex(sense).fillna(0); NO[(run, cond_)] = np.log2((no + 0.5) / no.sum())
NO = pd.DataFrame(NO).T; dno = NO[[k[1] == "Nox4" for k in NO.index]].mean() - NO[[k[1] == "control" for k in NO.index]].mean()
fcs = fc.reindex(sense); fse = f103[(f103.kind == "codon") & (f103.data == "KS2059") & (f103.site == "A")].set_index("codon").se.reindex(sense)  # SE added 2026-10-09
r_, p_ = spearmanr(dso, fcs); rows.append(dict(kind="test", test="codons: change of the codon's share among short footprints only (Nox4 − control) vs fitted change of log2 λ (Spearman; independent of the normal footprints)", n=61, statistic=r_, p=p_))
r_, p_ = spearmanr(dno, fcs); rows.append(dict(kind="test", test="codons: change of the codon's share among normal footprints (Nox4 − control) vs fitted change of log2 λ (Spearman; reference)", n=61, statistic=r_, p=p_))
for x in sense:
    sN, sC = SO[[k[1] == "Nox4" for k in SO.index]][x], SO[[k[1] == "control" for k in SO.index]][x]
    nN, nC = NO[[k[1] == "Nox4" for k in NO.index]][x], NO[[k[1] == "control" for k in NO.index]][x]
    rows.append(dict(kind="codon_short_only", codon=x, amino_acid=CODE[x], short_only_change=dso[x], normal_only_change=dno[x], fitted_change_log2_lambda=fcs[x],
                     short_only_se=np.sqrt(sN.var(ddof=1) / len(sN) + sC.var(ddof=1) / len(sC)), normal_only_se=np.sqrt(nN.var(ddof=1) / len(nN) + nC.var(ddof=1) / len(nC)),
                     fitted_se=fse.get(x, np.nan)))
ls_ = pd.DataFrame([r for r in rows if r["kind"] == "lengthshare"])
tt_ = ttest_ind(ls_[ls_.condition == "Nox4"].ratio, ls_[ls_.condition == "control"].ratio, equal_var=False)
rows.append(dict(kind="test", test="libraries: ratio of 20-22 nt to 28-31 nt reads, Nox4 vs control (Welch t)", n=6, statistic=ls_[ls_.condition == "Nox4"].ratio.mean() / ls_[ls_.condition == "control"].ratio.mean(), p=tt_.pvalue))
r_, p_ = spearmanr(nox.mean() + ctl.mean(), f103[(f103.kind == "codon") & (f103.data == "KS2059") & (f103.site == "A")].set_index("codon").mean_change.reindex(sense))
# baseline: short share per codon (both conditions) — which codons carry empty-A-site ribosomes; compare with Ma et al. stalling codons
MA = {"AGA", "AAU", "AAC", "UGU", "UGC", "CAA", "CAG", "AAA", "AAG", "UUC", "CCC", "AGU", "ACA", "ACC", "ACU"}
base = (nox.mean() + ctl.mean()) / 2
from scipy.stats import mannwhitneyu
rows.append(dict(kind="test", test="short share of the Ma et al. stalling codons vs other codons, both conditions (Mann-Whitney)", n=61, statistic=base[[x in MA for x in base.index]].mean() - base[[x not in MA for x in base.index]].mean(),
                 p=mannwhitneyu(base[[x in MA for x in base.index]], base[[x not in MA for x in base.index]]).pvalue))
for x in sense:
    rows.append(dict(kind="codon_base", codon=x, amino_acid=CODE[x], short_share=base[x], ma_stall=x in MA))
g = d[d.kind == "gene"].pivot_table(index="gene", columns=["library", "run"], values="count", aggfunc="sum").fillna(0)
runs = sorted(d.run.dropna().unique()); cond = d.dropna(subset=["run"]).drop_duplicates("run").set_index("run").condition
ok = (g["short"][runs] >= 20).all(axis=1); g = g[ok]
tot = {r: (d[(d.kind == "codon") & (d.run == r) & (d.library == "short")]["count"].sum(), d[(d.kind == "codon") & (d.run == r) & (d.library == "normal")]["count"].sum()) for r in runs}
gs = pd.DataFrame({r: np.log2((g["short"][r] + 0.5) / (g["normal"][r] + 0.5)) - np.log2(tot[r][0] / tot[r][1]) for r in runs})
gd = gs[[r for r in runs if cond[r] == "Nox4"]].mean(axis=1) - gs[[r for r in runs if cond[r] == "control"]].mean(axis=1)
k87 = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False); pos = k87[(k87.kind == "position") & (k87.determinant == "log2 lambda") & (k87.resolution == 1)]
mch = pos.groupby("gene").difference.mean(); g92 = pd.read_csv("KS2059SitesProteinRnaSelected_092.csv", low_memory=False); nd = g92[g92.kind == "gene"].set_index("gene").net_direction
for gg, v in gd.items():
    rows.append(dict(kind="gene", gene=gg, short_share_change=v, mean_change_log2_lambda=mch.get(gg, np.nan), net_direction=nd.get(gg, np.nan)))
G = pd.DataFrame([r for r in rows if r["kind"] == "gene"])
for col in ("mean_change_log2_lambda", "net_direction"):
    w = G.dropna(subset=[col]); r_, p_ = spearmanr(w.short_share_change, w[col]); rows.append(dict(kind="test", test=f"genes: change of short share vs {col} (Spearman)", n=len(w), statistic=r_, p=p_))
R = pd.DataFrame(rows); R.to_csv("KS2059ShortFootprintStats_105.csv", index=False)
pd.set_option("display.width", 220)
print(R[R.kind == "lengthshare"][["run", "condition", "short_20_22", "normal_28_31", "ratio"]].round(4).to_string(index=False))
fr = R[(R.kind == "frame") & R.length.isin([20, 21, 22, 29])]; print(fr.groupby(["library", "length"])[["frame0", "frame1", "frame2"]].mean().round(3).to_string())
pd.set_option("display.max_colwidth", 160); print(R[R.kind == "test"][["test", "n", "statistic", "p"]].to_string(index=False))
cc = R[R.kind == "codon"].sort_values("p"); print(cc.head(10)[["codon", "amino_acid", "difference", "p", "fdr", "fitted_change_log2_lambda"]].round(4).to_string(index=False))
print(R[R.kind == "codon_base"].sort_values("short_share", ascending=False).head(12)[["codon", "amino_acid", "short_share", "ma_stall"]].round(3).to_string(index=False))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.titlesize": 7})
d = pd.read_csv("KS2059ShortFootprintStats_105.csv", low_memory=False); raw = pd.read_csv("KS2059ShortFootprints_105.csv", low_memory=False); cm = 1 / 2.54
fig, ax = plt.subplots(1, 3, figsize=(17 * cm, 5.5 * cm)); col = {"Nox4": "C0", "control": "0.4"}
L = raw[raw.kind == "length"]
for run, v in L.groupby("run"):
    v = v.sort_values("length"); ax[0].plot(v.length, v.reads / v.reads.sum() * 100, "-", lw=0.7, color=col[v.condition.iloc[0]], label=v.condition.iloc[0])
h, l = ax[0].get_legend_handles_labels(); u = dict(zip(l, h)); ax[0].legend(u.values(), u.keys(), frameon=False, fontsize=6)
ax[0].set_xlabel("read length (nt)"); ax[0].set_ylabel("% of reads (after depletion)"); ax[0].set_xlim(17, 38)
f = d[(d.kind == "frame") & d.length.isin([20, 21, 22, 28, 29, 30])].groupby(["library", "length"])[["frame0", "frame1", "frame2"]].mean().reset_index()
x = np.arange(len(f)); ax[1].bar(x - 0.25, f.frame0, 0.25, label="frame 0"); ax[1].bar(x, f.frame1, 0.25, label="frame 1"); ax[1].bar(x + 0.25, f.frame2, 0.25, label="frame 2")
ax[1].set_xticks(x); ax[1].set_xticklabels([f"{int(a)}" for a in f.length]); ax[1].set_xlabel("read length (nt)"); ax[1].set_ylabel("share of P sites"); ax[1].legend(frameon=False, fontsize=5.5)
c = d[d.kind == "codon_short_only"]; t = d[d.kind == "test"].set_index("test")
ax[2].scatter(c.short_only_change, c.fitted_change_log2_lambda, s=6, lw=0, color="0.3")
k = "codons: change of the codon's share among short footprints only (Nox4 − control) vs fitted change of log2 λ (Spearman; independent of the normal footprints)"
ax[2].set_title(f"61 codons: Spearman {t.loc[k, 'statistic']:.2f}, p {t.loc[k, 'p']:.2g}", loc="left")
ax[2].axhline(0, color="0.8", lw=0.4); ax[2].axvline(0, color="0.8", lw=0.4)
ax[2].set_xlabel("codon share among short footprints," + chr(10) + "log2 Nox4 − control"); ax[2].set_ylabel("fitted change of log2 λ\nat the A-site codon")
for a, s in zip(ax, "abc"):
    a.text(-0.2, 1.03, s, transform=a.transAxes, fontsize=9, fontweight="bold")
plt.tight_layout(pad=0.3); fig.savefig("KS2059ShortFootprintStats_105a.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
'''
exec(compile(PA, "a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# KS2059ShortFootprintStats_105a\n", "Short (empty-A-site) footprints in KS2059: read lengths, 3-nt periodicity, and the Nox4-vs-control change of their share per A-site codon against the fitted change of the elongation rate. Plots from `KS2059ShortFootprintStats_105.csv` and `KS2059ShortFootprints_105.csv`."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("KS2059ShortFootprintStats_105a.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
