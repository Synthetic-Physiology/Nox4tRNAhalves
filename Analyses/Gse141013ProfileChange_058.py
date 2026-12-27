"""058 (profile part): which mRNAs change their footprint (RPF) profile after irradiation, and how does that overlap with the
mRNAs whose expression changes (Gse141013ExpressionChange_058.py)?

Why: the user asked how many mRNAs are expressed more or less over time, how many change their RPF profile over time, and how
the two populations overlap. This test uses the measured per-codon footprint counts directly, without any rate model.
Per cell line, T1 vs T0 and T24 vs T0; replicates 1 and 2 of each group (equal replicate number, as in 044); the four
libraries of a comparison thinned binomially (seed 58) to the shallowest of them on the selected mRNAs (P-site codons
16..n-2), so both groups have equal depth.
Statistic per gene: X = mean over codons 16..n-2 of (a_i - b_i)^2 / (V_a,i + V_b,i). a_i, b_i = footprint share of codon i in
group A and B (each replicate divided by its own footprint total on the gene, then the two replicates averaged; replicates
are not summed). V = variance of that share under a negative binomial with the group's size r (040) and mean E_j p_i, with
p_i = (a_i + b_i) / 2, averaged over the two replicates and halved for the mean of two. A gene with the same profile in both
groups has X near 1; a changed profile raises X.
Threshold from the replicates themselves: the same X for the mixed split {A1, B2} vs {A2, B1}, which contains no group effect
and, like the real comparison, one replicate 1 and one replicate 2 on each side; per fifth of the genes by footprint depth,
its 95th percentile is the threshold, so about 5 % of genes pass by chance. The other mixed split, {A1, B1} vs {A2, B2}, is
recorded but not used: it separates replicate 1 from replicate 2 and gave the largest X in every GSE141013 comparison, so
replicates 1 and 2 differ as batches (first version used both splits; its threshold was too high and only 0.2-1.9 % of genes passed). Changed profile = X above the threshold of its depth fifth.
In the variance, every library keeps its own group's r (first version used the mean r of the two groups for the mixed
split, which understates the scatter of the noisier library and made the mixed split look too different).
Overlap with expression change (058 DESeq2, layer rna, padj < 0.05 over the 5,795 mRNAs): 2 x 2 table, expected overlap if
unrelated (n_expr x n_profile / n), Fisher exact test.
Outputs: Gse141013ProfileChange_058.csv (kind gene: per gene x comparison X, threshold, flags; kind summary), .log.
"""
import numpy as np, pandas as pd
from scipy.stats import fisher_exact

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
OUT = f"{A}/Gse141013ProfileChange_058"
SKIP = 16
rng = np.random.default_rng(58)
log = open(f"{OUT}.log", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


sel = pd.read_csv(f"{A}/Gse141013GroupTables_039Selection.csv"); genes = sorted(sel[sel.selected].gene)
rnb = pd.read_csv(f"{A}/Gse141013ZeroModel_040.csv").query("kind == 'group'").set_index("group").r
de = pd.read_csv(f"{A}/Gse141013ExpressionChange_058.csv").query("layer == 'rna'")
p = pd.read_csv(f"{A}/Retired001To035/Gse141013GenomeProfiles_006.csv.gz",
                usecols=["gene", "principal_complete", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
p = p[p.principal_complete & p.gene.isin(genes) & p.replicate.isin([1, 2])]
p["group"] = p.cell_line + "_" + p.timepoint
prof = {(g, r, gene): np.asarray(v.split(","), float)[SKIP:-1] for g, r, gene, v in zip(p.group, p.replicate, p.gene, p.rawRPF_codon_profile)}


def stat(Ca, Cb, ra, rb):
    """Ca, Cb: lists of two count arrays (one per replicate) for group A and B; ra, rb: the NB size r of each replicate's own
    group (lists), so that a mixed split keeps every library's own scatter."""
    Ea = [c.sum() for c in Ca]; Eb = [c.sum() for c in Cb]
    if min(Ea + Eb) <= 0:
        return np.nan
    a = np.mean([c / e for c, e in zip(Ca, Ea)], axis=0); b = np.mean([c / e for c, e in zip(Cb, Eb)], axis=0)
    pp = (a + b) / 2
    va = np.mean([(e * pp + (e * pp) ** 2 / r_) / e ** 2 for e, r_ in zip(Ea, ra)], axis=0) / 2
    vb = np.mean([(e * pp + (e * pp) ** 2 / r_) / e ** 2 for e, r_ in zip(Eb, rb)], axis=0) / 2
    ok = (va + vb) > 0
    return float(np.mean((a[ok] - b[ok]) ** 2 / (va[ok] + vb[ok])))


rows, summ, genetab = [], [], []
for line in ("U251", "U343"):
    for tp in ("T1", "T24"):
        ga, gb = f"{line}_T0", f"{line}_{tp}"
        libs = [(ga, 1), (ga, 2), (gb, 1), (gb, 2)]
        have = [g for g in genes if all((l[0], l[1], g) in prof for l in libs)]
        tot = {l: sum(prof[(l[0], l[1], g)].sum() for g in have) for l in libs}; target = min(tot.values())
        th = {(l, g): rng.binomial(prof[(l[0], l[1], g)].astype(np.int64), target / tot[l]).astype(float) for l in libs for g in have}
        ra, rb = rnb[ga], rnb[gb]
        for g in have:
            A1, A2, B1, B2 = (th[(l, g)] for l in libs)
            rows.append(dict(kind="gene", comparison=f"{gb}vsT0", gene=g, footprints=A1.sum() + A2.sum() + B1.sum() + B2.sum(),
                             X=stat([A1, A2], [B1, B2], [ra, ra], [rb, rb]),
                             X_mix1=stat([A1, B2], [A2, B1], [ra, rb], [ra, rb]),
                             X_mix2=stat([A1, B1], [A2, B2], [ra, rb], [ra, rb])))
        x = pd.DataFrame([r for r in rows if r["comparison"] == f"{gb}vsT0"]).dropna(subset=["X", "X_mix1", "X_mix2"])
        x["depth5"] = pd.qcut(x.footprints, 5, labels=False, duplicates="drop")
        thr = x.groupby("depth5").apply(lambda y: np.percentile(y.X_mix1, 95))
        x["threshold"] = x.depth5.map(thr); x["profile_changed"] = x.X > x.threshold
        pv = np.empty(len(x))
        for d5, y in x.groupby("depth5"):                      # empirical p-value per gene against the null of its depth fifth
            nul = np.sort(y.X_mix1.to_numpy()); idx = np.searchsorted(nul, y.X.to_numpy(), side="left")
            pv[x.index.get_indexer(y.index)] = (1 + len(nul) - idx) / (1 + len(nul))
        x["p_profile"] = pv
        o_ = np.argsort(pv); q_ = np.minimum.accumulate((pv[o_] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
        qq = np.empty(len(pv)); qq[o_] = np.minimum(q_, 1); x["q_profile"] = qq
        genetab.append(x.drop(columns=["kind"]).assign(kind="gene"))
        d = de[de.contrast == f"{gb}vsT0"].set_index("gene")
        x = x.join(d[["log2FC", "padj"]], on="gene"); x = x[x.padj.notna()]
        x["expr_changed"] = x.padj < 0.05
        n = len(x); ne = int(x.expr_changed.sum()); npf = int(x.profile_changed.sum()); both = int((x.expr_changed & x.profile_changed).sum())
        odds, pf = fisher_exact(pd.crosstab(x.expr_changed, x.profile_changed).reindex(index=[False, True], columns=[False, True], fill_value=0).values)
        chance = float(np.mean(x.X_mix1 > x.threshold))
        nq = int((x.q_profile < 0.05).sum()) if "q_profile" in x else 0
        o = dict(kind="summary", q_below_005=nq, comparison=f"{gb}vsT0", genes=n, thinned_to=target, expr_up=int((x.expr_changed & (x.log2FC > 0)).sum()),
                 expr_down=int((x.expr_changed & (x.log2FC < 0)).sum()), profile_changed=npf, profile_by_chance=chance, both=both,
                 both_expected=ne * npf / n, fisher_p=pf, odds_ratio=odds, only_expr=ne - both, only_profile=npf - both, neither=n - ne - npf + both)
        summ.append(o)
        say(f"{gb} vs T0: {n} mRNAs (libraries thinned to {target:.0f} footprints); expression changed {ne} ({o['expr_up']} up, "
            f"{o['expr_down']} down); profile changed {npf} ({npf / n:.1%}; by chance {chance:.1%}); both {both} (expected if unrelated "
            f"{o['both_expected']:.0f}, Fisher p {pf:.2g}); only expression {o['only_expr']}, only profile {o['only_profile']}, neither {o['neither']}; profile changed at q < 0.05: {nq}")
pd.concat(genetab + [pd.DataFrame(summ)], ignore_index=True).to_csv(f"{OUT}.csv", index=False)   # per-gene rows with their own flags
log.close()
