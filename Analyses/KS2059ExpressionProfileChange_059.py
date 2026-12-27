"""059: the 058 test for KS2059 (HEK293, Nox4 overexpression vs control): which mRNAs change expression, which change their
footprint (RPF) profile, and how the two overlap. Same statistic and null as 058; differences listed here, the 058 text follows.
mRNAs: the 2,118 KS2059 selected mRNAs (047 rule). Expression: DESeq2 of the KS2059 RNA pipeline (RiboSeq/KS2059RNASeq/results/
DE_TvsE_paired.csv, paired by collection date, T = Nox4, E = control; the first version used the unpaired DE_TvsE.csv,
against the OxiCode convention that matched designs are analysed paired), Benjamini-Hochberg re-applied over the 2,118 mRNAs. Profiles:
KS2059GenomeProfiles_047.csv.gz, all three replicates of each condition (a first version used only replicates 1 and 2,
copied from the GSE141013 design; the user noted KS2059 has n = 3), NB size r per
condition estimated from the condition's own two replicates (047's values contradicted the replicate comparison, see
KS2059LibraryPairing_059.csv). Null for KS2059: the comparisons of the replicates of the same condition (three pairs per condition), with the
variance scaled by the replicate-estimated r, because the batch pairing of the Ribo libraries is unknown and the mixed split
was not calibrated (median X 1.14 vs real 1.05). Gene-level: empirical p-value against that null of the same depth fifth, then
Benjamini-Hochberg (q). Comparison: Nox4 vs control.

058 (profile part): which mRNAs change their footprint (RPF) profile after irradiation, and how does that overlap with the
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
OUT = f"{A}/KS2059ExpressionProfileChange_059"
SKIP = 16
rng = np.random.default_rng(59)
log = open(f"{OUT}.log", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + chr(10)); log.flush()


p = pd.read_csv(f"{A}/KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "n_codons", "timepoint", "replicate", "rawRPF_codon_profile"])
p = p[p.principal_complete & (p.n_codons >= 100)].copy()
p["fpc"] = [np.asarray(v.split(","), float)[SKIP:-1].sum() for v in p.rawRPF_codon_profile] / (p.n_codons - 1 - SKIP)
mn = p.pivot_table(index="gene", columns="timepoint", values="fpc", aggfunc="min"); genes = sorted(mn.index[(mn >= 1).any(axis=1)])
p = p[p.gene.isin(genes) & p.replicate.isin([1, 2, 3])]; p["group"] = p.timepoint   # all three replicates (user, 2026-09-25)
rnb = pd.read_csv(f"{A}/KS2059Reproducibility_047.csv", low_memory=False).query("kind == 'score'").groupby("group").r.first()
rnb.index = rnb.index.str.replace("KS2059_", "")
dz = pd.read_csv("Ribomodel/RiboSeq/KS2059RNASeq/results/DE_TvsE_paired.csv")   # paired by collection date (OxiCode convention; unpaired DE_TvsE.csv gave 5 genes, paired 466)
dz = dz[dz.SYMBOL.isin(genes) & dz.pvalue.notna()].drop_duplicates("SYMBOL")
def bh(pv):
    pv = np.asarray(pv, float); n = len(pv); o = np.argsort(pv)
    q = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]; out = np.empty(n); out[o] = np.minimum(q, 1); return out
dz["padj_sel"] = bh(dz.pvalue.values)
de = pd.DataFrame(dict(gene=dz.SYMBOL, contrast="Nox4vscontrol", log2FC=dz.log2FoldChange, padj=dz.padj_sel))
say(f"{len(genes)} selected mRNAs; {len(de)} with a DESeq2 p-value; NB r {rnb.to_dict()}")
prof = {(g, r, gene): np.asarray(v.split(","), float)[SKIP:-1] for g, r, gene, v in zip(p.group, p.replicate, p.gene, p.rawRPF_codon_profile)}


def stat(Ca, Cb, ra, rb):
    """Ca, Cb: lists of two count arrays (one per replicate) for group A and B; ra, rb: the NB size r of each replicate's own
    group (lists), so that a mixed split keeps every library's own scatter."""
    Ea = [c.sum() for c in Ca]; Eb = [c.sum() for c in Cb]; na, nb = len(Ca), len(Cb)
    if min(Ea + Eb) <= 0:
        return np.nan
    a = np.mean([c / e for c, e in zip(Ca, Ea)], axis=0); b = np.mean([c / e for c, e in zip(Cb, Eb)], axis=0)
    pp = (a + b) / 2
    va = np.mean([(e * pp + (e * pp) ** 2 / r_) / e ** 2 for e, r_ in zip(Ea, ra)], axis=0) / na
    vb = np.mean([(e * pp + (e * pp) ** 2 / r_) / e ** 2 for e, r_ in zip(Eb, rb)], axis=0) / nb
    ok = (va + vb) > 0
    return float(np.mean((a[ok] - b[ok]) ** 2 / (va[ok] + vb[ok])))


NULLS = [f"X_w{c}{i}{j}" for c in "AB" for i, j in ((1, 2), (1, 3), (2, 3))]
rows, summ, genetab = [], [], []
for line in ("KS2059",):
    for tp in ("Nox4",):
        ga, gb = "control", "Nox4"
        libs = [(ga, 1), (ga, 2), (ga, 3), (gb, 1), (gb, 2), (gb, 3)]
        have = [g for g in genes if all((l[0], l[1], g) in prof for l in libs)]
        tot = {l: sum(prof[(l[0], l[1], g)].sum() for g in have) for l in libs}; target = min(tot.values())
        th = {(l, g): rng.binomial(prof[(l[0], l[1], g)].astype(np.int64), target / tot[l]).astype(float) for l in libs for g in have}
        # negative-binomial size r per condition, estimated from the condition's own two (thinned) replicates so that the
        # variance model matches their observed differences (mean X of replicate 1 vs replicate 2 = 1); the 047 values (control
        # 2.51, Nox4 1.26) contradicted the replicate comparison (KS2059LibraryPairing_059.csv: control replicates differ most)
        def r_of(grp):
            lo, hi = 0.05, 50.0
            for _ in range(40):
                mid = np.sqrt(lo * hi)
                v = np.nanmean([stat([th[((grp, i), g)]], [th[((grp, j), g)]], [mid], [mid]) * 1.0 for g in have for i, j in ((1, 2), (1, 3), (2, 3))])
                lo, hi = (lo, mid) if v > 1 else (mid, hi)             # X > 1: variance too small -> smaller r
            return np.sqrt(lo * hi)
        ra, rb = r_of(ga), r_of(gb)
        say(f"NB size r from the replicates: {ga} {ra:.2f}, {gb} {rb:.2f} (047: {rnb[ga]:.2f}, {rnb[gb]:.2f})")
        for g in have:
            A1, A2, A3, B1, B2, B3 = (th[(l, g)] for l in libs)
            rows.append(dict(kind="gene", comparison="Nox4vscontrol", gene=g, footprints=A1.sum() + A2.sum() + B1.sum() + B2.sum(),
                             X=stat([A1, A2, A3], [B1, B2, B3], [ra] * 3, [rb] * 3),
                             **{f"X_w{c}{i}{j}": stat([Z[i - 1]], [Z[j - 1]], [rr_], [rr_]) for c, Z, rr_ in (("A", (A1, A2, A3), ra), ("B", (B1, B2, B3), rb))
                                for i, j in ((1, 2), (1, 3), (2, 3))}))
        x = pd.DataFrame([r for r in rows if r["comparison"] == "Nox4vscontrol"]).dropna(subset=["X"] + NULLS)
        x["depth5"] = pd.qcut(x.footprints, 5, labels=False, duplicates="drop")
        thr = x.groupby("depth5")[NULLS].apply(lambda y: np.percentile(y.to_numpy().ravel(), 95))   # null: replicates of the same condition
        x["threshold"] = x.depth5.map(thr); x["profile_changed"] = x.X > x.threshold
        pv = np.empty(len(x))
        for d5, y in x.groupby("depth5"):                      # empirical p-value per gene against the null of its depth fifth
            nul = np.sort(y[NULLS].to_numpy().ravel()); idx = np.searchsorted(nul, y.X.to_numpy(), side="left")
            pv[x.index.get_indexer(y.index)] = (1 + len(nul) - idx) / (1 + len(nul))
        x["p_profile"] = pv
        o_ = np.argsort(pv); q_ = np.minimum.accumulate((pv[o_] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
        qq = np.empty(len(pv)); qq[o_] = np.minimum(q_, 1); x["q_profile"] = qq
        genetab.append(x.drop(columns=["kind"]).assign(kind="gene"))
        d = de[de.contrast == "Nox4vscontrol"].set_index("gene")
        x = x.join(d[["log2FC", "padj"]], on="gene"); x = x[x.padj.notna()]
        x["expr_changed"] = x.padj < 0.05
        n = len(x); ne = int(x.expr_changed.sum()); npf = int(x.profile_changed.sum()); both = int((x.expr_changed & x.profile_changed).sum())
        odds, pf = fisher_exact(pd.crosstab(x.expr_changed, x.profile_changed).reindex(index=[False, True], columns=[False, True], fill_value=0).values)
        chance = float(np.mean(x[NULLS].to_numpy() > x.threshold.to_numpy()[:, None]))
        nq = int((x.q_profile < 0.05).sum()) if "q_profile" in x else 0
        o = dict(kind="summary", q_below_005=nq, comparison="Nox4vscontrol", genes=n, thinned_to=target, expr_up=int((x.expr_changed & (x.log2FC > 0)).sum()),
                 expr_down=int((x.expr_changed & (x.log2FC < 0)).sum()), profile_changed=npf, profile_by_chance=chance, both=both,
                 both_expected=ne * npf / n, fisher_p=pf, odds_ratio=odds, only_expr=ne - both, only_profile=npf - both, neither=n - ne - npf + both)
        summ.append(o)
        say(f"Nox4 vs control: {n} mRNAs (libraries thinned to {target:.0f} footprints); expression changed {ne} ({o['expr_up']} up, "
            f"{o['expr_down']} down); profile changed {npf} ({npf / n:.1%}; by chance {chance:.1%}); both {both} (expected if unrelated "
            f"{o['both_expected']:.0f}, Fisher p {pf:.2g}); only expression {o['only_expr']}, only profile {o['only_profile']}, neither {o['neither']}; profile changed at q < 0.05: {nq}")
pd.concat(genetab + [pd.DataFrame(summ)], ignore_index=True).to_csv(f"{OUT}.csv", index=False)   # per-gene rows with their own flags
log.close()
