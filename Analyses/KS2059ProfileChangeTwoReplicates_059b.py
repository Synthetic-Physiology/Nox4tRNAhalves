"""KS2059ProfileChangeTwoReplicates_059b: the two-replicate version of the 059 measured-RPF-profile test (HEK293, Nox4 against
control), kept so the selection of the 370 mRNAs of the HEK293 per-codon fits can be reproduced.

What it is: the code of KS2059ExpressionProfileChange_059.py as it stood on 2026-09-25 before the rerun on all three replicates
(replicates 1 and 2 of each condition, libraries thinned to equal depth with seed 59, NB size r per condition from its own two
replicates, per-gene X with the nulls X_wA, X_wB (replicates of the same condition) and X_mix1, X_mix2 (mixed splits)).
Where it came from: the copy that session saved as %TEMP%/059_two_reps.py on 2026-09-25 (just before the three-replicate edit,
chat archive line 9013); copied here unchanged except (i) this header, (ii) the log path (KS2059ProfileChangeTwoReplicates_059b.log)
and (iii) no csv is written (059's own csv now holds the three-replicate result and must not be overwritten).
It reproduces KS2059ChangedSets_059.csv: profile_within = X above the 95th percentile of the pooled X_wA, X_wB of the depth fifth
(254), profile_pairing = X above the 95th percentile of X_mix2 of the depth fifth (364), either = 370; checked in
Paper1Figure3_100SelectionData.py, which runs this file and uses its in-memory per-gene table (genetab) and expression table (de).
The original 059 docstring follows.
059: the 058 test for KS2059 (HEK293, Nox4 overexpression vs control): which mRNAs change expression, which change their
footprint (RPF) profile, and how the two overlap. Same statistic and null as 058; differences listed here, the 058 text follows.
mRNAs: the 2,118 KS2059 selected mRNAs (047 rule). Expression: DESeq2 of the KS2059 RNA pipeline (RiboSeq/KS2059RNASeq/results/
DE_TvsE_paired.csv, paired by collection date, T = Nox4, E = control; the first version used the unpaired DE_TvsE.csv,
against the OxiCode convention that matched designs are analysed paired), Benjamini-Hochberg re-applied over the 2,118 mRNAs. Profiles:
KS2059GenomeProfiles_047.csv.gz, replicates 1 and 2 of each condition (collected pairwise on the same dates), NB size r per
condition estimated from the condition's own two replicates (047's values contradicted the replicate comparison, see
KS2059LibraryPairing_059.csv). Null for KS2059: the comparison of the two replicates of the same condition (Nox4 1 vs 2, control 1 vs 2), with the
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
OUT = f"{A}/KS2059ProfileChangeTwoReplicates_059b"
SKIP = 16
rng = np.random.default_rng(59)
log = open(f"{OUT}.log", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + chr(10)); log.flush()


p = pd.read_csv(f"{A}/KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "n_codons", "timepoint", "replicate", "rawRPF_codon_profile"])
p = p[p.principal_complete & (p.n_codons >= 100)].copy()
p["fpc"] = [np.asarray(v.split(","), float)[SKIP:-1].sum() for v in p.rawRPF_codon_profile] / (p.n_codons - 1 - SKIP)
mn = p.pivot_table(index="gene", columns="timepoint", values="fpc", aggfunc="min"); genes = sorted(mn.index[(mn >= 1).any(axis=1)])
p = p[p.gene.isin(genes) & p.replicate.isin([1, 2])]; p["group"] = p.timepoint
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


rows, summ, genetab = [], [], []
for line in ("KS2059",):
    for tp in ("Nox4",):
        ga, gb = "control", "Nox4"
        libs = [(ga, 1), (ga, 2), (gb, 1), (gb, 2)]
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
                v = np.nanmean([stat([th[((grp, 1), g)]], [th[((grp, 2), g)]], [mid], [mid]) * 1.0 for g in have])
                lo, hi = (lo, mid) if v > 1 else (mid, hi)             # X > 1: variance too small -> smaller r
            return np.sqrt(lo * hi)
        ra, rb = r_of(ga), r_of(gb)
        say(f"NB size r from the replicates: {ga} {ra:.2f}, {gb} {rb:.2f} (047: {rnb[ga]:.2f}, {rnb[gb]:.2f})")
        for g in have:
            A1, A2, B1, B2 = (th[(l, g)] for l in libs)
            rows.append(dict(kind="gene", comparison="Nox4vscontrol", gene=g, footprints=A1.sum() + A2.sum() + B1.sum() + B2.sum(),
                             X=stat([A1, A2], [B1, B2], [ra, ra], [rb, rb]),
                             X_mix1=stat([A1, B2], [A2, B1], [ra, rb], [ra, rb]),
                             X_mix2=stat([A1, B1], [A2, B2], [ra, rb], [ra, rb]),
                             X_wA=stat([A1], [A2], [ra], [ra]), X_wB=stat([B1], [B2], [rb], [rb])))
        x = pd.DataFrame([r for r in rows if r["comparison"] == "Nox4vscontrol"]).dropna(subset=["X", "X_wA", "X_wB"])
        x["depth5"] = pd.qcut(x.footprints, 5, labels=False, duplicates="drop")
        thr = x.groupby("depth5").apply(lambda y: np.percentile(np.r_[y.X_wA, y.X_wB], 95))   # null: replicates of the same condition
        x["threshold"] = x.depth5.map(thr); x["profile_changed"] = x.X > x.threshold
        pv = np.empty(len(x))
        for d5, y in x.groupby("depth5"):                      # empirical p-value per gene against the null of its depth fifth
            nul = np.sort(np.r_[y.X_wA, y.X_wB]); idx = np.searchsorted(nul, y.X.to_numpy(), side="left")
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
        chance = float(np.mean(np.r_[x.X_wA > x.threshold, x.X_wB > x.threshold]))
        nq = int((x.q_profile < 0.05).sum()) if "q_profile" in x else 0
        o = dict(kind="summary", q_below_005=nq, comparison="Nox4vscontrol", genes=n, thinned_to=target, expr_up=int((x.expr_changed & (x.log2FC > 0)).sum()),
                 expr_down=int((x.expr_changed & (x.log2FC < 0)).sum()), profile_changed=npf, profile_by_chance=chance, both=both,
                 both_expected=ne * npf / n, fisher_p=pf, odds_ratio=odds, only_expr=ne - both, only_profile=npf - both, neither=n - ne - npf + both)
        summ.append(o)
        say(f"Nox4 vs control: {n} mRNAs (libraries thinned to {target:.0f} footprints); expression changed {ne} ({o['expr_up']} up, "
            f"{o['expr_down']} down); profile changed {npf} ({npf / n:.1%}; by chance {chance:.1%}); both {both} (expected if unrelated "
            f"{o['both_expected']:.0f}, Fisher p {pf:.2g}); only expression {o['only_expr']}, only profile {o['only_profile']}, neither {o['neither']}; profile changed at q < 0.05: {nq}")
