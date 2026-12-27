"""164 — Do the collision signs of Figure 5F, G hold with the sample (library) as the unit?

Question (user 2026-10-12). (1) Collision sensors and the ribosome-associated quality control genes EDF1, GCN1, MAP3K20 (ZAK), RACK1, ZNF598,
ASCC3, NEMF, LTN1, PELO, HBS1L: log2 expression per sample (U251 RNA T0 1-2 vs T24 1-3; HEK293 RNA control vs Nox4, also paired by date
466/469, 467/470, 468/471; HEK293 protein MaxLFQ, runs 1-3 control, 4-6 Nox4), each gene and the mean of the four sensors (EDF1, GCN1,
MAP3K20, RACK1). (2) Footprints one footprint upstream of strong peaks, per library: reproduced peaks of height >= 10 as in 147, mean height at
codons -11..-8 minus -30..-12 relative to the profile mean, averaged over the peaks of that library, random sets (128).
Tests: group means, Welch t-test, exact permutation p, separation without overlap; paired by date for HEK293 RNA.
Outputs: CollisionSignsPerSample_164.csv, .log.
"""
import itertools, os
import numpy as np, pandas as pd
from scipy.stats import ttest_ind, ttest_rel
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); RS = "Ribomodel/RiboSeq"
log = open("CollisionSignsPerSample_164.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


def test(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); diff = b.mean() - a.mean(); allv = np.concatenate([a, b]); perm = []
    for idx in itertools.combinations(range(len(allv)), len(b)):
        mk = np.zeros(len(allv), bool); mk[list(idx)] = True; perm.append(allv[mk].mean() - allv[~mk].mean())
    return diff, ttest_ind(b, a, equal_var=False).pvalue, (np.abs(perm) >= abs(diff) - 1e-12).mean(), bool(b.min() > a.max() or b.max() < a.min())


GENES = ["EDF1", "GCN1", "MAP3K20", "RACK1", "ZNF598", "ASCC3", "NEMF", "LTN1", "PELO", "HBS1L"]; SENS = ["EDF1", "GCN1", "MAP3K20", "RACK1"]
rows = []
# expression matrices (as 163)
u = pd.read_csv(f"{RS}/GSE141013/results/GSE141013RnaCounts.tsv", sep="\t", index_col=0)
sm = pd.read_csv(f"{RS}/GSE141013/results/sample_map.tsv", sep="\t"); sm = sm[(sm.cell_line == "U251") & sm.timepoint.isin(["T0", "T24"])]
sym = pd.read_csv("Gse141013ExpressionChange_058.csv", low_memory=False, usecols=["gene", "ENSG"]).dropna().drop_duplicates("ENSG").set_index("ENSG").gene
uc = u[sm.run_accession.tolist()]; U = np.log2(uc / uc.sum(0) * 1e6 + 1); U.index = U.index.map(lambda e: sym.get(e)); U = U[U.index.notna()].groupby(level=0).mean()
U.columns = [f"{t} {r}" for t, r in zip(sm.timepoint, sm.replicate)]
h = pd.read_csv(f"{RS}/KS2059RNASeq/results/counts_gene.tsv", sep="\t").dropna(subset=["SYMBOL"])
h = h.groupby(h.SYMBOL)[[f"R2411114{k}" for k in range(66, 72)]].sum(); H = np.log2(h / h.sum(0) * 1e6 + 1)
H.columns = ["Nox4 1", "Nox4 2", "Nox4 3", "control 1", "control 2", "control 3"]
t = pd.read_parquet("R/KS2064/report.parquet", columns=["Run", "Genes", "Protein.Group", "PG.MaxLFQ", "Q.Value", "PG.Q.Value"])
t = t[(t["Q.Value"] <= 0.01) & (t["PG.Q.Value"] <= 0.01)]; t["s"] = t.Run.str.extract(r"_s0(\d)_")[0]
m = np.log2(t.drop_duplicates(["s", "Protein.Group"]).pivot(index="Protein.Group", columns="s", values="PG.MaxLFQ"))
g_of = t.drop_duplicates("Protein.Group").set_index("Protein.Group").Genes.astype(str).str.split(";").str[0]
m.index = m.index.map(g_of); Pm = m.groupby(level=0).mean()[["1", "2", "3", "4", "5", "6"]]
Pm.columns = ["control 1", "control 2", "control 3", "Nox4 1", "Nox4 2", "Nox4 3"]
DATA = [("U251 RNA", U, ["T0 1", "T0 2"], ["T24 1", "T24 2", "T24 3"], None),
        ("HEK293 RNA", H, ["control 1", "control 2", "control 3"], ["Nox4 1", "Nox4 2", "Nox4 3"], [("Nox4 1", "control 1"), ("Nox4 2", "control 2"), ("Nox4 3", "control 3")]),
        ("HEK293 protein", Pm, ["control 1", "control 2", "control 3"], ["Nox4 1", "Nox4 2", "Nox4 3"], None)]
for name, X, ctrl, pert, pairs in DATA:
    say(f"== {name}")
    vals = {}
    for g in GENES:
        if g in X.index and X.loc[g, ctrl + pert].notna().all():
            vals[g] = X.loc[g]
    sens = [g for g in SENS if g in vals]
    if sens:
        vals["mean of sensors (" + ", ".join(sens) + ")"] = pd.concat([vals[g] - vals[g][ctrl].mean() for g in sens], axis=1).mean(1)
    for g, v in vals.items():
        diff, wp, pp, sep = test(v[ctrl], v[pert]); r = dict(kind="gene", data=name, gene=g, difference=diff, welch_p=wp, perm_p=pp, separated=sep,
                                                             control=" ".join(f"{x:.3f}" for x in v[ctrl]), perturbed=" ".join(f"{x:.3f}" for x in v[pert]))
        txt = f"  {g:45s} diff {diff:+.3f}  Welch p {wp:.3f}  perm p {pp:.2f}  separated {sep}"
        if pairs:
            d = np.array([v[x] - v[y] for x, y in pairs]); pr = ttest_rel([v[x] for x, _ in pairs], [v[y] for _, y in pairs]).pvalue
            r.update(paired_difference=d.mean(), paired_p=pr, pairs_same_sign=bool((d > 0).all() or (d < 0).all()))
            txt += f" | paired {d.mean():+.3f} p {pr:.3f} same sign {bool((d > 0).all() or (d < 0).all())} ({' '.join(f'{x:+.2f}' for x in d)})"
        rows.append(r); say(txt)
    for g in GENES:
        if g not in vals:
            say(f"  {g}: not quantified in all samples")

# footprints upstream of strong peaks, per library (147 rules)
MINC, MINH, REPH, REPC, SKIP, W = 10, 5.0, 2.5, 3, 16, 60
pu = pd.read_csv("Retired001To035/Gse141013GenomeProfiles_006.csv.gz", usecols=["gene", "principal_complete", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
pu = pu[pu.principal_complete & (pu.cell_line == "U251") & pu.timepoint.isin(["T0", "T24"])]
PROF = {"U251": {(g, t_, int(r)): np.asarray(v.split(","), float)[:-1] for g, t_, r, v in zip(pu.gene, pu.timepoint, pu.replicate, pu.rawRPF_codon_profile)}}
ph = pd.read_csv("KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "timepoint", "replicate", "rawRPF_codon_profile"])
ph = ph[ph.principal_complete & ph.timepoint.isin(["control", "Nox4"])]
PROF["HEK293"] = {(g, t_, int(r)): np.asarray(v.split(","), float)[:-1] for g, t_, r, v in zip(ph.gene, ph.timepoint, ph.replicate, ph.rawRPF_codon_profile)}
GSET = {"U251": set(open("RandomSetBothCellLines_128U251.txt").read().split()), "HEK293": set(open("RandomSetBothCellLines_128Hek293.txt").read().split())}
COND = {"U251": ("T0", "T24"), "HEK293": ("control", "Nox4")}
for cell in ("U251", "HEK293"):
    prof = {k: v for k, v in PROF[cell].items() if k[0] in GSET[cell]}; per = {}
    for (g, t_, r), x in prof.items():
        L = len(x); mean = x[SKIP:L - 1].mean()
        if mean <= 0:
            continue
        h_ = x / mean; same = [(g, t_, r2) for r2 in (1, 2, 3) if r2 != r and (g, t_, r2) in prof]
        for i in np.where((x >= MINC) & (h_ >= MINH))[0]:
            if i - W < SKIP or i + W >= L - 1 or h_[i] < 10:
                continue
            ok = True
            for k in same:
                y = prof[k]; m_ = y[SKIP:L - 1].mean()
                if m_ <= 0:
                    ok = False; break
                j = max(range(max(i - 1, 0), min(i + 2, L)), key=lambda q: y[q])
                if not (y[j] / m_ >= REPH and y[j] >= REPC):
                    ok = False; break
            if not (same and ok):
                continue
            seg = x[i - W:i + W + 1].copy(); seg[W] = np.nan; o = np.arange(len(seg)); seg[(seg >= MINC) & (o != W)] = np.nan; seg = seg / mean
            per.setdefault((t_, r), []).append(np.nanmean(seg[W - 11:W - 7]) - np.nanmean(seg[W - 30:W - 11]))
    c0, c1 = COND[cell]
    a = [np.nanmean(v) for (t_, r), v in sorted(per.items()) if t_ == c0]; b = [np.nanmean(v) for (t_, r), v in sorted(per.items()) if t_ == c1]
    for (t_, r), v in sorted(per.items()):
        rows.append(dict(kind="queue_library", data=cell, library=f"{t_} {r}", peaks=len(v), value=np.nanmean(v), se=np.nanstd(v, ddof=1) / np.sqrt(np.sum(np.isfinite(v)))))
        say(f"  {cell} {t_} {r}: {len(v)} peaks, upstream excess {np.nanmean(v):+.4f} ± {np.nanstd(v, ddof=1) / np.sqrt(np.sum(np.isfinite(v))):.4f}")
    diff, wp, pp, sep = test(a, b)
    rows.append(dict(kind="queue_test", data=cell, difference=diff, welch_p=wp, perm_p=pp, separated=sep, control=" ".join(f"{x:+.4f}" for x in a), perturbed=" ".join(f"{x:+.4f}" for x in b)))
    say(f"== {cell} upstream excess, perturbed − control libraries: {diff:+.4f} (Welch p {wp:.3f}, perm p {pp:.2f}, separated {sep}); all libraries > 0: {all(np.array(a + b) > 0)}")
pd.DataFrame(rows).to_csv("CollisionSignsPerSample_164.csv", index=False)
