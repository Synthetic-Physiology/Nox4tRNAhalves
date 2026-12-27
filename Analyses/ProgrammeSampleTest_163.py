"""163 — Do the expression programmes of Figure 5E hold with the sample as the unit?

Question (user 2026-10-12): the programme shifts of 123 (set genes against all other genes, Mann-Whitney on DESeq2/limma fold changes)
treat genes as independent, although all genes share the same samples. Here every sample gets one score per programme, and the groups are
compared with the sample as the unit (as 162 for the decoding features).
Score per sample and set: per gene the log2 expression centred on its mean over the samples of the data set (z), then mean z of the set
genes minus mean z of all genes of that sample (competitive, per sample).
Data: U251 RNA (GSE141013RnaCounts.tsv; T0 replicates 1-2, T24 replicates 1-3; log2 CPM + 1, genes with mean count >= 10);
HEK293 RNA (counts_gene.tsv; control R241111469-471, Nox4 R241111466-468; date pairs 466/469, 467/470, 468/471 as in the paired DESeq2);
HEK293 protein (DIA-NN report.parquet, PG.MaxLFQ, q <= 0.01; runs s01-s03 control, s04-s06 Nox4; protein groups quantified in all six runs).
Sets: the 17 programmes of Figure 5E (16 MSigDB hallmarks and IBRAHIM_NRF2_UP).
Tests per set: difference of the group means of the scores, Welch t-test, exact permutation p over all group assignments, separation of the
groups without overlap; HEK293 RNA also paired by date (mean of the three paired differences, paired t-test, all three pairs in one direction).
Outputs: ProgrammeSampleTest_163.csv (kind sample, test), .log, .png, .ipynb.
"""
import itertools, json, os
import numpy as np, pandas as pd
from scipy.stats import ttest_ind, ttest_rel
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); RS = "Ribomodel/RiboSeq"
log = open("ProgrammeSampleTest_163.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


gmt = {}
for f in ("GeneSets/MsigdbHshall.gmt", "GeneSets/MsigdbHsc2cgp.gmt"):
    for line in open(f, encoding="utf-8"):
        p = line.rstrip("\n").split("\t"); gmt[p[0]] = set(p[2:])
PANEL = ["HALLMARK_G2M_CHECKPOINT", "HALLMARK_E2F_TARGETS", "HALLMARK_MTORC1_SIGNALING", "HALLMARK_DNA_REPAIR", "HALLMARK_P53_PATHWAY", "HALLMARK_UV_RESPONSE_UP",
         "HALLMARK_APOPTOSIS", "HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
         "HALLMARK_INFLAMMATORY_RESPONSE", "HALLMARK_HYPOXIA", "HALLMARK_GLYCOLYSIS", "HALLMARK_OXIDATIVE_PHOSPHORYLATION",
         "HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY", "IBRAHIM_NRF2_UP", "HALLMARK_UNFOLDED_PROTEIN_RESPONSE"]


def logcpm(counts):
    keep = counts.mean(1) >= 10; c = counts[keep]
    return np.log2(c / c.sum(0) * 1e6 + 1)


# U251 RNA
u = pd.read_csv(f"{RS}/GSE141013/results/GSE141013RnaCounts.tsv", sep="\t", index_col=0)
sm = pd.read_csv(f"{RS}/GSE141013/results/sample_map.tsv", sep="\t"); sm = sm[(sm.cell_line == "U251") & sm.timepoint.isin(["T0", "T24"])]
sym = pd.read_csv("Gse141013ExpressionChange_058.csv", low_memory=False, usecols=["gene", "ENSG"]).dropna().drop_duplicates("ENSG").set_index("ENSG").gene
U = logcpm(u[sm.run_accession.tolist()]); U.index = U.index.map(lambda e: sym.get(e)); U = U[U.index.notna()]; U = U.groupby(level=0).mean()
U.index = U.index.str.upper(); U.columns = [f"{t} {r}" for t, r in zip(sm.timepoint, sm.replicate)]
# HEK293 RNA
h = pd.read_csv(f"{RS}/KS2059RNASeq/results/counts_gene.tsv", sep="\t").dropna(subset=["SYMBOL"])
h = h.groupby(h.SYMBOL.str.upper())[[f"R2411114{k}" for k in range(66, 72)]].sum()
H = logcpm(h); H.columns = ["Nox4 1", "Nox4 2", "Nox4 3", "control 1", "control 2", "control 3"]
# HEK293 protein
t = pd.read_parquet("R/KS2064/report.parquet", columns=["Run", "Genes", "Protein.Group", "PG.MaxLFQ", "Q.Value", "PG.Q.Value"])
t = t[(t["Q.Value"] <= 0.01) & (t["PG.Q.Value"] <= 0.01)]; t["s"] = t.Run.str.extract(r"_s0(\d)_")[0]
m = np.log2(t.drop_duplicates(["s", "Protein.Group"]).pivot(index="Protein.Group", columns="s", values="PG.MaxLFQ"))
g_of = t.drop_duplicates("Protein.Group").set_index("Protein.Group").Genes.astype(str).str.split(";").str[0].str.upper()
m = m.dropna(); m.index = m.index.map(g_of); m = m.groupby(level=0).mean()
Pm = m[["1", "2", "3", "4", "5", "6"]]; Pm.columns = ["control 1", "control 2", "control 3", "Nox4 1", "Nox4 2", "Nox4 3"]

DATA = [("U251 RNA, irradiation", U, ["T0 1", "T0 2"], ["T24 1", "T24 2", "T24 3"], None),
        ("HEK293 RNA, Nox4", H, ["control 1", "control 2", "control 3"], ["Nox4 1", "Nox4 2", "Nox4 3"], [("Nox4 1", "control 1"), ("Nox4 2", "control 2"), ("Nox4 3", "control 3")]),
        ("HEK293 protein, Nox4", Pm, ["control 1", "control 2", "control 3"], ["Nox4 1", "Nox4 2", "Nox4 3"], None)]
rows = []
for name, X, ctrl, pert, pairs in DATA:
    Z = X.sub(X.mean(1), axis=0); allm = Z.mean(0)
    say(f"== {name}: {X.shape[0]:,} genes, samples {list(X.columns)}")
    for st in PANEL:
        g = [x for x in gmt[st] if x in Z.index]
        if len(g) < 10:
            continue
        sc = Z.loc[g].mean(0) - allm
        for smp, v in sc.items():
            rows.append(dict(kind="sample", data=name, set=st, sample=smp, group="perturbed" if smp in pert else "control", score=v, n_genes=len(g)))
        a, b = sc[ctrl].values, sc[pert].values; diff = b.mean() - a.mean(); tt = ttest_ind(b, a, equal_var=False)
        allv = np.concatenate([a, b]); perm = []
        for idx in itertools.combinations(range(len(allv)), len(b)):
            mk = np.zeros(len(allv), bool); mk[list(idx)] = True; perm.append(allv[mk].mean() - allv[~mk].mean())
        p_perm = (np.abs(perm) >= abs(diff) - 1e-12).mean(); sep = b.min() > a.max() or b.max() < a.min()
        r = dict(kind="test", data=name, set=st, n_genes=len(g), difference=diff, welch_p=tt.pvalue, perm_p=p_perm, separated=sep)
        if pairs:
            d = np.array([sc[x] - sc[y] for x, y in pairs]); r.update(paired_difference=d.mean(), paired_p=ttest_rel([sc[x] for x, _ in pairs], [sc[y] for _, y in pairs]).pvalue,
                                                                      pairs_same_sign=bool((d > 0).all() or (d < 0).all()), pair_values=" ".join(f"{x:+.3f}" for x in d))
        rows.append(r)
    T = pd.DataFrame([x for x in rows if x["kind"] == "test" and x["data"] == name])
    T["set"] = T.set.str.replace("HALLMARK_", "").str.lower()
    cols = ["set", "n_genes", "difference", "welch_p", "perm_p", "separated"] + (["paired_difference", "paired_p", "pairs_same_sign"] if pairs else [])
    pd.set_option("display.width", 220); say(T[cols].round(4).to_string(index=False))
R = pd.DataFrame(rows); R.to_csv("ProgrammeSampleTest_163.csv", index=False)
old = pd.read_csv("AdaptationDamageSignature_123.csv")
say("== comparison with 123 (gene-based shift, FDR):")
for name, oname in (("U251 RNA, irradiation", "irradiation, U251 RNA"), ("HEK293 RNA, Nox4", "Nox4, HEK293 RNA"), ("HEK293 protein, Nox4", "Nox4, HEK293 protein")):
    T = R[(R.kind == "test") & (R.data == name)].set_index("set"); O = old[old.data == oname].set_index("set")
    for st in PANEL:
        if st in T.index and st in O.index:
            o, n = O.loc[st], T.loc[st]
            say(f"  {name:24s} {st.replace('HALLMARK_', '').lower():32s} 123: shift {o['shift']:+.3f} FDR {o.fdr:.3g} | 163: diff {n.difference:+.3f} perm p {n.perm_p:.2f} sep {n.separated}"
                + (f" paired {n.paired_difference:+.3f} p {n.paired_p:.3f} same sign {n.pairs_same_sign}" if name.startswith("HEK293 RNA") else ""))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False})
d = pd.read_csv("ProgrammeSampleTest_163.csv", low_memory=False); cm = 1 / 2.54
DATA = [("U251 RNA, irradiation", "#b2182b"), ("HEK293 RNA, Nox4", "#2166ac"), ("HEK293 protein, Nox4", "#e08214")]
sets = list(dict.fromkeys(d[d.kind == "sample"].set))
U = d[(d.kind == "sample") & (d.data == "U251 RNA, irradiation")]  # one shared order: strength of the programme change after irradiation, strongest at the top
eff = U[U.group == "perturbed"].groupby("set").score.mean() - U[U.group == "control"].groupby("set").score.mean()
sets = sorted(sets, key=lambda s_: -abs(eff.get(s_, 0)))
fig, ax = plt.subplots(1, 3, figsize=(17.4 * cm, 9.5 * cm), layout="constrained", sharey=True)
for a, (name, col) in zip(ax, DATA):
    S = d[(d.kind == "sample") & (d.data == name)]; T = d[(d.kind == "test") & (d.data == name)].set_index("set")
    for k, st in enumerate(sets):
        w = S[S.set == st]; mu = w[w.group == "control"].score.mean()
        c0 = w[w.group == "control"].score - mu; c1 = w[w.group == "perturbed"].score - mu
        a.plot(c0, np.full(len(c0), k) - 0.13, "o", ms=3, mfc="white", mec="0.35", mew=0.6); a.plot(c1, np.full(len(c1), k) + 0.13, "s", ms=3, color=col)
        if st in T.index:
            r = T.loc[st]; a.text(1.01, k, f"{r.perm_p:.2f}" + (" sep." if r.separated else ""), transform=a.get_yaxis_transform(), va="center")
    a.axvline(0, color="0.6", lw=0.5, ls="--"); a.set_title(name, fontsize=7, loc="left")
    a.set_xlabel("programme score per sample" + chr(10) + "minus control mean (log2)")
ax[0].set_yticks(range(len(sets))); ax[0].set_yticklabels([s.replace("HALLMARK_", "").replace("IBRAHIM_NRF2_UP", "NRF2 targets").replace("_", " ").lower() for s in sets]); ax[0].invert_yaxis()
fig.canvas.draw()
assert not [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
fig.savefig("../ProgrammeSampleTest_163.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(PA, "163", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# ProgrammeSampleTest_163" + chr(10), "Expression programme scores per sample, open control, filled perturbed; right: permutation p. Plots from `ProgrammeSampleTest_163.csv`."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + chr(10) for l in PA.strip(chr(10)).split(chr(10))])])
json.dump(nb, open("ProgrammeSampleTest_163.ipynb", "w", encoding="utf-8", newline=chr(10)), indent=1)
say("figure and notebook written")
