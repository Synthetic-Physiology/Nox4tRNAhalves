"""186 — tRNA fragments and the genes that control them, computed the same way for the three treatments, for figures that show them side by side.

User 2026-12-13: every result for which HEK293, HeLa and U251 data exist is shown for all three. The read tables of 166 (HEK293, Nox4
overexpression, 3 + 3 libraries), 181 (HeLa, 60 uM H2O2, 0/1/4/8 h, 3 replicates) and 167 (U251, before and 24 h after 5 Gy, 2 + 3
libraries) are re-read here with one set of definitions (those of 166/181):
  tRNA read = read aligned end-to-end, sense, to the 432 GtRNAdb hg38 tRNA genes + CCA; normalised per million reads given to bowtie2.
  5' half = starts at tRNA position 1-2, 30-36 nt, ends at least 10 nt before the 3' end.
  proline piece = proline tRNA read starting at position 9-11, 21-25 nt.
  amino acid / isoacceptor from the gene name (initiator methionine = iMet).
Changes, log2: HEK293 and U251 per library minus the control mean (control libraries shown too), group difference with Welch standard error
(SE), separation without overlap; HeLa per replicate minus its own 0-h library, mean +/- SE of the 3 replicates, one-sample t p, same sign.
Per amino acid on log2(per million + 1). RNA of RNH1, ANG, YRDC, DDIT3: log2 CPM + 1 per sample (U251 GSE141013 counts, HEK293 KS2059
counts as in 163), HeLa from 184 (gene_value, median-centred log2), changes as above (HEK293 also paired by culture date as in 163).
Outputs: TrnaFragmentsThreeTreatments_186.csv, TrnaFragmentsThreeTreatments_186.log.
"""
import os, re
import numpy as np, pandas as pd
from scipy.stats import ttest_ind, ttest_1samp

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
RS = "Ribomodel/RiboSeq"
REF = f"{RS}/GSE141013/ribo/ref/hg38-tRNAs.fa"
log = open("TrnaFragmentsThreeTreatments_186.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


length, name = {}, None
for line in open(REF):
    if line.startswith(">"):
        name = line[1:].split()[0].replace("Homo_sapiens_", ""); length[name] = 3
    elif name:
        length[name] += len(line.strip())
RX = r"(?:nm-)?tRNA-(\w+?)-(\w{3})-"

LIBS = ([("HEK293", f"TrnaFragmentsHek293_166Reads/{k}", v, "control" if v.startswith("control") else "treated", None, None)
         for k, v in {"XN24114037": "control 1", "XN24114038": "control 2", "XN24114039": "control 3",
                      "XN24114034": "Nox4 1", "XN24114035": "Nox4 2", "XN24114036": "Nox4 3"}.items()]
        + [("U251", f"TrnaFragmentsU251_167Reads/{k}", v, "control" if v.startswith("before") else "treated", None, None)
           for k, v in {"SRR10533453": "before 1", "SRR10533456": "before 2", "SRR10533455": "24 h 1", "SRR10533458": "24 h 2",
                        "SRR10533460": "24 h 3"}.items()]
        + [("HeLa", f"TrnaFragmentsHelaH2o2_181ReadsAll/Ribosome_footprint_H2O2_Rep{r}_{t}hr", f"rep {r} {t} h",
            "control" if t == 0 else "treated", r, t) for r in (1, 2, 3) for t in (0, 1, 4, 8)])
COV = {"Glu-CTC": lambda d: d.iso == "Glu-CTC", "His-GTG": lambda d: d.iso == "His-GTG", "Pro": lambda d: d.aa == "Pro"}

rows = []
for data, base, lab, grp, rep, hour in LIBS:
    n_in = float(re.search(r"(\d+) reads; of these", open(base + ".bt2.log").read()).group(1)); f = 1e6 / n_in
    d = pd.read_csv(base + ".tsv.gz", sep="\t", header=None, names=["trna", "pos", "len"])
    m = d.trna.str.extract(RX); d["aa"] = m[0]; d["iso"] = m[0] + "-" + m[1]; d = d.dropna(subset=["aa"])
    d["L"] = d.trna.map(length); d["end"] = d.pos + d.len - 1
    half = (d.pos <= 2) & (d.end < d.L - 10) & d.len.between(30, 36)
    meas = {"tRNA reads per million": f * len(d), "5' halves per million": f * half.sum(),
            "proline tRNA reads per million": f * (d.aa == "Pro").sum(),
            "proline pieces per million": f * ((d.aa == "Pro") & d.pos.between(9, 11) & d.len.between(21, 25)).sum()}
    for aa, k in d.aa.value_counts().items():
        meas[f"aa reads {aa}"] = f * k
    for aa, k in d[half].aa.value_counts().items():
        meas[f"aa halves {aa}"] = f * k
    base_row = dict(data=data, library=lab, group=grp, replicate=rep, hour=hour)
    for k, v in meas.items():
        rows.append(dict(kind="library", measure=k, value=v, **base_row))
    for tl, sel in COV.items():
        cov = np.zeros(95)
        for p_, l_ in zip(d[sel(d)].pos.values, d[sel(d)].len.values):
            cov[p_ - 1:min(p_ - 1 + l_, 95)] += 1
        for i, v in enumerate(cov[:90]):
            rows.append(dict(kind="coverage", measure=tl, position=i + 1, value=v * f / 1000, **base_row))  # per 1,000 reads
    for ln_, k in d.len.value_counts().sort_index().items():
        rows.append(dict(kind="tRNA read length", measure="share", position=ln_, value=k / len(d), **base_row))
    say(f"{data:6s} {lab:12s} reads in {int(n_in):>11,}  tRNA {f * len(d):8.0f}/M  halves {meas[chr(53) + chr(39) + ' halves per million']:7.0f}/M  "
        f"Pro {meas['proline tRNA reads per million']:6.0f}/M  Pro pieces {meas['proline pieces per million']:6.0f}/M  shortest tRNA read {d.len.min()} nt")

L = pd.DataFrame(rows)


def change_rows(lib_values, measure, data):
    """lib_values: DataFrame with columns library, group, replicate, hour, y (log2). Returns per-library rows and the summary row(s)."""
    out = []
    if data in ("HEK293", "U251"):
        c = lib_values[lib_values.group == "control"].y.values; t = lib_values[lib_values.group == "treated"].y.values
        for r in lib_values.itertuples():
            out.append(dict(kind="lib_change", data=data, measure=measure, library=r.library, group=r.group, value=r.y - c.mean()))
        se = np.sqrt(c.var(ddof=1) / len(c) + t.var(ddof=1) / len(t))
        p = ttest_ind(t, c, equal_var=False).pvalue if (c.var() + t.var()) > 0 else np.nan
        out.append(dict(kind="change", data=data, measure=measure, hour=None, change=t.mean() - c.mean(), se=se, p=p,
                        consistent=bool(t.min() > c.max() or t.max() < c.min()), n=len(t)))
    else:
        # HeLa, since 2026-12-15 analysed like HEK293 and U251 (user): the three 0-h libraries are the control group,
        # the three libraries of one time point the treated group; Welch t-test; consistent = the groups do not overlap.
        # Before: each time point against the 0-h library of the same replicate (one-sample t over the three paired
        # differences). The effect is the same number either way; the test and the consistency flag are not (191).
        W = lib_values.pivot_table(index="replicate", columns="hour", values="y")
        c = W[0].dropna().values
        for rp, v in W[0].items():
            out.append(dict(kind="lib_change", data=data, measure=measure, library=f"rep {rp}", group="0 h",
                            replicate=rp, hour=0, value=v - c.mean()))
        for h in (1, 4, 8):
            t = W[h].dropna().values
            dd = (W[h] - W[0]).dropna().values
            for rp, v in W[h].items():
                out.append(dict(kind="lib_change", data=data, measure=measure, library=f"rep {rp}", group=f"{h} h",
                                replicate=rp, hour=h, value=v - c.mean()))
            se = np.sqrt(c.var(ddof=1) / len(c) + t.var(ddof=1) / len(t))
            pval = ttest_ind(t, c, equal_var=False).pvalue if (c.var() + t.var()) > 0 else np.nan
            out.append(dict(kind="change", data=data, measure=measure, hour=h, change=t.mean() - c.mean(), se=se, p=pval,
                            consistent=bool(t.min() > c.max() or t.max() < c.min()), n=len(t),
                            per_replicate=" ".join(f"{x:+.2f}" for x in dd),
                            paired_p=ttest_1samp(dd, 0).pvalue, paired_consistent=bool((dd > 0).all() or (dd < 0).all())))
    return out


C = []
lib = L[L.kind == "library"]
for data in ("HEK293", "HeLa", "U251"):
    sub = lib[lib.data == data]
    for meas in sorted(sub.measure.unique()):
        s = sub[sub.measure == meas].copy()
        if meas.startswith("aa "):
            if s.value.mean() < 10 or len(s) < (sub.library.nunique()):
                continue  # amino acids with fewer than 10 per million on average or missing in a library are not compared
            s["y"] = np.log2(s.value + 1)
        else:
            s["y"] = np.log2(s.value)
        C += change_rows(s, meas, data)

# RNA of the genes that control tRNA cleavage and t6A, and CHOP
GENES = ["RNH1", "ANG", "YRDC", "DDIT3", "RTCB"]


def logcpm(counts):
    keep = counts.mean(1) >= 10; c = counts[keep]
    return np.log2(c / c.sum(0) * 1e6 + 1)


u = pd.read_csv(f"{RS}/GSE141013/results/GSE141013RnaCounts.tsv", sep="\t", index_col=0)
sm = pd.read_csv(f"{RS}/GSE141013/results/sample_map.tsv", sep="\t"); sm = sm[(sm.cell_line == "U251") & sm.timepoint.isin(["T0", "T24"])]
# same gene-symbol mapping as 189, so a gene is measurable in both (user rule: one selection for all data sets)
sym = pd.read_csv("TablesAndScripts/Gse141013ExpressionChangeAllGenes_062.csv", low_memory=False, usecols=["gene", "ENSG"]).dropna().drop_duplicates("ENSG").set_index("ENSG").gene
uu = u[sm.run_accession.tolist()].copy(); uu.index = uu.index.map(lambda e: sym.get(e)); uu = uu[uu.index.notna()]
U = logcpm(uu.groupby(uu.index.str.upper()).sum())   # collapse transcripts to the gene first, then filter, exactly as 189
U.columns = [f"{t} {r}" for t, r in zip(sm.timepoint, sm.replicate)]
h = pd.read_csv(f"{RS}/KS2059RNASeq/results/counts_gene.tsv", sep="\t").dropna(subset=["SYMBOL"])
h = h.groupby(h.SYMBOL.str.upper())[[f"R2411114{k}" for k in range(66, 72)]].sum()
H = logcpm(h); H.columns = ["Nox4 1", "Nox4 2", "Nox4 3", "control 1", "control 2", "control 3"]
E = pd.read_csv("HelaH2o2Expression_184.csv", low_memory=False); E = E[(E.kind == "gene_value") & (E.data == "HeLa RNA")]
for g in GENES:
    if g in U.index:
        s = pd.DataFrame(dict(library=U.columns, group=["control" if c.startswith("T0") else "treated" for c in U.columns], y=U.loc[g].values))
        C += change_rows(s, f"RNA {g}", "U251")
    if g in H.index:
        s = pd.DataFrame(dict(library=H.columns, group=["control" if c.startswith("control") else "treated" for c in H.columns], y=H.loc[g].values))
        C += change_rows(s, f"RNA {g}", "HEK293")
        dd = H.loc[g, ["Nox4 1", "Nox4 2", "Nox4 3"]].values - H.loc[g, ["control 1", "control 2", "control 3"]].values  # date pairs 466/469 ...
        C.append(dict(kind="change_paired", data="HEK293", measure=f"RNA {g}", change=dd.mean(), se=dd.std(ddof=1) / np.sqrt(3),
                      p=ttest_1samp(dd, 0).pvalue, consistent=bool((dd > 0).all() or (dd < 0).all()), n=3, per_replicate=" ".join(f"{x:+.2f}" for x in dd)))
    e = E[E.gene == g]
    if len(e):
        s = pd.DataFrame(dict(library=[f"rep {r} {t} h" for r, t in zip(e.replicate, e.hour)], replicate=e.replicate.values, hour=e.hour.astype(int).values,
                              group=["control" if t == 0 else "treated" for t in e.hour], y=e.value.values))
        C += change_rows(s, f"RNA {g}", "HeLa")

C = pd.DataFrame(C)
pd.concat([L, C], ignore_index=True).to_csv("TrnaFragmentsThreeTreatments_186.csv", index=False)
pd.set_option("display.width", 220)
S = C[C.kind.isin(["change", "change_paired"])].copy()
S["fold"] = 2 ** S.change
key = ["tRNA reads per million", "5' halves per million", "proline tRNA reads per million", "proline pieces per million"] + [f"RNA {g}" for g in GENES]
say("== main measures (log2 change, SE, p, consistent = treated libraries outside the control range / all replicates same sign)")
say(S[S.measure.isin(key)].sort_values(["measure", "data", "hour"]).round(3)[["measure", "data", "kind", "hour", "change", "fold", "se", "p", "consistent", "per_replicate"]].to_string(index=False))
for what in ("aa reads", "aa halves"):
    P = S[S.measure.str.startswith(what) & (S.kind == "change")].copy(); P["col"] = P.data + np.where(P.hour.notna(), " " + P.hour.astype(str).str.replace(".0", "", regex=False) + " h", "")
    say(f"== {what}: log2 change (* consistent)")
    P["txt"] = P.change.map(lambda x: f"{x:+.2f}") + np.where(P.consistent, "*", " ")
    say(P.pivot_table(index="measure", columns="col", values="txt", aggfunc="first").to_string())
