"""189 — Other tRNA-cutting enzymes and which tRNA halves rise, in the three treatments.

User 2026-12-15: RNH1 and angiogenin (ANG) do not change with Nox4 overexpression. Check whether the Schlafen nucleases, RNASE4 or RNASEL change in
the three data sets. If halves are made by a specific enzyme or group of enzymes, the halves that rise tell which; the next step is then the oxidation
of that enzyme.
Literature for the tRNA preferences: ANG knockout leaves most arsenite-induced halves (Glu, Gly, Lys, Val) and removes the 5' His-GTG and 3' Asp-GTC
halves (Su et al. 2019, doi 10.1074/jbc.RA119.009272); SLFN11 and SLFN14 cut type II tRNAs (Leu, Ser; Li et al. 2018, doi 10.1038/s41594-018-0142-5;
Ding et al. 2026, doi 10.1371/journal.pbio.3003830); SLFN12 cuts tRNA-Leu-TAA (Lee et al. 2023, doi 10.1038/s41589-022-01170-9); SLFN13 cuts the
acceptor stem, 11 nt from the 3' end (Yang et al. 2018, doi 10.1038/s41467-018-03544-x).
Parts:
 (1) RNA of SLFN5, SLFN11, SLFN12, SLFN12L, SLFN13, SLFN14, RNASE4, RNASEL, with ANG, RNH1, RTCB for reference. One measure in all three data sets:
     log2 CPM + 1 per library (genes with >= 10 counts on average). HEK293 and U251: treated mean minus control mean, Welch SE and p (as 186);
     HeLa: the three libraries of one time point against the three 0-h libraries, Welch t-test (as 186/188, salmon counts of 184). DESeq2 values of HEK293
     (DE_TvsE_paired) and U251 (062, all genes) as confirmation. Mean CPM of the controls given as expression level.
 (2) Redox proteome of HEK-tet-Nox4 (Löwe et al. 2019; proteinGroups LFQ, 5 per group): log2 difference, Welch p, for the genes detected.
 (3) Own HEK293 proteome (KS2064, DIA, MaxLFQ, 3 vs 3): total protein change for the genes detected.
 (4) Halves per isoacceptor from the read tables of 186 (166 HEK293, 181 HeLa, 167 U251; Ribo-seq libraries): 5' half as in 186 (starts at
     position 1-2, 30-36 nt, ends >= 10 nt before the 3' end); 3' half = ends at the last 3 nt of the tRNA + CCA, starts at position >= 30,
     30-45 nt. Per million reads given to bowtie2; isoacceptors with >= 10 per million on average and present in every library; changes as (1).
Run: python TablesAndScripts/TrnaNucleasesThreeTreatments_189.py (in Nox4tRNAAnalyses). Outputs TrnaNucleasesThreeTreatments_189.csv, .log.
"""
import os, re
import numpy as np, pandas as pd
from scipy.stats import ttest_ind, ttest_1samp

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
RS = "Ribomodel/RiboSeq"
REF = f"{RS}/GSE141013/ribo/ref/hg38-tRNAs.fa"
log = open("TrnaNucleasesThreeTreatments_189.log", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()
pd.set_option("display.width", 250)

GENES = ["SLFN5", "SLFN11", "SLFN12", "SLFN12L", "SLFN13", "SLFN14", "RNASE4", "RNASEL", "ANG", "RNH1", "RTCB"]
rows = []

def change(data, measure, ctrl=None, trt=None, hela=None, extra=None):
    extra = extra or {}
    if hela is None:
        c, t = np.asarray(ctrl, float), np.asarray(trt, float)
        se = np.sqrt(c.var(ddof=1) / len(c) + t.var(ddof=1) / len(t))
        p = ttest_ind(t, c, equal_var=False).pvalue if se > 0 else np.nan
        rows.append(dict(kind="change", data=data, measure=measure, hour=np.nan, change=t.mean() - c.mean(), se=se, p=p,
                         consistent=bool(t.min() > c.max() or t.max() < c.min()), n=len(t), **extra))
    else:
        # HeLa, since 2026-12-15 analysed like HEK293 and U251 (user): the three 0-h libraries are the control group (c0),
        # the three libraries of one time point the treated group; Welch t-test; consistent = the groups do not overlap.
        # The paired values (one-sample t over the three same-day differences) are kept as paired_p / paired_consistent.
        c0, pairs = None, {}
        for h, v in hela.items():
            if h == 0: c0 = np.asarray(v, float)
            else: pairs[h] = np.asarray(v, float)
        for h, t in pairs.items():
            dd = t - c0
            se = np.sqrt(c0.var(ddof=1) / len(c0) + t.var(ddof=1) / len(t))
            rows.append(dict(kind="change", data=data, measure=measure, hour=h, change=t.mean() - c0.mean(), se=se,
                             p=ttest_ind(t, c0, equal_var=False).pvalue if se > 0 else np.nan,
                             consistent=bool(t.min() > c0.max() or t.max() < c0.min()), n=len(t),
                             per_replicate=" ".join(f"{x:+.2f}" for x in dd),
                             paired_p=ttest_1samp(dd, 0).pvalue, paired_consistent=bool((dd > 0).all() or (dd < 0).all()), **extra))

def logcpm(counts):
    keep = counts.mean(1) >= 10; c = counts[keep]
    return np.log2(c / c.sum(0) * 1e6 + 1), (c / c.sum(0) * 1e6)

# (1) RNA
h = pd.read_csv(f"{RS}/KS2059RNASeq/results/counts_gene.tsv", sep="\t").dropna(subset=["SYMBOL"])
h = h.groupby(h.SYMBOL.str.upper())[[f"R2411114{k}" for k in range(66, 72)]].sum()
H, Hc = logcpm(h); H.columns = Hc.columns = ["Nox4 1", "Nox4 2", "Nox4 3", "control 1", "control 2", "control 3"]
u = pd.read_csv(f"{RS}/GSE141013/results/GSE141013RnaCounts.tsv", sep="\t", index_col=0)
sm = pd.read_csv(f"{RS}/GSE141013/results/sample_map.tsv", sep="\t"); sm = sm[(sm.cell_line == "U251") & sm.timepoint.isin(["T0", "T24"])]
sym = pd.read_csv("TablesAndScripts/Gse141013ExpressionChangeAllGenes_062.csv", low_memory=False, usecols=["gene", "ENSG"]).dropna().drop_duplicates("ENSG").set_index("ENSG").gene
uu = u[sm.run_accession.tolist()].copy(); uu.index = uu.index.map(lambda e: sym.get(e)); uu = uu[uu.index.notna()]; uu = uu.groupby(uu.index.str.upper()).sum()
U, Uc = logcpm(uu); U.columns = Uc.columns = [f"{t} {r}" for t, r in zip(sm.timepoint, sm.replicate)]
t2g = pd.read_csv(f"{RS}/KS2059RNASeq/ref/tx2gene.tsv", sep="\t", header=None, names=["tx", "ensg", "sym"]); t2g["tx"] = t2g.tx.str.split(".").str[0]
cols = {}
for r_ in (1, 2, 3):
    for t_ in (0, 1, 4, 8):
        q = pd.read_csv(f"{RS}/GSE113171/rna/quant/Total_RNA_H2O2_Rep{r_}_{t_}hr/quant.sf", sep="\t", usecols=["Name", "NumReads"])
        q["tx"] = q.Name.str.split(".").str[0]; q = q.merge(t2g, on="tx", how="inner"); cols[(r_, t_)] = q.groupby(q.sym.str.upper()).NumReads.sum()
L, Lc = logcpm(pd.DataFrame(cols).fillna(0))
dek = pd.read_csv(f"{RS}/KS2059RNASeq/results/DE_TvsE_paired.csv").dropna(subset=["SYMBOL"]).drop_duplicates("SYMBOL").set_index("SYMBOL")
deu = pd.read_csv("TablesAndScripts/Gse141013ExpressionChangeAllGenes_062.csv", low_memory=False)
deu = deu[(deu.contrast == "U251_T24vsT0") & (deu.layer == "rna")].drop_duplicates("gene").set_index("gene")
for g in GENES:
    if g in H.index:
        change("HEK293", f"RNA {g}", H.loc[g, ["control 1", "control 2", "control 3"]], H.loc[g, ["Nox4 1", "Nox4 2", "Nox4 3"]],
               extra=dict(cpm_control=Hc.loc[g, ["control 1", "control 2", "control 3"]].mean(),
                          deseq2_log2fc=dek.log2FoldChange.get(g, np.nan), deseq2_p=dek.pvalue.get(g, np.nan), deseq2_padj=dek.padj.get(g, np.nan)))
    else:
        rows.append(dict(kind="not_expressed", data="HEK293", measure=f"RNA {g}"))
    if g in U.index:
        change("U251", f"RNA {g}", U.loc[g, [c for c in U.columns if c.startswith("T0")]], U.loc[g, [c for c in U.columns if c.startswith("T24")]],
               extra=dict(cpm_control=Uc.loc[g, [c for c in Uc.columns if c.startswith("T0")]].mean(),
                          deseq2_log2fc=deu.log2FC.get(g, np.nan), deseq2_p=deu.p.get(g, np.nan), deseq2_padj=deu.padj.get(g, np.nan)))
    else:
        rows.append(dict(kind="not_expressed", data="U251", measure=f"RNA {g}"))
    if g in L.index:
        change("HeLa", f"RNA {g}", hela={hr: [L.loc[g, (r_, hr)] for r_ in (1, 2, 3)] for hr in (0, 1, 4, 8)},
               extra=dict(cpm_control=np.mean([Lc.loc[g, (r_, 0)] for r_ in (1, 2, 3)])))
    else:
        rows.append(dict(kind="not_expressed", data="HeLa", measure=f"RNA {g}"))

# (2) redox proteome (Löwe et al. 2019)
p = pd.read_csv("Nox4/Data/ProteomicsRedoxHek293OL22B/Processed/txt/proteinGroups.txt", sep="\t", low_memory=False)
p = p[(p.get("Reverse") != "+") & (p.get("Potential contaminant") != "+") & (p.get("Only identified by site") != "+")]
p["g"] = p["Gene names"].astype(str).str.split(";").str[0].str.upper()
for g in GENES:
    s = p[p.g == g]
    if not len(s):
        rows.append(dict(kind="redox_not_detected", data="HEK293 redox", measure=g)); continue
    v = np.log2(s.iloc[0][[c for c in p.columns if c.startswith("LFQ intensity")]].astype(float).replace(0, np.nan))
    grp = {k: v[[f"LFQ intensity {k}{i:02d}" for i in range(1, 6)]].dropna().values for k in ("C", "N4", "D")}
    for lab, a_, b_ in (("Nox4 overexpression - control", "C", "N4"), ("Nox4 overexpression - (Nox4 overexpression + DPI)", "D", "N4")):
        a, b = grp[a_], grp[b_]
        if len(a) >= 3 and len(b) >= 3:
            rows.append(dict(kind="redox", data="HEK293 redox", measure=g, contrast=lab, change=b.mean() - a.mean(),
                             se=np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)), p=ttest_ind(b, a, equal_var=False).pvalue, n=len(b), n_first=len(a)))
        else:
            rows.append(dict(kind="redox_too_few", data="HEK293 redox", measure=g, contrast=lab, n=len(b), n_first=len(a)))

# (3) own HEK293 proteome KS2064
t = pd.read_parquet("R/KS2064/report.parquet", columns=["Run", "Genes", "Protein.Group", "PG.MaxLFQ", "Q.Value", "PG.Q.Value"])
t = t[(t["Q.Value"] <= 0.01) & (t["PG.Q.Value"] <= 0.01)]; t["s"] = t.Run.str.extract(r"_s0(\d)_")[0]
m = np.log2(t.drop_duplicates(["s", "Protein.Group"]).pivot(index="Protein.Group", columns="s", values="PG.MaxLFQ"))
g_of = t.drop_duplicates("Protein.Group").set_index("Protein.Group").Genes.astype(str).str.split(";").str[0].str.upper()
m.index = m.index.map(g_of); TOT = m.groupby(level=0).mean()
for g in GENES:
    if g in TOT.index and TOT.loc[g, ["1", "2", "3"]].notna().sum() >= 2 and TOT.loc[g, ["4", "5", "6"]].notna().sum() >= 2:
        change("HEK293 protein", f"protein {g}", TOT.loc[g, ["1", "2", "3"]].dropna(), TOT.loc[g, ["4", "5", "6"]].dropna())
    else:
        rows.append(dict(kind="protein_not_detected", data="HEK293 protein", measure=g))

# (4) halves per isoacceptor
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
lib = []
for data, base, lab, grp, rep, hour in LIBS:
    n_in = float(re.search(r"(\d+) reads; of these", open(base + ".bt2.log").read()).group(1)); f = 1e6 / n_in
    d = pd.read_csv(base + ".tsv.gz", sep="\t", header=None, names=["trna", "pos", "len"])
    mm = d.trna.str.extract(RX); d["iso"] = mm[0] + "-" + mm[1]; d = d.dropna(subset=["iso"])
    d["L"] = d.trna.map(length); d["end"] = d.pos + d.len - 1
    h5 = (d.pos <= 2) & (d.end < d.L - 10) & d.len.between(30, 36)
    h3 = (d.end >= d.L - 2) & (d.pos >= 30) & d.len.between(30, 45)
    for half, sel in (("5' half", h5), ("3' half", h3)):
        for iso, k in d[sel].iso.value_counts().items():
            lib.append(dict(data=data, library=lab, group=grp, replicate=rep, hour=hour, half=half, iso=iso, value=f * k))
    say(f"{data:6s} {lab:12s} 5' halves {f * h5.sum():7.0f}/M  3' halves {f * h3.sum():7.0f}/M")
LB = pd.DataFrame(lib)
nlib = LB.groupby("data").library.nunique()
for (data, half, iso), s in LB.groupby(["data", "half", "iso"]):
    if len(s) < nlib[data] or s.value.mean() < 10:
        continue
    s = s.assign(y=np.log2(s.value + 1))
    meas = f"{half} {iso}"
    if data == "HeLa":
        W = s.pivot_table(index="replicate", columns="hour", values="y")
        if W.shape != (3, 4): continue
        change("HeLa", meas, hela={hr: W[hr].values for hr in (0, 1, 4, 8)}, extra=dict(per_million_control=s[s.hour == 0].value.mean()))
    else:
        change(data, meas, s[s.group == "control"].y, s[s.group == "treated"].y, extra=dict(per_million_control=s[s.group == "control"].value.mean()))

R = pd.DataFrame(rows)
R["kind2"] = np.where(R.measure.astype(str).str.contains("half"), "half", R.kind)
R.drop(columns="kind2").to_csv("TrnaNucleasesThreeTreatments_189.csv", index=False)
R["col"] = R.data + np.where(R.hour.notna(), " " + R.hour.fillna(0).astype(int).astype(str) + " h", "")
R["txt"] = R.change.map(lambda x: f"{x:+.2f}" if pd.notna(x) else "") + R.p.map(lambda x: f" (p {x:.3f})" if pd.notna(x) else "")
say("== RNA, log2 CPM change (Welch / one-sample t p); level = mean CPM of controls")
r = R[(R.kind == "change") & R.measure.str.startswith("RNA")]
say(r.pivot_table(index="measure", columns="col", values="txt", aggfunc="first").reindex([f"RNA {g}" for g in GENES]).to_string())
say(r.pivot_table(index="measure", columns="data", values="cpm_control", aggfunc="first").reindex([f"RNA {g}" for g in GENES]).round(1).to_string())
say(r[r.data.isin(["HEK293", "U251"])][["data", "measure", "deseq2_log2fc", "deseq2_p", "deseq2_padj"]].round(3).to_string(index=False))
say("not expressed (< 10 counts on average):", R[R.kind == "not_expressed"][["data", "measure"]].values.tolist())
say("== redox proteome"); say(R[R.kind.str.startswith("redox")][["measure", "contrast", "change", "se", "p", "n", "n_first", "kind"]].round(3).to_string(index=False))
say("== own HEK293 proteome"); say(R[R.data == "HEK293 protein"][["measure", "kind", "change", "se", "p"]].round(3).to_string(index=False))
say("== halves per isoacceptor, log2 change (p)")
hh = R[(R.kind == "change") & R.measure.str.contains("half")]
say(hh.pivot_table(index="measure", columns="col", values="txt", aggfunc="first").to_string())
