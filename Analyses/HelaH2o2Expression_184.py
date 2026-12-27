"""184 — RNA and protein of HeLa cells after 60 µM H2O2 (GSE113171, Rendleman et al. 2018): expression programmes, collision sensors and
tRNA-handling genes, each time point against the 0-h sample of the same replicate, as 163 and 164 for irradiation and Nox4 overexpression.

Question (user 2026-11-27): make the H2O2 data an integral part of the manuscript, including the proteome.
RNA: salmon quant.sf per library (HelaH2o2RnaQuant_184.sh; runs of a library joined), NumReads summed per gene (tx2gene of KS2059, GENCODE v46),
log2 counts per million + 1, genes with mean count >= 10; replicates 1-3, 0/1/4/8 h.
Protein: eLife supplementary file 4, sheet All_Identified_Protein_Groups (MaxQuant TMT), per-sample columns Prot_H2O2_Rep<r>_<t>hr (linear
reporter intensities); reverse hits and contaminants removed; gene from the Ensembl gene ID in the Fasta header mapped to GENCODE v46 names;
log2 with zeros as missing, each sample centred on its median, genes quantified in all samples; replicates 1 and 3 have all four time points, replicate 2
only 4 and 8 h, so paired changes use replicates 1 and 3 (and replicate 2 is not paired).
Scores: per sample and programme, gene-centred values (each gene minus its mean over the samples of the data set), mean of the set genes minus
mean of all genes (competitive, as 163). Programmes: the 17 of 163 (16 MSigDB hallmarks and IBRAHIM_NRF2_UP), plus tRNA sets as 171.
Change: value at t minus value at 0 h of the same replicate; mean ± standard error (SE) over replicates, one-sample t-test, same sign in all.
Outputs: HelaH2o2Expression_184.csv (kind score, gene_value, change), HelaH2o2Expression_184.log.
"""
import os, re
import numpy as np, pandas as pd
from scipy.stats import ttest_1samp
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); RS = "Ribomodel/RiboSeq"
log = open("HelaH2o2Expression_184.log", "w", encoding="utf-8")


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
TRNA_SETS = {
    "aminoacyl-tRNA synthetases (cytosolic)": {"AARS1", "AARS", "CARS1", "CARS", "DARS1", "DARS", "EPRS1", "EPRS", "FARSA", "FARSB", "GARS1", "GARS", "HARS1", "HARS",
                                                "IARS1", "IARS", "KARS1", "KARS", "LARS1", "LARS", "MARS1", "MARS", "NARS1", "NARS", "QARS1", "QARS", "RARS1", "RARS",
                                                "SARS1", "SARS", "TARS1", "TARS", "VARS1", "VARS", "WARS1", "WARS", "YARS1", "YARS", "AIMP1", "AIMP2", "EEF1E1"},
    "tRNA modification": {"NSUN2", "TRDMT1", "METTL1", "WDR4", "TRMT1", "TRMT112", "TRMT6", "TRMT61A", "TRMT10A", "TRMT5", "TRMT2A", "PUS1", "PUS3", "PUS7", "ELP1",
                          "ELP2", "ELP3", "ELP4", "ELP5", "ELP6", "CTU1", "CTU2", "URM1", "ALKBH8", "TYW1", "TYW3", "LCMT2", "DUS1L", "DUS2", "DUS3L", "ADAT1",
                          "ADAT2", "ADAT3", "QTRT1", "QTRT2", "TRIT1", "CDKAL1", "CDK5RAP1", "MTO1", "GTPBP3", "TRMU", "THUMPD1", "NAT10", "METTL2A", "METTL2B",
                          "METTL6", "METTL8", "ALKBH1", "FTO", "YRDC", "OSGEP", "TP53RK", "TPRKB", "LAGE3", "GON7"},
    "t6A and m3C32 enzymes": {"YRDC", "OSGEP", "TP53RK", "TPRKB", "LAGE3", "GON7", "METTL2A", "METTL2B", "METTL6"},
}
GENES = ["EDF1", "GCN1", "MAP3K20", "RACK1", "ZNF598", "ASCC3", "NEMF", "LTN1", "PELO", "HBS1L", "YRDC", "OSGEP", "TP53RK", "TPRKB", "LAGE3", "METTL2A",
         "METTL2B", "METTL6", "TRIT1", "NSUN2", "ELP3", "DUS3L", "QTRT1", "ANG", "RNH1", "RTCB", "AARS1", "AARS", "SARS1", "SARS", "PARS2", "EPRS1", "EPRS",
         "HMOX1", "NQO1", "TXNRD1", "SRXN1", "GCLM", "ATF4", "DDIT3", "CHAC1"]
SAMPLES = [(r, t) for r in (1, 2, 3) for t in (0, 1, 4, 8)]

# RNA
t2g = pd.read_csv(f"{RS}/KS2059RNASeq/ref/tx2gene.tsv", sep="\t", header=None, names=["tx", "ensg", "sym"]); t2g["tx"] = t2g.tx.str.split(".").str[0]
cols = {}
for r, t in SAMPLES:
    q = pd.read_csv(f"{RS}/GSE113171/rna/quant/Total_RNA_H2O2_Rep{r}_{t}hr/quant.sf", sep="\t", usecols=["Name", "NumReads"])
    q["tx"] = q.Name.str.split(".").str[0]; q = q.merge(t2g, on="tx", how="inner")
    cols[(r, t)] = q.groupby(q.sym.str.upper()).NumReads.sum()
C = pd.DataFrame(cols).fillna(0); keep = C.mean(1) >= 10; C = C[keep]
R = np.log2(C / C.sum(0) * 1e6 + 1)
mr = {}
for r, t in SAMPLES:
    txt = open(f"{RS}/GSE113171/rna/quant/Total_RNA_H2O2_Rep{r}_{t}hr/logs/salmon_quant.log").read(); m_ = re.findall(r"[Mm]apping rate = ([\d.]+)%", txt) or re.findall(r"mapping rate[^\d]*([\d.]+)%", txt)
    mr[(r, t)] = m_[-1] if m_ else "?"
say(f"RNA: {R.shape[0]} genes with mean count >= 10; mapping rates", mr)

# protein
f4 = f"{RS}/GSE113171/protein/ElifeSupplement/17792suppl/17792suppl4.xlsx"
P0 = pd.read_excel(f4, sheet_name="All_Identified_Protein_Groups")
P0 = P0[(P0["Reverse"] != "+") & (P0["Potential contaminant"] != "+")]
ens2sym = t2g.assign(ensg=t2g.ensg.str.split(".").str[0]).drop_duplicates("ensg").set_index("ensg").sym.str.upper()
P0["gene"] = P0["Fasta headers"].astype(str).str.extract(r"gene:(ENSG\d+)")[0].map(ens2sym)   # headers are Ensembl GRCh37 with gene IDs
pc = {(r, t): f"Prot_H2O2_Rep{r}_{t}hr" for r, t in SAMPLES if f"Prot_H2O2_Rep{r}_{t}hr" in P0.columns}
P = P0.dropna(subset=["gene"]).groupby("gene")[list(pc.values())].mean(); P.columns = list(pc.keys())
# deposited values are linear TMT reporter intensities (zeros = not measured): log2, zeros as missing, each sample centred on its median
P = np.log2(P.where(P > 0)); P = P - P.median(0); P = P.dropna()
say(f"protein: {len(P)} genes quantified in all {P.shape[1]} samples {sorted(pc)}; log2 reporter intensity, median-centred per sample")
rows = []


def scores(X, label):
    Z = X.sub(X.mean(1), axis=0); allm = Z.mean(0)
    for s, gs in list({k: gmt[k] for k in PANEL}.items()) + list(TRNA_SETS.items()):
        mem = [g for g in gs if g in Z.index]
        if len(mem) < 5:
            continue
        sc = Z.loc[mem].mean(0) - allm
        for k, v in sc.items():
            rows.append(dict(kind="score", data=label, set=s, replicate=k[0], hour=k[1], value=v, genes=len(mem)))
    for g in GENES:
        if g in X.index:
            for k, v in X.loc[g].items():
                rows.append(dict(kind="gene_value", data=label, gene=g, replicate=k[0], hour=k[1], value=v))


scores(R, "HeLa RNA"); scores(P, "HeLa protein")
S = pd.DataFrame(rows)
for (label, key), w in list(S[S.kind == "score"].groupby(["data", "set"])) + list(S[S.kind == "gene_value"].groupby(["data", "gene"])):
    v = w.set_index(["replicate", "hour"]).value
    for t in (1, 4, 8):
        d = np.array([v[(r, t)] - v[(r, 0)] for r in (1, 2, 3) if (r, t) in v.index and (r, 0) in v.index])
        if len(d) < 2:
            continue
        rows.append(dict(kind="change", data=label, item=key, item_kind="set" if key in PANEL or key in TRNA_SETS else "gene", hour=t, change=d.mean(),
                         se=d.std(ddof=1) / np.sqrt(len(d)), p=ttest_1samp(d, 0).pvalue if len(d) > 2 else np.nan, n=len(d),
                         same_sign=bool((d > 0).all() or (d < 0).all()), per_replicate=" ".join(f"{x:+.3f}" for x in d)))
CH = pd.DataFrame([r for r in rows if r["kind"] == "change"])
pd.set_option("display.width", 230); pd.set_option("display.max_rows", 500)
for label in ("HeLa RNA", "HeLa protein"):
    say(f"== {label}: programmes and tRNA sets, change against 0 h of the same replicate")
    say(CH[(CH.data == label) & (CH.item_kind == "set")].pivot_table(index="item", columns="hour", values="change").round(3).to_string())
    say(CH[(CH.data == label) & (CH.item_kind == "set") & CH.same_sign].sort_values(["hour", "change"])[["item", "hour", "change", "se", "p", "per_replicate"]].round(3).to_string(index=False))
    say(f"== {label}: genes")
    say(CH[(CH.data == label) & (CH.item_kind == "gene")].pivot_table(index="item", columns="hour", values="change").round(3).to_string())
pd.DataFrame(rows).to_csv("HelaH2o2Expression_184.csv", index=False)
