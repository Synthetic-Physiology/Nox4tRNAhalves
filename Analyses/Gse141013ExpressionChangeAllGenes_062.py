"""Gse141013ExpressionChangeAllGenes_062 — the 058 DESeq2 (mRNA layer only) with the Benjamini-Hochberg correction over ALL
tested genes, to count the genome-wide mRNA changes and compare them with the footprint coverage (062). Genes are named via
tx2gene. The 058 docstring follows.

Gse141013ExpressionChange_058 — mRNA (and footprint) expression change T1 / T24 vs T0 per cell line for the 5,795 selected
mRNAs of 039. The DESeq2 model and contrasts are those of 023 unchanged (both cell lines in one model, design ~ group,
fitted on all genes with >= 10 counts, SRR10533468 left out for the footprints); only the reported gene set changes from the
2,521 genes of 022 to the 5,795 selected mRNAs (039), and Benjamini-Hochberg is applied over that set. The translational-
efficiency layer of 023 is not repeated (the question is mRNA expression). Why: the user asked how many mRNAs change
expression over time, how many change their footprint profile (Gse141013ProfileChange_058.py), and how the two overlap.
Output: Gse141013ExpressionChange_058.csv (gene x layer x contrast), .log. Env: WSL micromamba ks2059.
The docstring of 023 follows.

Gse141013DifferentialExpression_023 â€” are the 2,527 genes with a reliable ribosome load differentially expressed
after irradiation, and do U251 and U343 respond differently?

Genes: the 2,527 genes of 022 (>= 1 footprint per codon in every sample, reliable RpfRNA: no histones or H3 variants,
readthrough, unnamed loci or pseudogene-like paralogs; RNA TPM >= 10 in every sample; median RpfRNA in the 1st-99th
percentile). DESeq2 (pydeseq2 0.5.4) is fitted on all genes with at least 10 counts, so that dispersions are estimated
from the whole transcriptome; results are reported and Benjamini-Hochberg adjusted over the 2,527 genes only.

Three layers, both cell lines in one model (the pipeline's RiboRnaDE_TE.py fits each cell line separately and has no
cell-line interaction):
  rna   salmon gene counts (GSE141013RnaCounts.tsv), design ~ group, group = cell line x timepoint (6 levels)
  ribo  in-CDS footprint counts (counts_rawRPF_U251/U343.tsv), design ~ group; SRR10533468 left out (low-quality
        library, 016)
  te    RNA and footprint counts in one matrix, design ~ assay + group + assay:group (as in the pipeline); the
        change in translational efficiency is (ribo_Tx - ribo_T0) - (rna_Tx - rna_T0)
Contrasts per layer: T1 vs T0 and T24 vs T0 in each cell line, and the interaction (U343 response - U251 response)
for T1 and T24. Counts are not summed between replicates; DESeq2 models each sample.

Input:  RiboSeq/GSE141013/results/GSE141013RnaCounts.tsv, counts_rawRPF_U251.tsv, counts_rawRPF_U343.tsv,
        GSE141013RiboRnaMatch.tsv; RiboSeq/KS2059RNASeq/ref/tx2gene.tsv; Gse141013PauseDepthBound_022.csv (gene set);
        Gse141013GenomeProfiles_006.csv (ENSG of each gene)
Output: Gse141013DifferentialExpression_023.csv (one row per gene x layer x contrast: log2FC, lfcSE, p, padj over the
        gene set). Env: WSL `micromamba run -n ks2059 python Gse141013DifferentialExpression_023.py`.
"""
import os, warnings
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

ROOT = "Ribomodel"
RES = f"{ROOT}/RiboSeq/GSE141013/results"
HERE = f"{ROOT}/Nox4tRNAAnalyses"
OUT = f"{HERE}/Gse141013ExpressionChangeAllGenes_062.csv"
DROP = {"SRR10533468"}

match = pd.read_csv(f"{RES}/GSE141013RiboRnaMatch.tsv", sep="\t")
grp_rna = {r.run_accession_rna: f"{r.cell_line}_{r.timepoint}" for r in match.itertuples()}
grp_ribo = {r.run_accession_ribo: f"{r.cell_line}_{r.timepoint}" for r in match.itertuples() if r.run_accession_ribo not in DROP}

rna = pd.read_csv(f"{RES}/GSE141013RnaCounts.tsv", sep="\t").set_index("ENSG")
rna = rna[[c for c in rna.columns if c in grp_rna]].fillna(0).round().astype(int)
ribo = pd.concat([pd.read_csv(f"{RES}/counts_rawRPF_{l}.tsv", sep="\t").set_index("ENSG").drop(columns="SYMBOL")
                  for l in ["U251", "U343"]], axis=1)
ribo = ribo[[c for c in ribo.columns if c in grp_ribo]].fillna(0).round().astype(int)

# gene set: symbols of 022 -> ENSG (006; genes with one ENSG only)
g22 = pd.read_csv(f"{HERE}/Gse141013GroupTables_039Selection.csv").query("selected").gene   # 058: the 5,795 selected mRNAs
s6 = pd.read_csv(f"{HERE}/Retired001To035/Gse141013GenomeProfiles_006.csv", usecols=["gene", "ENSG"]).drop_duplicates("gene").set_index("gene")
ens = s6.ENSG.reindex(g22).dropna(); ens = ens[~ens.str.contains(";")]
sym_of = dict(zip(ens.values, ens.index))
print(f"{len(g22)} genes in the set, {len(ens)} with one ENSG; RNA samples {rna.shape[1]}, Ribo samples {ribo.shape[1]}", flush=True)

GROUPS = ["U251_T0", "U251_T1", "U251_T24", "U343_T0", "U343_T1", "U343_T24"]
lab = {g: f"g{i}_{g}" for i, g in enumerate(GROUPS)}          # alphabetical order = U251_T0 reference


def fit(counts, meta, design):
    keep = counts.sum(axis=1) >= 10
    dds = DeseqDataSet(counts=counts.loc[keep].T, metadata=meta.loc[counts.columns], design=design, quiet=True,
                       refit_cooks=True)
    dds.deseq2()
    return dds


def result(dds, vec, layer, contrast):
    st = DeseqStats(dds, contrast=np.asarray(vec, float), quiet=True); st.summary()
    r = st.results_df.dropna(subset=["log2FoldChange"])
    return pd.DataFrame(dict(gene=[SYM.get(e, e) for e in r.index], ENSG=r.index, layer=layer, contrast=contrast,
                             baseMean=r.baseMean, log2FC=r.log2FoldChange, lfcSE=r.lfcSE, p=r.pvalue))


rows = []
T2G_ = pd.read_csv(f"{ROOT}/RiboSeq/KS2059RNASeq/ref/tx2gene.tsv", sep="	", header=None, names=["tx", "ensg", "sym"])
SYM = dict(zip(T2G_.ensg.str.split(".").str[0], T2G_.sym)); SYM.update({k: v for k, v in zip(T2G_.ensg, T2G_.sym)})
for layer, counts, grp in [("rna", rna, grp_rna)]:
    meta = pd.DataFrame({"group": [lab[grp[c]] for c in counts.columns]}, index=counts.columns)
    dds = fit(counts, meta, "~group")
    c = lambda g: dds.cond(group=lab[g])                                              # noqa: E731
    for cl in ["U251", "U343"]:
        for tp in ["T1", "T24"]:
            rows.append(result(dds, c(f"{cl}_{tp}") - c(f"{cl}_T0"), layer, f"{cl}_{tp}vsT0"))
    for tp in ["T1", "T24"]:
        rows.append(result(dds, (c(f"U343_{tp}") - c("U343_T0")) - (c(f"U251_{tp}") - c("U251_T0")), layer,
                           f"interaction_{tp}"))
    print(f"{layer} fitted", flush=True)

d = pd.concat(rows, ignore_index=True)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


d["padj"] = np.nan
for key, x in d.groupby(["layer", "contrast"]):
    ok = x.p.notna(); d.loc[x.index[ok], "padj"] = bh(x.p[ok].values)
d.to_csv(OUT, index=False)
print("\ngenes with padj < 0.05 (up / down):")
for (layer, con), x in d.groupby(["layer", "contrast"], sort=False):
    s = x[x.padj < 0.05]
    print(f"  {layer:4s} {con:17s} {len(s):5d}  ({int((s.log2FC > 0).sum())} / {int((s.log2FC < 0).sum())}) of {len(x)}")
