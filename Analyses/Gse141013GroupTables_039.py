"""039: group tables and the selection of well-loaded mRNAs (GSE141013, six groups, replicates separate).

Per gene and sample (principal transcript with complete CDS, CDS >= 100 codons):
  footprints_all / footprints = P-sites in the CDS, all codons / without P-site codons 0-15 (cycloheximide start peak)
  fp_per_codon = footprints / (n_codons - 16)
  RNA: peak, mean coverage and fragments on the same principal transcript (038), TPM and rawRPF_CPM (006)
  RpfRNA = rawRPF_CPM / RNA_TPM (as before); RpfRNA_cov = (footprints / sum footprints) / (peak / sum peak) within the
  sample pair (footprints on the same transcript as the RNA peak), both relative, ~1 on average by construction.
Well loaded (user, 2026-09-24): in a group, every replicate thinned to the group's shallowest replicate (for that gene)
  still has >= 1 footprint per codon on average, i.e. min over replicates of fp_per_codon >= 1. An mRNA well loaded in
  any group is taken into all six groups (selection = union).
Outputs: Gse141013GroupTables_039.csv (one row per gene x sample), Gse141013GroupTables_039Selection.csv (one row per
  gene: min fp_per_codon per group, well-loaded flags, selected), .log.
"""
import numpy as np, pandas as pd

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
G = "Ribomodel/RiboSeq/GSE141013"
OUT = f"{A}/Gse141013GroupTables_039"
SKIP, MINLEN = 16, 100
log = open(f"{OUT}.log", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


match = pd.read_csv(f"{G}/results/GSE141013RiboRnaMatch.tsv", sep="\t")
p = pd.read_csv(f"{A}/Retired001To035/Gse141013GenomeProfiles_006.csv.gz",
                usecols=["gene", "principal_ENST", "principal_complete", "n_codons", "run_ribo", "run_rna", "cell_line",
                         "timepoint", "replicate", "rawRPF_CPM", "RNA_TPM", "RpfRNA", "rawRPF_codon_profile"])
p = p[p.principal_complete & (p.n_codons >= MINLEN)].copy()
prof = [np.asarray(s.split(","), float) for s in p.rawRPF_codon_profile]
p["footprints_all"] = [a.sum() for a in prof]
p["footprints"] = [a[SKIP:].sum() for a in prof]
p["fp_per_codon"] = p.footprints / (p.n_codons - SKIP)
p = p.drop(columns="rawRPF_codon_profile")
rows = []
for _, m in match.iterrows():
    c = pd.read_csv(f"{A}/Gse141013RnaCoverage_038/{m.run_accession_rna}.tsv", sep="\t")
    x = p[p.run_ribo == m.run_accession_ribo].merge(c[["gene", "ENST", "peak", "mean", "fragments"]],
                                                     left_on=["gene", "principal_ENST"], right_on=["gene", "ENST"],
                                                     how="left").drop(columns="ENST")
    x = x.rename(columns={"peak": "rna_peak", "mean": "rna_mean", "fragments": "rna_fragments"})
    ok = (x.rna_peak > 0) & (x.footprints > 0)
    x["RpfRNA_cov"] = np.where(ok, (x.footprints / x.footprints[ok].sum()) / (x.rna_peak / x.rna_peak[ok].sum()), np.nan)
    rows.append(x)
t = pd.concat(rows, ignore_index=True)
t.to_csv(f"{OUT}.csv", index=False)
say("gene x sample rows:", len(t), "genes:", t.gene.nunique(), "samples:", t.run_ribo.nunique())

t["group"] = t.cell_line + "_" + t.timepoint
mn = t.pivot_table(index="gene", columns="group", values="fp_per_codon", aggfunc="min")
nrep = t.groupby("group").replicate.nunique()
sel = mn.add_prefix("min_fp_per_codon_")
for gname in mn.columns:
    sel[f"well_loaded_{gname}"] = mn[gname] >= 1
sel["n_groups_well_loaded"] = sel[[c for c in sel.columns if c.startswith("well_loaded_")]].sum(axis=1)
sel["selected"] = sel.n_groups_well_loaded > 0
sel = sel.join(t.drop_duplicates("gene").set_index("gene")[["principal_ENST", "n_codons"]])
sel.reset_index().to_csv(f"{OUT}Selection.csv", index=False)
for gname in mn.columns:
    say(f"{gname} ({nrep[gname]} replicates): well loaded {int(sel[f'well_loaded_{gname}'].sum())} genes")
say("well loaded in all six groups:", int((sel.n_groups_well_loaded == 6).sum()))
say("selected (well loaded in at least one group, taken into all six):", int(sel.selected.sum()))
s = sel[sel.selected]
say("selected CDS length codons median %d (IQR %d-%d)" % (s.n_codons.median(), s.n_codons.quantile(.25), s.n_codons.quantile(.75)))
log.close()
