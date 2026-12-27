"""048 stage B: the 038 per-gene comparison for KS2059 (HEK293, Nox4 and control, 3 + 3 pairs): the peak of the RNA
fragment-coverage profile against the footprints on the same mRNA, per condition, replicates kept separate. The code is
the 038 stage D script with KS2059 inputs; the column timepoint holds the condition.

RNA peak: maximum over the principal transcript of the fragment coverage from the recomputed RNA alignments
(KS2059RnaCoverage_048/<run_rna>.tsv, column peak). Footprints: P-sites in the CDS of the same principal transcript
in the paired Ribo run (KS2059GenomeProfiles_047.csv.gz, rawRPF_codon_profile), without P-site codons 0-15
(cycloheximide start peak). Pairing: KS2059RiboRnaMatch_047.tsv.
Per gene and replicate: ratio = footprints / peak (same direction as k, ribosomes per mRNA).
Outputs: KS2059PeakVsFootprints_048.csv (kind gene: one row per gene x replicate; kind replicate: summary per
replicate with fit and ratio statistics), .log.
"""
import numpy as np, pandas as pd
from scipy import stats

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
G = "Ribomodel/RiboSeq/GSE141013"
OUT = f"{A}/KS2059PeakVsFootprints_048"
SKIP = 16                                                   # P-site codons 0..15 excluded
log = open(f"{OUT}.log", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


match = pd.read_csv(f"{A}/KS2059RiboRnaMatch_047.tsv", sep="\t")
prof = pd.read_csv(f"{A}/KS2059GenomeProfiles_047.csv.gz",
                   usecols=["gene", "principal_ENST", "principal_complete", "run_ribo", "rawRPF_codon_profile"])
prof["footprints"] = [np.asarray(p.split(","), float)[SKIP:].sum() for p in prof.rawRPF_codon_profile]
prof = prof.drop(columns="rawRPF_codon_profile")

genes, reps = [], []
for _, m in match.iterrows():
    c = pd.read_csv(f"{A}/KS2059RnaCoverage_048/{m.run_accession_rna}.tsv", sep="\t")
    p = prof[prof.run_ribo == m.run_accession_ribo]
    j = c.merge(p, left_on=["gene", "ENST"], right_on=["gene", "principal_ENST"], how="inner")
    j = j[j.principal_complete]
    both = j[(j.peak > 0) & (j.footprints > 0)].copy()
    both["ratio"] = both.footprints / both.peak
    lx, ly = np.log10(both.peak), np.log10(both.footprints)
    f = stats.linregress(lx, ly)
    rep = dict(kind="replicate", cell_line=m.cell_line, timepoint=m.timepoint, replicate=int(m.replicate),
               run_rna=m.run_accession_rna, run_ribo=m.run_accession_ribo, genes_joined=len(j), genes_used=len(both),
               genes_no_footprints=int(((j.footprints == 0) & (j.peak > 0)).sum()), genes_no_rna=int((j.peak == 0).sum()),
               slope=f.slope, intercept=f.intercept, r2=f.rvalue ** 2, spearman=stats.spearmanr(both.peak, both.footprints)[0],
               ratio_mean=both.ratio.mean(), ratio_median=both.ratio.median(),
               ratio_weighted=both.footprints.sum() / both.peak.sum(),
               ratio_mean_peak10=both[both.peak >= 10].ratio.mean(), ratio_median_peak10=both[both.peak >= 10].ratio.median())
    reps.append(rep)
    both = both.assign(kind="gene", cell_line=m.cell_line, timepoint=m.timepoint, replicate=int(m.replicate),
                       run_rna=m.run_accession_rna, run_ribo=m.run_accession_ribo)
    genes.append(both[["kind", "cell_line", "timepoint", "replicate", "run_rna", "run_ribo", "gene", "ENST", "length",
                       "fragments", "peak", "footprints", "ratio"]])
    say(f"{m.cell_line} {m.timepoint} rep {int(m.replicate)} ({m.run_accession_rna}/{m.run_accession_ribo}): "
        f"{len(both)} genes (no footprints {rep['genes_no_footprints']}, no RNA {rep['genes_no_rna']}); "
        f"log-log slope {f.slope:.2f} R2 {f.rvalue**2:.2f} Spearman {rep['spearman']:.2f}; footprints/peak mean "
        f"{rep['ratio_mean']:.2f} median {rep['ratio_median']:.2f} weighted {rep['ratio_weighted']:.2f}")
res = pd.concat([pd.DataFrame(reps), pd.concat(genes)], ignore_index=True)
res.to_csv(f"{OUT}.csv", index=False)
r = pd.DataFrame(reps)
say("per group (median over replicates):")
say(r.groupby(["cell_line", "timepoint"])[["slope", "r2", "ratio_mean", "ratio_median", "ratio_weighted"]].median()
    .round(2).to_string())
log.close()
