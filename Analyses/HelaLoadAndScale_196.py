"""196 - ribosome load per gene and library for the nine HeLa H2O2 libraries (0, 1, 8 h; replicates 1-3) and the HeLa
ribosome scale (k) by route 1, so that the per-codon fits on FUCHS have a number of ribosomes (N = k x RpfRNA_cov).

Why (user 2026-12-18, decision to fit the HeLa H2O2 libraries per codon): the 183 profile table left the ribosome load per
RNA coverage (RpfRNA) and the RNA transcripts per million (RNA_TPM) empty, so no load exists for HeLa. The RNA coverage
peak per gene came from 195 (single-end read span from the CIGAR). This analysis joins the two and then repeats, for HeLa,
the translation-rate check that fixed the scale for U251 (069) and HEK293 (070).

Method, unchanged from 070 except for the inputs and the constants named below:
  footprints per gene and library = sum of the per-codon profile from codon 16 on (rawRPF_codon_profile of 183; SKIP = 16
    as in 048, so the start peak and the first codons are excluded);
  load (RpfRNA_cov) = (footprints / sum of footprints) / (RNA peak / sum of RNA peaks) within the library pair, the pair
    being the Ribo-seq and RNA-seq library of the same replicate and time point (the 183 match table has no RNA accession,
    so the pairing is made by replicate and time point, which is unambiguous);
  mRNA copies per cell (M) = RNA_TPM x 200,000 / 1e6; 200,000 mRNAs per cell, Bionumbers identifier (BNID) 109916, range
    100,000-500,000, the same value used for U251 and HEK293 (069, 070);
  protein copies per cell (P) = HeLa copies of Hein et al. 2015, Cell 163:712, Table S3 - the native proteome of these
    cells, not a transfer from another cell line as U251 needed;
  protein half-life (t_half) = median human half-life of Mathieson et al. 2018, Nat Commun 9:689, Supplementary Data 2,
    good quality only, fallback the mouse half-life of Schwanhaeusser et al. 2011;
  needed protein production (ksp_need) = P (ln2 / t_half + ln2 / TDIV) / M, proteins per mRNA per hour;
  possible flux without drop-off (J0) = N v / codons with N = K x RpfRNA_cov and elongation speed v = 3.5 (Yan 2016) or
    5.6 codons/s (Ingolia 2011); needed ribosome scale k_needed = K x ksp_need / J0.
  HeLa doubling time (TDIV) = 39 h, the midpoint of the Cellosaurus range for HeLa (CVCL_0030): 1.3 days (31 h, PubMed
    29156801) and about 48 h (DSMZ ACC-57). The same midpoint rule gave 27 h for HEK293 (24-30 h, CVCL_0045) and 24 h for
    U251. The run also reports k_needed at 31 h and at 48 h, because the choice is a midpoint of a wide range.
  K = 4.44, the reference scale of 069/070; it cancels in k_needed = K x ratio and only sets the units of N here.
Route 2 for HeLa is already done in 071 (2.24e6 ribosomes per cell from the core ribosomal proteins, active fraction
0.65-0.87, 200,000 mRNAs -> k 7.3-9.7) and is only quoted in the log for the comparison, not recomputed.

Outputs: HelaLoadAndScale_196.csv (kind load / route1 / summary), HelaLoadAndScale_196.log.
Env: Windows python (pandas, numpy, scipy, openpyxl, xlrd).
"""
import os, numpy as np, pandas as pd
from scipy.stats import spearmanr

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
LIT = f"{A}/Literature"
COV = f"{A}/HelaRnaCoverage_195"
TX2GENE = "Ribomodel/RiboSeq/KS2059RNASeq/ref/tx2gene.tsv"
OUT = f"{A}/HelaLoadAndScale_196"

SKIP = 16                       # P-site codons 0..15 excluded, as in 048
K = 4.44                        # reference ribosome scale of 069/070
TDIV = 39.0                     # HeLa doubling time, h (midpoint of Cellosaurus 31 h and 48 h)
TDIV_ALT = (31.0, 48.0)         # the two ends of that range
MTOT = 200000                   # mRNAs per cell, BNID 109916
SPEEDS = (3.5, 5.6)             # codons/s
HOURS = (0, 1, 8)               # the 4 h point is excluded (user 2026-12-18)

log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


say(f"196 HeLa load and ribosome scale; SKIP={SKIP}, K={K}, TDIV={TDIV} h, mRNAs/cell={MTOT}, speeds {SPEEDS}")

# ---------------- footprints from codon 16 on, per gene and Ribo library
say("reading HelaH2o2Profiles_183.csv.gz ...")
prof = pd.read_csv(f"{A}/HelaH2o2Profiles_183.csv.gz",
                   usecols=["gene", "principal_ENST", "principal_complete", "n_codons", "timepoint",
                            "replicate", "run_ribo", "gene_psites_cds", "zero_frac", "rawRPF_codon_profile"])
prof["hour"] = prof.timepoint.astype(str).str.extract(r"(\d+)").astype(int)
prof = prof[prof.hour.isin(HOURS)].copy()
prof["footprints"] = [np.asarray(p.split(","), float)[SKIP:].sum() for p in prof.rawRPF_codon_profile]
prof = prof.drop(columns="rawRPF_codon_profile")
say(f"183 profiles: {prof.gene.nunique()} genes x {prof.run_ribo.nunique()} Ribo libraries = {len(prof)} rows "
    f"({prof.hour.nunique()} time points {sorted(prof.hour.unique())}, replicates {sorted(prof.replicate.unique())})")

# ---------------- RNA coverage peak per gene and RNA library (195), paired by replicate and time point
rows = []
for rep in sorted(prof.replicate.unique()):
    for h in HOURS:
        lib = f"Total_RNA_H2O2_Rep{rep}_{h}hr"
        t = pd.read_csv(f"{COV}/{lib}.tsv", sep="\t")
        t["replicate"], t["hour"], t["rna_library"] = rep, h, lib
        rows.append(t)
cov = pd.concat(rows, ignore_index=True)
say(f"195 coverage: {cov.gene.nunique()} genes x 9 RNA libraries = {len(cov)} rows")

# ---------------- gene-level RNA transcripts per million from the 195 salmon runs
t2g = pd.read_csv(TX2GENE, sep="\t", header=None, names=["tx", "ensg", "sym"]).set_index("tx").sym
rows = []
for rep in sorted(prof.replicate.unique()):
    for h in HOURS:
        lib = f"Total_RNA_H2O2_Rep{rep}_{h}hr"
        q = pd.read_csv(f"{COV}/{lib}_salmon/quant.sf", sep="\t", usecols=["Name", "TPM"])
        q["gene"] = t2g.reindex(q.Name.str.split(".").str[0]).values
        g = q.dropna(subset=["gene"]).groupby("gene", as_index=False).TPM.sum()
        g["replicate"], g["hour"] = rep, h
        rows.append(g)
tpm = pd.concat(rows, ignore_index=True).rename(columns={"TPM": "RNA_TPM"})
say(f"salmon: {tpm.gene.nunique()} genes with a gene-level RNA_TPM")

# ---------------- the load per gene and library pair
d = prof.merge(cov[["gene", "replicate", "hour", "rna_library", "reads", "peak", "p95", "mean"]],
               on=["gene", "replicate", "hour"], how="inner") \
        .merge(tpm, on=["gene", "replicate", "hour"], how="left")
say(f"joined: {d.gene.nunique()} genes, {len(d)} gene x library rows")
usable = d[(d.peak > 0) & (d.footprints > 0)].copy()
say(f"with footprints and RNA peak both > 0: {usable.gene.nunique()} genes, {len(usable)} rows "
    f"(dropped {len(d) - len(usable)}: no footprints {int(((d.footprints == 0) & (d.peak > 0)).sum())}, "
    f"no RNA peak {int((d.peak == 0).sum())})")
usable["RpfRNA_cov"] = usable.groupby(["replicate", "hour"], group_keys=False).apply(
    lambda x: (x.footprints / x.footprints.sum()) / (x.peak / x.peak.sum()))
usable["pileup"] = (usable.reads >= 20) & (usable.peak >= 0.8 * usable.reads)
say(f"single-position RNA pile-ups flagged (reads >= 20 and peak >= 0.8 x reads): "
    f"{int(usable.pileup.sum())} rows, {usable.loc[usable.pileup, 'gene'].nunique()} genes")
for (rep, h), x in usable.groupby(["replicate", "hour"]):
    say(f"  Rep{rep} {h} h: {len(x)} genes, load median {x.RpfRNA_cov.median():.3f}, "
        f"quartiles {x.RpfRNA_cov.quantile(.25):.3f}-{x.RpfRNA_cov.quantile(.75):.3f}, max {x.RpfRNA_cov.max():.1f}")

# reproducibility of the load between the three replicates, per time point
for h in HOURS:
    w = usable[usable.hour == h].pivot_table(index="gene", columns="replicate", values="RpfRNA_cov")
    w = w.dropna()
    pairs = [(a, b) for i, a in enumerate(w.columns) for b in w.columns[i + 1:]]
    rs = [spearmanr(w[a], w[b])[0] for a, b in pairs]
    say(f"  load Spearman between replicates at {h} h ({len(w)} genes): " + ", ".join(f"{a}-{b} {r:.3f}" for (a, b), r in zip(pairs, rs)))

# ---------------- route 1: the ribosome scale HeLa needs to make its own proteome
hein = pd.read_excel(f"{LIT}/Hein2015Cell163TableS3.xlsx", sheet_name="HeLa proteome")
hein = hein.assign(gene=hein["Gene.name"].astype(str).str.split(";")).explode("gene")
hein["copies"] = pd.to_numeric(hein["Copy.number"], errors="coerce")
hein = hein.sort_values("Razor+unique.peptides", ascending=False).drop_duplicates("gene").set_index("gene").copies
say(f"Hein 2015 HeLa proteome: {hein.notna().sum()} genes with a copy number, total {hein.sum():.2e} molecules per cell")

mat = pd.read_excel(f"{LIT}/Mathieson2018NatCommun9_MOESM5.xlsx", sheet_name="protein half lives high qual")
hl_cols = [c for c in mat.columns if c.endswith("half_life") and "Mouse" not in c]
mat["t_half"] = pd.concat([pd.to_numeric(mat[c], errors="coerce").where(
    mat[c.replace("half_life", "dataQual")].astype(str) == "good") for c in hl_cols], axis=1).median(axis=1)
mat = mat.dropna(subset=["t_half"]).assign(gene=mat.gene_name.astype(str).str.upper()).drop_duplicates("gene").set_index("gene").t_half
sch = pd.read_excel(f"{LIT}/MOESM304_ESM.xls")
sch = sch.assign(gene=sch["Gene Names"].astype(str).str.split(";")).explode("gene")
sch["gene"] = sch.gene.str.upper()
thcol = [c for c in sch.columns if str(c).startswith("Protein half-life average")][0]
sch = pd.to_numeric(sch.drop_duplicates("gene").set_index("gene")[thcol], errors="coerce")
say(f"half-lives: Mathieson human {mat.notna().sum()}, Schwanhaeusser mouse fallback {sch.notna().sum()}")

u = usable.copy()
G = u.gene.astype(str).str.upper()
u["protein_copies"] = hein.reindex(u.gene).values
u["t_half_h"] = mat.reindex(G).values
u["t_half_source"] = "Mathieson 2018 human"
miss = ~np.isfinite(u.t_half_h)
u.loc[miss, "t_half_h"] = sch.reindex(G[miss]).values
u.loc[miss & np.isfinite(u.t_half_h), "t_half_source"] = "Schwanhaeusser 2011 mouse"
u.loc[~np.isfinite(u.t_half_h), "t_half_source"] = ""
u["mRNA_copies"] = u.RNA_TPM * MTOT / 1e6
u["codons"] = u.n_codons - 1
u["ribosomes_N"] = K * u.RpfRNA_cov


def ksp_at(tdiv):
    ok = np.isfinite(u.protein_copies) & np.isfinite(u.t_half_h) & (u.mRNA_copies > 0)
    return np.where(ok, u.protein_copies * (np.log(2) / u.t_half_h + np.log(2) / tdiv) / u.mRNA_copies, np.nan)


u["ksp_need"] = ksp_at(TDIV)
for v in SPEEDS:
    J0 = np.where(u.codons > 0, u.ribosomes_N * v / u.codons * 3600, np.nan)
    u[f"J0_v{v}"] = J0
    u[f"ratio_v{v}"] = u.ksp_need / np.where(J0 > 0, J0, np.nan)
    u[f"k_needed_v{v}"] = K * u[f"ratio_v{v}"]

complete = u[np.isfinite(u.ksp_need) & np.isfinite(u[f"k_needed_v{SPEEDS[0]}"])]
say(f"route 1 coverage: {len(u)} rows, protein {int(np.isfinite(u.protein_copies).sum())}, "
    f"half-life {int(np.isfinite(u.t_half_h).sum())}, RNA_TPM > 0 {int((u.mRNA_copies > 0).sum())}, "
    f"complete {len(complete)} rows / {complete.gene.nunique()} genes")

summary = []
for v in SPEEDS:
    c = complete[f"k_needed_v{v}"]
    cn = complete.loc[~complete.pileup, f"k_needed_v{v}"]
    say(f"  k needed at {v} codons/s: median {c.median():.2f} (quartiles {c.quantile(.25):.2f}-{c.quantile(.75):.2f}), "
        f"without the RNA pile-up genes median {cn.median():.2f} ({cn.quantile(.25):.2f}-{cn.quantile(.75):.2f}), "
        f"{len(cn)} rows")
    summary.append(dict(kind="summary", what=f"k_needed_v{v}", tdiv_h=TDIV, n=len(c), median=c.median(),
                        q25=c.quantile(.25), q75=c.quantile(.75), median_no_pileup=cn.median()))
for tdiv in TDIV_ALT:
    u2 = ksp_at(tdiv)
    for v in SPEEDS:
        J0 = np.where(u.codons > 0, u.ribosomes_N * v / u.codons * 3600, np.nan)
        kk = K * u2 / np.where(J0 > 0, J0, np.nan)
        kk = kk[np.isfinite(kk)]
        say(f"  doubling {tdiv} h, {v} codons/s: k needed median {np.median(kk):.2f}")
        summary.append(dict(kind="summary", what=f"k_needed_v{v}", tdiv_h=tdiv, n=len(kk), median=float(np.median(kk))))

say("route 2 for HeLa (071, not recomputed): 2.24e6 ribosomes per cell, active fraction 0.65-0.87, "
    "200,000 mRNAs -> k 7.3-9.7")

# ---------------- output
load_out = u.drop(columns=[c for c in u.columns if c.startswith("J0_v")]).assign(kind="load")
pd.concat([load_out, pd.DataFrame(summary)], ignore_index=True).to_csv(f"{OUT}.csv.tmp", index=False)
os.replace(f"{OUT}.csv.tmp", f"{OUT}.csv")
say(f"wrote {OUT}.csv: {len(load_out)} load rows, {len(summary)} summary rows")
log.close()
