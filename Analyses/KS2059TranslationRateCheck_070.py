"""070: protein copies per cell for KS2064 (proteomic ruler) and the translation-rate check for KS2059 (HEK293).

Why (user, 2026-09-27): no quantitative proteome exists for U343, so the translation-rate check of 069 is done on the own
HEK293 data: KS2064 (DIA-NN proteome, 3 control + 3 Nox4 runs) with KS2059 (Ribo-seq and RNA-seq, 3 + 3). It tests the
ribosome scale k (N = k x RpfRNA_cov) and the room for drop-off with protein data measured in the same cells.
Protein copies (Wisniewski et al. 2014, Mol Cell Proteomics 13:3497, "proteomic ruler", full text read 2026-09-27): per run,
  copies_i = (MS signal_i / summed MS signal of all histone-derived peptides) x DNA mass per cell x N_A / molar mass_i.
  MS signal: summed Precursor.Normalised of the precursors with global and run q-value <= 0.01; a protein uses only the
  precursors assigned to that gene alone; the histone signal uses every precursor mapped to a histone gene (H1, H2A, H2B,
  H3, H4 families), shared or not, each counted once. DNA per HEK293 cell: 6.5 pg per diploid human cell (Wisniewski) x 64/46
  (hypotriploid, modal chromosome number 64; ATCC CRL-1573) = 9.04 pg. Molar mass: codons of the principal CDS (047) x 110 Da.
  Conditions: s01-s03 control, s04-s06 Nox4 (NOX4 protein only in s04-s06); the pairing of protein runs with Ribo/RNA
  libraries is not recorded, so the protein value per gene and condition is the mean of the three runs.
Check of the copies: against HeLa (Hein et al. 2015, Table S3), Spearman and median ratio over shared genes.
Translation-rate check per KS2059 profile (as 069): ksp_need = P (ln2 / t_half + ln2 / 27 h) / M; M = RNA_TPM x 200,000 / 1e6;
  HEK293 doubling 24-30 h (Cellosaurus CVCL_0045: CLS ~30 h, DSMZ 24-30 h) -> 27 h; t_half = median human half-life
  (Mathieson 2018), fallback mouse (Schwanhaeusser 2011); N = k x RpfRNA_cov with RpfRNA_cov = (footprints / sum) / (RNA
  peak / sum) within the library pair (048; footprints from codon 16 on); J0 = N v / codons; v 3.5 and 5.6 codons/s.
Outputs: KS2059TranslationRateCheck_070.csv (kind protein / profile / summary), .log.
"""
import numpy as np, pandas as pd, re
from scipy.optimize import brentq
from scipy.stats import spearmanr
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; LIT = f"{A}/Literature"; OUT = f"{A}/KS2059TranslationRateCheck_070"
K, TDIV, MTOT, SPEEDS = 4.44, 27.0, 200000, (3.5, 5.6)
DNA_PG = 6.5 * 64 / 46; NA = 6.02214076e23
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


# ---------------- KS2064 proteomic ruler
d = pd.read_parquet("R/KS2064/report.parquet",
                    columns=["Run", "Precursor.Id", "Genes", "Precursor.Normalised", "Q.Value", "Global.Q.Value"])
d = d[(d["Q.Value"] <= 0.01) & (d["Global.Q.Value"] <= 0.01) & d["Precursor.Normalised"].gt(0)].copy()
d["sample"] = d.Run.str.extract(r"_(s0\d)_")[0]
HIST = re.compile(r"^(H1-\d|H1F|H2A|H2B|H3C|H3-|H3F|H4C|H4-|H4F|HIST)")
d["is_hist"] = d.Genes.astype(str).str.split(";").apply(lambda gs: any(HIST.match(g) for g in gs))
hist = d[d.is_hist].drop_duplicates(["Run", "Precursor.Id"]).groupby("sample")["Precursor.Normalised"].sum()
tot = d.drop_duplicates(["Run", "Precursor.Id"]).groupby("sample")["Precursor.Normalised"].sum()
single = d[~d.Genes.astype(str).str.contains(";")]
sig = single.groupby(["sample", "Genes"])["Precursor.Normalised"].sum().unstack(0)
prof = pd.read_csv(f"{A}/KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "n_codons", "timepoint", "replicate", "RNA_TPM"])
codons = prof.drop_duplicates("gene").set_index("gene").n_codons
mw = (codons - 1) * 110.0                                              # Da, principal CDS without the stop codon
copies = sig.div(hist, axis=1) * DNA_PG * 1e-12 * NA
copies = copies.div(mw.reindex(copies.index), axis=0).dropna(how="all")
say(f"KS2064: histone share of the MS signal per run {', '.join(f'{s} {hist[s] / tot[s]:.3f}' for s in sorted(hist.index))} "
    f"(Wisniewski: 0.021-0.040 in four cell lines); DNA per cell {DNA_PG:.2f} pg; proteins with copies {copies.notna().any(axis=1).sum()}")
ctl, nox = copies[["s01", "s02", "s03"]].mean(axis=1), copies[["s04", "s05", "s06"]].mean(axis=1)
say(f"total protein molecules per cell: control {copies[['s01','s02','s03']].sum().mean():.2e}, Nox4 {copies[['s04','s05','s06']].sum().mean():.2e} "
    f"(HeLa, Hein: 2.92e9)")
hein = pd.read_excel(f"{LIT}/Hein2015Cell163TableS3.xlsx", sheet_name="HeLa proteome")
hein = hein.assign(gene=hein["Gene.name"].astype(str).str.split(";")).explode("gene")
hein["copies"] = pd.to_numeric(hein["Copy.number"], errors="coerce")
hein = hein.sort_values("Razor+unique.peptides", ascending=False).drop_duplicates("gene").set_index("gene").copies
j = pd.concat([ctl, hein], axis=1, keys=["hek", "hela"]).dropna(); j = j[(j > 0).all(axis=1)]
say(f"check against HeLa (Hein 2015): {len(j)} genes, Spearman {spearmanr(j.hek, j.hela)[0]:.2f}, median ratio HEK293 / HeLa {np.median(j.hek / j.hela):.2f}")
rows = [dict(kind="protein", gene=g, copies_control=ctl.get(g, np.nan), copies_nox4=nox.get(g, np.nan)) for g in copies.index]

# ---------------- translation-rate check per KS2059 profile
mat = pd.read_excel(f"{LIT}/Mathieson2018NatCommun9_MOESM5.xlsx", sheet_name="protein half lives high qual")
hl_cols = [c for c in mat.columns if c.endswith("half_life") and "Mouse" not in c]
mat["t_half"] = pd.concat([pd.to_numeric(mat[c], errors="coerce").where(mat[c.replace("half_life", "dataQual")].astype(str) == "good") for c in hl_cols], axis=1).median(axis=1)
mat = mat.dropna(subset=["t_half"]).assign(gene=mat.gene_name.astype(str).str.upper()).drop_duplicates("gene").set_index("gene").t_half
sch = pd.read_excel(f"{LIT}/MOESM304_ESM.xls")
sch = sch.assign(gene=sch["Gene Names"].astype(str).str.split(";")).explode("gene"); sch["gene"] = sch.gene.str.upper()
thcol = [c for c in sch.columns if str(c).startswith("Protein half-life average")][0]
sch = pd.to_numeric(sch.drop_duplicates("gene").set_index("gene")[thcol], errors="coerce")
pk = pd.read_csv(f"{A}/KS2059PeakVsFootprints_048.csv", low_memory=False)
pk = pk[(pk.kind == "gene") & pk.peak.gt(0) & pk.footprints.gt(0)].copy()
pk["RpfRNA_cov"] = pk.groupby(["timepoint", "replicate"], group_keys=False).apply(lambda x: (x.footprints / x.footprints.sum()) / (x.peak / x.peak.sum()))
tpm = prof.set_index(["gene", "timepoint", "replicate"]).RNA_TPM
sets = pd.read_csv(f"{A}/KS2059ChangedSets_059.csv")
fitset = set(sets[sets.profile_within | sets.profile_pairing].gene)       # the 370 mRNAs of the KS2059 fits (a first version took all 2,118 listed genes)


def survival(r):
    if not np.isfinite(r) or r <= 0:
        return np.nan
    return 1.0 if r >= 1 else brentq(lambda s: s * np.log(1 / s) / (1 - s) - r, 1e-9, 1 - 1e-12)


for _, t in pk.iterrows():
    g, cond, rep = t.gene, t.timepoint, int(t.replicate); G = str(g).upper()
    P = (nox if cond == "Nox4" else ctl).get(g, np.nan)
    th = mat.get(G, np.nan); src = "Mathieson 2018 human"
    if not np.isfinite(th):
        th, src = sch.get(G, np.nan), "Schwanhaeusser 2011 mouse"
    tp = tpm.get((g, cond, rep), np.nan); M = tp * MTOT / 1e6
    L = codons.get(g, np.nan) - 1; N = K * t.RpfRNA_cov
    ksp = P * (np.log(2) / th + np.log(2) / TDIV) / M if (np.isfinite(P) and np.isfinite(th) and M > 0) else np.nan
    o = dict(kind="profile", gene=g, condition=cond, replicate=rep, in_fit_set=g in fitset, codons=L, protein_copies=P, t_half_h=th,
             t_half_source=src, RNA_TPM=tp, mRNA_copies=M, RpfRNA_cov=t.RpfRNA_cov, ribosomes_N=N, ksp_need=ksp)
    for v in SPEEDS:
        J0 = N * v / L * 3600 if L > 0 else np.nan; r = ksp / J0 if J0 and J0 > 0 else np.nan
        o[f"J0_v{v}"] = J0; o[f"ratio_v{v}"] = r; o[f"k_needed_v{v}"] = K * r; o[f"survival_v{v}"] = survival(r)
    rows.append(o)
df = pd.DataFrame(rows); pr = df[(df.kind == "profile") & df.ksp_need.notna()]
say(f"profiles with complete data: {len(pr)} ({pr.gene.nunique()} genes; in the 370-mRNA fit set {pr[pr.in_fit_set].gene.nunique()})")
summ = []
for sub, name in [(pr, "all genes"), (pr[pr.in_fit_set], "370 fit set")] + [(pr[pr.condition == c], f"all genes, {c}") for c in ("control", "Nox4")] + [(pr[pr.in_fit_set & (pr.condition == c)], f"370 fit set, {c}") for c in ("control", "Nox4")]:
    for v in SPEEDS:
        r = sub[f"ratio_v{v}"]; kn = sub[f"k_needed_v{v}"]
        s = dict(kind="summary", subset=name, speed=v, profiles=len(sub), ratio_median=r.median(), ratio_q25=r.quantile(.25), ratio_q75=r.quantile(.75),
                 share_ratio_above1=(r > 1).mean(), k_needed_median=kn.median(), k_needed_q25=kn.quantile(.25), k_needed_q75=kn.quantile(.75),
                 survival_median=sub[f"survival_v{v}"].median())
        summ.append(s)
        say(f"{name}, {v} codons/s: needed / possible without drop-off median {s['ratio_median']:.2f} ({s['ratio_q25']:.2f}-{s['ratio_q75']:.2f}); "
            f"k 4.44 insufficient in {s['share_ratio_above1']:.0%}; k needed median {s['k_needed_median']:.1f} ({s['k_needed_q25']:.1f}-{s['k_needed_q75']:.1f}); "
            f"allowed survival median {s['survival_median']:.2f}")
pd.concat([df, pd.DataFrame(summ)], ignore_index=True).to_csv(f"{OUT}.csv", index=False)
log.close()
