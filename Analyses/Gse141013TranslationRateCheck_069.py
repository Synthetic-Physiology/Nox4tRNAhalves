"""069: translation-rate check of the ribosome number and the drop-off, for the 292 U251 genes (T0 and T24).

Why (user, 2026-09-27: "think about the biology"; "collect as many data as needed"): one measured RPF profile cannot separate
drop-off from the elongation rates. Protein amounts give an outside constraint: at steady state, the proteins made per mRNA
per hour (the flux of ribosomes at the stop codon) must replace the proteins lost by degradation and by dilution at division.
Data (all per gene symbol):
  Protein copies per cell, two sources: (1) HeLa, Hein et al. 2015, Cell 163:712, Table S3 "HeLa proteome"
    (Literature/Hein2015Cell163TableS3.xlsx), per gene the protein group with the most razor+unique peptides; (2) U251
    (added 2026-09-27; user: find protein data for U251): Beck et al. 2011 (Mol Syst Biol 7:549) U2OS absolute abundance x the
    ratio U-251 MG / U-2 OS of Lundberg et al. 2010 (Mol Syst Biol 6:450, triple SILAC of A-431, U-2 OS, U-251 MG), both as
    PaxDb 6.1 ppm files (Literature/PaxDb61Human/), ppm x 2.92e9 protein molecules per cell (the sum of the Hein HeLa copies).
    Check: Lundberg U2OS vs Beck U2OS Spearman 0.79, single proteins off by a factor ~4 (sd of log10 ratio 0.61); Lundberg
    U251 vs U2OS Spearman 0.95, so the ratio is the precise part.
  Protein half-life: Mathieson et al. 2018, Nat Commun 9:689, Supplementary Data 2, sheet "protein half lives high qual",
    human B cells, NK cells, hepatocytes, monocytes (two replicates each), values with dataQual "good", median (hours).
    Fallback: Schwanhaeusser et al. 2011, Nature 473:337, Table S3 (mouse NIH3T3, same symbol case-insensitive).
  mRNA copies per cell: RNA_TPM of the same GSE141013 sample (039) x total mRNAs per cell / 1e6; total 200,000 per typical
    mammalian cell (Bionumbers BNID 109916), range 100,000-500,000.
  Division: U-251 MG doubling 23-24 h (Cellosaurus CVCL_0021: 23 h, 24 h, 23.8 h) -> 24 h.
  Ribosomes per mRNA: N = k x RpfRNA_cov (k 4.44, as in 067), footprints from codon 16 on.
  Elongation speed: 3.5 codons/s (Yan et al. 2016, U2OS, 3.0-3.5) and 5.6 codons/s (Ingolia et al. 2011, mouse ES cells).
Per profile (gene x time point x replicate; one value per profile, replicates not pooled):
  needed production per mRNA  ksp_need = P x (ln2 / t_half + ln2 / 24 h) / M          [proteins per mRNA per hour]
  flux without drop-off       J0 = N x v / (codons) x 3600                            [ribosomes per mRNA per hour]
  ratio r = ksp_need / J0: r > 1 means N ribosomes cannot deliver the protein even without any drop-off (k too low for this
  gene, or HeLa has more of the protein than U251); r < 1 allows a loss; for drop-off spread along the mRNA the survival S
  solves S ln(1/S) / (1 - S) = r. k_needed = k x r is the scale at which no drop-off is needed.
Check of the formula: the mouse data of Schwanhaeusser give ksp_need = 176/h for Epb41l2 against their measured 165/h.
Outputs: Gse141013TranslationRateCheck_069.csv (kind profile / gene / summary), .log.
"""
import numpy as np, pandas as pd
from scipy.optimize import brentq
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; LIT = f"{A}/Literature"; OUT = f"{A}/Gse141013TranslationRateCheck_069"
K, TDIV, MTOT, MTOT_RANGE, SPEEDS = 4.44, 24.0, 200000, (100000, 500000), (3.5, 5.6)
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


genes = [l.strip() for l in open(f"{A}/Gse141013PerCodonFit_067Genes.txt") if l.strip()]
hein = pd.read_excel(f"{LIT}/Hein2015Cell163TableS3.xlsx", sheet_name="HeLa proteome")
hein = hein.assign(gene=hein["Gene.name"].astype(str).str.split(";")).explode("gene")
hein["copies"] = pd.to_numeric(hein["Copy.number"], errors="coerce")
hein = hein.sort_values("Razor+unique.peptides", ascending=False).drop_duplicates("gene").set_index("gene")
mat = pd.read_excel(f"{LIT}/Mathieson2018NatCommun9_MOESM5.xlsx", sheet_name="protein half lives high qual")
hl_cols = [c for c in mat.columns if c.endswith("half_life") and "Mouse" not in c]
vals = []
for c in hl_cols:
    q = c.replace("half_life", "dataQual")
    vals.append(pd.to_numeric(mat[c], errors="coerce").where(mat[q].astype(str) == "good"))
mat["t_half"] = pd.concat(vals, axis=1).median(axis=1)
mat = mat.dropna(subset=["t_half"]).assign(gene=mat.gene_name.astype(str).str.upper()).drop_duplicates("gene").set_index("gene")
rdp = lambda f: pd.read_csv(f"{LIT}/PaxDb61Human/9606/9606-{f}", sep="	", comment="#", header=None, names=["gene", "string", "ppm"]).drop_duplicates("gene").set_index("gene").ppm
TOTAL = pd.to_numeric(pd.read_excel(f"{LIT}/Hein2015Cell163TableS3.xlsx", sheet_name="HeLa proteome")["Copy.number"], errors="coerce").sum()
beck, l2os, l251 = rdp("Cellline_U2OS_Beck_2011.txt"), rdp("U2OS_cellline_Lundberg_2010.txt"), rdp("U251MG_cellline_Lundberg_2010.txt")
u251 = (beck * l251 / l2os * TOTAL / 1e6).replace([np.inf, -np.inf], np.nan).dropna()
u251 = u251[u251 > 0]
sch = pd.read_excel(f"{LIT}/MOESM304_ESM.xls")
sch = sch.assign(gene=sch["Gene Names"].astype(str).str.split(";")).explode("gene")
sch["gene"] = sch.gene.str.upper()
thcol = [c for c in sch.columns if str(c).startswith("Protein half-life average")][0]
kscol = [c for c in sch.columns if str(c).startswith("translation rate constant (ksp) average")][0]
sch = sch.drop_duplicates("gene").set_index("gene")
tab = pd.read_csv(f"{A}/Gse141013GroupTables_039.csv")
tab = tab[tab.principal_complete & tab.gene.isin(genes) & (tab.cell_line == "U251") & tab.timepoint.isin(["T0", "T24"])]


def survival(r):
    if not np.isfinite(r) or r <= 0:
        return np.nan
    if r >= 1:
        return 1.0
    return brentq(lambda s: s * np.log(1 / s) / (1 - s) - r, 1e-9, 1 - 1e-12)


rows = []
for (_, t), SRC in [(r, src) for src in ("HeLa", "U251") for r in tab.iterrows()]:
    g = t.gene; G = g.upper()
    P = hein.copies.get(g, np.nan) if SRC == "HeLa" else u251.get(g, np.nan)
    th, th_src = (mat.t_half.get(G, np.nan), "Mathieson 2018 human")
    if not np.isfinite(th):
        th, th_src = (pd.to_numeric(sch[thcol], errors="coerce").get(G, np.nan), "Schwanhaeusser 2011 mouse")
    M = t.RNA_TPM * MTOT / 1e6
    ksp = P * (np.log(2) / th + np.log(2) / TDIV) / M if (np.isfinite(P) and np.isfinite(th) and M > 0) else np.nan
    N = K * t.RpfRNA_cov; L = t.n_codons - 1
    o = dict(kind="profile", protein_source=SRC, gene=g, timepoint=t.timepoint, replicate=t.replicate, codons=L, protein_copies_HeLa=P, t_half_h=th,
             t_half_source=th_src, RNA_TPM=t.RNA_TPM, mRNA_copies=M, ribosomes_N=N, ksp_need=ksp,
             ksp_mouse_measured=pd.to_numeric(sch[kscol], errors="coerce").get(G, np.nan))
    for v in SPEEDS:
        J0 = N * v / L * 3600; r = ksp / J0 if J0 > 0 else np.nan
        o[f"J0_v{v}"] = J0; o[f"ratio_v{v}"] = r; o[f"k_needed_v{v}"] = K * r; o[f"survival_v{v}"] = survival(r)
        for mt in MTOT_RANGE:
            o[f"ratio_v{v}_M{mt}"] = r * MTOT / mt
    rows.append(o)
df = pd.DataFrame(rows)
summ = []
for SRC in ("HeLa", "U251"):
  d_ = df[df.protein_source == SRC]
  say(f"protein source {SRC}: profiles {len(d_)} of {d_.gene.nunique()} genes; with protein copies {d_.protein_copies_HeLa.notna().mean():.0%}, "
      f"with a half-life {d_.t_half_h.notna().mean():.0%} ({(d_.t_half_source == 'Mathieson 2018 human').mean():.0%} human), complete {d_.ksp_need.notna().mean():.0%}")
  ok = d_[d_.ksp_need.notna()]
  for v in SPEEDS:
      r = ok[f"ratio_v{v}"]; kn = ok[f"k_needed_v{v}"]
      s = dict(kind="summary", protein_source=SRC, speed=v, profiles=len(ok), ratio_median=r.median(), ratio_q25=r.quantile(.25), ratio_q75=r.quantile(.75),
               share_ratio_above1=(r > 1).mean(), k_needed_median=kn.median(), k_needed_q25=kn.quantile(.25), k_needed_q75=kn.quantile(.75),
               survival_median=ok[f"survival_v{v}"].median(),
               share_above1_M100000=(ok[f"ratio_v{v}_M100000"] > 1).mean(), share_above1_M500000=(ok[f"ratio_v{v}_M500000"] > 1).mean())
      summ.append(s)
      say(f"  elongation {v} codons/s: ratio needed / possible without drop-off median {s['ratio_median']:.2f} (quartiles {s['ratio_q25']:.2f}-"
          f"{s['ratio_q75']:.2f}); profiles where k 4.44 cannot deliver the protein even without drop-off {s['share_ratio_above1']:.0%} "
          f"(with 100,000 / 500,000 mRNAs per cell: {s['share_above1_M100000']:.0%} / {s['share_above1_M500000']:.0%}); k needed without "
          f"drop-off median {s['k_needed_median']:.1f} ({s['k_needed_q25']:.1f}-{s['k_needed_q75']:.1f}); survival allowed median {s['survival_median']:.2f}")
ok = df[df.ksp_need.notna()]
e = ok[(ok.gene == "EPB41L2") & (ok.protein_source == "U251")]
say("EPB41L2 (U251 protein): " + "; ".join(f"{r.timepoint} rep {r.replicate}: need {r.ksp_need:.0f}/h, possible {r['J0_v3.5']:.0f}-{r['J0_v5.6']:.0f}/h" for _, r in e.iterrows()))
gene = ok.groupby(["protein_source", "gene"]).agg(codons=("codons", "first"), protein_copies_HeLa=("protein_copies_HeLa", "first"), t_half_h=("t_half_h", "first"),
                              ksp_need_median=("ksp_need", "median"), ratio_v35_median=("ratio_v3.5", "median"), ratio_v56_median=("ratio_v5.6", "median"),
                              k_needed_v56_median=("k_needed_v5.6", "median")).reset_index().assign(kind="gene")
pd.concat([df, gene, pd.DataFrame(summ)], ignore_index=True).to_csv(f"{OUT}.csv", index=False)
log.close()
