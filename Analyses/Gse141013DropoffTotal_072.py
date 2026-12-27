"""072: drop-off totals per measured RPF profile for the per-codon fits of the 292 U251 genes (T0, T24).

Why (user, 2026-09-28: go on with GSE141013 U251 T0 vs T24, find a solution to get the determinants per RPF profile, use the
protein data): one measured RPF profile cannot separate drop-off from the elongation rates. The total drop-off of each
profile is therefore set from two independent sources, each with its uncertainty, and passed to the fit (067, DSTART067 = file).
End part (codons 30 to the last sense codon): from the profile itself (user, 2026-09-27): footprints per codon in the last 150
  sense codons (the last one left out) against codons 30-179 (below 360 codons: the last and the first third of codons
  30..n-2); D_end = max(0, -ln ratio), standard error sqrt(1/a + 1/b) from the two window counts.
Total (all codons): from the protein need (069, protein source U251 = Beck 2011 U2OS x Lundberg 2010 U251/U2OS): the ratio
  r = needed / possible proteins per mRNA and hour at k = 6.2 and 3.5 codons/s; survival S solves S ln(1/S)/(1-S) = r (S = 1 for
  r >= 1); D_total = -ln S. k 6.2 and 3.5 codons/s: the two routes to k meet there for U251 (071: gene-by-gene need 6.2 at
  3.5 codons/s; ribosome count 6.2-8.3); 3.5 codons/s is the human measurement (Yan et al. 2016, U2OS, 3.0-3.5). Uncertainty:
  the protein inputs are uncertain by about a factor of 4 (Lundberg vs Beck, single proteins), so S_low / S_high use r / 4 and
  r x 4.
Conflict rule: the end loss from the profile may not exceed the most drop-off the protein data allow, D_max = -ln S_low (from
  r / 4); where it does, the decline of footprints after codon 30 is more than lost ribosomes can explain and is left to the
  elongation rates: D_end_used = min(D_end, D_max). Without protein data D_end_used = D_end.
Reliability rule (2026-09-28, after the pilot selection showed e.g. ATRX: U251 estimate 2,182 copies, HeLa 13,450, which alone
  would impose a 96 % start loss; with the central value 37 % of profiles got a start loss above 0.5): the protein-based
  values are used only for genes whose U251 and HeLa protein copies agree within a factor of 2, and the start part uses the
  conservative end of the protein uncertainty, the least loss the protein data require (S_high, from 4 r). Elsewhere the start
  part is not determined (none) and the end part is not capped.
Start part (codons 0-29): D_start = max(0, -ln S_high - D_end_used). Profiles without protein data: D_start not determined (none);
  the fit then uses 0 for the start part and records it as not determined.
Outputs: Gse141013DropoffTotal_072.csv (one row per profile: gene, group, replicate, D_end, D_end_se, r, S_protein, S_low,
  S_high, D_total, D_start, source), .log.
"""
import numpy as np, pandas as pd
from scipy.optimize import brentq
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; OUT = f"{A}/Gse141013DropoffTotal_072"
K_OLD, K_NEW, V = 4.44, 6.2, 3.5
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


def surv(r):
    if not np.isfinite(r) or r <= 0:
        return np.nan
    return 1.0 if r >= 1 else brentq(lambda s: s * np.log(1 / s) / (1 - s) - r, 1e-9, 1 - 1e-12)


genes = [l.strip() for l in open(f"{A}/Gse141013PerCodonFit_067Genes.txt") if l.strip()]
p = pd.read_csv(f"{A}/Retired001To035/Gse141013GenomeProfiles_006.csv.gz",
                usecols=["gene", "principal_complete", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
p = p[p.principal_complete & p.gene.isin(genes) & (p.cell_line == "U251") & p.timepoint.isin(["T0", "T24"])]
chk = pd.read_csv(f"{A}/Gse141013TranslationRateCheck_069.csv", low_memory=False)
both = chk[chk.kind == "profile"]
pu = both[both.protein_source == "U251"].groupby("gene").protein_copies_HeLa.first()
ph = both[both.protein_source == "HeLa"].groupby("gene").protein_copies_HeLa.first()
AGREE = set((np.abs(np.log10(pu / ph)) <= np.log10(2)).loc[lambda x: x].index)
chk = chk[(chk.kind == "profile") & (chk.protein_source == "U251")].set_index(["gene", "timepoint", "replicate"])
rows = []
for g, t, rep, v in zip(p.gene, p.timepoint, p.replicate, p.rawRPF_codon_profile):
    x = np.asarray(v.split(","), float); L = len(x) - 1; x = x[:L]
    if L - 1 >= 360:
        a, b = x[30:180], x[L - 151:L - 1]
    else:
        n3 = max((L - 1 - 30) // 3, 1); a, b = x[30:30 + n3], x[L - 1 - n3:L - 1]
    if a.sum() > 0 and b.sum() > 0:
        rb = b.mean() / a.mean(); D_end = max(0.0, -np.log(rb)); se = float(np.sqrt(1 / a.sum() + 1 / b.sum()))
    else:
        D_end, se = 0.0, np.nan
    key = (g, t, int(rep))
    r = chk[f"ratio_v{V}"].get(key, np.nan) * K_OLD / K_NEW if (key in chk.index and g in AGREE) else np.nan
    S, Slo, Shi = surv(r), surv(r / 4), surv(r * 4)
    D_tot = -np.log(S) if np.isfinite(S) else np.nan
    D_max = -np.log(Slo) if np.isfinite(Slo) else np.inf
    D_end_used = min(D_end, D_max)
    D_start = max(0.0, -np.log(Shi) - D_end_used) if np.isfinite(Shi) else np.nan
    rows.append(dict(gene=g, group=f"U251_{t}", replicate=int(rep), codons=L, D_end=D_end, D_end_se=se, ratio_protein=r, S_protein=S,
                     S_low=Slo, S_high=Shi, D_total=D_tot, D_max_protein=D_max, D_end_used=D_end_used, D_start=D_start, protein_sources_agree=g in AGREE,
                     source="U251 protein (069), U251 and HeLa agree within 2x" if np.isfinite(D_tot) else "none"))
df = pd.DataFrame(rows).sort_values(["gene", "group", "replicate"])
df.to_csv(f"{OUT}.csv", index=False)
ok = df[df.source != "none"]
say(f"profiles {len(df)} ({df.gene.nunique()} genes); genes with U251 and HeLa protein agreeing within 2x: {len(AGREE & set(genes))}; "
    f"profiles with a protein-based total {len(ok)} ({ok.gene.nunique()} genes)")
say(f"end loss (codon 30 on): median D {df.D_end.median():.3f}, loss {1 - np.exp(-df.D_end.median()):.3f}; zero in {(df.D_end == 0).mean():.0%}")
say(f"protein-based survival: median {ok.S_protein.median():.2f}; S = 1 (no room for drop-off) in {(ok.S_protein >= 1).mean():.0%}; "
    f"uncertainty (x4 on the protein) median range {ok.S_low.median():.2f}-{ok.S_high.median():.2f}")
say(f"end loss capped by the protein maximum in {(ok.D_end > ok.D_max_protein).mean():.0%} of profiles with protein data")
say(f"start loss D_start: median {ok.D_start.median():.3f}; > 0 in {(ok.D_start > 0).mean():.0%}; end loss larger than the protein total "
    f"(D_end > D_total) in {(ok.D_end > ok.D_total).mean():.0%}")
log.close()
