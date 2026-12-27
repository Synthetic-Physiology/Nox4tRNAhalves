"""071: absolute scale of the KS2064 proteome from housekeeping proteins, and the ribosome scale k from two routes.

Why (user, 2026-09-28): the histone proteomic ruler (070) fails for KS2064 (histones 1.1-1.3 % of the MS signal instead of
2-4 %), so the absolute scale is taken from housekeeping proteins; k (ribosomes per mRNA, N = k x RpfRNA_cov) is then checked
by a second, independent route, the number of ribosomes per cell; both for the KS2064 control and Nox4 cells (user), and
route 2 also for HeLa and U251.
Housekeeping proteins, chosen without KS2064: proteins quantified in A-431, U-2 OS and U-251 MG (Lundberg et al. 2010) and in
  HeLa (Hein et al. 2015) and U2OS (Beck et al. 2011) with (1) sd of log10 abundance across the three Lundberg lines in the
  lowest 20 %, (2) |log10 HeLa / U2OS copies| in the lowest 20 %, (3) HeLa copies at or above the median of these proteins.
Scale: per KS2064 condition, factor = median over the housekeeping proteins of (reference copies / KS2064 ruler copies from
  070), for HeLa (Hein) and U2OS (Beck) as references; the protein mass per cell follows as ruler mass x factor.
Route 1 (gene by gene): the 070 k_needed per profile x factor, median per gene over the condition's three profiles.
Route 2 (ribosome count): ribosomes per cell = median copies of the core ribosomal proteins (RPL*, RPS*, RPLP0-2, RPSA;
  paralogs RPL3L, RPL10L, RPL39L, RPS4Y1/2, RPL36AL, RPL26L1, RPL7L1, RPS27L, RPL22L1 excluded); k = ribosomes x active fraction
  (0.65-0.87, HeLa polysome fraction in growth, Duncan & Hershey 1985) / mRNAs per cell (200,000, Bionumbers BNID 109916;
  range 100,000-500,000).
Data (local copies, see Nox4tRNAMethods.md): Literature/Hein2015Cell163TableS3.xlsx; Literature/PaxDb61Human/9606/ (Lundberg
  A431 / U2OS / U251MG, Beck U2OS; PaxDb 6.1 ppm); PaxDb ppm x 2.92e9 molecules per cell (the summed Hein HeLa copies);
  KS2059TranslationRateCheck_070.csv (KS2064 ruler copies and the per-profile check); KS2059GenomeProfiles_047.csv.gz (codons).
Outputs: ProteinScaleRibosomeCount_071.csv (kind housekeeping / scale / route1 / route2), .log.
"""
import numpy as np, pandas as pd, re, zipfile, os
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; LIT = f"{A}/Literature"; OUT = f"{A}/ProteinScaleRibosomeCount_071"
TOT, NA, ACTIVE, MRNA = 2.92e9, 6.02214076e23, (0.65, 0.87), (100000, 200000, 500000)
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


for f in ("A431_cellline_Lundberg_2010", "U2OS_cellline_Lundberg_2010", "U251MG_cellline_Lundberg_2010", "Cellline_U2OS_Beck_2011"):
    if not os.path.exists(f"{LIT}/PaxDb61Human/9606/9606-{f}.txt"):
        zipfile.ZipFile(f"{LIT}/PaxDb61Human9606.zip").extract(f"9606/9606-{f}.txt", f"{LIT}/PaxDb61Human")
rd = lambda f: pd.read_csv(f"{LIT}/PaxDb61Human/9606/9606-{f}.txt", sep="\t", comment="#", header=None, names=["gene", "s", "ppm"]).drop_duplicates("gene").set_index("gene").ppm
a431, l2os, l251, beck = rd("A431_cellline_Lundberg_2010"), rd("U2OS_cellline_Lundberg_2010"), rd("U251MG_cellline_Lundberg_2010"), rd("Cellline_U2OS_Beck_2011")
h = pd.read_excel(f"{LIT}/Hein2015Cell163TableS3.xlsx", sheet_name="HeLa proteome")
h = h.assign(gene=h["Gene.name"].astype(str).str.split(";")).explode("gene"); h["c"] = pd.to_numeric(h["Copy.number"], errors="coerce")
hela = h.sort_values("Razor+unique.peptides", ascending=False).drop_duplicates("gene").set_index("gene").c
u2os = beck * TOT / 1e6
u251 = (beck * l251 / l2os * TOT / 1e6).replace([np.inf, -np.inf], np.nan)
L = pd.concat([a431, l2os, l251], axis=1, keys=["a431", "u2os", "u251"]).dropna(); L = L[(L > 0).all(axis=1)]
cv = np.log10(L).std(axis=1)
ref = pd.concat([hela, u2os], axis=1, keys=["hela", "u2os"]).dropna(); ref = ref[(ref > 0).all(axis=1)]
dv = np.abs(np.log10(ref.hela / ref.u2os))
cand = pd.concat([cv.rename("sd_log10_lundberg"), dv.rename("abs_log10_hela_u2os"), ref.hela.rename("hela_copies"), ref.u2os.rename("u2os_copies")], axis=1).dropna()
hk = cand[(cand.sd_log10_lundberg <= cand.sd_log10_lundberg.quantile(.2)) & (cand.abs_log10_hela_u2os <= cand.abs_log10_hela_u2os.quantile(.2))
          & (cand.hela_copies >= cand.hela_copies.median())]
say(f"housekeeping proteins: {len(hk)} of {len(cand)} candidates (quantified in all five references)")
rows = [dict(kind="housekeeping", gene=g, **r) for g, r in hk.iterrows()]
d = pd.read_csv(f"{A}/KS2059TranslationRateCheck_070.csv", low_memory=False)
pr = d[d.kind == "protein"].set_index("gene")
cod = pd.read_csv(f"{A}/KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "n_codons"]).drop_duplicates("gene").set_index("gene").n_codons
RP = re.compile(r"^(RPL\d+A?|RPS\d+A?|RPLP[012]|RPSA|RPS27A|RPL36A|RPS4X)$")
PAR = {"RPL3L", "RPL10L", "RPL39L", "RPS4Y1", "RPS4Y2", "RPL36AL", "RPL26L1", "RPL7L1", "RPS27L", "RPL22L1"}


def ribosomes(copies):
    c = copies[[g for g in copies.index if isinstance(g, str) and RP.match(g) and g not in PAR]].dropna(); c = c[c > 0]
    return c.median(), c.quantile(.25), c.quantile(.75), len(c)


def route2(name, copies):
    r, q1, q3, n = ribosomes(copies)
    o = dict(kind="route2", cells=name, ribosomal_proteins=n, ribosomes_per_cell=r, ribosomes_q25=q1, ribosomes_q75=q3)
    for act in ACTIVE:
        for m in MRNA:
            o[f"k_active{act}_mRNA{m}"] = r * act / m
    rows.append(o)
    say(f"route 2, {name}: {n} core ribosomal proteins, ribosomes per cell {r:.2e} (quartiles {q1:.2e}-{q3:.2e}); k at 200,000 mRNAs "
        f"{r * ACTIVE[0] / 2e5:.1f}-{r * ACTIVE[1] / 2e5:.1f} (active {ACTIVE[0]}-{ACTIVE[1]}); range {r * ACTIVE[0] / 5e5:.1f}-{r * ACTIVE[1] / 1e5:.1f} for 500,000-100,000 mRNAs")


route2("HeLa (Hein 2015)", hela)
route2("U251 (Beck U2OS x Lundberg U251/U2OS)", u251)
for cond, col in (("control", "copies_control"), ("Nox4", "copies_nox4")):
    c = pr[col].dropna(); c = c[c > 0]
    mass = (c * (cod.reindex(c.index) - 1) * 110.0).sum() / NA * 1e12
    fac = {}
    for rn, refc in (("HeLa", hela), ("U2OS", u2os)):
        j = pd.concat([c, refc], axis=1, keys=["ks", "ref"]).loc[lambda x: x.index.isin(hk.index)].dropna()
        lr = np.log10(j.ref / j.ks); fac[rn] = 10 ** lr.median()
        rows.append(dict(kind="scale", condition=cond, reference=rn, proteins=len(j), factor=fac[rn], sd_log10=lr.std(),
                         ruler_mass_pg=mass, scaled_mass_pg=mass * fac[rn]))
        say(f"{cond}: scale to {rn}: {len(j)} proteins, factor {fac[rn]:.3f} (single proteins x{10 ** lr.std():.1f}) -> {mass * fac[rn]:.0f} pg per cell (ruler {mass:.0f} pg)")
    x = d[(d.kind == "profile") & (d.condition == cond) & d.ksp_need.notna()]
    for rn, f in fac.items():
        for v in (5.6, 3.5):
            kg = x.groupby("gene")[f"k_needed_v{v}"].median() * f; r = x.groupby("gene")[f"ratio_v{v}"].median() * f
            rows.append(dict(kind="route1", condition=cond, reference=rn, speed=v, genes=len(kg), k_needed_median=kg.median(),
                             k_needed_q25=kg.quantile(.25), k_needed_q75=kg.quantile(.75), share_k444_insufficient=(r > 1).mean()))
            say(f"   route 1, {rn} scale, {v} codons/s: k needed per gene median {kg.median():.1f} ({kg.quantile(.25):.1f}-{kg.quantile(.75):.1f}); "
                f"k 4.44 insufficient in {(r > 1).mean():.0%} of {len(kg)} genes")
    route2(f"HEK293 {cond} (KS2064, housekeeping scale to HeLa)", c * fac["HeLa"])
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
log.close()
