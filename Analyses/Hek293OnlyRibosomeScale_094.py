"""094: the ribosome scale k for HEK293 (KS2059) from HEK293 data only, without HeLa.

Why (user 2026-10-06: "we agreed that we use HEK293 and not HeLa. Please check that ... test it and if that needs a rerun, go for
it"): k = 9.5 (083, 085) came from 071, where the absolute scale of the KS2064 proteome was set by housekeeping proteins referenced to
HeLa (Hein 2015) and U2OS (Beck 2011) copies, and route 2 used the HeLa active ribosome fraction (Duncan & Hershey 1985).
HEK293-only scale: the KS2064 histone-ruler copies (070) are scaled so that the protein mass per cell equals the measured protein
mass of HEK293 cells (infrared microscopy, median 105-122 pg, arXiv 2403.18881; middle 113.5 pg), separately for control and Nox4
(ruler mass from the same formula as 071: copies x (codons - 1) x 110 Da). No reference proteome enters.
Route 1 (protein need, gene by gene, 070): k needed per gene = 070 k_needed (ruler scale) x factor; median per gene over the
condition's profiles; at 5.6 and 3.5 codons/s.
Route 2 (ribosome count): ribosomes per cell = median copies of the core ribosomal proteins (071 rule) x factor; k = ribosomes x
active fraction / 200,000 mRNAs per cell. Active fraction: HEK293 value if one is found in the literature (see
Literature/Hek293ActiveRibosomeFraction20261006.md), else the HeLa range 0.65-0.87, stated as the remaining outside value.
k rule (as 071/083): one k for both conditions, the median of the route-1 gene-level k needed at 5.6 codons/s over both conditions,
checked against the route-2 range. The same rule is also applied to the old HeLa/U2OS scale for comparison.
Outputs: Hek293OnlyRibosomeScale_094.csv (kind scale, route1, route2, decision), .log.
"""
import os, re, sys
import numpy as np, pandas as pd
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); OUT = "Hek293OnlyRibosomeScale_094"
NA = 6.02214076e23; MASS = (105.0, 113.5, 122.0); MRNA = 2e5
ACTIVE = tuple(float(x) for x in os.environ.get("ACTIVE094", "0.65,0.87").split(",")); ACT_SRC = os.environ.get("ACTSRC094", "HeLa, Duncan & Hershey 1985")
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


d = pd.read_csv("KS2059TranslationRateCheck_070.csv", low_memory=False); pr = d[d.kind == "protein"].set_index("gene")
cod = pd.read_csv("KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "n_codons"]).drop_duplicates("gene").set_index("gene").n_codons
o71 = pd.read_csv("ProteinScaleRibosomeCount_071.csv"); old = o71[o71.kind == "scale"].groupby("condition").factor.mean().to_dict()
RP = re.compile(r"^(RPL\d+A?|RPS\d+A?|RPLP[012]|RPSA|RPS27A|RPL36A|RPS4X)$")
PAR = {"RPL3L", "RPL10L", "RPL39L", "RPS4Y1", "RPS4Y2", "RPL36AL", "RPL26L1", "RPL7L1", "RPS27L", "RPL22L1"}
rows = []; kn = {"HEK293 mass": [], "HeLa/U2OS (071)": []}
say(f"active fraction for route 2: {ACTIVE[0]}-{ACTIVE[1]} ({ACT_SRC}); mRNAs per cell {MRNA:,.0f}")
for cond, col in (("control", "copies_control"), ("Nox4", "copies_nox4")):
    c = pr[col].dropna(); c = c[c > 0]
    mass = (c * (cod.reindex(c.index) - 1) * 110.0).sum() / NA * 1e12
    fac = {m: m / mass for m in MASS}
    rows.append(dict(kind="scale", condition=cond, ruler_mass_pg=mass, factor_105pg=fac[105.0], factor_113pg=fac[113.5], factor_122pg=fac[122.0], factor_071_hela_u2os_mean=old[cond]))
    say(f"{cond}: ruler mass {mass:.0f} pg; HEK293-mass factor {fac[113.5]:.4f} ({fac[105.0]:.4f}-{fac[122.0]:.4f}) against the 071 HeLa/U2OS factor {old[cond]:.4f}")
    x = d[(d.kind == "profile") & (d.condition == cond) & d.ksp_need.notna()]
    for v in (5.6, 3.5):
        base = x.groupby("gene")[f"k_needed_v{v}"].median()
        for lab, f in (("HEK293 mass", fac[113.5]), ("HeLa/U2OS (071)", old[cond])):
            kg = base * f
            rows.append(dict(kind="route1", condition=cond, scale=lab, speed=v, genes=len(kg), k_needed_median=kg.median(), q25=kg.quantile(.25), q75=kg.quantile(.75)))
            if v == 5.6:
                kn[lab].append(kg)
            say(f"   route 1, {lab} scale, {v} codons/s: k needed per gene median {kg.median():.2f} ({kg.quantile(.25):.1f}-{kg.quantile(.75):.1f}), {len(kg)} genes")
    rp = c[[g for g in c.index if isinstance(g, str) and RP.match(g) and g not in PAR]]; rib = rp.median()
    for lab, f in (("HEK293 mass", fac[113.5]), ("HeLa/U2OS (071)", old[cond])):
        r = rib * f
        rows.append(dict(kind="route2", condition=cond, scale=lab, ribosomal_proteins=len(rp), ribosomes_per_cell=r, k_low=r * ACTIVE[0] / MRNA, k_high=r * ACTIVE[1] / MRNA))
        say(f"   route 2, {lab} scale: {len(rp)} core ribosomal proteins, ribosomes per cell {r:.3e}; k {r * ACTIVE[0] / MRNA:.2f}-{r * ACTIVE[1] / MRNA:.2f}")
dec = {}
for lab, ks in kn.items():
    k = pd.concat(ks).median(); dec[lab] = k
    r2 = [r for r in rows if r["kind"] == "route2" and r["scale"] == lab]
    lo, hi = min(r["k_low"] for r in r2), max(r["k_high"] for r in r2)
    rows.append(dict(kind="decision", scale=lab, k_pooled_median_5p6=k, k_rounded=round(k, 1), route2_low=lo, route2_high=hi, within_route2=lo <= k <= hi))
    say(f"k rule, {lab}: median of route-1 k needed over both conditions at 5.6 codons/s {k:.2f} -> {round(k, 1)}; route 2 range {lo:.2f}-{hi:.2f}; within: {lo <= k <= hi}")
knew = round(dec["HEK293 mass"], 1)
say(f"decision: k used so far 9.5; HEK293-only k {knew}; {'rerun needed' if knew != 9.5 else 'no rerun needed'}")
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False); log.close()
