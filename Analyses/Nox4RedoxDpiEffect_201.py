"""201 — Figure 5 of manuscript V05, reworked: is the difference between Nox4 overexpression and Nox4 overexpression + DPI an effect of DPI itself?

Question (user 2026-12-21): "You mentioned several times that there was a basic effect of DPI alone. Maybe it is better to show DPI-control in a
figure against Nox4-Nox4+DPI? ... I suggest we show some selected genes and then a plot like the ones you made for the Nox4 H2O2 correlation."
Her reading of the design (2026-12-20, comment [155] in V05b): Nox4 overexpression + DPI is the control; an effect of Nox4 activity is
Nox4 overexpression - (Nox4 overexpression + DPI) different from 0.

Data: BIAM switch redox proteome of HEK-tet-Nox4 cells (Loewe et al. 2019; MaxQuant proteinGroups LFQ, n = 5 cultures per group):
C = uninduced control (ethanol), N4 = Nox4 overexpression (tetracycline 24 h), D = Nox4 overexpression + DPI (3 uM, 3 h). There is no group
with DPI alone, so "DPI - control" is (Nox4 overexpression + DPI) - control. Values are log2 LFQ intensities of the captured proteins, not
corrected for protein amount (no amount was measured with DPI). Same filters and tests as 171: reverse, contaminant and site-only hits
removed, zero = missing, >= 3 values per group, Welch t-test, Benjamini-Hochberg q over all proteins of the contrast.

Per protein, three contrasts: y = N4 - D, x = D - C, and N4 - C = x + y (the distance from the line y = -x).
Both axes contain the mean of the D group with opposite sign. Counting noise in that one mean alone pulls the points along y = -x, so the
correlation of x and y is negative even without any biology. Expected correlation from the shared group alone, per protein set:
r0 = -mean(vD) / sqrt(mean(vN + vD) * mean(vD + vC)), v = variance of the group mean (s^2 / n). The observed correlation is reported
next to r0, with a 95 % bootstrap interval over proteins.

Selected proteins (panel a): the proteins that make or rejoin tRNA halves (RNH1, RTCB, DDX1, FAM98B, RNASET2; angiogenin not detected),
the tRNA enzymes of 171 with Welch p < 0.05 in at least one of the three contrasts, and the peroxiredoxins and thioredoxins as the direct
targets of H2O2. Scatter (panel b): all tRNA enzymes of 171 (aminoacyl-tRNA synthetases, tRNA modification, processing and export, tRNA
halves) plus the peroxiredoxins and thioredoxins; the whole proteome is summarised in the log and the csv (kind = summary).

Outputs: Nox4RedoxDpiEffect_201.csv (kind protein / summary), Nox4RedoxDpiEffect_201.log; notebooks _201a, _201b and their PNGs are
written by Nox4RedoxDpiEffectNotebooks_201.py.
Run: python TablesAndScripts/Nox4RedoxDpiEffect_201.py (in Nox4tRNAAnalyses).
"""
import os
import numpy as np, pandas as pd
from scipy.stats import ttest_ind, spearmanr, pearsonr
from statsmodels.stats.multitest import multipletests

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
TXT = "Nox4/Data/ProteomicsRedoxHek293OL22B/Processed/txt"
OUT = "Nox4RedoxDpiEffect_201"
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


# the tRNA sets of 171, unchanged, plus the direct H2O2 targets
SETS = {
    "cytosolic synthetases": ["EPRS", "EPRS1", "IARS", "IARS1", "LARS", "LARS1", "MARS", "MARS1", "QARS", "QARS1", "RARS", "RARS1", "KARS", "KARS1",
                              "DARS", "DARS1", "AIMP1", "AIMP2", "EEF1E1", "AARS", "AARS1", "CARS", "CARS1", "FARSA", "FARSB", "GARS", "GARS1",
                              "HARS", "HARS1", "NARS", "NARS1", "SARS", "SARS1", "TARS", "TARS1", "VARS", "VARS1", "WARS", "WARS1", "YARS", "YARS1"],
    "mitochondrial synthetases": ["AARS2", "CARS2", "DARS2", "EARS2", "FARS2", "HARS2", "IARS2", "LARS2", "MARS2", "NARS2", "PARS2", "RARS2", "SARS2",
                                  "TARS2", "VARS2", "WARS2", "YARS2"],
    "tRNA modification": ["NSUN2", "TRDMT1", "METTL1", "WDR4", "TRMT1", "TRMT112", "TRMT6", "TRMT61A", "TRMT10A", "TRMT5", "TRMT2A", "PUS1", "PUS3",
                          "PUS7", "ELP1", "ELP2", "ELP3", "ELP4", "ELP5", "ELP6", "CTU1", "CTU2", "URM1", "ALKBH8", "TYW1", "TYW3", "LCMT2", "DUS1L",
                          "DUS2", "DUS3L", "ADAT1", "ADAT2", "ADAT3", "QTRT1", "QTRT2", "TRIT1", "CDKAL1", "CDK5RAP1", "MTO1", "GTPBP3", "TRMU",
                          "THUMPD1", "NAT10", "METTL2A", "METTL2B", "METTL6", "METTL8", "ALKBH1", "FTO", "YRDC", "OSGEP", "TP53RK", "TPRKB", "LAGE3"],
    "tRNA processing, export": ["POP1", "POP4", "POP5", "POP7", "RPP14", "RPP21", "RPP25", "RPP30", "RPP38", "RPP40", "ELAC2", "TRNT1", "TSEN2", "TSEN34",
                                "TSEN54", "TSEN15", "CLP1", "SSB", "XPOT", "XPO5"],
    "tRNA halves": ["ANG", "RNH1", "RTCB", "RNASET2", "SLFN13", "DDX1", "FAM98B"],
    "peroxiredoxins, thioredoxins": ["PRDX1", "PRDX2", "PRDX3", "PRDX4", "PRDX5", "PRDX6", "TXN", "TXN2", "TXNRD1", "TXNRD2"],
}
SET_OF = {g: s for s, gs in SETS.items() for g in gs}
HALVES = SETS["tRNA halves"]

p = pd.read_csv(f"{TXT}/proteinGroups.txt", sep="\t", low_memory=False)
p = p[(p.get("Reverse") != "+") & (p.get("Potential contaminant") != "+") & (p.get("Only identified by site") != "+")]
p["gene"] = p["Gene names"].astype(str).str.split(";").str[0].str.upper()
COLS = {g: [f"LFQ intensity {g}{i:02d}" for i in range(1, 6)] for g in ("C", "N4", "D")}
L = np.log2(p[sum(COLS.values(), [])].astype(float).replace(0, np.nan)); L.index = p.gene.values
L = L[~L.index.duplicated() & (L.index != "NAN")]
ok = np.all([L[c].notna().sum(1) >= 3 for c in COLS.values()], axis=0)
L = L[ok]
say(f"proteins with >= 3 values in each of the three groups: {len(L):,}")

R = pd.DataFrame(index=L.index)
for g, c in COLS.items():
    R[f"mean_{g}"] = L[c].mean(1); R[f"vmean_{g}"] = L[c].var(1, ddof=1) / L[c].notna().sum(1)
for name, a, b in (("N4_D", "N4", "D"), ("D_C", "D", "C"), ("N4_C", "N4", "C")):   # name = a - b
    R[name] = R[f"mean_{a}"] - R[f"mean_{b}"]
    R[f"se_{name}"] = np.sqrt(R[f"vmean_{a}"] + R[f"vmean_{b}"])
    pv = ttest_ind(L[COLS[a]], L[COLS[b]], axis=1, equal_var=False, nan_policy="omit").pvalue
    R[f"p_{name}"] = np.asarray(pv); R[f"q_{name}"] = multipletests(R[f"p_{name}"], method="fdr_bh")[1]
R["set"] = R.index.map(SET_OF)
R["in_scatter"] = R.set.notna()
sig_any = (R[["p_N4_D", "p_D_C", "p_N4_C"]] < 0.05).any(axis=1)
R["selected"] = R.set.notna() & (R.index.isin(HALVES) | (sig_any & (R.set != "peroxiredoxins, thioredoxins")) | (R.set == "peroxiredoxins, thioredoxins"))

rows = []
rng = np.random.default_rng(201)


def summarise(name, D):
    x, y = D.D_C.values, D.N4_D.values
    r = pearsonr(x, y)[0]; rs = spearmanr(x, y)[0]
    bs = [pearsonr(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(2000))]
    r0 = -D.vmean_D.mean() / np.sqrt((D.vmean_N4 + D.vmean_D).mean() * (D.vmean_D + D.vmean_C).mean())
    row = dict(kind="summary", group=name, n=len(D), pearson=r, pearson_lo=np.percentile(bs, 2.5), pearson_hi=np.percentile(bs, 97.5), spearman=rs,
               r_shared_group_only=r0,
               sd_N4_D=D.N4_D.std(), sd_D_C=D.D_C.std(), sd_N4_C=D.N4_C.std(),
               **{f"frac_p05_{k}": (D[f"p_{k}"] < 0.05).mean() for k in ("N4_D", "D_C", "N4_C")},
               **{f"n_q05_{k}": int((D[f"q_{k}"] < 0.05).sum()) for k in ("N4_D", "D_C", "N4_C")})
    rows.append(row)
    say(f"{name:32s} n {len(D):5d}  Pearson {r:+.2f} [{row['pearson_lo']:+.2f}, {row['pearson_hi']:+.2f}]  Spearman {rs:+.2f}  "
        f"shared group alone {r0:+.2f}  SD N4-D {row['sd_N4_D']:.2f} D-C {row['sd_D_C']:.2f} N4-C {row['sd_N4_C']:.2f}  "
        f"p<0.05: N4-D {row['frac_p05_N4_D']:.3f} D-C {row['frac_p05_D_C']:.3f} N4-C {row['frac_p05_N4_C']:.3f}  "
        f"q<0.05: {row['n_q05_N4_D']} / {row['n_q05_D_C']} / {row['n_q05_N4_C']}")


say("\nx = (Nox4 OE + DPI) - control, y = Nox4 OE - (Nox4 OE + DPI); N4 - C = x + y")
summarise("whole proteome", R)
summarise("tRNA enzymes + Prx/Trx (panel b)", R[R.in_scatter])
for s in SETS:
    if (R.set == s).sum() >= 3:
        summarise(s, R[R.set == s])

say("\nselected proteins (panel a):")
S = R[R.selected].sort_values(["set", "N4_D"])
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
say(S[["set", "N4_D", "p_N4_D", "q_N4_D", "D_C", "p_D_C", "q_D_C", "N4_C", "p_N4_C", "q_N4_C"]].round(3).to_string())

out = pd.concat([R.reset_index(names="gene").assign(kind="protein"), pd.DataFrame(rows)], ignore_index=True)
out.to_csv(f"{OUT}.csv", index=False)
say(f"\nwritten {OUT}.csv ({len(R):,} proteins, {R.in_scatter.sum()} in the scatter, {R.selected.sum()} selected)")
