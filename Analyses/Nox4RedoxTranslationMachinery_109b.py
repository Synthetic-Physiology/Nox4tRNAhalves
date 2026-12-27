"""109b — Does DPI reverse the Nox4 oxidation of the translation machinery? Both treatments against the same control.

Question (user 2026-10-09): 109a showed Nox4 − control and Nox4 − (Nox4 + DPI). The direct contrast is Nox4 − control next to (Nox4 + DPI) − control.
If DPI reverses the oxidation, (Nox4 + DPI) − control is near 0 where Nox4 − control is positive.
Data: Löwe et al. 2019 redox proteome (BIAM switch, HEK-tet-Nox4, n = 5 per group: control C, Nox4 N4, Nox4 + DPI D), Perseus matrix 34
  (log2 LFQ, imputed). Per protein: mean difference of each treated group to C, SE = sqrt(var1/5 + var2/5), Welch t-test.
Correction for protein amount: the HEK293 total-protein change with Nox4 (limma, Nox4 − control) is subtracted from both contrasts. The protein
  amount with DPI was not measured; DPI does not change the tetracycline-induced Nox4 expression, so the same correction is used (stated in the legend).
Per set: median over proteins ± bootstrap SE (2,000 resamples over proteins); set against all other proteins (Mann-Whitney); within the set,
  N4 − C against D − C paired over proteins (Wilcoxon) = the DPI effect.
Outputs: Nox4RedoxTranslationMachinery_109b.csv (per protein and per set), figure _109b with notebook (plots from the csv).
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind, wilcoxon

os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses/TablesAndScripts")   # the 109 tables and the 109b figure live here
NOX = "Nox4/Data"
m = pd.read_csv(f"{NOX}/ProteomicsRedoxHek293OL22B/Analysis/Perseus-Paper/Matrix34.txt", sep="\t", low_memory=False)
m = m[~m.iloc[:, 0].astype(str).str.startswith("#!")].copy()
grp = {g: [f"{g}0{i}" for i in range(1, 6)] for g in ("C", "D", "N4")}
X = {g: m[c].apply(pd.to_numeric, errors="coerce") for g, c in grp.items()}
red = pd.DataFrame({"gene": m["Gene names"].astype(str).str.upper().str.split(";")})
for t in ("N4", "D"):
    a, c = X[t].values, X["C"].values
    red[f"{t}_C"] = a.mean(1) - c.mean(1)
    red[f"se_{t}_C"] = np.sqrt(a.var(1, ddof=1) / 5 + c.var(1, ddof=1) / 5)
    red[f"p_{t}_C"] = ttest_ind(a, c, axis=1, equal_var=False).pvalue
red = red.explode("gene"); red["gene"] = red.gene.str.strip()
red = red[red.gene.ne("NAN")].drop_duplicates("gene").set_index("gene")

s109 = pd.read_csv("Nox4RedoxTranslationMachinery_109.csv", low_memory=False)
prot = s109[s109.kind == "protein"].set_index("gene")
red = red.join(prot[["protein_KS2064", "set"]])
for t in ("N4", "D"):
    red[f"{t}_C_adj"] = red[f"{t}_C"] - red.protein_KS2064
SETS = {r.set: r.members for r in s109[(s109.kind == "set") & (s109.measure == "ox_N4_C")].itertuples()}
SETS = {s: [x.split(":")[0] for x in str(v).split(";") if ":" in x] for s, v in SETS.items()}
# members in 109 are those with an ox_N4_C value; the gene lists themselves are the same for both contrasts
# Nox4 overexpression against Nox4 overexpression + DPI, per protein: the contrast that tests whether the change needs
# active Nox4 (user 2026-12-16; the figure used to show DPI - control, which answers a different question).
red["N4_D"] = red["N4_C"] - red["D_C"]
red["N4_D_adj"] = red["N4_C_adj"] - red["D_C_adj"]
rng = np.random.default_rng(1); rows = []
for col in ("N4_C_adj", "D_C_adj", "N4_C", "D_C", "N4_D", "N4_D_adj"):
    x = red[col].dropna()
    for s, gs in SETS.items():
        a = x[x.index.isin(gs)]; o = x[~x.index.isin(gs)]
        bs = [np.median(rng.choice(a.values, len(a))) for _ in range(2000)] if len(a) >= 2 else [np.nan]
        rows.append(dict(kind="set", measure=col, set=s, members=";".join(gs), n=len(a), median_set=a.median(), se_median=np.nanstd(bs, ddof=1), median_rest=o.median(),
                         p_vs_rest=mannwhitneyu(a, o).pvalue if len(a) >= 3 else np.nan))
for s, gs in SETS.items():
    q = red[red.index.isin(gs)][["N4_C_adj", "D_C_adj"]].dropna()
    rows.append(dict(kind="set", measure="DPI_effect_paired", set=s, n=len(q), median_set=(q.D_C_adj - q.N4_C_adj).median(),
                     p_vs_rest=wilcoxon(q.N4_C_adj, q.D_C_adj).pvalue if len(q) >= 5 else np.nan))
S = pd.DataFrame(rows)
out = pd.concat([S, red.reset_index().assign(kind="protein")], ignore_index=True)
out.to_csv("Nox4RedoxTranslationMachinery_109b.csv", index=False)
pd.set_option("display.width", 250)
print(S.round(3).to_string(index=False))
print(red.loc[red.index.isin(["PRDX1", "PRDX2", "PRDX3", "PRDX5", "TXN", "RPL4", "EIF5A"]), ["N4_C_adj", "p_N4_C", "D_C_adj", "p_D_C"]].round(3))

PB = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("Nox4RedoxTranslationMachinery_109b.csv", low_memory=False); cm = 1 / 2.54
p = d[d.kind == "protein"]; s = d[d.kind == "set"]
sets = ["peroxiredoxins and thioredoxins (control)", "cytosolic ribosomal proteins", "exit tunnel (uL4, uL22, uL23, uL24, eL39)", "eIF5A and polyamine synthesis",
        "elongation factors", "aminoacyl-tRNA synthetases", "tRNA-modification enzymes", "exit-site factors (NAC, SRP, Sec61)"]
lab = ["peroxiredoxins, thioredoxins\n(positive control)", "cytosolic ribosomal\nproteins", "exit tunnel\n(uL4, uL22, uL23, uL24, eL39)", "eIF5A and polyamine\nsynthesis",
       "elongation factors", "aminoacyl-tRNA\nsynthetases", "tRNA-modification\nenzymes", "exit-site factors\n(NAC, SRP, Sec61)"]
members = {st: s[(s.measure == "N4_C_adj") & (s.set == st)].members.iloc[0].split(";") for st in sets}
fig, ax = plt.subplots(figsize=(8.5 * cm, 7.2 * cm)); rng = np.random.default_rng(1)
cols = {"N4_C_adj": ("#1f77b4", "Nox4 − control", -0.17), "D_C_adj": ("#ff7f0e", "Nox4 + DPI − control", 0.17)}
ax.axvline(0, color="0.6", lw=0.5, ls="--")
for i, st in enumerate(sets):
    g = p[p.gene.isin(members[st])]
    for col, (c, name, off) in cols.items():
        v = g[col].dropna(); ax.scatter(v, i + off + rng.uniform(-0.06, 0.06, len(v)), s=3, lw=0, color=c, alpha=0.35)
        r = s[(s.measure == col) & (s.set == st)].iloc[0]
        ax.errorbar(r.median_set, i + off, xerr=r.se_median, fmt="o", ms=3.2, color=c, mec="k", mew=0.4, elinewidth=0.8, capsize=1.5,
                    label=name if i == 0 else None, zorder=3)
    q = s[(s.measure == "DPI_effect_paired") & (s.set == st)].p_vs_rest.iloc[0]
    ax.text(1.01, i, "n.s." if not np.isfinite(q) else (f"{q:.0e}" if q < 0.01 else f"{q:.2f}"), transform=ax.get_yaxis_transform(), fontsize=6.5, va="center")
ax.text(1.01, -0.85, "p DPI", transform=ax.get_yaxis_transform(), fontsize=6.5, va="center")
ax.set_yticks(range(len(sets))); ax.set_yticklabels(lab, fontsize=6.5); ax.set_ylim(len(sets) - 0.5, -0.6)
ax.set_xlim(-2.2, 2.8); ax.set_xlabel("oxidised cysteine signal, log2 difference to control\n(minus total-protein change)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)
fig.tight_layout(); fig.savefig("Nox4RedoxTranslationMachinery_109b.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(PB, "b", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# Nox4RedoxTranslationMachinery_109b\n", "Oxidised-cysteine signal of translation-machinery proteins with Nox4 and with Nox4 + DPI, both against the uninduced control (BIAM switch, HEK-tet-Nox4, Löwe et al. 2019), minus the total-protein change with Nox4. Small dots: proteins; large dots: set medians ± bootstrap SE; p DPI: Nox4 − control against Nox4 + DPI − control, paired over the proteins of the set (Wilcoxon). Plots from `Nox4RedoxTranslationMachinery_109b.csv` (made by `Nox4RedoxTranslationMachinery_109b.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PB.strip("\n").split("\n")])])
json.dump(nb, open("Nox4RedoxTranslationMachinery_109b.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
