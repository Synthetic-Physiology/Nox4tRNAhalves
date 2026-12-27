"""109 — Does Nox4 oxidise the translation machinery? Redox proteome (BIAM switch, Löwe et al. 2019) and Nox4 proximity (BioID) of HEK293 cells.

Question (user 2026-10-08): what in the Nox4 proteomics could cause the Nox4 elongation pattern of KS2059 (acidic stretches faster, prolines slower)?
Data (read-only, from Nox4/Data):
  OL22B, HEK-tet-Nox4, n = 5 per group: uninduced control (C), tetracycline-induced Nox4 (N4, 24 h), Nox4 + DPI (D). BIAM switch: free thiols blocked
  with NEM, reversibly oxidised thiols reduced with DTT and labelled with biotin-iodoacetamide, streptavidin pull-down, label-free quantification (LFQ).
  The signal is the amount of reversibly oxidised protein (oxidised fraction × protein amount). Perseus matrix of the paper (Matrix34: log2 LFQ,
  ≥ 4 of 5 valid values in one group, missing values imputed, t-tests N4 vs C and N4 vs D).
  Correction for protein amount: oxidation signal (N4 − C) minus the KS2064 total-protein change (Nox4 − control, limma; same cell line, other experiment).
  BioID (Schader 2019), HEK293, SILAC, n = 3: L = BioID ligase alone, M = Nox4-BioID, H = inactive Nox4-BioID. Normalised ratios, log2.
Protein sets: cytosolic ribosomal proteins; exit-tunnel proteins (uL4 RPL4, uL22 RPL17, uL23 RPL23A, uL24 RPL26, eL39 RPL39); eIF5A and polyamine
  synthesis; elongation factors; aminoacyl-tRNA synthetases; tRNA-modification enzymes; ribosome-associated factors at the exit (NAC, SRP, Sec61);
  peroxiredoxins and thioredoxins as positive control. Each set against all other proteins (Mann-Whitney).
Outputs: Nox4RedoxTranslationMachinery_109.csv (per protein and per set), figure _109a with notebook (plots from the csv).
"""
import json, os, re
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, ttest_1samp

os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
NOX = "Nox4/Data"
m = pd.read_csv(f"{NOX}/ProteomicsRedoxHek293OL22B/Analysis/Perseus-Paper/Matrix34.txt", sep="\t", low_memory=False)
m = m[~m.iloc[:, 0].astype(str).str.startswith("#!")].copy()
gcol = lambda s: s.astype(str).str.split(";").str[0].str.strip().str.upper()
m["gene"] = gcol(m["Gene names"])
num = lambda c: pd.to_numeric(m[c], errors="coerce")
red = pd.DataFrame({"gene": m.gene, "ox_N4_C": num("Student's t-test Difference N4_C"), "p_N4_C": 10 ** -num("-Log Student's t-test p-value N4_C"),
                    "ox_N4_D": num("Student's t-test Difference N4_D"), "p_N4_D": 10 ** -num("-Log Student's t-test p-value N4_D")})
red = red.assign(gene=m["Gene names"].astype(str).str.upper().str.split(";")).explode("gene"); red["gene"] = red.gene.str.strip()
red = red[red.gene.ne("NAN")].drop_duplicates("gene").set_index("gene")
pro = pd.read_csv("Ribomodel/RiboSeq/KS2059RiboSeq/results/KS2064ProteinDE.csv").dropna(subset=["Genes"])
pro["gene"] = gcol(pro.Genes); pro = pro.drop_duplicates("gene").set_index("gene")
red["protein_KS2064"] = [pro.log2FC_limma.get(g, pro.log2FC_limma.get(g + "1", np.nan)) for g in red.index]
red["ox_N4_C_adj"] = red.ox_N4_C - red.protein_KS2064

b = pd.read_csv(f"{NOX}/ProteomicsBioIdNox4Hek293/Analysis/PerseusAnalysis/Nox4-vs-ctl_perseus.txt", sep="\t", low_memory=False, decimal=",")
b["gene"] = b["Gene names"].astype(str).str.upper().str.split(";"); b = b.explode("gene"); b["gene"] = b.gene.str.strip()
b = b[b.gene.ne("NAN")].drop_duplicates("gene").set_index("gene")
rep = lambda r: [f"Ratio {r} normalized Ligase(L).Nox4(M).nullMutant(H).Replicate({i})" for i in (1, 2, 3)]
for r, name in (("M/L", "bioid_Nox4_vs_ligase"), ("H/M", "bioid_inactive_vs_Nox4")):
    v = np.log2(b[rep(r)].apply(lambda c: pd.to_numeric(c.astype(str).str.replace(",", "."), errors="coerce")))
    b[name] = v.mean(axis=1); b["n_" + name] = v.notna().sum(axis=1)
    b["p_" + name] = [ttest_1samp(x.dropna(), 0).pvalue if x.notna().sum() >= 2 else np.nan for _, x in v.iterrows()]
bio = b[["bioid_Nox4_vs_ligase", "p_bioid_Nox4_vs_ligase", "n_bioid_Nox4_vs_ligase", "bioid_inactive_vs_Nox4", "p_bioid_inactive_vs_Nox4"]]

U = sorted(set(red.index) | set(bio.index))
rib = [g for g in U if re.fullmatch(r"RP[LS]\d+[A-Z]?\d*[A-Z]?|RPLP[0-2]|RPSA|RACK1|FAU|UBA52|RPS27A", g)]
SETS = {"cytosolic ribosomal proteins": rib,
        "exit tunnel (uL4, uL22, uL23, uL24, eL39)": ["RPL4", "RPL17", "RPL23A", "RPL26", "RPL39"],
        "eIF5A and polyamine synthesis": ["EIF5A", "EIF5A2", "DHPS", "DOHH", "ODC1", "AMD1", "SRM", "SMS"],
        "elongation factors": ["EEF1A1", "EEF1A2", "EEF1B2", "EEF1D", "EEF1G", "EEF2", "EEF2K", "EIF5B", "ABCE1", "GCN1"],
        "aminoacyl-tRNA synthetases": [g for g in U if re.fullmatch(r"[A-Z]ARS1?|EPRS1?|FARS[AB]", g)],
        "tRNA-modification enzymes": ["ELP1", "ELP2", "ELP3", "ELP4", "ELP5", "ELP6", "CTU1", "CTU2", "URM1", "ALKBH8", "TRMT112", "QTRT1", "QTRT2", "NSUN2", "METTL1", "WDR4",
                                      "PUS1", "PUS3", "PUS7", "TRMT1", "TRIT1", "ADAT2", "ADAT3", "TYW1", "TRMT5", "TRMT61A", "TRMT6", "DUS1L", "DUS3L", "TRMT10A", "FTSJ1",
                                      "YRDC", "OSGEP", "TP53RK", "TPRKB", "LAGE3", "METTL2A", "METTL2B", "METTL6"],
        "exit-site factors (NAC, SRP, Sec61)": ["NACA", "BTF3", "BTF3L4", "SRP54", "SRP14", "SRP9", "SRP19", "SRP68", "SRP72", "SRPRA", "SRPRB", "SEC61A1", "SEC61B", "SEC61G",
                                                "SEC62", "SEC63", "SSR1", "SSR3", "RPN1", "RPN2", "DDOST", "STT3A"],
        "peroxiredoxins and thioredoxins (control)": ["PRDX1", "PRDX2", "PRDX3", "PRDX4", "PRDX5", "PRDX6", "TXN", "TXN2", "TXNRD1", "TXNRD2"]}
rows = []
for col, src in (("ox_N4_C", red), ("ox_N4_C_adj", red), ("ox_N4_D", red), ("protein_KS2064", red), ("bioid_Nox4_vs_ligase", bio), ("bioid_inactive_vs_Nox4", bio)):
    x = src[col].dropna()
    for s, gs in SETS.items():
        a = x[x.index.isin(gs)]; o = x[~x.index.isin(gs)]
        rows.append(dict(kind="set", measure=col, set=s, n=len(a), median_set=a.median() if len(a) else np.nan, median_rest=o.median(),
                         p=mannwhitneyu(a, o).pvalue if len(a) >= 3 else np.nan, members=";".join(f"{g}:{v:+.2f}" for g, v in a.sort_values().items())))
P = red.join(bio, how="outer")
P["set"] = [next((s for s, gs in SETS.items() if g in gs), "") for g in P.index]
out = pd.concat([pd.DataFrame(rows), P.reset_index().rename(columns={"index": "gene"}).assign(kind="protein")], ignore_index=True)
out.to_csv("Nox4RedoxTranslationMachinery_109.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 140)
S = pd.DataFrame(rows)
for col in S.measure.unique():
    print("==", col); print(S[S.measure == col][["set", "n", "median_set", "median_rest", "p"]].to_string(index=False))
print(P[P.set != ""].sort_values(["set", "ox_N4_C"])[["set", "ox_N4_C", "p_N4_C", "ox_N4_D", "p_N4_D", "protein_KS2064", "ox_N4_C_adj", "bioid_Nox4_vs_ligase", "p_bioid_Nox4_vs_ligase"]].round(3).to_string())

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.titlesize": 7})
d = pd.read_csv("Nox4RedoxTranslationMachinery_109.csv", low_memory=False); cm = 1 / 2.54
p = d[d.kind == "protein"]; s = d[d.kind == "set"]
sets = ["peroxiredoxins and thioredoxins (control)", "cytosolic ribosomal proteins", "exit tunnel (uL4, uL22, uL23, uL24, eL39)", "eIF5A and polyamine synthesis",
        "elongation factors", "aminoacyl-tRNA synthetases", "tRNA-modification enzymes", "exit-site factors (NAC, SRP, Sec61)"]
tun = ["RPL4", "RPL17", "RPL23A", "RPL26", "RPL39"]; eif = ["EIF5A", "EIF5A2", "DHPS", "DOHH", "ODC1", "AMD1", "SRM", "SMS"]
fig, ax = plt.subplots(1, 2, figsize=(10 * cm, 7 * cm), sharey=True); rng = np.random.default_rng(1)
for a, col, title in ((ax[0], "ox_N4_C_adj", "Nox4 − control\n(oxidised minus total protein)"), (ax[1], "ox_N4_D", "Nox4 − Nox4 + DPI\n(Nox4-activity dependence)")):
    rest = p[col].dropna(); a.axvline(rest.median(), color="0.7", lw=0.5, ls="--")
    for i, st in enumerate(sets):
        g = p[p.gene.isin(tun)] if st.startswith("exit tunnel") else p[p.gene.isin(eif)] if st.startswith("eIF5A") else p[p.set == st]
        v = g[col].dropna(); y = i + rng.uniform(-0.18, 0.18, len(v))
        a.scatter(v, y, s=4, lw=0, color="C3" if st.startswith("perox") else "C0", alpha=0.7)
        if len(v): a.plot([v.median()] * 2, [i - 0.3, i + 0.3], color="k", lw=1)
        r = s[(s.measure == col) & (s.set == st)]
        if len(r) and np.isfinite(r.p.iloc[0]): a.text(1.0, i, f"p {r.p.iloc[0]:.0e}" if r.p.iloc[0] < 0.01 else f"p {r.p.iloc[0]:.2f}", transform=a.get_yaxis_transform(), fontsize=5.5, va="center")
    a.set_xlim(-2.5, 3); a.set_xlabel("log2 BIAM signal"); a.set_title(title, loc="left")
ax[0].set_yticks(range(len(sets))); ax[0].set_yticklabels([x.replace(" (control)", "\n(control)").replace(" (uL4", "\n(uL4") for x in sets], fontsize=6); ax[0].invert_yaxis()
fig.tight_layout(); fig.savefig("Nox4RedoxTranslationMachinery_109a.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
'''
exec(compile(PA, "a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# Nox4RedoxTranslationMachinery_109a\n", "Oxidation of translation-machinery proteins with Nox4 (BIAM switch, HEK-tet-Nox4, Löwe et al. 2019). Bars: medians; dashed line: median of all proteins; p: set against all other proteins (Mann-Whitney). Plots from `Nox4RedoxTranslationMachinery_109.csv` (made by `Nox4RedoxTranslationMachinery_109.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("Nox4RedoxTranslationMachinery_109a.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
