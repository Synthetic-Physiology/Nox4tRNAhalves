"""126 — Standard errors of the HEK293 protein changes (Nox4 against control).

Why: the facility table (KS2064ProteinDE.csv) gives log2 fold changes and limma p-values but no standard error, so protein changes in the figures
had no error bars (standing rule: no naked estimates).
Data (read-only): DIA-NN report `R/KS2064/report.parquet` (vendor name kept), six runs s01–s06. Nox4 is detected
only in s04–s06, so s04–s06 = Nox4, s01–s03 = control. Precursors and protein groups at q ≤ 0.01; per run and protein group the PG.MaxLFQ value.
Per protein: log2 fold change = mean log2 Nox4 − mean log2 control (reproduces the facility log2FC, r 0.9994, median difference 4e-5);
SE = sqrt(var_Nox4 / n_Nox4 + var_control / n_control) (Welch), computed when each group has ≥ 2 values.
Output: Hek293ProteinSe_126.csv (Protein.Ids, Genes, log2FC, se, n_control, n_nox4, log2FC_facility, p_limma, FDR_limma).
"""
import os
import numpy as np, pandas as pd

os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
t = pd.read_parquet("R/KS2064/report.parquet", columns=["Run", "Genes", "Protein.Group", "PG.MaxLFQ", "Q.Value", "PG.Q.Value"])
t = t[(t["Q.Value"] <= 0.01) & (t["PG.Q.Value"] <= 0.01)]
t["s"] = t.Run.str.extract(r"_s0(\d)_")[0]
nox = sorted(t[t.Genes.str.contains(r"(^|;)NOX4($|;)", na=False)].s.unique())
assert nox == ["4", "5", "6"], nox
m = np.log2(t.drop_duplicates(["s", "Protein.Group"]).pivot(index="Protein.Group", columns="s", values="PG.MaxLFQ"))
N, C = m[["4", "5", "6"]], m[["1", "2", "3"]]
out = pd.DataFrame({"log2FC": N.mean(1) - C.mean(1), "n_control": C.notna().sum(1), "n_nox4": N.notna().sum(1)})
out["se"] = np.sqrt(N.var(1, ddof=1) / out.n_nox4 + C.var(1, ddof=1) / out.n_control).where((out.n_control >= 2) & (out.n_nox4 >= 2))
de = pd.read_csv("Ribomodel/RiboSeq/KS2059RiboSeq/results/KS2064ProteinDE.csv").set_index("Protein.Ids")
out = out.join(de[["Genes", "log2FC", "log2FC_limma", "p_limma", "FDR_limma"]].rename(columns={"log2FC": "log2FC_facility"}))
out.index.name = "Protein.Ids"; out.reset_index().to_csv("Hek293ProteinSe_126.csv", index=False)
j = out.dropna(subset=["log2FC_facility"])
print(len(out), "protein groups;", out.se.notna().sum(), "with SE; median SE", round(out.se.median(), 3),
      "; r with facility log2FC", round(j.log2FC.corr(j.log2FC_facility), 5))
