"""115 — Do codons read by fewer active tRNA genes change more? tRNA gene activity (gtRNAdb tRAP; Thornlow et al. 2020) against the per-codon change of
the elongation rate with Nox4 and after irradiation.

Why (user 2026-10-09): codons associated with slower sites may point to tRNAs rather than pH. tRAP (Thornlow et al. 2020, Genome Res 30:85,
doi 10.1101/gr.256164.119, full text read) predicts from DNA sequence and genome context whether each human tRNA gene is active (open chromatin in at
least one Roadmap tissue); it gives no abundance per cell line (HEK293 and U251 are not in it). The number of active genes per anticodon is
therefore a genomic proxy of tRNA supply, not a measurement.
Supply per codon: active tRAP genes summed over the anticodons that read the codon, with standard eukaryotic rules (N34 = G reads C and U; A34
(inosine) reads U, C and A; C34 reads G; U34 reads A and G); iMet, SeC and suppressor tRNAs excluded. Also with all genes (active + inactive).
Codon change: mean change of log2 λ with the codon in the A site (103; Nox4 − control; T24 − T0). Tests over the 61 sense codons: Spearman of the
change with log2 supply; and within amino acid (codon change minus its amino-acid mean, against log2 supply minus the amino-acid mean), which removes
amino-acid effects such as a pH effect on peptide-bond formation and leaves only codon/tRNA effects. Codons named as changed in 103 are listed.
Outputs: TrnaGeneSupplyCodonChangeSelected_115.csv.
"""
import os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
t = pd.read_csv("Literature/TrapTrnaAbundance/TrapHumanTrnaAbundance.csv")
t = t[~t.amino_acid.isin(["iMet", "SeC", "Sup", "Undet"])]
comp = {"A": "U", "C": "G", "G": "C", "T": "A"}
WOB = {"G": "CU", "A": "UCA", "C": "G", "T": "AG"}
sup_act, sup_all = {}, {}
for r in t.itertuples():
    a = r.anticodon.upper()
    if len(a) != 3:
        continue
    first2 = comp[a[2]] + comp[a[1]]
    for x in WOB[a[0]]:
        c = first2 + x
        sup_all[c] = sup_all.get(c, 0) + 1
        if r.Prediction == "active":
            sup_act[c] = sup_act.get(c, 0) + 1
c103 = pd.read_csv("CodonTrnaTestsSelected_103.csv", low_memory=False); c103 = c103[(c103.kind == "codon") & (c103.site == "A")]
rows = []; tests = []
for n, v in c103.groupby("data"):
    v = v.copy(); v["supply_active"] = v.codon.map(sup_act).fillna(0); v["supply_all"] = v.codon.map(sup_all).fillna(0)
    v["log2_supply"] = np.log2(v.supply_active + 0.5)
    v["change_within_aa"] = v.mean_change - v.groupby("amino_acid").mean_change.transform("mean")
    v["supply_within_aa"] = v.log2_supply - v.groupby("amino_acid").log2_supply.transform("mean")
    for c in ("log2_supply",):
        r_, p_ = spearmanr(v[c], v.mean_change); tests.append(dict(kind="test", data=n, test="codon change vs log2 active-gene supply (61 codons)", statistic=r_, p=p_, n=len(v)))
    w = v[v.groupby("amino_acid").codon.transform("count") > 1]
    r_, p_ = spearmanr(w.supply_within_aa, w.change_within_aa); tests.append(dict(kind="test", data=n, test="within amino acid: codon change vs log2 supply (both minus amino-acid mean)", statistic=r_, p=p_, n=len(w)))
    r_, p_ = spearmanr(np.log2(v.supply_all + 0.5), v.mean_change); tests.append(dict(kind="test", data=n, test="codon change vs log2 supply, all genes incl. inactive", statistic=r_, p=p_, n=len(v)))
    rows += v.assign(kind="codon")[["kind", "data", "codon", "amino_acid", "n", "mean_change", "se", "supply_active", "supply_all", "log2_supply", "change_within_aa", "supply_within_aa"]].to_dict("records")
R = pd.concat([pd.DataFrame(rows), pd.DataFrame(tests)], ignore_index=True); R.to_csv("TrnaGeneSupplyCodonChangeSelected_115.csv", index=False)
pd.set_option("display.width", 200)
print(pd.DataFrame(tests).round(4).to_string(index=False))
c = pd.DataFrame(rows)
show = ["AGC", "AGU", "UCA", "UCC", "UCG", "UCU", "AUA", "GGG", "ACC", "CCU", "CCC", "CCA", "CCG", "GAA", "GAG", "GAU", "GAC"]
print(c[c.codon.isin(show)].pivot_table(index=["codon", "amino_acid"], columns="data", values="mean_change").round(3).join(c.drop_duplicates("codon").set_index("codon")[["supply_active", "supply_all"]], on="codon").to_string())
