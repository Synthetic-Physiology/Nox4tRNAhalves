"""138 — tRNA gene supply (tRAP active genes per codon; Thornlow et al. 2020) against the per-codon change, as 115, on the random mRNA sets.

Same code as TrnaGeneSupplyCodonChangeSelected_115.py; the per-codon change at the A site comes from CodonTestsRandom_136.csv (random sets, 128/129)
instead of CodonTrnaTestsSelected_103.csv (selected sets). Tests over the 61 sense codons: Spearman of the mean change with log2 active-gene supply; within
amino acid (both minus the amino-acid mean); and with all genes (active + inactive). Output: TrnaSupplyRandom_138.csv/.log.
"""
import os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
log = open("TrnaSupplyRandom_138.log", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()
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
c136 = pd.read_csv("CodonTestsRandom_136.csv", low_memory=False); c136 = c136[(c136.kind == "codon") & (c136.site == "A")]
rows = []; tests = []
for n, v in c136.groupby("data"):
    v = v.copy(); v["supply_active"] = v.codon.map(sup_act).fillna(0); v["supply_all"] = v.codon.map(sup_all).fillna(0)
    v["log2_supply"] = np.log2(v.supply_active + 0.5)
    v["change_within_aa"] = v.mean_change - v.groupby("amino_acid").mean_change.transform("mean")
    v["supply_within_aa"] = v.log2_supply - v.groupby("amino_acid").log2_supply.transform("mean")
    r_, p_ = spearmanr(v.log2_supply, v.mean_change); tests.append(dict(kind="test", data=n, test="codon change vs log2 active-gene supply (61 codons)", statistic=r_, p=p_, n=len(v)))
    w = v[v.groupby("amino_acid").codon.transform("count") > 1]
    r_, p_ = spearmanr(w.supply_within_aa, w.change_within_aa); tests.append(dict(kind="test", data=n, test="within amino acid: codon change vs log2 supply (both minus amino-acid mean)", statistic=r_, p=p_, n=len(w)))
    r_, p_ = spearmanr(np.log2(v.supply_all + 0.5), v.mean_change); tests.append(dict(kind="test", data=n, test="codon change vs log2 supply, all genes incl. inactive", statistic=r_, p=p_, n=len(v)))
    rows += v.assign(kind="codon")[["kind", "data", "codon", "amino_acid", "n", "mean_change", "se", "supply_active", "supply_all", "log2_supply", "change_within_aa", "supply_within_aa"]].to_dict("records")
T = pd.DataFrame(tests)
old = pd.read_csv("TrnaGeneSupplyCodonChangeSelected_115.csv"); old = old[old.kind == "test"].set_index(["data", "test"])
T["selected_statistic"] = [old.statistic.get((d, x), np.nan) for d, x in zip(T.data, T.test)]; T["selected_p"] = [old.p.get((d, x), np.nan) for d, x in zip(T.data, T.test)]
# 95 % CI of Spearman rho by bootstrap over codons (1,000 resamples)
rng = np.random.default_rng(138); C = pd.DataFrame(rows)
for i, r in T.iterrows():
    v = C[C.data == r.data]
    if r.test.startswith("within"):
        v = v[v.groupby("amino_acid").codon.transform("count") > 1]; x, y = v.supply_within_aa.values, v.change_within_aa.values
    elif "all genes" in r.test:
        x, y = np.log2(v.supply_all.values + 0.5), v.mean_change.values
    else:
        x, y = v.log2_supply.values, v.mean_change.values
    bs = [spearmanr(x[ix], y[ix])[0] for ix in (rng.integers(0, len(x), len(x)) for _ in range(1000))]
    T.loc[i, "ci_lo"], T.loc[i, "ci_hi"] = np.nanpercentile(bs, [2.5, 97.5])
R = pd.concat([C, T], ignore_index=True); R.to_csv("TrnaSupplyRandom_138.csv", index=False)
pd.set_option("display.width", 220)
say("Spearman rho, selected (115) -> random (138), with 95 % bootstrap CI over codons")
say(T[["data", "test", "n", "selected_statistic", "selected_p", "statistic", "ci_lo", "ci_hi", "p"]].round(4).to_string(index=False))
log.close()
