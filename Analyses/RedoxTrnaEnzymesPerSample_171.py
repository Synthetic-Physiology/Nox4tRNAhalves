"""171 — tRNA enzymes in the redox proteomics of Nox4 overexpression, with the sample as the unit.

Question (user 2026-10-13): do the tRNA-handling proteins (aminoacyl-tRNA synthetases, the multi-synthetase complex next to Nox4 in BioID,
tRNA-modifying enzymes, tRNA processing and the tRNA-half enzymes) change their cysteine oxidation with Nox4 overexpression, tested per
sample, and is a change oxidation or protein amount?
Data: BIAM switch redox proteomics of HEK-tet-Nox4 (Löwe et al. 2019, OL22B; MaxQuant proteinGroups LFQ, n = 5 per group):
C = uninduced control, N4 = Nox4 overexpression (tetracycline), D = Nox4 overexpression + DPI. Readout: LFQ intensity of proteins carrying
reversibly oxidised cysteines (reduced, then labelled with PEO-biotin and enriched). It rises with oxidation and with protein amount.
(1) Per protein: log2 LFQ, Nox4 overexpression − control and Nox4 overexpression − (+ DPI); Welch p, Benjamini-Hochberg q over all proteins
    of the contrast, exact permutation p over all 252 relabelings of 5 + 5 samples, separation without overlap. >= 3 values per group.
(2) Per sample set scores: each protein centred on its mean over the 10 samples of the contrast; sample score = mean of the set proteins
    minus the mean of all proteins of that sample (competitive); groups compared as in (1).
(3) Amount: total-protein change with Nox4 overexpression from our KS2064 proteome (DIA, MaxLFQ, 3 vs 3; a different experiment) for the
    same proteins. Oxidation change (approx.) = BIAM change − total change.
(4) Cysteine sites: PEO-biotin (oxidised) and NEM (reduced) site intensities of the same proteins, per sample; occupancy
    PEO / (PEO + NEM) where both are measured.
Outputs: RedoxTrnaEnzymesPerSample_171.csv (kind protein, set_sample, set_test, site), .log.
"""
import itertools, os
import numpy as np, pandas as pd
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
TXT = "Nox4/Data/ProteomicsRedoxHek293OL22B/Processed/txt"
log = open("RedoxTrnaEnzymesPerSample_171.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


SETS = {
    "multi-synthetase complex": ["EPRS", "EPRS1", "IARS", "IARS1", "LARS", "LARS1", "MARS", "MARS1", "QARS", "QARS1", "RARS", "RARS1", "KARS", "KARS1",
                                 "DARS", "DARS1", "AIMP1", "AIMP2", "EEF1E1"],
    "synthetases outside the complex": ["AARS", "AARS1", "CARS", "CARS1", "FARSA", "FARSB", "GARS", "GARS1", "HARS", "HARS1", "NARS", "NARS1", "SARS", "SARS1",
                                        "TARS", "TARS1", "VARS", "VARS1", "WARS", "WARS1", "YARS", "YARS1"],
    "mitochondrial synthetases": ["AARS2", "CARS2", "DARS2", "EARS2", "FARS2", "HARS2", "IARS2", "LARS2", "MARS2", "NARS2", "PARS2", "RARS2", "SARS2", "TARS2",
                                  "VARS2", "WARS2", "YARS2"],
    "tRNA modification": ["NSUN2", "TRDMT1", "METTL1", "WDR4", "TRMT1", "TRMT112", "TRMT6", "TRMT61A", "TRMT10A", "TRMT5", "TRMT2A", "PUS1", "PUS3", "PUS7",
                          "ELP1", "ELP2", "ELP3", "ELP4", "ELP5", "ELP6", "CTU1", "CTU2", "URM1", "ALKBH8", "TYW1", "TYW3", "LCMT2", "DUS1L", "DUS2", "DUS3L",
                          "ADAT1", "ADAT2", "ADAT3", "QTRT1", "QTRT2", "TRIT1", "CDKAL1", "CDK5RAP1", "MTO1", "GTPBP3", "TRMU", "THUMPD1", "NAT10", "METTL2A",
                          "METTL2B", "METTL6", "METTL8", "ALKBH1", "FTO"],
    "tRNA processing / export": ["POP1", "POP4", "POP5", "POP7", "RPP14", "RPP21", "RPP25", "RPP30", "RPP38", "RPP40", "ELAC2", "TRNT1", "TSEN2", "TSEN34",
                                 "TSEN54", "TSEN15", "CLP1", "RTCB", "DDX1", "SSB", "XPOT", "XPO5"],
    "tRNA halves (angiogenin, inhibitor, ligase)": ["ANG", "RNH1", "RTCB", "RNASET2", "SLFN13", "DDX1", "FAM98B"],
}
GENES = sorted({g for v in SETS.values() for g in v})
p = pd.read_csv(f"{TXT}/proteinGroups.txt", sep="\t", low_memory=False)
p = p[(p.get("Reverse") != "+") & (p.get("Potential contaminant") != "+") & (p.get("Only identified by site") != "+")]
p["gene"] = p["Gene names"].astype(str).str.split(";").str[0].str.upper()
L = np.log2(p[[f"LFQ intensity {g}{i:02d}" for g in ("C", "N4", "D") for i in range(1, 6)]].astype(float).replace(0, np.nan))
L.index = p.gene.values


def test(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    diff = b.mean() - a.mean(); allv = np.concatenate([a, b]); perm = []
    for idx in itertools.combinations(range(len(allv)), len(b)):
        mk = np.zeros(len(allv), bool); mk[list(idx)] = True; perm.append(allv[mk].mean() - allv[~mk].mean())
    return diff, ttest_ind(b, a, equal_var=False).pvalue, (np.abs(perm) >= abs(diff) - 1e-12).mean(), bool(b.min() > a.max() or b.max() < a.min())


# (3) total protein, KS2064
t = pd.read_parquet("R/KS2064/report.parquet", columns=["Run", "Genes", "Protein.Group", "PG.MaxLFQ", "Q.Value", "PG.Q.Value"])
t = t[(t["Q.Value"] <= 0.01) & (t["PG.Q.Value"] <= 0.01)]; t["s"] = t.Run.str.extract(r"_s0(\d)_")[0]
m = np.log2(t.drop_duplicates(["s", "Protein.Group"]).pivot(index="Protein.Group", columns="s", values="PG.MaxLFQ"))
g_of = t.drop_duplicates("Protein.Group").set_index("Protein.Group").Genes.astype(str).str.split(";").str[0].str.upper()
m.index = m.index.map(g_of); TOT = m.groupby(level=0).mean()[["1", "2", "3", "4", "5", "6"]]
TOT.columns = ["control 1", "control 2", "control 3", "Nox4 overexpression 1", "Nox4 overexpression 2", "Nox4 overexpression 3"]

rows = []
CONTRASTS = [("Nox4 overexpression − control", "C", "N4"), ("Nox4 overexpression − (Nox4 overexpression + DPI)", "D", "N4"),
             ("(Nox4 overexpression + DPI) − control", "C", "D")]   # user 2026-12-19: does DPI change the capture on its own? (amount columns refer to Nox4 overexpression only)
for lab, a_, b_ in CONTRASTS:
    ca = [f"LFQ intensity {a_}{i:02d}" for i in range(1, 6)]; cb = [f"LFQ intensity {b_}{i:02d}" for i in range(1, 6)]
    X = L[ca + cb]; ok = (X[ca].notna().sum(1) >= 3) & (X[cb].notna().sum(1) >= 3); X = X[ok]; X = X[~X.index.duplicated()]
    tt = ttest_ind(X[cb], X[ca], axis=1, equal_var=False, nan_policy="omit"); q = multipletests(np.asarray(tt.pvalue), method="fdr_bh")[1]
    Q = pd.Series(q, index=X.index); P = pd.Series(np.asarray(tt.pvalue), index=X.index)
    say(f"== {lab}: {len(X):,} proteins with >= 3 values per group")
    for g in GENES:
        if g not in X.index:
            continue
        diff, wp, pp, sep = test(X.loc[g, ca], X.loc[g, cb])
        gt = g if g in TOT.index else (g + "1" if g + "1" in TOT.index else None)  # KS2064 uses current names (EPRS1, MARS1 ...)
        tot = TOT.loc[gt, TOT.columns[3:]].mean() - TOT.loc[gt, TOT.columns[:3]].mean() if gt else np.nan
        se_ = lambda a, b: np.sqrt(np.nanvar(a, ddof=1) / np.isfinite(a).sum() + np.nanvar(b, ddof=1) / np.isfinite(b).sum())
        se_biam = se_(X.loc[g, ca].values.astype(float), X.loc[g, cb].values.astype(float))
        se_tot = se_(TOT.loc[gt, TOT.columns[:3]].values.astype(float), TOT.loc[gt, TOT.columns[3:]].values.astype(float)) if gt else np.nan
        sets = "; ".join(k for k, v in SETS.items() if g in v)
        rows.append(dict(kind="protein", contrast=lab, gene=g, sets=sets, log2_difference=diff, welch_p=P[g], q_BH=Q[g], perm_p=pp, separated=sep,
                         n_first=int(X.loc[g, ca].notna().sum()), n_second=int(X.loc[g, cb].notna().sum()), total_protein_change_KS2064=tot, se_difference=se_biam, se_total_protein_change=se_tot,
                         oxidation_minus_amount=diff - tot if np.isfinite(tot) else np.nan))
    R = pd.DataFrame([r for r in rows if r["kind"] == "protein" and r["contrast"] == lab]).sort_values("welch_p")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    say(R[["gene", "sets", "log2_difference", "welch_p", "q_BH", "perm_p", "separated", "total_protein_change_KS2064", "oxidation_minus_amount"]].round(3).to_string(index=False))
    # (2) set scores per sample
    C_ = X.sub(X.mean(1), axis=0); allm = C_.mean(0)
    for s, gl in SETS.items():
        mem = [g for g in gl if g in C_.index]
        if len(mem) < 3:
            continue
        sc = C_.loc[mem].mean(0) - allm
        for smp, v in sc.items():
            rows.append(dict(kind="set_sample", contrast=lab, set=s, sample=smp.replace("LFQ intensity ", ""), score=v))
        diff, wp, pp, sep = test(sc[ca], sc[cb])
        rows.append(dict(kind="set_test", contrast=lab, set=s, proteins=len(mem), log2_difference=diff, welch_p=wp, perm_p=pp, separated=sep))
        say(f"  set {s:45s} ({len(mem):2d} proteins): {diff:+.3f}  Welch p {wp:.4f}  perm p {pp:.4f}  separated {sep}")
# (4) sites
for f, kind in (("PEO_BiotinSites.txt", "PEO-biotin (oxidised)"), ("NEMSites.txt", "NEM (reduced)")):
    s = pd.read_csv(f"{TXT}/{f}", sep="\t", low_memory=False); s["gene"] = s["Gene names"].astype(str).str.split(";").str[0].str.upper()
    s = s[s.gene.isin(GENES)]
    for _, r in s.iterrows():
        rows.append(dict(kind="site", label=kind, gene=r.gene, position=r["Positions within proteins"],
                         **{g + str(i): r.get(f"Intensity {g}{i:02d}", np.nan) for g in ("C", "N4", "D") for i in range(1, 6)}))
S = pd.DataFrame([r for r in rows if r["kind"] == "site"])
say(f"== cysteine sites of these proteins: {len(S)} ({S.groupby('label').size().to_dict() if len(S) else {}})")
if len(S):
    say(S.assign(nC=S[[f"C{i}" for i in range(1, 6)]].gt(0).sum(1), nN4=S[[f"N4{i}" for i in range(1, 6)]].gt(0).sum(1))[["label", "gene", "position", "nC", "nN4"]].to_string(index=False))
pd.DataFrame(rows).to_csv("RedoxTrnaEnzymesPerSample_171.csv", index=False)
