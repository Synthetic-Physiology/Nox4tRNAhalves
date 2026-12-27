"""083: inputs for the per-codon fits of KS2059 (HEK293 Nox4 vs control), prepared while the GSE141013 production runs.

Why (user, 2026-10-04: prepare the KS2059 analysis in parallel; Paper 1 compares the local changes of the determinants).
Genes: the 370 mRNAs with a changed measured RPF profile of 059 (profile_within or profile_pairing in KS2059ChangedSets_059.csv;
user decision 2026-09-25, a working set because the 059 test cannot be calibrated in KS2059, 066).
Profiles: KS2059GenomeProfiles_047.csv.gz (rawRPF per codon, principal transcript, conditions Nox4 and control, replicates 1-3).
Ribosome load: RpfRNA_cov = (footprints / sum over genes) / (RNA coverage peak / sum over genes) within each library pair
(048 gene rows, as in 070), for every profile.
GC3 correction (user, 2026-10-04; 084): per library the LOWESS trend of log2 RpfRNA_cov against GC3 over all genes is removed
(centred on its median); RpfRNA_cov_raw keeps the uncorrected value, N_target uses the corrected one.
Ribosome scale (2026-10-06, 094, user: HEK293 data only, no HeLa): k = 8.9 for HEK293 at 5.6 codons/s, the median of the
route-1 gene-level k needed over both conditions with the KS2064 scale set by the measured HEK293 protein mass (113.5 pg per cell);
route 2 (ribosome count) 7.1-9.6 agrees; control and Nox4 the same. Until 2026-10-06: k = 9.5 with the HeLa/U2OS housekeeping scale
of 071 (archived in KS2059K95HelaScale20261006/).
Drop-off totals per profile (as 072): end part D_end from the profile (footprints per codon in the last 150 sense codons against
codons 30-179; below 360 codons the last and first third of codons 30..n-2) with its standard error; protein part from KS2064 of
the same condition (070 copies on the histone-ruler scale times the HEK293 protein-mass factor of 094: control 0.1591, Nox4
0.1519; until 2026-10-06 the HeLa/U2OS factor of 071) and the 070 needed/possible ratio rescaled to k = 8.9: r = ratio_v5.6(070,
k 4.44) x factor x 4.44 / 8.9; survival S solves S ln(1/S)/(1-S) = r; uncertainty x4 on the protein (S_low from r/4, S_high from 4r); D_end_used =
min(D_end, -ln S_low); D_start = max(0, -ln S_high - D_end_used). KS2064 is measured in the same cells, so the protein part is
used, as for GSE141013 (072; user 2026-10-04), only for genes whose KS2064 share and the HEK293 share of Geiger et al. 2012 (iBAQ,
PaxDb 6.1) agree within a factor of 2; elsewhere the start part is not determined (0) and the end part is not capped.
Peaks (as 074, but one common set per gene, lesson of GSE141013 080: peaks captured in some replicates and not in others created
false local changes): a peak is a codon (16..n-2) with >= 10 footprints and >= 5 x the profile mean in a profile; reproduced in
another library of the same condition at +-1 codon if height >= 2.5 and >= 3 footprints; the capture set of a gene is the union
of its peaks over all six profiles, written for every profile, so all profiles of a gene treat the same codons as capture peaks.
Exclusions (user, 2026-10-04): unusable ribosome load (replication-dependent histones, no RNA coverage) and ribosome target above full
packing (median packing > 1 ribosome per 10 codons) are left out of the fits and kept for the analysis of exceptions (084).
Outputs: KS2059PerCodonFit_083Genes.txt (gene list for the fit, without exclusions), KS2059FitInputs_083.csv (kind profile: one row per profile with
depth, RpfRNA_cov, drop-off totals; kind summary), KS2059PeakSet_083.csv (kind peak: the common capture set per profile, in the
074 format read by the fit; kind peakcheck: per peak and profile its reproducibility class), .log.
"""
import numpy as np, pandas as pd
from scipy.optimize import brentq
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; OUT = f"{A}/KS2059FitInputs_083"
# 2026-10-06 (094): HEK293-only k and scale (protein mass of HEK293 cells); until then K_NEW 9.5 and the HeLa/U2OS factors of 071
_sc = pd.read_csv(f"{A}/Hek293OnlyRibosomeScale_094.csv"); _sc = _sc[_sc.kind == "scale"].set_index("condition").factor_113pg
K_OLD, K_NEW, V = 4.44, 8.9, "5.6"; FACTOR = {"control": float(_sc["control"]), "Nox4": float(_sc["Nox4"])}
MINC, MINH, REPH, REPC, SKIP = 10, 5.0, 2.5, 3, 16
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


def surv(r):
    if not np.isfinite(r) or r <= 0:
        return np.nan
    return 1.0 if r >= 1 else brentq(lambda s: s * np.log(1 / s) / (1 - s) - r, 1e-9, 1 - 1e-12)


cs = pd.read_csv(f"{A}/KS2059ChangedSets_059.csv"); genes = sorted(cs[cs.profile_within | cs.profile_pairing].gene)
p = pd.read_csv(f"{A}/KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "timepoint", "replicate", "rawRPF_codon_profile"])
p = p[p.principal_complete & p.gene.isin(genes)]
prof = {(g, t, int(r)): np.asarray(v.split(","), float)[:-1] for g, t, r, v in zip(p.gene, p.timepoint, p.replicate, p.rawRPF_codon_profile)}
pk = pd.read_csv(f"{A}/KS2059PeakVsFootprints_048.csv", low_memory=False); pk = pk[pk.kind == "gene"].copy()
pk["RpfRNA_cov_raw"] = pk.groupby(["timepoint", "replicate"], group_keys=False).apply(lambda x: (x.footprints / x.footprints.sum()) / (x.peak / x.peak.sum()))
# GC3 correction (user, 2026-10-04; 084: the KS2059 Ribo libraries favour AT-rich footprints, log2 RpfRNA falls with GC3 genome-wide):
# per library, the LOWESS trend (fraction 0.3) of log2 RpfRNA_cov against GC3 of the principal CDS over all genes is removed and
# centred on its median, so the median gene keeps its value and k stays on the scale of 071; ER/Golgi/secreted genes keep their
# excess (they are not AT-rich, 084)
import gzip
from statsmodels.nonparametric.smoothers_lowess import lowess
FA = "Ribomodel/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
pe = pd.read_csv(f"{A}/KS2059GenomeProfiles_047.csv", usecols=["gene", "principal_ENST", "principal_complete"]).query("principal_complete").drop_duplicates("gene")
g2e = dict(zip(pe.gene, pe.principal_ENST.str.split(".").str[0])); need = set(g2e.values()); gc3e = {}
with gzip.open(FA, "rt") as h:
    e_, s_, cd_ = None, [], None
    def _fl():
        if e_:
            x_ = "".join(s_)[cd_[0]:cd_[1]]; c_ = [x_[i:i + 3] for i in range(0, len(x_) - 2, 3)]
            gc3e[e_] = np.mean([q[2] in "GC" for q in c_]) if c_ else np.nan
    for line in h:
        if line.startswith(">"):
            _fl(); f_ = line[1:].split("|"); e_ = f_[0].split(".")[0] if f_[0].split(".")[0] in need else None; s_ = []
            if e_:
                c_ = [y for y in f_ if y.startswith("CDS:")][0][4:].split("-"); cd_ = (int(c_[0]) - 1, int(c_[1]))
        elif e_:
            s_.append(line.strip())
    _fl()
pk["gc3"] = pk.gene.map(g2e).map(gc3e)
pk["RpfRNA_cov"] = pk.RpfRNA_cov_raw
for key, idx in pk.groupby(["timepoint", "replicate"]).groups.items():
    v = pk.loc[idx]; ok_ = (v.RpfRNA_cov_raw > 0) & v.gc3.notna()
    l2 = np.log2(v.RpfRNA_cov_raw[ok_]); tr = lowess(l2, v.gc3[ok_], frac=0.3, return_sorted=False)
    pk.loc[l2.index, "RpfRNA_cov"] = 2 ** (l2 - (tr - np.median(tr)))
load = pk.set_index(["gene", "timepoint", "replicate"]).RpfRNA_cov
load_raw = pk.set_index(["gene", "timepoint", "replicate"]).RpfRNA_cov_raw
gc3g = pk.groupby("gene").gc3.first()
chk = pd.read_csv(f"{A}/KS2059TranslationRateCheck_070.csv", low_memory=False)
chk = chk[chk.kind == "profile"].set_index(["gene", "condition", "replicate"])
# reliability rule as for GSE141013 (072; user 2026-10-04: "same as in GSE141013", second source HEK293, not HeLa): the protein-based
# values are used only for genes whose two protein sources agree within a factor of 2 — KS2064 of the condition and HEK293 of
# Geiger et al. 2012 (Mol Cell Proteomics 11:M111.014050, iBAQ, PaxDb 6.1 file 9606-iBAQ_HEK293_Geiger_2012_uniprot.txt, ppm),
# compared as shares of the proteome (ppm), so no absolute scale enters; elsewhere the start part is not determined (0) and the
# end part is not capped
gei = pd.read_csv(f"{A}/Literature/PaxDb61Human/9606/9606-iBAQ_HEK293_Geiger_2012_uniprot.txt", sep="	", comment="#", header=None,
                  names=["gene", "string_id", "ppm"]).groupby("gene").ppm.sum()
kp = pd.read_csv(f"{A}/KS2059TranslationRateCheck_070.csv", low_memory=False); kp = kp[kp.kind == "protein"].set_index("gene")
AGREE = set()
for c, col in (("control", "copies_control"), ("Nox4", "copies_nox4")):
    v = kp[col].dropna(); v = v[v > 0]; ppm = v / v.sum() * 1e6
    AGREE |= {(g, c) for g, x in ppm.items() if g in gei.index and gei[g] > 0 and abs(np.log10(x / gei[g])) <= np.log10(2)}
rows = []
for (g, t, rep), x in prof.items():
    L = len(x)
    if L - 1 >= 360:
        a, b = x[30:180], x[L - 151:L - 1]
    else:
        n3 = max((L - 1 - 30) // 3, 1); a, b = x[30:30 + n3], x[L - 1 - n3:L - 1]
    if a.sum() > 0 and b.sum() > 0:
        D_end = max(0.0, -np.log(b.mean() / a.mean())); se = float(np.sqrt(1 / a.sum() + 1 / b.sum()))
    else:
        D_end, se = 0.0, np.nan
    key = (g, t, float(rep))
    r0 = chk[f"ratio_v{V}"].get(key, np.nan) if key in chk.index else np.nan
    rc = load.get((g, t, rep), np.nan); rc_raw = load_raw.get((g, t, rep), np.nan)
    # the possible flux of 070 scales with N = k x load; rescale to k K_NEW and to the GC3-corrected load
    r = r0 * FACTOR[t] * K_OLD / K_NEW * (rc_raw / rc) if ((g, t) in AGREE and np.isfinite(r0) and np.isfinite(rc) and rc > 0 and np.isfinite(rc_raw)) else np.nan
    S, Slo, Shi = surv(r), surv(r / 4), surv(r * 4)
    D_max = -np.log(Slo) if np.isfinite(Slo) else np.inf
    D_end_used = min(D_end, D_max); D_start = max(0.0, -np.log(Shi) - D_end_used) if np.isfinite(Shi) else np.nan
    rows.append(dict(kind="profile", gene=g, group=f"HEK_{t}", replicate=rep, codons=L, footprints=x[SKIP:L - 1].sum(),
                     per_codon=x[SKIP:L - 1].mean(), gc3=gc3g.get(g, np.nan), RpfRNA_cov_raw=rc_raw, RpfRNA_cov=rc, N_target_raw=K_NEW * rc_raw if np.isfinite(rc_raw) else np.nan, N_target=K_NEW * rc if np.isfinite(rc) else np.nan, D_end=D_end, D_end_se=se,
                     ratio_protein=r, S_protein=S, S_low=Slo, S_high=Shi, D_total=-np.log(S) if np.isfinite(S) else np.nan, D_max_protein=D_max,
                     D_end_used=D_end_used, D_start=D_start, source="KS2064 protein of the same condition (070 x 094 HEK293-mass factor, k 8.9), KS2064 and HEK293 (Geiger 2012) agree within 2x" if np.isfinite(S) else "none"))
df = pd.DataFrame(rows).sort_values(["gene", "group", "replicate"])
# exclusions (user, 2026-10-04): unusable ribosome load (replication-dependent histone mRNAs without poly(A); no RNA coverage on the
# principal transcript) and physically impossible ribosome target (median packing over the six profiles above 1 ribosome per 10
# codons); excluded genes are kept in the table (column exclusion) for the analysis of such exceptions (084)
import re
df["packing"] = df.N_target / ((df.codons - 1) / 10)
pkm = df.groupby("gene").packing.median(); nocov = set(df[df.RpfRNA_cov.isna()].gene)
hist = {g for g in df.gene.unique() if re.match(r"^H(1|2A|2B|3|4)C\d|^H1-[0-5]$|^H3-7$", g)}
unusable = hist | nocov
impossible = {g for g, v in pkm.items() if v > 1 and g not in unusable}
df["exclusion"] = [("unusable load: replication-dependent histone (no poly(A))" if g in hist else "unusable load: no RNA coverage") if g in unusable
                   else ("ribosome target above full packing" if g in impossible else "") for g in df.gene]
fitgenes = sorted(set(genes) - unusable - impossible)
open(f"{A}/KS2059PerCodonFit_083Genes.txt", "w", newline="\n").write("\n".join(fitgenes) + "\n")
say(f"exclusions: unusable load {len(unusable)} ({', '.join(sorted(unusable))}); target above full packing {len(impossible)}; genes for the fits {len(fitgenes)}")
ok = df[df.source != "none"]
say(f"genes {len(genes)}; profiles {len(df)}; with RpfRNA_cov {int(df.RpfRNA_cov.notna().sum())}; with a protein-based total {len(ok)} ({ok.gene.nunique()} genes)")
say(f"depth: footprints per profile median {df.footprints.median():.0f} (quartiles {df.footprints.quantile(.25):.0f}-{df.footprints.quantile(.75):.0f}), per codon median {df.per_codon.median():.2f}")
say(f"ribosome target N = {K_NEW} x RpfRNA_cov: median {df.N_target.median():.1f} (quartiles {df.N_target.quantile(.25):.1f}-{df.N_target.quantile(.75):.1f})")
say(f"end loss: median D {df.D_end.median():.3f} (loss {1 - np.exp(-df.D_end.median()):.3f}); zero in {(df.D_end == 0).mean():.0%}")
say(f"protein: survival median {ok.S_protein.median():.2f}; S = 1 in {(ok.S_protein >= 1).mean():.0%}; end loss capped in {(ok.D_end > ok.D_max_protein).mean():.0%}; "
    f"start loss > 0 in {(ok.D_start > 0).mean():.0%} (median of those {ok[ok.D_start > 0].D_start.median():.2f})")

# peaks: per profile, reproducibility within the condition, union per gene
pr, union = [], {}
for (g, t, rep), x in prof.items():
    L = len(x); m = x[SKIP:L - 1].mean()
    if m <= 0:
        continue
    for i in np.where((x >= MINC) & (x / m >= MINH))[0]:
        if not (SKIP <= i < L - 1):
            continue
        rep_ok = []
        for r2 in (1, 2, 3):
            if r2 == rep or (g, t, r2) not in prof:
                continue
            y = prof[(g, t, r2)]; my = y[SKIP:L - 1].mean(); j = max(range(max(i - 1, 0), min(i + 2, L)), key=lambda k: y[k])
            rep_ok.append(my > 0 and y[j] / my >= REPH and y[j] >= REPC)
        cls = "true pause" if all(rep_ok) else ("jackpot candidate" if not any(rep_ok) else "partial")
        pr.append(dict(kind="peakcheck", gene=g, timepoint=t, replicate=rep, codon=int(i), count=x[i], height=x[i] / m, cls=cls))
        union.setdefault(g, set()).add(int(i))
P = pd.DataFrame(pr)
peak_rows = [dict(kind="peak", gene=g, timepoint=t, replicate=rep, codon=c) for (g, t, rep) in prof for c in sorted(union.get(g, set()))]
pd.concat([pd.DataFrame(peak_rows), P], ignore_index=True).to_csv(f"{A}/KS2059PeakSet_083.csv", index=False)
say(f"peaks: {len(P)} profile peaks in {P.gene.nunique()} genes; " + ", ".join(f"{c} {n} ({n / len(P):.0%})" for c, n in P.cls.value_counts().items()))
say(f"common capture set: {sum(len(v) for v in union.values())} codons in {len(union)} genes (median {np.median([len(v) for v in union.values()]):.0f} per gene); "
    f"per profile the measured peaks are {len(P) / max(len(peak_rows), 1):.0%} of the codons of the common set")
summ = pd.DataFrame([dict(kind="summary", genes=len(genes), profiles=len(df), k=K_NEW, speed=5.6, factor_control=FACTOR["control"], factor_nox4=FACTOR["Nox4"],
                          profiles_protein=len(ok), capture_codons=sum(len(v) for v in union.values()))])
pd.concat([df, summ], ignore_index=True).to_csv(f"{OUT}.csv", index=False)
log.close()
