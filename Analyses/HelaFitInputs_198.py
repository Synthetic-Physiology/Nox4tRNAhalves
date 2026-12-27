"""198 - inputs for the per-codon fits of the HeLa H2O2 libraries on FUCHS: drop-off totals per profile and the common
capture peak set, by the rules of 083 (HEK293) and 072 (U251), with the two differences named below.

Genes: the 300 of 197 (HelaFitGeneSet_197Genes.txt); the pilot of 50 is a subset and needs no separate input file.
Profiles: HelaH2o2Profiles_183.csv.gz, per-codon footprints on the principal transcript, groups HeLa_0h / HeLa_1h /
HeLa_8h, replicates 1-3, so nine profiles per gene. The 4 h point is not fitted (user 2026-12-18).
Ribosome load: RpfRNA_cov of 196 (footprints from codon 16 on against the RNA coverage peak of 195, normalised within the
library pair). Ribosome scale (k) = 7.3 (197). Ribosome target N_target = k x RpfRNA_cov.

Difference 1 - no GC3 correction. 083 removed the trend of the ribosome load against the GC content of the third codon
position (GC3) because the KS2059 HEK293 libraries favour AT-rich footprints (084). Measured here for HeLa: the Spearman
correlation of log2 load against GC3 is -0.045 (median over the nine libraries, range -0.014 to -0.100), against -0.454
in the KS2059 libraries. There is no trend to remove, so the raw load is used, as for U251 (072/128, no GC3 correction).
RpfRNA_cov_raw and RpfRNA_cov are therefore equal; both columns are kept so the file has the format the fit reads.

Protein part (user 2026-12-19: "we want the same analyses we had"), as 083 with HeLa sources. Needed/possible flux ratio
r = ratio_v5.6 of 196 (computed at the reference scale 4.44) x 4.44 / 7.3, so r is the ratio at the HeLa scale. Speed 5.6
codons/s as in the HEK293 production (083): it is the speed at which route 1 comes closest to route 2 for HeLa (k needed
21 at 5.6 codons/s, 34 at 3.5, against 7.3-9.7). No protein-mass factor: the Hein 2015 copy numbers are absolute per HeLa
cell and are not on the inflated histone-ruler scale that 094 had to correct for KS2064. Survival S solves
S ln(1/S)/(1-S) = r (S = 1 for r >= 1); uncertainty x4 on the protein (S_low from r/4, S_high from 4r); D_max = -ln S_low;
D_end_used = min(D_end, D_max); D_start = max(0, -ln S_high - D_end_used). Reliability rule of 072/083: the protein part is
used only for genes whose two protein sources agree within a factor of 2, compared as shares of the proteome (ppm), so no
absolute scale enters: Hein 2015 (Table S3, the copy numbers of 196) and Geiger et al. 2012 (Mol Cell Proteomics
11:M111.014050, HeLa iBAQ, PaxDb 6.1 file 9606-iBAQ_HeLa_Geiger_2012_uniprot.txt, extracted 2026-12-19 from the PaxDb 6.1
human archive already on disk, Literature/PaxDb61Human9606.zip) - the HeLa counterpart of the HEK293 file 083 used. Where the
sources disagree or a value is missing, the start part is not determined (empty) and the end part is not capped, as in 083.

End drop-off (D_end), exactly as 083/072: footprints per codon in the last 150 sense codons against codons 30-179; below
360 codons the last and the first third of codons 30..n-2; D_end = max(0, -ln(last mean / first mean)), standard error
sqrt(1/sum_first + 1/sum_last).

Capture peak set, exactly as 083: a peak is a codon between 16 and n-2 with at least 10 footprints and at least 5 x the
profile mean in some profile; it counts as reproduced if another library of the same group has, within +-1 codon, at
least 2.5 x the profile mean and at least 3 footprints; the capture set of a gene is the union of its peaks over all nine
profiles and is written for every profile, so all profiles of a gene treat the same codons as capture peaks (the lesson
of 080: peaks captured in some replicates and not in others created false local changes).

Outputs: HelaFitInputs_198.csv (kind profile / summary), HelaFitInputs_198PeakSet.csv (kind peak / peakcheck),
HelaFitInputs_198.log.
"""
import os, numpy as np, pandas as pd
from scipy.optimize import brentq

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
OUT = f"{A}/HelaFitInputs_198"
K_HELA = 7.3
HOURS = (0, 1, 8)
SKIP = 16
MINC, MINH, REPH, REPC = 10, 5.0, 2.5, 3        # 083 peak thresholds
K_OLD, V = 4.44, "5.6"                          # reference scale of 196 and the speed of the ratio

log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


say(f"198 HeLa fit inputs; k={K_HELA}, groups {['HeLa_%dh' % h for h in HOURS]}, no GC3 correction, protein part as 083 (Hein 2015 vs Geiger 2012 HeLa within 2x)")
genes = [g.strip() for g in open(f"{A}/HelaFitGeneSet_197Genes.txt") if g.strip()]
pilot = {g.strip() for g in open(f"{A}/HelaFitGeneSet_197Pilot.txt") if g.strip()}
say(f"{len(genes)} genes, of which {len(pilot)} in the pilot")

p = pd.read_csv(f"{A}/HelaH2o2Profiles_183.csv.gz",
                usecols=["gene", "principal_complete", "timepoint", "replicate", "rawRPF_codon_profile"])
p["hour"] = p.timepoint.astype(str).str.extract(r"(\d+)").astype(int)
p = p[p.principal_complete & p.gene.isin(genes) & p.hour.isin(HOURS)]
prof = {(g, int(h), int(r)): np.asarray(v.split(","), float)[:-1]
        for g, h, r, v in zip(p.gene, p.hour, p.replicate, p.rawRPF_codon_profile)}
say(f"{len(prof)} profiles loaded (expected {len(genes) * 9})")

lo = pd.read_csv(f"{A}/HelaLoadAndScale_196.csv", low_memory=False)
lo = lo[lo.kind == "load"]
load = lo.set_index(["gene", "hour", "replicate"]).RpfRNA_cov
ratio = lo.set_index(["gene", "hour", "replicate"])[f"ratio_v{V}"]


def surv(r):
    if not np.isfinite(r) or r <= 0:
        return np.nan
    return 1.0 if r >= 1 else brentq(lambda x: x * np.log(1 / x) / (1 - x) - r, 1e-9, 1 - 1e-12)


# reliability rule: Hein 2015 and Geiger 2012 HeLa agree within 2x as proteome shares (ppm)
LIT = f"{A}/Literature"
hein = pd.read_excel(f"{LIT}/Hein2015Cell163TableS3.xlsx", sheet_name="HeLa proteome")
hein = hein.assign(gene=hein["Gene.name"].astype(str).str.split(";")).explode("gene")
hein["copies"] = pd.to_numeric(hein["Copy.number"], errors="coerce")
hein = hein.sort_values("Razor+unique.peptides", ascending=False).drop_duplicates("gene").set_index("gene").copies.dropna()
hein = hein[hein > 0]
hppm = hein / hein.sum() * 1e6
gei = pd.read_csv(f"{LIT}/PaxDb61Human/9606/9606-iBAQ_HeLa_Geiger_2012_uniprot.txt", sep="\t", comment="#", header=None,
                  names=["gene", "string_id", "ppm"]).groupby("gene").ppm.sum()
AGREE = {g for g, x in hppm.items() if g in gei.index and gei[g] > 0 and abs(np.log10(x / gei[g])) <= np.log10(2)}
both = [g for g in hppm.index if g in gei.index and gei[g] > 0]
say(f"protein sources: Hein 2015 {len(hppm)} genes, Geiger 2012 HeLa {int((gei > 0).sum())}, in both {len(both)}, agree within 2x {len(AGREE)}; "
    f"of the {len(genes)} fit genes in both {sum(g in both for g in genes)}, agree {sum(g in AGREE for g in genes)}")

# ---------------- drop-off totals per profile
rows = []
for (g, h, rep), x in prof.items():
    L = len(x)
    if L - 1 >= 360:
        a, b = x[30:180], x[L - 151:L - 1]
    else:
        n3 = max((L - 1 - 30) // 3, 1)
        a, b = x[30:30 + n3], x[L - 1 - n3:L - 1]
    if a.sum() > 0 and b.sum() > 0:
        D_end = max(0.0, -np.log(b.mean() / a.mean()))
        se = float(np.sqrt(1 / a.sum() + 1 / b.sum()))
    else:
        D_end, se = 0.0, np.nan
    rc = float(load.get((g, float(h), float(rep)), load.get((g, h, rep), np.nan)))
    r0 = float(ratio.get((g, float(h), float(rep)), np.nan)) if (g, float(h), float(rep)) in ratio.index else np.nan
    r = r0 * K_OLD / K_HELA if (g in AGREE and np.isfinite(r0)) else np.nan
    S, Slo, Shi = surv(r), surv(r / 4), surv(r * 4)
    D_max = -np.log(Slo) if np.isfinite(Slo) else np.inf
    D_end_used = min(D_end, D_max)
    D_start = max(0.0, -np.log(Shi) - D_end_used) if np.isfinite(Shi) else np.nan
    rows.append(dict(kind="profile", gene=g, group=f"HeLa_{h}h", replicate=rep, codons=L,
                     footprints=x[SKIP:L - 1].sum(), per_codon=x[SKIP:L - 1].mean(), gc3=np.nan,
                     RpfRNA_cov_raw=rc, RpfRNA_cov=rc,
                     N_target_raw=K_HELA * rc if np.isfinite(rc) else np.nan,
                     N_target=K_HELA * rc if np.isfinite(rc) else np.nan,
                     D_end=D_end, D_end_se=se, ratio_protein=r, S_protein=S, S_low=Slo, S_high=Shi,
                     D_total=-np.log(S) if np.isfinite(S) else np.nan, D_max_protein=D_max, D_end_used=D_end_used, D_start=D_start,
                     source=("Hein 2015 HeLa protein (196 ratio at 5.6 codons/s, k 7.3), Hein and Geiger 2012 HeLa agree within 2x"
                             if np.isfinite(S) else "none"),
                     packing=K_HELA * rc / ((L - 1) / 10) if np.isfinite(rc) else np.nan, exclusion="",
                     genes=len(genes), profiles=9, k=K_HELA, speed=5.6, pilot=g in pilot))
df = pd.DataFrame(rows).sort_values(["gene", "group", "replicate"])
say(f"profiles written {len(df)}; load missing in {int(df.RpfRNA_cov.isna().sum())}")
pp = df[df.source != "none"]
say(f"  protein part used in {len(pp)} of {len(df)} profiles ({pp.gene.nunique()} genes); r >= 1 (no drop-off allowed) in {int((pp.ratio_protein >= 1).sum())}; "
    f"start drop-off > 0 in {int((pp.D_start > 0).sum())} profiles (median of those {pp.D_start[pp.D_start > 0].median():.2f}, max {pp.D_start.max():.2f}); "
    f"end drop-off capped in {int((pp.D_end_used < pp.D_end).sum())}")
say(f"  D_end: median {df.D_end.median():.3f}, quartiles {df.D_end.quantile(.25):.3f}-{df.D_end.quantile(.75):.3f}, "
    f"zero in {int((df.D_end == 0).sum())} profiles, above 1 in {int((df.D_end > 1).sum())}")
say(f"  N_target: median {df.N_target.median():.2f}, quartiles {df.N_target.quantile(.25):.2f}-{df.N_target.quantile(.75):.2f}, max {df.N_target.max():.1f}")
say(f"  packing: median {df.packing.median():.3f}, max {df.packing.max():.3f} (all must be <= 1 by the 197 exclusion)")
for grp, x in df.groupby("group"):
    say(f"  {grp}: {len(x)} profiles, D_end median {x.D_end.median():.3f}, N_target median {x.N_target.median():.2f}")

# ---------------- common capture peak set (083 rules)
peaks, checks = [], []
for g in genes:
    xs = {(h, r): prof[(g, h, r)] for h in HOURS for r in (1, 2, 3) if (g, h, r) in prof}
    if not xs:
        continue
    cand = {}
    for (h, r), x in xs.items():
        m = x[SKIP:len(x) - 1].mean()
        if not np.isfinite(m) or m <= 0:
            continue
        for i in range(SKIP, len(x) - 1):
            if x[i] >= MINC and x[i] >= MINH * m:
                cand.setdefault(i, []).append((h, r))
    for i, found in cand.items():
        rep_ok = False
        for (h, r) in found:
            for r2 in (1, 2, 3):
                if r2 == r or (h, r2) not in xs:
                    continue
                y = xs[(h, r2)]
                my = y[SKIP:len(y) - 1].mean()
                if my <= 0:
                    continue
                w = y[max(SKIP, i - 1):min(len(y) - 1, i + 2)]
                if len(w) and w.max() >= REPH * my and w.max() >= REPC:
                    rep_ok = True
        checks.append(dict(kind="peakcheck", gene=g, codon=i, n_profiles_found=len(found), reproduced=rep_ok,
                           groups=";".join(sorted({f"HeLa_{h}h" for h, _ in found}))))
    for i in sorted(cand):
        for h in HOURS:
            for r in (1, 2, 3):
                if (h, r) in xs:
                    peaks.append(dict(kind="peak", gene=g, group=f"HeLa_{h}h", timepoint=f"{h}h", replicate=r, codon=i))   # timepoint: the fit filters on GROUP.split("_")[-1]
pk = pd.DataFrame(peaks)
ck = pd.DataFrame(checks)
say(f"capture set: {ck.gene.nunique() if len(ck) else 0} genes have at least one peak, {len(ck)} distinct gene-codon peaks, "
    f"reproduced in another replicate of the same time point {int(ck.reproduced.sum()) if len(ck) else 0} "
    f"({100 * ck.reproduced.mean():.0f} %)" if len(ck) else "capture set: no peaks")
say(f"  written for every profile: {len(pk)} rows; genes without a peak {len(genes) - (ck.gene.nunique() if len(ck) else 0)}")

summary = [dict(kind="summary", what="genes", value=len(genes)), dict(kind="summary", what="pilot", value=len(pilot)),
           dict(kind="summary", what="profiles", value=len(df)), dict(kind="summary", what="k", value=K_HELA),
           dict(kind="summary", what="peak_gene_codons", value=len(ck))]
pd.concat([df, pd.DataFrame(summary)], ignore_index=True).to_csv(f"{OUT}.csv.tmp", index=False)
os.replace(f"{OUT}.csv.tmp", f"{OUT}.csv")
pd.concat([pk, ck], ignore_index=True).to_csv(f"{OUT}PeakSet.csv.tmp", index=False)
os.replace(f"{OUT}PeakSet.csv.tmp", f"{OUT}PeakSet.csv")
say(f"wrote {OUT}.csv and {OUT}PeakSet.csv")
log.close()
