"""080 sites: merge the local changes of the elongation rate (080, single codons, FDR < 0.1) into regions, mark regions with a
capture peak in any profile of the gene, and check every region against the measured RPF profiles.

Check: per region the measured footprints per codon relative to the profile mean (codons 16 to the last sense codon), mean over
the replicates of each group. A site that becomes faster at T24 should carry relatively fewer footprints at T24, a slower one
more (measured_agrees); replicates_separate = all T24 replicates beyond all T0 replicates (20 % expected by chance for 2 against 3).
Regions with a capture peak count by their non-capture codons (2026-10-06, 090: the rate changes there are real; only the capture codon itself does not follow the density); before, regions with a capture peak were not counted
as local changes (counted = False).
Outputs: Gse141013LocalChangeSelected_080Regions.csv (one row per region, with the check), printed summary.
"""
import glob, os, re
import numpy as np, pandas as pd
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
d = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False)
ch = d[(d.kind == "change") & (d.determinant == "log2 lambda") & (d.resolution == 1)]
cap = {}
for f in glob.glob("Gse141013PerCodonFit_073ProductionFits/*.csv"):
    g = re.match(r"(.+)_U251_T\d+_rep\d_s\d", os.path.basename(f)).group(1)
    if g not in set(ch.gene):
        continue
    p = pd.read_csv(f, low_memory=False, usecols=["kind", "codon", "capture_peak"]); p = p[p.kind == "params"]
    cap.setdefault(g, set()).update(p.codon[p.capture_peak.astype(str) == "True"].astype(int))
pr = pd.read_csv("Retired001To035/Gse141013GenomeProfiles_006.csv.gz", usecols=["gene", "principal_complete", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
pr = pr[pr.principal_complete & pr.gene.isin(set(ch.gene)) & (pr.cell_line == "U251") & pr.timepoint.isin(["T0", "T24"])]
prof = {(g, t, int(r)): np.asarray(v.split(","), float)[:-1] for g, t, r, v in zip(pr.gene, pr.timepoint, pr.replicate, pr.rawRPF_codon_profile)}
rows = []
for g, v in ch.sort_values("start").groupby("gene"):
    s = v.start.to_numpy().astype(int); brk = np.r_[0, np.where(np.diff(s) > 1)[0] + 1, len(s)]
    for a, b in zip(brk[:-1], brk[1:]):
        w = v.iloc[a:b]; st, en = int(w.start.min()), int(w.start.max())
        faster = w.difference.mean() > 0; capc = [k for k in range(st, en + 1) if k in cap.get(g, set())]; c = bool(capc)
        # 2026-10-06 (090, user): a region counts by its non-capture codons; the capture codons are left out of the site and the check
        nonc = [k for k in range(st, en + 1) if k not in capc]; wn = w[w.start.astype(int).isin(nonc)]
        site = int(wn.sort_values("fdr").start.iloc[0]) if len(wn) else -1
        rel = {}
        for t, reps in (("T0", (1, 2)), ("T24", (1, 2, 3))):
            rel[t] = []
            for k in reps:
                x = prof[(g, t, k)]; L = len(x); rel[t].append(x[nonc if nonc else list(range(st, en + 1))].mean() / x[16:L - 1].mean())
        t0, t24 = np.mean(rel["T0"]), np.mean(rel["T24"])
        rows.append(dict(gene=g, start=st, end=en, codons=b - a, direction="faster at T24" if faster else "slower at T24",
                         log2_lambda_change=w.difference.mean(), min_fdr=w.fdr.min(), cap=c, density_t0=t0, density_t24=t24,
                         log2_density_change=np.log2((t24 + 1e-3) / (t0 + 1e-3)), measured_agrees=bool((t24 < t0) if faster else (t24 > t0)),
                         replicates_separate=bool(min(rel["T24"]) > max(rel["T0"]) or max(rel["T24"]) < min(rel["T0"])), counted=bool(nonc),
                         site=site, capture_codons=len(capc)))
o = pd.DataFrame(rows); o.to_csv("Gse141013LocalChangeSelected_080Regions.csv", index=False)
k = o[o.counted]
print(f"regions {len(o)} in {o.gene.nunique()} genes; with capture peak {int(o.cap.sum())}, of which {int((o.cap & o.counted).sum())} counted by their non-capture codons "
      f"(measured agrees {o[o.cap & o.counted].measured_agrees.mean():.0%}) and {int((o.cap & ~o.counted).sum())} excluded (capture codons only)")
print(f"counted local changes: {len(k)} regions in {k.gene.nunique()} genes; faster at T24 {int((k.direction == 'faster at T24').sum())}, slower {int((k.direction == 'slower at T24').sum())}; "
      f"codons per region median {k.codons.median():.0f}, max {k.codons.max()}; measured density agrees {k.measured_agrees.mean():.0%}, replicates fully separated {k.replicates_separate.mean():.0%} (chance 20 %); "
      f"median |log2 density change| {k.log2_density_change.abs().median():.2f}")
