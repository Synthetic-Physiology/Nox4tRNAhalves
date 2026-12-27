"""074: are the strongest single-codon peaks of the 292 U251 genes true pauses or library artefacts (PCR jackpots)?

Why (user, 2026-09-29, agreed): in the pilot fits the slowest elongation units are single codons with >= 10 footprints in
profiles averaging ~1 per codon; if they were true pauses they would cap the ribosome flux far below what the protein data
require (EEA1: at most ~280 proteins per mRNA per hour through its slowest unit vs ~1,300-2,000 needed). GSE141013 has no UMIs,
so one library can carry PCR jackpots. A true pause is raised in every library of the same condition; a jackpot in one only.
This is a data-quality check of single codons before the fit; the fits themselves stay one profile at a time.
Peaks: per measured RPF profile (rawRPF, U251 T0 replicates 1-2, T24 replicates 1-3), codons 16 to the last sense codon
  (cycloheximide start peak excluded) with >= 10 footprints and a height >= 5 (count / mean count per codon of that profile).
Test per peak: in every other library of the same condition, the height at the same codon, allowing +-1 codon (P-site
  assignment); the peak counts as reproduced in a library if its height there is >= 2.5 (half the peak threshold) and the
  count is >= 3. Classes: reproduced in all other libraries of the condition = true pause; in none = jackpot candidate; in
  some = partial. Also the height in the other time point (T0 vs T24) for information.
Also the mean profile around the reproducible peaks (kind metagene, offsets -60..+60).
Outputs: Gse141013PeakCheckSelected_074.csv (kind peak: one row per peak; kind gene; kind summary; kind metagene), .log.
"""
import numpy as np, pandas as pd
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; OUT = f"{A}/Gse141013PeakCheckSelected_074"
MINC, MINH, REPH, REPC, SKIP = 10, 5.0, 2.5, 3, 16
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


genes = [l.strip() for l in open(f"{A}/Gse141013PerCodonFit_067Genes.txt") if l.strip()]
p = pd.read_csv(f"{A}/Retired001To035/Gse141013GenomeProfiles_006.csv.gz",
                usecols=["gene", "principal_complete", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
p = p[p.principal_complete & p.gene.isin(genes) & (p.cell_line == "U251") & p.timepoint.isin(["T0", "T24"])]
prof = {(g, t, int(r)): np.asarray(v.split(","), float)[:-1] for g, t, r, v in zip(p.gene, p.timepoint, p.replicate, p.rawRPF_codon_profile)}
rows = []
for (g, t, r), x in prof.items():
    L = len(x); mean = x[SKIP:L - 1].mean()
    if mean <= 0:
        continue
    h = x / mean
    same = [(g, t, r2) for r2 in (1, 2, 3) if r2 != r and (g, t, r2) in prof]
    other = [(g, t2, r2) for t2 in ("T0", "T24") if t2 != t for r2 in (1, 2, 3) if (g, t2, r2) in prof]
    for i in np.where((x >= MINC) & (h >= MINH))[0]:
        if i < SKIP or i >= L - 1:
            continue

        def height(key):
            y = prof[key]; m = y[SKIP:L - 1].mean()
            if m <= 0:
                return np.nan, 0
            w = slice(max(i - 1, 0), min(i + 2, L)); j = max(range(w.start, w.stop), key=lambda k: y[k])
            return y[j] / m, y[j]
        hs = [height(k) for k in same]; ho = [height(k) for k in other]
        rep = [hh >= REPH and cc >= REPC for hh, cc in hs]
        cls = "true pause" if same and all(rep) else ("jackpot candidate" if same and not any(rep) else ("partial" if same else "no other library"))
        rows.append(dict(kind="peak", gene=g, timepoint=t, replicate=r, codon=int(i), count=x[i], height=h[i], mean_per_codon=mean,
                         other_libraries_same=len(same), reproduced_same=int(sum(rep)), heights_same=" ".join(f"{hh:.1f}" for hh, _ in hs),
                         heights_other_timepoint=" ".join(f"{hh:.1f}" for hh, _ in ho), cls=cls))
df = pd.DataFrame(rows)
say(f"profiles {len(prof)} of {len({k[0] for k in prof})} genes; peaks (>= {MINC} footprints, height >= {MINH}) {len(df)} in {df.gene.nunique()} genes")
for c, n in df.cls.value_counts().items():
    say(f"  {c}: {n} ({n / len(df):.0%})")
top = df.sort_values("height", ascending=False)
say("strongest peaks: " + "; ".join(f"{r.gene} {r.timepoint} rep {r.replicate} codon {r.codon} height {r.height:.0f} ({r.cls}; same condition {r.heights_same})" for r in top.head(8).itertuples()))
for gname in ("EPB41L2", "EEA1", "LRWD1"):
    x = df[(df.gene == gname) & (df.timepoint == "T24") & (df.replicate == 1)].sort_values("height", ascending=False)
    say(f"{gname} T24 rep 1: {len(x)} peaks; " + "; ".join(f"codon {r.codon} count {r.count:.0f} height {r.height:.0f} -> {r.cls} ({r.heights_same})" for r in x.head(6).itertuples()))
# mean profile around the reproducible peaks (height >= 10): a true flux-limiting pause would show a queue upstream (extra
# density about one footprint, 9-10 codons, before the peak) and depletion downstream; other peaks in the window are left out
W = 60; acc = []
for r in df[(df.cls == "true pause") & (df.height >= 10)].itertuples():
    x = prof[(r.gene, r.timepoint, int(r.replicate))]; L = len(x); i = int(r.codon)
    if i - W < SKIP or i + W >= L - 1:
        continue
    seg = x[i - W:i + W + 1].copy(); seg[W] = np.nan; o = np.arange(len(seg)); seg[(seg >= MINC) & (o != W)] = np.nan
    acc.append(seg / x[SKIP:L - 1].mean())
mg = np.nanmean(np.array(acc), axis=0); off = np.arange(-W, W + 1)
band = lambda lo, hi: float(np.nanmean(mg[(off >= lo) & (off <= hi)]))
say(f"mean profile around {len(acc)} reproducible peaks (height >= 10): upstream -60..-31 {band(-60, -31):.2f}, -30..-11 {band(-30, -11):.2f}, "
    f"-10..-1 {band(-10, -1):.2f}; downstream +1..+10 {band(1, 10):.2f}, +11..+30 {band(11, 30):.2f}, +31..+60 {band(31, 60):.2f} (profile mean = 1)")
A_ = np.array(acc); se_ = np.nanstd(A_, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(A_), axis=0))  # added 2026-10-09: SE per offset for the figure
metagene = pd.DataFrame(dict(kind="metagene", offset=off, mean_height=mg, se=se_, peaks=len(acc)))
gene = df.groupby("gene").cls.value_counts().unstack(fill_value=0).reset_index().assign(kind="gene")
summ = pd.DataFrame([dict(kind="summary", cls=c, peaks=n, share=n / len(df)) for c, n in df.cls.value_counts().items()])
pd.concat([df, gene, summ, metagene], ignore_index=True).to_csv(f"{OUT}.csv", index=False)
log.close()
