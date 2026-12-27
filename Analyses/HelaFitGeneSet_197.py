"""197 - the HeLa H2O2 mRNA set for the per-codon fits on FUCHS: the pool rule of 059b/128, the fittability exclusions of
128 applied to HeLa for the first time, a uniform random draw of 300, and the 50-mRNA pilot inside that draw.

Why (user 2026-12-18): the HeLa libraries are to be fitted per codon. Analysis 183 already drew 300 random HeLa mRNAs,
but with only the pool rule and the histone exclusion - the RNA and packing rules of 128 could not be applied because no
HeLa RNA coverage existed. It does now (195), and the load and the ribosome scale come from 196, so the same selection
method that produced the U251 and the HEK293 sets can be used here. The set of 183 is therefore replaced, not extended.

Pool rule (059b, as coded in 183): principal transcript complete, at least 100 codons, and in at least one time point the
mean footprint density from codon 16 to the last-but-one codon is >= 1 in every one of the three replicates. The pool is
rebuilt on the three time points that will be fitted (0, 1, 8 h); the 4 h point is excluded (user 2026-12-18), so a gene
that reached the threshold only at 4 h is no longer in the pool.

Fittability exclusions (128, in this order, a gene is reported under the first that applies):
  missing fitted profile       - fewer than 9 profiles (3 time points x 3 replicates);
  unusable load: replication-dependent histone (no poly(A)) - the 083 name pattern;
  unusable load: no RNA coverage - the load (RpfRNA_cov) is missing in any of the fitted profiles;
  ribosome target above full packing - median over the fitted profiles of k x RpfRNA_cov / ((codons - 1) / 10) > 1,
    with the HeLa ribosome scale k = 7.3;
  unusable load: single-position RNA pile-up - NEW for HeLa, not in 128: the RNA coverage peak of 195 sits on one
    position (at least 20 reads and peak >= 0.8 x reads) in any fitted profile, so the peak is not a coverage and the
    load computed from it is meaningless (found in 195 on ULBP3: 633 reads, peak 630, 95th percentile 1). This exclusion
    is possible only for HeLa because 195 reports the peak and the 95th percentile per gene; U251 and HEK293 were not
    screened for it.

Ribosome scale (k) = 7.3, the lower end of the route 2 range for HeLa in 071 (2.24e6 ribosomes per cell, active fraction
0.65-0.87, 200,000 mRNAs per cell -> 7.3-9.7). The same rule fixed U251 at 6.2, the lower end of its route 2 range
(6.2-8.3). Route 1 in 196 gives a median of 21 (5.6 codons/s) and 34 (3.5 codons/s) for HeLa, far above route 2; the same
overshoot appears whenever the Hein 2015 HeLa proteome is used gene by gene (069: k 13-21 for U251 against 3.9-6.2 from
U251's own proteome), so route 2 is taken here as it was for U251 and HEK293.

Draw: 300 mRNAs uniformly at random without replacement from the sorted eligible pool (numpy default_rng(197)). Pilot:
the first 50 of the drawn set in the same random order (default_rng(197) again, so the pilot is a random subset of the
draw and not the alphabetically first genes).

Outputs: HelaFitGeneSet_197.csv (kind gene / comparison / summary), HelaFitGeneSet_197Genes.txt (the 300),
HelaFitGeneSet_197Pilot.txt (the 50), HelaFitGeneSet_197.log.
"""
import os, re, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
OUT = f"{A}/HelaFitGeneSet_197"
K_HELA = 7.3
HOURS = (0, 1, 8)
N_PROFILES = 9
N_DRAW, N_PILOT = 300, 50
SEED = 197
HIST = re.compile(r"^H(1|2A|2B|3|4)C\d|^H1-[0-5]$|^H3-7$")        # 083 / 183 pattern

log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


say(f"197 HeLa fit gene set; k={K_HELA}, time points {HOURS}, {N_PROFILES} profiles per gene, draw {N_DRAW}, pilot {N_PILOT}, seed {SEED}")

# ---------------- pool rule of 059b / 183, on the three fitted time points
t = pd.read_csv(f"{A}/HelaH2o2Profiles_183.csv.gz",
                usecols=["gene", "principal_ENST", "principal_complete", "n_codons", "timepoint", "replicate", "rawRPF_codon_profile"])
t["hour"] = t.timepoint.astype(str).str.extract(r"(\d+)").astype(int)
t = t[t.principal_complete & (t.n_codons >= 100) & t.hour.isin(HOURS)].copy()
counts = {(g, h, int(r)): np.asarray(v.split(","), float)[:-1]
          for g, h, r, v in zip(t.gene, t.hour, t.replicate, t.rawRPF_codon_profile)}
pool = []
for g in t.gene.unique():
    for h in HOURS:
        ms = [counts[(g, h, r)][16:len(counts[(g, h, r)]) - 1].mean() if (g, h, r) in counts else 0 for r in (1, 2, 3)]
        if min(ms) >= 1:
            pool.append(g)
            break
pool = sorted(set(pool))
say(f"pool (059b rule on {HOURS} h): {len(pool)} genes, of {t.gene.nunique()} with a complete principal transcript and >= 100 codons")

# ---------------- per-gene table: profiles, codons, load, packing, pile-up
lo = pd.read_csv(f"{A}/HelaLoadAndScale_196.csv", low_memory=False)
lo = lo[lo.kind == "load"]
lo = lo[lo.gene.isin(pool)]
g = pd.DataFrame(index=pd.Index(pool, name="gene"))
g["codons"] = t.drop_duplicates("gene").set_index("gene").n_codons.reindex(pool) - 1
g["profiles"] = lo.groupby("gene").size().reindex(pool).fillna(0).astype(int)
g["histone"] = [bool(HIST.match(x)) for x in g.index]
g["nocov"] = g.profiles < N_PROFILES
g["pileup"] = lo.groupby("gene").pileup.any().reindex(pool).fillna(False)
g["load_median"] = lo.groupby("gene").RpfRNA_cov.median().reindex(pool)
g["packing_median"] = K_HELA * g.load_median / ((g.codons - 1) / 10)

g["exclusion"] = ""
g.loc[g.profiles == 0, "exclusion"] = "missing fitted profile"
m = (g.exclusion == "") & g.histone
g.loc[m, "exclusion"] = "unusable load: replication-dependent histone (no poly(A))"
m = (g.exclusion == "") & g.nocov
g.loc[m, "exclusion"] = "unusable load: no RNA coverage"
m = (g.exclusion == "") & (g.packing_median > 1)
g.loc[m, "exclusion"] = "ribosome target above full packing"
m = (g.exclusion == "") & g.pileup
g.loc[m, "exclusion"] = "unusable load: single-position RNA pile-up"
say("exclusions: " + ", ".join(f"{k} {v}" for k, v in g.exclusion[g.exclusion != ""].value_counts().items()))

elig = sorted(g.index[g.exclusion == ""])
say(f"eligible and fittable: {len(elig)} genes")
say(f"of the 300 drawn in 183 (pool rule and histones only), {len(set(pd.read_csv(f'{A}/HelaH2o2Decoding_183Genes.txt', header=None)[0]) & set(elig))} "
    f"are eligible under the full 128 rules")

# ---------------- draw
rng = np.random.default_rng(SEED)
drawn = rng.choice(elig, N_DRAW, replace=False)
pilot = sorted(drawn[:N_PILOT].tolist())
drawn_sorted = sorted(drawn.tolist())
open(f"{OUT}Genes.txt", "w").write("\n".join(drawn_sorted) + "\n")
open(f"{OUT}Pilot.txt", "w").write("\n".join(pilot) + "\n")
say(f"drawn {len(drawn_sorted)} genes (default_rng({SEED})); pilot {len(pilot)} genes, a random subset of the draw")

# ---------------- is the draw representative of the pool?
comp = []
dens = lo.groupby("gene").apply(lambda x: (x.footprints / (x.n_codons - 1)).median(), include_groups=False).reindex(elig)
tpm = lo.groupby("gene").RNA_TPM.median().reindex(elig)
for name, s in [("codons", g.codons.reindex(elig)), ("footprints per codon", dens),
                ("RNA_TPM", tpm), ("load (RpfRNA_cov)", g.load_median.reindex(elig))]:
    a_, b_ = s.reindex(drawn_sorted).dropna(), s.dropna()
    p = mannwhitneyu(a_, b_, alternative="two-sided")[1] if len(a_) and len(b_) else np.nan
    say(f"  {name}: drawn median {a_.median():.2f} vs eligible pool {b_.median():.2f}, Mann-Whitney p {p:.2f}")
    comp.append(dict(kind="comparison", what=name, drawn_median=a_.median(), pool_median=b_.median(), p=p))

g_out = g.reset_index().assign(kind="gene", drawn=g.index.isin(drawn_sorted), pilot=g.index.isin(pilot))
summary = [dict(kind="summary", what="pool", n=len(pool)), dict(kind="summary", what="eligible", n=len(elig)),
           dict(kind="summary", what="drawn", n=len(drawn_sorted)), dict(kind="summary", what="pilot", n=len(pilot)),
           dict(kind="summary", what="k_hela", n=K_HELA)]
pd.concat([g_out, pd.DataFrame(comp), pd.DataFrame(summary)], ignore_index=True).to_csv(f"{OUT}.csv.tmp", index=False)
os.replace(f"{OUT}.csv.tmp", f"{OUT}.csv")
say(f"wrote {OUT}.csv, {OUT}Genes.txt, {OUT}Pilot.txt")
log.close()
