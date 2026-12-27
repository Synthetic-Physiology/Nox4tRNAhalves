"""040: are zero-count codons sampling? Held-out test of Poisson and negative-binomial counting per group.

Selected mRNAs (039), codons 16..n-1 (P-site codons 0-15 excluded). For each replicate j of a group, the expected count
at codon i is m_ij = T_j * shape_i, where T_j is replicate j's footprint total on the gene and shape_i is the
profile of the OTHER replicates of the group (their counts summed only to estimate a shape; each other replicate is
first normalised to its own total, then averaged; pseudocount 0.5 footprints spread evenly so that no codon has shape
0). Poisson: P(0) = exp(-m). Negative binomial with one size parameter r per group (maximum likelihood on a random 1 M
codon subsample of that group): P(0) = (r / (r + m))^r. Observed zero fractions are compared with both predictions in
bins of m. Replicates without any footprint on a gene are skipped for that gene. SRR10533468 is kept (it is part of U343 T1).
Outputs: Gse141013ZeroModel_040.csv (kind bin: per group x bin observed / Poisson / NB zero fraction; kind group:
  fitted r, log-likelihoods, overall zero fractions), .log.
"""
import numpy as np, pandas as pd
from scipy.special import gammaln

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
OUT = f"{A}/Gse141013ZeroModel_040"
SKIP = 16
rng = np.random.default_rng(40)
log = open(f"{OUT}.log", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


sel = pd.read_csv(f"{A}/Gse141013GroupTables_039Selection.csv")
genes = set(sel[sel.selected].gene)
p = pd.read_csv(f"{A}/Retired001To035/Gse141013GenomeProfiles_006.csv.gz",
                usecols=["gene", "principal_complete", "run_ribo", "cell_line", "timepoint", "replicate",
                         "rawRPF_codon_profile"])
p = p[p.principal_complete & p.gene.isin(genes)]
p["group"] = p.cell_line + "_" + p.timepoint


def nb_ll(k, m, r):
    return (gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(r / (r + m)) + k * np.log(m / (r + m))).sum()


bins = np.r_[0, np.logspace(-2, 2.5, 19), np.inf]
rows = []
for gname, gp in p.groupby("group"):
    K, M = [], []
    for gene, x in gp.groupby("gene"):
        if x.replicate.nunique() < 2:
            continue
        prof = {r: np.asarray(v.split(","), float)[SKIP:] for r, v in zip(x.replicate, x.rawRPF_codon_profile)}
        L = len(next(iter(prof.values())))
        for j, cj in prof.items():
            if cj.sum() == 0:                              # no footprints in this replicate: no expectation
                continue
            others = [c / max(c.sum(), 1) for r, c in prof.items() if r != j]
            sh = np.mean(others, axis=0)
            n_o = np.mean([prof[r].sum() for r in prof if r != j])
            sh = (sh * n_o + 0.5 / L) / (n_o + 0.5)
            K.append(cj); M.append(cj.sum() * sh)
    K = np.concatenate(K); M = np.concatenate(M)
    idx = rng.choice(len(K), size=min(1_000_000, len(K)), replace=False)
    grid = np.logspace(-1, 3, 41)
    lls = np.array([nb_ll(K[idx], M[idx], r) for r in grid])
    r_hat = grid[lls.argmax()]
    fine = np.logspace(np.log10(r_hat) - 0.1, np.log10(r_hat) + 0.1, 21)
    r_hat = fine[np.argmax([nb_ll(K[idx], M[idx], r) for r in fine])]
    ll_pois = (K[idx] * np.log(M[idx]) - M[idx] - gammaln(K[idx] + 1)).sum()
    ll_nb = nb_ll(K[idx], M[idx], r_hat)
    z = K == 0; p_pois = np.exp(-M); p_nb = (r_hat / (r_hat + M)) ** r_hat
    b = np.digitize(M, bins) - 1
    for k in range(len(bins) - 1):
        s = b == k
        if s.sum() < 200:
            continue
        rows.append(dict(kind="bin", group=gname, m_lo=bins[k], m_hi=bins[k + 1], m_median=np.median(M[s]),
                         codons=int(s.sum()), zero_observed=z[s].mean(), zero_poisson=p_pois[s].mean(),
                         zero_nb=p_nb[s].mean()))
    rows.append(dict(kind="group", group=gname, codons=len(K), r=r_hat, ll_poisson=ll_pois, ll_nb=ll_nb,
                     zero_observed=z.mean(), zero_poisson=p_pois.mean(), zero_nb=p_nb.mean()))
    say(f"{gname}: {len(K)} codons; NB size r {r_hat:.2f}; logL per codon Poisson {ll_pois/len(idx):.4f} "
        f"NB {ll_nb/len(idx):.4f}; zero fraction observed {z.mean():.4f}, Poisson {p_pois.mean():.4f}, NB {p_nb.mean():.4f}")
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
log.close()
