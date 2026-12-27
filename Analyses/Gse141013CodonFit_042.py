"""STATUS 2026-09-25: partly superseded; the rate parameters (lambda_ini, lambda_exit, slowest lambda, rate fields, synthesis rate) come from the mean-field inversion, not from a per-codon Gillespie fit; see Nox4tRNAMethods.md, audit.

042: per-codon fit with a codon-level prior, scored on held-out replicates; queue-aware rate fields for 043.

Region fitted: P-site codons 16..n-2 of the 5,795 selected mRNAs (039); n includes the stop codon, so n-2 is the last
sense codon (stop codon in the A site). Codons 0-15 are excluded (cycloheximide start peak); P-site n-1 (stop in the
P site, after termination) is not used.

Density model per gene, codon i, replicate j: expected count mu_ij = E_j * s_i, with E_j the gene's footprints in the
region in replicate j and s the shape (sum 1 over the region).
  M0 uniform: s_i = 1 / L.
  M1 codon-level: s_i ~ w_P[c_P(i)] * w_A[c_A(i)] * exp(beta_g * i / n). w_P, w_A: one weight per codon type in the P
     and the A site, per group, fitted on the training replicates of all genes (Poisson, alternating updates).
     beta_g: per-gene log change of density from start to stop after the codon correction (grid -3..3).
  M2 per codon with the codon-level prior: s_i ~ m_i * theta_i, m = M1 shape, theta_i ~ Gamma(a, a) (mean 1, strength
     a); posterior mean theta_i = (a + sum_j c_ij) / (a + m_i * sum_j E_j) over the training replicates, each with
     its own exposure (joint likelihood; replicates are not summed into one library). a -> 0 is the training-replicate
     mean (M3 = a 0.001), a -> infinity is M1.
Held-out score: leave one replicate out within the group, fit on the rest, negative-binomial log-likelihood of the
held-out counts with the group's size r (040) and mu = E_h * s_i. Reported per codon, relative to M0.

Rate field (for 043), fit on all replicates of the group with the group's best a. Density in ribosomes per codon on
the lattice of P-site codons 0..n-2: rho_i = N * s_i, N = k * RpfRNA_cov (geometric mean over replicates, 041),
k = 4.44 and 7; codons 0-15 take the M1 shape (not observed). Queue-aware mean-field inversion of the extended TASEP
(exclusion length D = FU + FD + 1 = 10, engine.py; Shaw et al. 2003):
  J_i = lambda_i * rho_i * (1 - W_i) / (1 - W_i + rho_{i+D}),  W_i = sum_{s=1..D} rho_{i+s} (sites beyond the lattice 0),
  so lambda_i = J_i * (1 - W_i + rho_{i+D}) / (rho_i * (1 - W_i)).  W is capped at 0.95.
Current J_i = lambda_ini * S(i), survival S(i) = exp(-kappa * i), kappa = max(-beta_g, 0) / n (per codon, the same at all
codons of a gene; density falling towards the stop is drop-off, a positive beta, density rising towards the stop, is left to lambda). Last lattice site n-2: its lambda is lambda_exit.
Time unit: the mean dwell of a codon, defined by the codon-level prior: dwell d(c) = w_P[c] / (usage-weighted mean of
w_P) (low-density limit). Per gene lambda_ini is fixed so that sum_i 1/lambda_i = sum_i d(c_P(i)) (the gene's
intrinsic transit time equals the one predicted by its codons). Per-gene speed differences beyond codon composition
are therefore not identifiable from a density profile.
Not fitted: restart r(i) and footprint(i). A density profile carries one number per codon; lambda(i), r(i) and
footprint(i) all act on that number, so they cannot be separated per codon. r = none, footprint = 10 codons.
Outputs: Gse141013CodonFit_042.csv (kind score: group x fold x model; kind weight: codon weights per group; kind
  gene: per gene x group x k lambda_ini, kappa, lambda_exit, T_transit, max W, slowest lambda), .log,
  Gse141013CodonFit_042Fields.npz (per group x k x gene: lambda field on codons 0..n-2 incl. lambda_exit, kappa, lambda_ini).
"""
import gzip, numpy as np, pandas as pd
from scipy.special import gammaln

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
FA = "Ribomodel/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
OUT = f"{A}/Gse141013CodonFit_042"
SKIP, D, WCAP = 16, 10, 0.95
KS = [4.44, 7.0]
AGRID = [1e-3, 0.1, 0.3, 1, 3, 10, 30, 100, 1e6]
BGRID = np.linspace(-3, 3, 61)
log = open(f"{OUT}.log", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


sel = pd.read_csv(f"{A}/Gse141013GroupTables_039Selection.csv"); sel = sel[sel.selected]
enst = dict(zip(sel.principal_ENST.str.split(".").str[0], sel.gene))
B = "TCAG"; CODON = {a + b + c: 16 * i + 4 * j + k for i, a in enumerate(B) for j, b in enumerate(B) for k, c in enumerate(B)}
seqs = {}
with gzip.open(FA, "rt") as f:
    keep = None
    for line in f:
        if line[0] == ">":
            h = line[1:].strip().split("|"); e = h[0].split(".")[0]; keep = None
            if e in enst:
                c = [x for x in h if x.startswith("CDS:")][0][4:].split("-"); keep = (enst[e], int(c[0]) - 1, int(c[1]))
                seqs[keep] = []
        elif keep:
            seqs[keep].append(line.strip())
cds = {g: "".join(v)[a:b] for (g, a, b), v in seqs.items()}
ctype = {g: np.array([CODON.get(s[3 * i:3 * i + 3], -1) for i in range(len(s) // 3)]) for g, s in cds.items()}
say("CDS sequences:", len(ctype))

tab = pd.read_csv(f"{A}/Gse141013GroupTables_039.csv", usecols=["gene", "run_ribo", "RpfRNA_cov"])
nb_r = pd.read_csv(f"{A}/Gse141013ZeroModel_040.csv").query("kind == 'group'").set_index("group").r
p = pd.read_csv(f"{A}/Retired001To035/Gse141013GenomeProfiles_006.csv.gz",
                usecols=["gene", "principal_complete", "run_ribo", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
p = p[p.principal_complete & p.gene.isin(ctype)].merge(tab, on=["gene", "run_ribo"], how="left")
p["group"] = p.cell_line + "_" + p.timepoint


def fit_weights(C, E, gi, cp, ca, pos, ng, beta=None, rounds=6):
    """Poisson fit of P- and A-site codon weights with gene exposures; C, E summed over training replicates per codon
    (C = counts, E = per-codon exposure = gene exposure). Returns w_P, w_A and the per-codon M1 shape."""
    wP = np.ones(64); wA = np.ones(64); b = np.zeros(ng) if beta is None else beta
    for _ in range(rounds):
        for which in (0, 1):
            m = wP[cp] * wA[ca] * np.exp(b[gi] * pos)
            s = m / np.bincount(gi, m, ng)[gi]
            mu = E * s
            if which == 0:
                wP *= np.bincount(cp, C, 64) / np.maximum(np.bincount(cp, mu, 64), 1e-12)
            else:
                wA *= np.bincount(ca, C, 64) / np.maximum(np.bincount(ca, mu, 64), 1e-12)
            wP /= np.exp(np.mean(np.log(wP[wP > 0]))); wA /= np.exp(np.mean(np.log(wA[wA > 0])))
    m = wP[cp] * wA[ca] * np.exp(b[gi] * pos)
    return wP, wA, m / np.bincount(gi, m, ng)[gi]


def fit_beta(C, E, gi, base, pos, ng):
    """Per-gene grid fit of beta (Poisson log-likelihood of the summed training counts given the base shape)."""
    ll = np.empty((len(BGRID), ng))
    for k, b in enumerate(BGRID):
        m = base * np.exp(b * pos); s = m / np.bincount(gi, m, ng)[gi]
        ll[k] = np.bincount(gi, C * np.log(np.maximum(E * s, 1e-300)) - E * s, ng)
    return BGRID[ll.argmax(0)]


def nb_ll(k, mu, r):
    return gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(r / (r + mu)) + k * np.log(np.maximum(mu, 1e-300) / (r + mu))


def m2_shape(m, C, Em, gi, ng, a):
    th = (a + C) / (a + Em)
    s = m * th
    return s / np.bincount(gi, s, ng)[gi]


rows, fields = [], {}
for gname, gp in p.groupby("group"):
    genes = sorted(set(gp.gene)); ng = len(genes); gid = {g: i for i, g in enumerate(genes)}
    reps = sorted(gp.replicate.unique())
    L = {g: len(ctype[g]) for g in genes}
    gi = np.concatenate([np.full(L[g] - 1 - SKIP, gid[g]) for g in genes])            # region: codons 16..n-2
    idx = np.concatenate([np.arange(SKIP, L[g] - 1) for g in genes])
    pos = np.concatenate([np.arange(SKIP, L[g] - 1) / L[g] for g in genes])
    cp = np.concatenate([ctype[g][SKIP:L[g] - 1] for g in genes]); ca = np.concatenate([ctype[g][SKIP + 1:L[g]] for g in genes])
    cp = np.where(cp < 0, 0, cp); ca = np.where(ca < 0, 0, ca)
    cnt = {}
    for r in reps:
        x = gp[gp.replicate == r].set_index("gene").rawRPF_codon_profile
        cnt[r] = np.concatenate([np.asarray(x[g].split(","), float)[SKIP:L[g] - 1] if g in x.index else np.zeros(L[g] - 1 - SKIP)
                                 for g in genes])
    tot = {r: np.bincount(gi, cnt[r], ng) for r in reps}
    rr = nb_r[gname]
    for h in reps:
        tr = [r for r in reps if r != h]
        C = sum(cnt[r] for r in tr); Eg = sum(tot[r] for r in tr); E = Eg[gi]
        ok = (Eg > 0) & (tot[h] > 0)
        wP, wA, base = fit_weights(C, E, gi, cp, ca, pos, ng)
        beta = fit_beta(C, E, gi, base, pos, ng)
        _, _, m1 = fit_weights(C, E, gi, cp, ca, pos, ng, beta=beta)
        kh = cnt[h]; Eh = tot[h][gi]; use = ok[gi]
        s0 = 1.0 / np.bincount(gi, minlength=ng)[gi]
        ll0 = nb_ll(kh, Eh * s0, rr)[use].sum()
        res = {"M0 uniform": ll0, "M1 codon-level": nb_ll(kh, Eh * m1, rr)[use].sum()}
        for a in AGRID[:-1]:
            res[f"M2 a={a:g}"] = nb_ll(kh, Eh * m2_shape(m1, C, m1 * E, gi, ng, a), rr)[use].sum()
        nc = use.sum()
        for mname, ll in res.items():
            rows.append(dict(kind="score", group=gname, heldout=h, model=mname, codons=int(nc), ll_per_codon=ll / nc,
                             gain_vs_M0=(ll - ll0) / nc))
        say(f"{gname} held-out rep {h}: " + ", ".join(f"{k} {(v - ll0) / nc:+.4f}" for k, v in res.items()))
    sc = pd.DataFrame([r for r in rows if r["kind"] == "score" and r["group"] == gname])
    best = sc.groupby("model").gain_vs_M0.mean(); a_best = float(best.filter(like="M2").idxmax().split("=")[1])
    say(f"{gname}: best a {a_best:g} (mean gain {best.max():+.4f} per codon)")

    # final fit on all replicates of the group
    C = sum(cnt.values()); Eg = sum(tot.values()); E = Eg[gi]
    wP, wA, base = fit_weights(C, E, gi, cp, ca, pos, ng)
    beta = fit_beta(C, E, gi, base, pos, ng)
    wP, wA, m1 = fit_weights(C, E, gi, cp, ca, pos, ng, beta=beta)
    s2 = m2_shape(m1, C, m1 * E, gi, ng, a_best)
    usage = np.bincount(cp, minlength=64).astype(float)
    dwell = wP / (np.sum(usage * wP) / usage.sum())
    for c in range(64):
        rows.append(dict(kind="weight", group=gname, codon=[k for k, v in CODON.items() if v == c][0], w_P=wP[c], w_A=wA[c],
                         dwell=dwell[c], usage=int(usage[c])))
    load = gp.groupby("gene").RpfRNA_cov.apply(lambda v: np.exp(np.mean(np.log(v[v > 0]))) if (v > 0).any() else np.nan)
    starts = np.r_[0, np.cumsum(np.bincount(gi, minlength=ng))]
    for g in genes:
        j = gid[g]; n = L[g]
        if Eg[j] <= 0 or not np.isfinite(load.get(g, np.nan)):
            continue
        sl = slice(starts[j], starts[j + 1])
        c0 = ctype[g][:n - 1]; c0 = np.where(c0 < 0, 0, c0); a0 = ctype[g][1:n]; a0 = np.where(a0 < 0, 0, a0)
        prior = wP[c0] * wA[a0] * np.exp(beta[j] * np.arange(n - 1) / n)     # M1 shape on the full lattice 0..n-2
        prior = prior / prior[SKIP:].sum()
        s_full = np.r_[prior[:SKIP], s2[sl]]                                  # observed region scaled like the prior
        s_full = s_full / s_full.sum()
        kap = max(-beta[j], 0.0) / n
        T_prior = dwell[c0].sum()
        for k in KS:
            N = k * load[g]; rho = N * s_full
            cs = np.r_[0, np.cumsum(np.r_[rho, np.zeros(D)])]
            W = cs[np.arange(n - 1) + 1 + D] - cs[np.arange(n - 1) + 1]          # sum rho_{i+1..i+D}
            Wc = np.minimum(W, WCAP); ahead = np.r_[rho[D:], np.zeros(D)]
            S = np.exp(-kap * np.arange(n - 1))
            lam1 = S * (1 - Wc + ahead) / (rho * (1 - Wc))                    # lambda at J0 = 1
            J0 = (1 / lam1).sum() / T_prior
            lam = J0 * lam1
            fields[(gname, k, g)] = (lam.astype(np.float32), kap, J0)
            rows.append(dict(kind="gene", group=gname, gene=g, k=k, n_codons=n, N=N, lam_ini=J0, beta=beta[j], kappa=kap,
                             lam_exit=lam[-1], T_transit=(1 / lam).sum(), W_max=W.max(), frac_W_capped=(W > WCAP).mean(),
                             lam_slow=lam[SKIP:-1].min(), lam_median=np.median(lam)))
    x = pd.DataFrame([r for r in rows if r["kind"] == "gene" and r["group"] == gname])
    for k in KS:
        y = x[x.k == k]
        say(f"{gname} k {k:g}: {len(y)} genes; lambda_ini median {y.lam_ini.median():.4f} per mean dwell; beta median "
            f"{y.beta.median():+.2f} (<0 = drop-off in {(y.beta < 0).mean():.2f}, kappa median {y.kappa.median()*1e3:.3f} per 1000 codons); max W median {y.W_max.median():.2f}, genes with W > "
            f"{WCAP} {(y.frac_W_capped > 0).mean():.3f}; lambda_exit median {y.lam_exit.median():.2f}")

out = pd.DataFrame(rows); out.to_csv(f"{OUT}.csv", index=False)
np.savez_compressed(f"{OUT}Fields.npz", **{f"{g}|{k:g}|{gene}|lam": v[0] for (g, k, gene), v in fields.items()},
                    **{f"{g}|{k:g}|{gene}|kap_ini": np.array([v[1], v[2]]) for (g, k, gene), v in fields.items()})
s = out[out.kind == "score"].groupby(["group", "model"]).gain_vs_M0.mean().unstack()
say(s.round(4).to_string())
log.close()
