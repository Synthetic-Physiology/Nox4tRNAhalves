"""047: does what was found in GSE141013 recur in KS2059 (HEK293, Nox4 vs control, 3 + 3 replicates, shallower)?

Input: KS2059GenomeProfiles_047.csv.gz (the 006 exporter applied to KS2059) and, for comparison, the GSE141013 export
(006) with the 039 selection and 042 results.
Selection in KS2059: principal transcript with complete CDS >= 100 codons, well loaded (039 rule: min over the replicates
of a condition of footprints per codon on P-site codons 16..n-2 >= 1) in at least one condition, taken into both.
Tests, each per condition, replicates never summed:
  1. Depth: footprints per library on the selected mRNAs, and on the GSE141013 selection (5,795 mRNAs) for comparison.
  2. Held-out score (042 method): leave one replicate out; uniform, codon-level prior (P/A-site weights + per-gene
     gradient beta), per-codon model with Gamma(a, a) shrinkage for a in 0.1..100; NB log-likelihood with size r
     fitted per condition as in 040 (grid ML on held-out counts against the other replicates' mean shape).
  3. Codon dwell d(c) (P-site weights, 61 sense codons): Spearman between the KS2059 conditions and against each
     GSE141013 group (042 weights).
  4. Profile shape (046 method, genes >= 400 codons): ramp (16-65 / middle), stop rise (-60..-11 / middle), stop peak
     (-2..-1 / middle), per replicate; fraction of genes with beta < 0.
  5. Per-gene shapes across data sets: for mRNAs selected in both data sets with the same principal transcript, the
     Pearson correlation of the per-codon model shape (a = 1, 21-codon running mean, codons 16..n-2) between KS2059
     control and each GSE141013 group, and between U251 T0 and U343 T0 as the within-GSE141013 reference.
Outputs: KS2059Reproducibility_047.csv (kinds depth, score, dwell, shape, genecorr), .log.
"""
import gzip, numpy as np, pandas as pd
from scipy.special import gammaln
from scipy.stats import spearmanr

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
FA = "Ribomodel/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
OUT = f"{A}/KS2059Reproducibility_047"
SKIP, MINLEN, SMOOTH = 16, 100, 21
AGRID = [0.1, 0.3, 1, 3, 10, 30, 100]
BGRID = np.linspace(-3, 3, 61)
log = open(f"{OUT}.log", "w")
out = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


B = "TCAG"; CODON = {a + b + c: 16 * i + 4 * j + k for i, a in enumerate(B) for j, b in enumerate(B) for k, c in enumerate(B)}
NAME = {v: k for k, v in CODON.items()}; SENSE = [c for c in range(64) if NAME[c] not in ("TAA", "TAG", "TGA")]
cols = ["gene", "principal_ENST", "principal_complete", "n_codons", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"]
ks = pd.read_csv(f"{A}/KS2059GenomeProfiles_047.csv.gz", usecols=cols)
ks = ks[ks.principal_complete & (ks.n_codons >= MINLEN)].copy(); ks["group"] = "KS2059_" + ks.timepoint
gse = pd.read_csv(f"{A}/Retired001To035/Gse141013GenomeProfiles_006.csv.gz", usecols=cols)
gse = gse[gse.principal_complete]; gse["group"] = gse.cell_line + "_" + gse.timepoint
gsel = pd.read_csv(f"{A}/Gse141013GroupTables_039Selection.csv"); gsel = gsel[gsel.selected]
gse = gse[gse.gene.isin(gsel.gene)]
for d in (ks, gse):
    d["fp"] = [np.asarray(v.split(","), float)[SKIP:-1].sum() for v in d.rawRPF_codon_profile]
    d["fpc"] = d.fp / (d.n_codons - 1 - SKIP)
mn = ks.pivot_table(index="gene", columns="group", values="fpc", aggfunc="min")
ksel = set(mn.index[(mn >= 1).any(axis=1)])
ks = ks[ks.gene.isin(ksel)]
say("KS2059 well loaded:", {g: int((mn[g] >= 1).sum()) for g in mn.columns}, "selected (union):", len(ksel))
for g, x in ks.groupby(["group", "replicate"]):
    out.append(dict(kind="depth", dataset="KS2059", group=g[0], replicate=g[1], genes=len(x), footprints=x.fp.sum()))
for g, x in gse.groupby(["group", "replicate"]):
    out.append(dict(kind="depth", dataset="GSE141013", group=g[0], replicate=g[1], genes=len(x), footprints=x.fp.sum()))
dp = pd.DataFrame([o for o in out if o["kind"] == "depth"])
say("footprints per library on the own selection: KS2059 median %.2e, GSE141013 median %.2e" %
    (dp[dp.dataset == "KS2059"].footprints.median(), dp[dp.dataset == "GSE141013"].footprints.median()))
common = ks[ks.gene.isin(set(gse.gene))].groupby(["group", "replicate"]).fp.sum()
say("KS2059 footprints on mRNAs selected in both data sets, per library:", common.astype(int).to_dict())

want = {}
for d in (ks, gse):
    for e, g in zip(d.principal_ENST.str.split(".").str[0], d.gene):
        want[e] = g
seqs = {}
with gzip.open(FA, "rt") as f:
    keep = None
    for line in f:
        if line[0] == ">":
            h = line[1:].strip().split("|"); e = h[0].split(".")[0]; keep = None
            if e in want:
                c = [x for x in h if x.startswith("CDS:")][0][4:].split("-"); keep = (e, int(c[0]) - 1, int(c[1])); seqs[keep] = []
        elif keep:
            seqs[keep].append(line.strip())
ctype = {e: np.array([CODON.get(s[3 * i:3 * i + 3], 0) for i in range(len(s) // 3)])
         for (e, a, b), v in seqs.items() for s in ["".join(v)[a:b]]}


def nb_ll(k, mu, r):
    mu = np.maximum(mu, 1e-300)
    return gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(r / (r + mu)) + k * np.log(mu / (r + mu))


class Group:
    """Flat per-codon arrays (P-site codons 16..n-2) of one group; counts per replicate."""
    def __init__(self, x):
        x = x.copy(); x["enst"] = x.principal_ENST.str.split(".").str[0]
        first = x.drop_duplicates("gene").set_index("gene")
        self.genes = sorted(g for g in first.index if first.enst[g] in ctype and len(ctype[first.enst[g]]) == first.n_codons[g])
        self.enst = {g: first.enst[g] for g in self.genes}; ng = len(self.genes); self.ng = ng
        L = {g: first.n_codons[g] for g in self.genes}; self.L = L
        self.gi = np.concatenate([np.full(L[g] - 1 - SKIP, i) for i, g in enumerate(self.genes)])
        self.pos = np.concatenate([np.arange(SKIP, L[g] - 1) / L[g] for g in self.genes])
        self.cp = np.concatenate([ctype[self.enst[g]][SKIP:L[g] - 1] for g in self.genes])
        self.ca = np.concatenate([ctype[self.enst[g]][SKIP + 1:L[g]] for g in self.genes])
        self.starts = np.r_[0, np.cumsum(np.bincount(self.gi, minlength=ng))]
        self.cnt = {}
        for r, y in x.groupby("replicate"):
            y = y.set_index("gene").rawRPF_codon_profile
            self.cnt[r] = np.concatenate([np.asarray(y[g].split(","), float)[SKIP:L[g] - 1] if g in y.index
                                          else np.zeros(L[g] - 1 - SKIP) for g in self.genes])
        self.tot = {r: np.bincount(self.gi, c, ng) for r, c in self.cnt.items()}

    def weights(self, C, E, beta, rounds=6):
        gi, ng = self.gi, self.ng; wP = np.ones(64); wA = np.ones(64)
        for _ in range(rounds):
            for which in (0, 1):
                m = wP[self.cp] * wA[self.ca] * np.exp(beta[gi] * self.pos); s = m / np.bincount(gi, m, ng)[gi]; mu = E * s
                if which == 0:
                    wP *= np.bincount(self.cp, C, 64) / np.maximum(np.bincount(self.cp, mu, 64), 1e-12)
                else:
                    wA *= np.bincount(self.ca, C, 64) / np.maximum(np.bincount(self.ca, mu, 64), 1e-12)
                wP /= np.exp(np.mean(np.log(wP[wP > 0]))); wA /= np.exp(np.mean(np.log(wA[wA > 0])))
        m = wP[self.cp] * wA[self.ca] * np.exp(beta[gi] * self.pos)
        return wP, wA, m / np.bincount(gi, m, ng)[gi]

    def fit(self, reps):
        C = sum(self.cnt[r] for r in reps); Eg = sum(self.tot[r] for r in reps); E = Eg[self.gi]
        _, _, base = self.weights(C, E, np.zeros(self.ng))
        ll = np.empty((len(BGRID), self.ng))
        for k, b in enumerate(BGRID):
            m = base * np.exp(b * self.pos); s = m / np.bincount(self.gi, m, self.ng)[self.gi]
            ll[k] = np.bincount(self.gi, C * np.log(np.maximum(E * s, 1e-300)) - E * s, self.ng)
        beta = BGRID[ll.argmax(0)]
        wP, wA, m1 = self.weights(C, E, beta)
        return dict(C=C, Eg=Eg, E=E, wP=wP, wA=wA, m1=m1, beta=beta)

    def shape(self, f, a):
        s = f["m1"] * (a + f["C"]) / (a + f["m1"] * f["E"])
        return s / np.bincount(self.gi, s, self.ng)[self.gi]


def dwell(grp, wP):
    u = np.bincount(grp.cp, minlength=64).astype(float)
    return wP / (np.sum(u * wP) / u.sum())


G = {g: Group(x) for g, x in ks.groupby("group")}
res_dwell, res_fit = {}, {}
for gname, grp in G.items():
    reps = sorted(grp.cnt)
    # NB size r per condition (040 method, on the other replicates' mean shape)
    K, M = [], []
    for h in reps:
        others = [r for r in reps if r != h]
        sh = sum(grp.cnt[r] / np.maximum(grp.tot[r][grp.gi], 1) for r in others) / len(others)
        n_o = sum(grp.tot[r] for r in others)[grp.gi] / len(others); Lg = np.bincount(grp.gi, minlength=grp.ng)[grp.gi]
        sh = (sh * n_o + 0.5 / Lg) / (n_o + 0.5)
        ok = grp.tot[h][grp.gi] > 0
        K.append(grp.cnt[h][ok]); M.append((grp.tot[h][grp.gi] * sh)[ok])
    K = np.concatenate(K); M = np.concatenate(M)
    grid = np.logspace(-1, 3, 81); rr = grid[np.argmax([nb_ll(K, M, r).sum() for r in grid])]
    say(f"{gname}: {grp.ng} genes, {len(reps)} replicates, NB size r {rr:.2f}")
    for h in reps:
        tr = [r for r in reps if r != h]; f = grp.fit(tr)
        use = ((f["Eg"] > 0) & (grp.tot[h] > 0))[grp.gi]; kh = grp.cnt[h]; Eh = grp.tot[h][grp.gi]
        s0 = 1.0 / np.bincount(grp.gi, minlength=grp.ng)[grp.gi]
        ll0 = nb_ll(kh, Eh * s0, rr)[use].sum(); nc = use.sum()
        res = {"M1 codon-level": nb_ll(kh, Eh * f["m1"], rr)[use].sum()}
        for a in AGRID:
            res[f"M2 a={a:g}"] = nb_ll(kh, Eh * grp.shape(f, a), rr)[use].sum()
        for m, v in res.items():
            out.append(dict(kind="score", dataset="KS2059", group=gname, replicate=h, model=m, codons=int(nc), r=rr,
                            gain_vs_M0=(v - ll0) / nc))
        say(f"{gname} held-out rep {h}: " + ", ".join(f"{m} {(v - ll0) / nc:+.4f}" for m, v in res.items()))
    f = grp.fit(reps); res_fit[gname] = f; res_dwell[gname] = dwell(grp, f["wP"])

# 3. codon dwell against GSE141013 (042 weights)
w = pd.read_csv(f"{A}/Gse141013CodonFit_042.csv", low_memory=False).query("kind == 'weight'")
gd = {g: x.set_index("codon").dwell for g, x in w.groupby("group")}
kk = sorted(res_dwell)
rho = spearmanr(res_dwell[kk[0]][SENSE], res_dwell[kk[1]][SENSE])[0]
out.append(dict(kind="dwell", group_a=kk[0], group_b=kk[1], spearman=rho)); say(f"dwell {kk[0]} vs {kk[1]}: Spearman {rho:.2f}")
for k in kk:
    for g, v in gd.items():
        rho = spearmanr(res_dwell[k][SENSE], v[[NAME[c] for c in SENSE]].to_numpy())[0]
        out.append(dict(kind="dwell", group_a=k, group_b=g, spearman=rho))
    say(f"dwell {k} vs GSE141013 groups: " + ", ".join(f"{g} {o['spearman']:.2f}" for g, o in
                                                       zip(gd, [o for o in out if o['kind'] == 'dwell' and o['group_a'] == k][-len(gd):])))

# 4. profile shape (046 method)
for gname, grp in G.items():
    f = res_fit[gname]; wP, wA = f["wP"], f["wA"]
    for r in sorted(grp.cnt):
        M = []
        for j, g in enumerate(grp.genes):
            n = grp.L[g]
            if n < 400:
                continue
            c = np.r_[np.zeros(SKIP), grp.cnt[r][grp.starts[j]:grp.starts[j + 1]]]    # P-site codons 0..n-2
            if c[SKIP:].sum() == 0:
                continue
            rr_ = c / c[SKIP:].mean(); mid = rr_[150:n - 150].mean()
            if mid <= 0:
                continue
            M.append((mid, rr_[16:66].mean(), rr_[n - 61:n - 11].mean(), rr_[n - 3:n - 1].mean()))
        M = np.array(M).mean(0)
        o = dict(kind="shape", dataset="KS2059", group=gname, replicate=r, ramp=M[1] / M[0], stop_rise=M[2] / M[0],
                 stop_peak=M[3] / M[0], frac_beta_neg=(f["beta"] < 0).mean())
        out.append(o)
        say(f"{gname} rep {r}: ramp {o['ramp']:.3f}, stop rise {o['stop_rise']:.3f}, stop peak {o['stop_peak']:.2f}, "
            f"beta < 0 in {o['frac_beta_neg']:.2f}")

# 5. per-gene shapes across data sets
ctrl = G["KS2059_control"]; fk = res_fit["KS2059_control"]; sk = ctrl.shape(fk, 1.0)
gse_sel = gse[gse.gene.isin(ctrl.genes)]
same = {g for g, e in zip(gse_sel.gene, gse_sel.principal_ENST.str.split(".").str[0]) if ctrl.enst.get(g) == e}
say("mRNAs selected in both data sets with the same principal transcript:", len(same))
GG = {g: Group(x[x.gene.isin(same)]) for g, x in gse_sel[gse_sel.gene.isin(same)].groupby("group")}
sm = lambda v: np.convolve(v, np.ones(SMOOTH) / SMOOTH, "valid")
shapes = {"KS2059_control": {g: sk[ctrl.starts[j]:ctrl.starts[j + 1]] for j, g in enumerate(ctrl.genes) if g in same}}
for g, grp in GG.items():
    s = grp.shape(grp.fit(sorted(grp.cnt)), 1.0)
    shapes[g] = {x: s[grp.starts[j]:grp.starts[j + 1]] for j, x in enumerate(grp.genes)}
pairs = [("KS2059_control", g) for g in GG] + [("U251_T0", "U343_T0"), ("U251_T0", "U251_T24")]
for a_, b_ in pairs:
    gs = sorted(set(shapes[a_]) & set(shapes[b_]))
    rs = [np.corrcoef(sm(shapes[a_][g]), sm(shapes[b_][g]))[0, 1] for g in gs if len(shapes[a_][g]) > 3 * SMOOTH]
    out.append(dict(kind="genecorr", group_a=a_, group_b=b_, genes=len(rs), median_r=np.nanmedian(rs),
                    q25=np.nanpercentile(rs, 25), q75=np.nanpercentile(rs, 75)))
    say(f"per-gene shape correlation {a_} vs {b_}: {len(rs)} genes, median r {np.nanmedian(rs):.2f} "
        f"(IQR {np.nanpercentile(rs, 25):.2f}-{np.nanpercentile(rs, 75):.2f})")
pd.DataFrame(out).to_csv(f"{OUT}.csv", index=False)
log.close()
