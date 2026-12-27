"""199 interim (2026-12-25): the same code as HelaPilotFittedFeatures_199.py, run on every HeLa gene with all 18 fits done (5,291 of 5,400
fits on 2026-12-25; 8 long genes still running). User 2026-12-25: "look at the fits we have so far to see where the results point to".
Outputs HelaInterimFittedFeatures_199.*. Original description follows.

199 — Preliminary HeLa values for every fitted-rate panel of V05 (Figures 5, S3, S4B, S6), from the 49 complete random pilot genes.

User 2026-12-23: "Figures 5, S3, S4, S6 miss the preliminary HeLa data". The HEK293 and U251 values of these panels come from the fitted
elongation rates (λ) of 300 random mRNAs per cell type; the HeLa fits (analysis 199) are complete so far for 49 of the 50 random pilot genes
(HelaFitGeneSet_197Pilot.txt; SPTAN1 is still running). Each HeLa value below uses the code of the HEK293/U251 analysis, copied, with HeLa
1 h and 8 h after 60 µM H2O2 each against the three 0-h libraries (4 h is not shown, user 2026-12-16):
  local test       — 129 (as HelaPilotSerine_199): per codon, the three 0-h profiles against the three treated profiles, start variance of the
                     two fit starts added, dispersion phi with DF = 4, BH FDR < 0.1; consecutive changed codons form a region, faster if the
                     mean change > 0; a region of capture codons only is not counted.
  Figure 5         — 141: net direction per gene = (faster − slower regions) / all counted regions; Spearman with the RNA change (DESeq2 of
                     200, design ~time, the HeLa design used in all RNA panels), 95 % interval from a gene bootstrap (2,000).
  Figure S3A       — 135: change per codon (codons 30 to the last 7, capture codons out) against the number of Asp + Glu (and Lys + Arg) in
                     five windows relative to the P site, least squares with the gene mean removed, gene bootstrap (1,000, seed 101).
  Figure S3B, S6   — 162: per library, 21 decoding features from log2 λ (mean of the two starts; "fit") and from footprint density (single
                     codon "counts", five codons "counts5"), the same 49 genes; per time point treated − 0 h, Welch t-test, exact permutation
                     p over the 20 assignments of 3 + 3 libraries, separated groups; 169: separated features, real grouping against all 20
                     relabellings.
  Figure S4B       — 136/138: per A-site codon the mean change over all tested positions; Spearman with log2 active tRNA genes (tRAP),
                     both minus the amino-acid mean, 95 % bootstrap interval over codons (1,000, seed 138).
Output: HelaPilotFittedFeatures_199.csv (kind gene, net_test, window, library, test, chance, chance_assignment, codon, supply_test), .log.
2026-12-26: rerun on 5,360 of 5,400 fits (294 complete genes) as HelaInterim294FittedFeatures_199.*: python TablesAndScripts/HelaInterimFittedFeatures_199.py HelaInterim294FittedFeatures_199.
Run: python TablesAndScripts/HelaInterimFittedFeatures_199.py (in Nox4tRNAAnalyses).
"""
import glob, gzip, itertools, os, re
import numpy as np, pandas as pd
from scipy.stats import norm, spearmanr, ttest_ind, binom

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); RS = "Ribomodel/RiboSeq"
FA = f"{RS}/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
import sys; OUT = sys.argv[1] if len(sys.argv) > 1 else "HelaInterimFittedFeatures_199"   # 2026-12-26: output name as argument (HelaInterim294FittedFeatures_199 = 5,360 fits, 294 genes)
if os.path.exists(f"{OUT}.csv"): sys.exit(f"STOP: {OUT}.csv exists; nothing written.")
LN2 = np.log(2); DF = 4; EPS = 0.1
CODE = {a + b + c: x for (a, b, c), x in zip([(p, q, r) for p in "TCAG" for q in "TCAG" for r in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
GENES = open("HelaPerCodonFit_199Genes.txt").read().split()   # interim 2026-12-25: all 300 genes of 197, those with 18 fits
PAT = r"(.+)_(HeLa_\d+h)_rep(\d)_s(\d)$"; TPS = ("HeLa_0h", "HeLa_1h", "HeLa_8h"); HOUR = {"HeLa_0h": 0, "HeLa_1h": 1, "HeLa_8h": 8}
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


# ---- fits, CDS, footprint profiles ----
fits = {}
for f in sorted(glob.glob("HelaPerCodonFit_199Fits/*.csv")):
    g, grp, rep, s = re.match(PAT, os.path.basename(f)[:-4]).groups()
    if g in GENES:
        d = pd.read_csv(f, low_memory=False, usecols=["kind", "codon", "lam", "se_log_lam", "capture_peak"])
        fits.setdefault((g, grp, int(rep)), []).append(d[d.kind == "params"].sort_values("codon").reset_index(drop=True))
genes = sorted(g for g in GENES if all(len(fits.get((g, t, r), [])) == 2 for t in TPS for r in (1, 2, 3)))
say(f"pilot genes {len(GENES)}; complete (18 fits) {len(genes)}; missing: {sorted(set(GENES) - set(genes))}")
pr = pd.read_csv("HelaH2o2Profiles_183.csv.gz", usecols=["gene", "principal_ENST", "principal_complete", "timepoint", "replicate", "rawRPF_codon_profile"])
pr = pr[pr.principal_complete.astype(str) == "True"]; pr = pr[pr.gene.isin(genes)]
counts = {(g, "HeLa_" + t, int(r)): np.asarray(v.split(","), float)[:-1] for g, t, r, v in zip(pr.gene, pr.timepoint, pr.replicate, pr.rawRPF_codon_profile)}
tx = {e.split(".")[0]: g for g, e in zip(pr.gene, pr.principal_ENST)}
cod = {}
with gzip.open(FA, "rt") as h:
    name, seq, cds = None, [], None
    def done():
        if name and seq and cds:
            s = "".join(seq)[cds[0]:cds[1]]; cod[name] = np.array([s[i:i + 3] for i in range(0, len(s) - 2, 3)])
    for line in h:
        if line.startswith(">"):
            done(); f = line[1:].split("|"); name = tx.get(f[0].split(".")[0]); seq = []
            c = [x for x in f if x.startswith("CDS:")]; cds = (int(c[0][4:].split("-")[0]) - 1, int(c[0][4:].split("-")[1])) if c else None
        else:
            seq.append(line.strip())
    done()
genes = [g for g in genes if g in cod]
say(f"CDS found for {len(genes)} genes")


def startpair(ps):   # 129
    l2 = [np.log2(p.lam.to_numpy()) for p in ps]; se = np.mean([p.se_log_lam.to_numpy() / LN2 for p in ps], axis=0)
    d2 = (l2[0] - l2[1]) ** 2; s2 = np.nanmean(d2[16:-1]) / 2
    return (l2[0] + l2[1]) / 2, np.sqrt(se ** 2 + s2 / 2), ps[0].capture_peak.astype(str).to_numpy() == "True"


def test(x0, s0, x1, s1):   # 129
    w0, w1 = 1 / s0 ** 2, 1 / s1 ** 2
    m0 = (w0 * x0).sum(0) / w0.sum(0); m1 = (w1 * x1).sum(0) / w1.sum(0); v = 1 / w0.sum(0) + 1 / w1.sum(0)
    Q = (w0 * (x0 - m0) ** 2).sum(0) + (w1 * (x1 - m1) ** 2).sum(0); phi = np.maximum(1, Q / DF)
    d = m1 - m0; z = d / np.sqrt(v * phi); return d, 2 * norm.sf(np.abs(z))


SP = {(g, t, r): startpair(fits[(g, t, r)]) for g in genes for t in TPS for r in (1, 2, 3)}
rows = []

# ---- local test, regions, net direction (129, 141), windows (135), codon means (136) ----
rna = pd.read_csv("DecodingAndEnzymesThreeTreatmentsHelaDeseq2_200.csv"); rna = rna[rna.design == "~time"].dropna(subset=["gene"])
WIN = {"tunnel far (i−30..i−11)": (-30, -10), "tunnel near (i−10..i−1)": (-10, 0), "P site (i)": (0, 1), "A site (i+1)": (1, 2), "downstream (i+2..i+6)": (2, 7)}
for tp in ("HeLa_1h", "HeLa_8h"):
    hr = HOUR[tp]; pos = []; ng = []
    for g in genes:
        P0 = [SP[(g, "HeLa_0h", r)] for r in (1, 2, 3)]; P1 = [SP[(g, tp, r)] for r in (1, 2, 3)]
        L = len(P0[0][0]); idx = np.arange(16, L - 1)
        x0 = np.array([p[0][idx] for p in P0]); s0 = np.array([p[1][idx] for p in P0]); x1 = np.array([p[0][idx] for p in P1]); s1 = np.array([p[1][idx] for p in P1])
        d, p_ = test(x0, s0, x1, s1); q = bh(p_); capc = set(np.where(P0[0][2])[0])
        ch = idx[q < 0.1]; excl = set(); f_ = s_ = 0
        if len(ch):
            brk = np.r_[0, np.where(np.diff(ch) > 1)[0] + 1, len(ch)]
            for a, b in zip(brk[:-1], brk[1:]):
                reg = list(range(int(ch[a]), int(ch[b - 1]) + 1))
                if all(k in capc for k in reg):
                    excl |= set(reg); continue
                if d[np.isin(idx, ch[a:b])].mean() > 0:
                    f_ += 1
                else:
                    s_ += 1
        ng.append(dict(kind="gene", data=tp, hour=hr, gene=g, regions=f_ + s_, faster=f_, slower=s_, net_direction=(f_ - s_) / (f_ + s_) if f_ + s_ else np.nan))
        cs = cod[g]; aa = np.array([CODE.get(c, "*") for c in cs])
        for i, di in zip(idx, d):
            if i in excl or i in capc or not (16 <= i < len(cs) - 6) or aa[i] == "*" or aa[i + 1] == "*":
                continue
            rec = dict(gene=g, start=i, cA=cs[i + 1], aaA=aa[i + 1], difference=di)
            for res, lab in ((["D", "E"], "DE"), (["K", "R"], "KR")):
                for wn, (a0, a1) in WIN.items():
                    rec[f"{lab}|{wn}"] = int(np.isin(aa[max(0, i + a0):i + a1], res).sum())
            pos.append(rec)
    G = pd.DataFrame(ng); fc = rna[rna.hour == hr].drop_duplicates("gene").set_index("gene")
    G["rna_log2FC"] = G.gene.map(fc.log2FoldChange); G["rna_padj"] = G.gene.map(fc.padj); rows += G.to_dict("records")
    w = G.dropna(subset=["net_direction", "rna_log2FC"]); rho, p = spearmanr(w.net_direction, w.rna_log2FC)
    rng = np.random.default_rng(141); x, y = w.net_direction.values, w.rna_log2FC.values
    bs = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(2000))]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    rows.append(dict(kind="net_test", data=tp, hour=hr, test="Spearman net direction vs RNA log2FC", statistic=rho, p=p, lo=lo, hi=hi, n=len(w)))
    say(f"{tp}: {len(genes)} genes, {int(G.regions.sum())} counted regions (faster {int(G.faster.sum())}, slower {int(G.slower.sum())}) in {int((G.regions > 0).sum())} genes; "
        f"net direction vs RNA Spearman {rho:+.2f} [{lo:+.2f}, {hi:+.2f}] p {p:.2g} (n {len(w)})")
    # 135 windows
    P = pd.DataFrame(pos); Pw = P[[30 <= i < len(cod[g]) - 7 for g, i in zip(P.gene, P.start)]].reset_index(drop=True)
    y_ = (Pw.difference - Pw.difference.groupby(Pw.gene).transform("mean")).values
    rng = np.random.default_rng(101)
    for res in ("DE", "KR"):
        cols = [c for c in Pw.columns if c.startswith(res + "|")]
        X = Pw[cols].astype(float); Xc = (X - X.groupby(Pw.gene).transform("mean")).values
        beta = np.linalg.lstsq(Xc, y_, rcond=None)[0]
        gl = list(dict.fromkeys(Pw.gene)); gix = pd.Categorical(Pw.gene, categories=gl).codes; k = len(cols)
        XtX = np.zeros((len(gl), k, k)); Xty = np.zeros((len(gl), k))
        np.add.at(XtX, gix, Xc[:, :, None] * Xc[:, None, :]); np.add.at(Xty, gix, Xc * y_[:, None]); gp = {g: j for j, g in enumerate(gl)}; bb = []
        for _ in range(1000):
            c = np.bincount([gp[g] for g in rng.choice(gl, len(gl), replace=True)], minlength=len(gl)).astype(float)
            bb.append(np.linalg.lstsq(np.tensordot(c, XtX, 1), c @ Xty, rcond=None)[0])
        bb = np.array(bb)
        for j, c in enumerate(cols):
            rows.append(dict(kind="window", data=tp, hour=hr, residues=res, window=c.split("|")[1], n=len(y_), n_genes=len(gl), slope=beta[j], se=bb[:, j].std(),
                             lo=np.percentile(bb[:, j], 2.5), hi=np.percentile(bb[:, j], 97.5), p=max(2 * min((bb[:, j] >= 0).mean(), (bb[:, j] <= 0).mean()), 1 / 1000)))
    say("  windows: " + "; ".join(f"{r['residues']} {r['window'].split(' (')[0]} {r['slope']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]" for r in rows if r.get("kind") == "window" and r.get("data") == tp))
    # 136 codon means at the A site
    for c, v in P.groupby("cA"):
        rows.append(dict(kind="codon", data=tp, hour=hr, codon=c.replace("T", "U"), amino_acid=CODE[c], n=len(v), mean_change=v.difference.mean(), se=v.difference.std(ddof=1) / np.sqrt(len(v))))

# ---- 138 tRNA supply ----
t = pd.read_csv("Literature/TrapTrnaAbundance/TrapHumanTrnaAbundance.csv"); t = t[~t.amino_acid.isin(["iMet", "SeC", "Sup", "Undet"])]
comp = {"A": "U", "C": "G", "G": "C", "T": "A"}; WOB = {"G": "CU", "A": "UCA", "C": "G", "T": "AG"}; sup_act = {}
for r in t.itertuples():
    a = r.anticodon.upper()
    if len(a) != 3:
        continue
    for x in WOB[a[0]]:
        c = comp[a[2]] + comp[a[1]] + x
        if r.Prediction == "active":
            sup_act[c] = sup_act.get(c, 0) + 1
C = pd.DataFrame([r for r in rows if r.get("kind") == "codon"])
for tp, v in C.groupby("data"):
    v = v.copy(); v["supply_active"] = v.codon.map(sup_act).fillna(0); v["log2_supply"] = np.log2(v.supply_active + 0.5)
    v["change_within_aa"] = v.mean_change - v.groupby("amino_acid").mean_change.transform("mean")
    v["supply_within_aa"] = v.log2_supply - v.groupby("amino_acid").log2_supply.transform("mean")
    for r in v.itertuples():
        for row in rows:
            if row.get("kind") == "codon" and row["data"] == tp and row["codon"] == r.codon:
                row.update(supply_active=r.supply_active, log2_supply=r.log2_supply, change_within_aa=r.change_within_aa, supply_within_aa=r.supply_within_aa)
    w = v[v.groupby("amino_acid").codon.transform("count") > 1]; x, y = w.supply_within_aa.values, w.change_within_aa.values
    rho, p = spearmanr(x, y); rng = np.random.default_rng(138)
    bs = [spearmanr(x[ix], y[ix])[0] for ix in (rng.integers(0, len(x), len(x)) for _ in range(1000))]; lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    rows.append(dict(kind="supply_test", data=tp, hour=HOUR[tp], test="within amino acid: codon change vs log2 supply (both minus amino-acid mean)", statistic=rho, p=p, lo=lo, hi=hi, n=len(w)))
    say(f"{tp} tRNA supply within amino acid: Spearman {rho:+.2f} [{lo:+.2f}, {hi:+.2f}] p {p:.2g} ({len(w)} codons)")

# ---- 162 library features, 169 chance ----
WIN162 = [("chain i−30 to i−11", -30, -11), ("chain i−10 to i−1", -10, -1), ("P site i", 0, 0), ("A site i+1", 1, 1), ("after i+2 to i+6", 2, 6)]


def features(y, P):   # 162, unchanged
    dc = y - pd.Series(y).groupby(P.gene.values).transform("mean").values
    F = {}
    for a in "DEPGAS":
        F[f"A site {a}"] = dc[P.aA.values == a].mean()
    for res in ("DE", "KR"):
        for wn, _, _ in WIN162:
            x = P[f"{res}|{wn}"].values.astype(float); xc = x - pd.Series(x).groupby(P.gene.values).transform("mean").values
            F[f"{res} {wn}"] = (xc * dc).sum() / (xc * xc).sum()
    for nm, col in (("slope Asp + Glu ±5", "de5"), ("slope Pro ±5", "pro5")):
        x = P[col].values.astype(float); xc = x - pd.Series(x).groupby(P.gene.values).transform("mean").values
        F[nm] = (xc * dc).sum() / (xc * xc).sum()
    cm = pd.Series(dc).groupby(P.cA.values).mean()
    cm = cm[[c for c in cm.index if CODE.get(c.replace("U", "T"), "*") != "*"]]
    aa_of = {c: CODE[c.replace("U", "T")] for c in cm.index}
    pairs = [cm[c] - cm[c[:2] + "C"] for c in cm.index if c[2] == "G" and (c[:2] + "C") in cm.index and aa_of[c] == aa_of[c[:2] + "C"]]
    syn = []
    for a in set(aa_of.values()):
        cs = [c for c in cm.index if aa_of[c] == a]; gs = {c: c.count("G") for c in cs}
        if len(set(gs.values())) > 1:
            syn.append(np.mean([cm[c] for c in cs if gs[c] == max(gs.values())]) - np.mean([cm[c] for c in cs if gs[c] == min(gs.values())]))
    F["guanine: NNG − NNC"] = np.mean(pairs); F["guanine: most − fewest G synonym"] = np.mean(syn)
    F["serine: AGY − UCN"] = cm[["AGC", "AGU"]].mean() - cm[["UCA", "UCC", "UCG", "UCU"]].mean()
    return F


LIB = []
for tp in TPS:
    for r in (1, 2, 3):
        recs = []
        for g in genes:
            if (g, tp, r) not in counts:
                continue
            y_fit = SP[(g, tp, r)][0]; n = counts[(g, tp, r)]; cs = [c.replace("T", "U") for c in cod[g]]; L = min(len(y_fit), len(n), len(cs))
            m = n[16:L - 1].mean()
            if m <= 0:
                continue
            capt = set(np.where(SP[(g, "HeLa_0h", 1)][2])[0]); dn = n / m; aa = np.array([CODE.get(c.replace("U", "T"), "*") for c in cs])
            for i in range(16, L - 6):
                if i in capt or aa[i + 1] == "*":
                    continue
                rec = dict(gene=g, i=i, fit=y_fit[i], counts=-np.log2(dn[i] + EPS), counts5=-np.log2(dn[max(i - 2, 0):i + 3].mean() + EPS),
                           aA=aa[i + 1], cA=cs[i + 1], de5=int(np.isin(aa[max(0, i - 5):i + 6], ["D", "E"]).sum()), pro5=int((aa[max(0, i - 5):i + 6] == "P").sum()))
                for wn, a_, b_ in WIN162:
                    seg = aa[max(0, i + a_):max(0, i + b_ + 1)]
                    rec[f"DE|{wn}"] = int(np.isin(seg, ["D", "E"]).sum()); rec[f"KR|{wn}"] = int(np.isin(seg, ["K", "R"]).sum())
                recs.append(rec)
        P = pd.DataFrame(recs)
        for meas in ("fit", "counts", "counts5"):
            for k, v in features(P[meas].values, P).items():
                LIB.append(dict(kind="library", cell="HeLa", library=f"{HOUR[tp]} h {r}", group=f"{HOUR[tp]} h", hour=HOUR[tp], measure=meas, feature=k, value=v))
        say(f"  library {tp} rep{r}: {P.gene.nunique()} genes, {len(P):,} positions")
rows += LIB; Lb = pd.DataFrame(LIB)
for hr in (1, 8):
    for (meas, feat), w in Lb.groupby(["measure", "feature"], sort=False):
        a = w[w.hour == 0].value.values; b = w[w.hour == hr].value.values
        diff = b.mean() - a.mean(); tt = ttest_ind(b, a, equal_var=False); allv = np.concatenate([a, b]); perm = []
        for idx in itertools.combinations(range(6), 3):
            m_ = np.zeros(6, bool); m_[list(idx)] = True; perm.append(allv[m_].mean() - allv[~m_].mean())
        perm = np.array(perm); sep = bool((b.min() > a.max()) or (b.max() < a.min()))
        rows.append(dict(kind="test", cell="HeLa", hour=hr, measure=meas, feature=feat, control_mean=a.mean(), perturbed_mean=b.mean(), difference=diff,
                         welch_p=tt.pvalue, perm_p=(np.abs(perm) >= abs(diff) - 1e-12).mean(), separated=sep, n_control=3, n_perturbed=3))
    for meas in ("fit", "counts", "counts5"):
        W = Lb[(Lb.measure == meas) & Lb.hour.isin([0, hr])].pivot(index="feature", columns="library", values="value"); libs = list(W.columns)
        real = tuple(sorted(l for l in libs if l.startswith("0 h"))); cnt = {}
        for ctrl in itertools.combinations(libs, 3):
            a = W[list(ctrl)].values; b = W[[l for l in libs if l not in ctrl]].values
            cnt[tuple(sorted(ctrl))] = int(((b.min(1) > a.max(1)) | (b.max(1) < a.min(1))).sum())
        # each assignment and its mirror give the same count; the real grouping and its mirror both count as "real"
        n_real = cnt[real]; null = np.array(list(cnt.values()))
        rows.append(dict(kind="chance", cell="HeLa", hour=hr, measure=meas, features=len(W), separated_real=n_real, expected_per_feature=0.1, expected_count=len(W) * 0.1,
                         relabelings=len(null), null_mean=null.mean(), null_max=null.max(), p_joint=(null >= n_real).mean(), binomial_p=binom.sf(n_real - 1, len(W), 0.1)))
        for k, v in cnt.items():
            rows.append(dict(kind="chance_assignment", cell="HeLa", hour=hr, measure=meas, control_libraries=" | ".join(k), separated=v, real=(k == real)))
        say(f"  {hr} h {meas}: {n_real} of {len(W)} features separate; relabellings mean {null.mean():.1f}, share with >= real {(null >= n_real).mean():.2f}")
T = pd.DataFrame([r for r in rows if r.get("kind") == "test"])
pd.set_option("display.width", 250)
for hr in (1, 8):
    say(f"-- fitted features, {hr} h − 0 h"); say(T[(T.hour == hr) & (T.measure == "fit")][["feature", "difference", "welch_p", "perm_p", "separated"]].round(4).to_string(index=False))
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
say("written", f"{OUT}.csv", len(rows), "rows")
