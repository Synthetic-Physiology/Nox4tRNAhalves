"""183 — Decoding features in the HeLa Ribo-seq libraries after 60 µM H2O2 (GSE113171, Rendleman et al. 2018), as 162 for irradiation and
Nox4 overexpression.

Question (user 2026-11-27): perform the analyses done for U251 and HEK293 cells on the H2O2 series; here the decoding features of Figure 4A
(guanine signature, serine split, A-site amino acids, Asp + Glu and Lys + Arg windows).
Profiles: HelaH2o2Profiles_183.csv.gz (genome profile builder of 047, P-site offsets of RiboPsiteCounts.py), 12 libraries, replicates 1-3 at
0, 1, 4 and 8 h.
Gene set: the rule of 128, step 1 (pool) and the histone exclusion of step 2, then a uniform random draw of 300 (numpy default_rng(183)).
Pool = principal transcript with complete CDS, >= 100 codons, minimum over the three replicates of one time point of the footprints per
codon (codons 16..n-2) >= 1 in at least one time point; replication-dependent histone mRNAs (083 pattern) removed. Not applied: the RNA
coverage and packing rules of step 2 (they serve the per-codon fits; the profiles of 183 carry no RNA).
Measures: 162's counts (−log2(n(i)/mean n + 0.1), single codon) and counts5 (density averaged over codons i−2..i+2); the per-position table
and the feature functions are those of 162 unchanged. No fits exist for HeLa, so the fit measure of 162 is not computed and no capture
codons are left out.
Design: the samples of a replicate were collected on the same day, so each time point is compared with the 0-h library of the same replicate:
change = feature(t) − feature(0 h), mean ± standard error (SE) over the three replicates, one-sample t-test, same sign in all three.
For comparison the counts and counts5 values of U251 and HEK293 are read from TablesAndScripts/LibraryFeatureTest_162.csv.
Outputs: HelaH2o2Decoding_183.csv (kind library, change), HelaH2o2Decoding_183.log, HelaH2o2Decoding_183Genes.txt.
"""
import gzip, os, re
import numpy as np, pandas as pd
from scipy.stats import ttest_1samp
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
FA = "Ribomodel/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
CODE = {a + b + c: x for (a, b, c), x in zip([(p, q, r) for p in "TCAG" for q in "TCAG" for r in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
EPS = 0.1
WIN = [("chain i−30 to i−11", -30, -11), ("chain i−10 to i−1", -10, -1), ("P site i", 0, 0), ("A site i+1", 1, 1), ("after i+2 to i+6", 2, 6)]
log = open("HelaH2o2Decoding_183.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


# load_codons and features: copied unchanged from LibraryFeatureTest_162.py
def load_codons(genes, tx):
    need = {tx[g]: g for g in genes if g in tx}; cod = {}
    with gzip.open(FA, "rt") as h:
        name, seq, cds = None, [], None
        for line in h:
            if line.startswith(">"):
                if name and cds:
                    s = "".join(seq)[cds[0]:cds[1]]; cod[name] = [s[i:i + 3].replace("T", "U") for i in range(0, len(s) - 2, 3)]
                f = line[1:].split("|"); name = need.get(f[0].split(".")[0]); seq = []
                cc = [x for x in f if x.startswith("CDS:")]; cds = (int(cc[0][4:].split("-")[0]) - 1, int(cc[0][4:].split("-")[1])) if cc else None
            elif name:
                seq.append(line.strip())
        if name and cds:
            s = "".join(seq)[cds[0]:cds[1]]; cod[name] = [s[i:i + 3].replace("T", "U") for i in range(0, len(s) - 2, 3)]
    return cod


def features(y, P):
    dc = y - pd.Series(y).groupby(P.gene.values).transform("mean").values
    F = {}
    for a in "DEPGAS":
        F[f"A site {a}"] = dc[P.aA.values == a].mean()
    for res in ("DE", "KR"):
        for wn, _, _ in WIN:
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


t = pd.read_csv("HelaH2o2Profiles_183.csv.gz", usecols=["gene", "principal_ENST", "principal_complete", "n_codons", "timepoint", "replicate", "rawRPF_codon_profile"])
t = t[t.principal_complete & (t.n_codons >= 100)]
counts = {(g, tp, int(r)): np.asarray(v.split(","), float)[:-1] for g, tp, r, v in zip(t.gene, t.timepoint, t.replicate, t.rawRPF_codon_profile)}
TPS = ["0h", "1h", "4h", "8h"]
pool = []
for g, w in t.groupby("gene"):
    ok = False
    for tp in TPS:
        ms = [counts[(g, tp, r)][16:len(counts[(g, tp, r)]) - 1].mean() if (g, tp, r) in counts else 0 for r in (1, 2, 3)]
        if min(ms) >= 1:
            ok = True; break
    if ok:
        pool.append(g)
hist = {g for g in pool if re.match(r"^H(1|2A|2B|3|4)C\d|^H1-[0-5]$|^H3-7$", g)}
pool = sorted(set(pool) - hist)
genes = sorted(np.random.default_rng(183).choice(pool, 300, replace=False).tolist())
open("HelaH2o2Decoding_183Genes.txt", "w").write("\n".join(genes) + "\n")
say(f"pool {len(pool)} genes (histones removed: {len(hist)}); drawn 300 (default_rng(183))")
tx = t.drop_duplicates("gene").set_index("gene").principal_ENST.str.split(".").str[0].to_dict()
cod = load_codons(genes, tx); say(f"sequences {len(cod)}")

rows = []
for r in (1, 2, 3):
    for tp in TPS:
        recs = []
        for g in genes:
            if g not in cod or (g, tp, r) not in counts:
                continue
            n = counts[(g, tp, r)]; L = min(len(n), len(cod[g])); m = n[16:L - 1].mean()
            if m <= 0:
                continue
            dn = n / m; aa = np.array([CODE.get(c.replace("U", "T"), "*") for c in cod[g]])
            for i in range(16, L - 6):
                if aa[i + 1] == "*":
                    continue
                rec = dict(gene=g, i=i, counts=-np.log2(dn[i] + EPS), counts5=-np.log2(dn[max(i - 2, 0):i + 3].mean() + EPS),
                           aA=aa[i + 1], cA=cod[g][i + 1], de5=int(np.isin(aa[max(0, i - 5):i + 6], ["D", "E"]).sum()), pro5=int((aa[max(0, i - 5):i + 6] == "P").sum()))
                for wn, a_, b_ in WIN:
                    seg = aa[max(0, i + a_):max(0, i + b_ + 1)]
                    rec[f"DE|{wn}"] = int(np.isin(seg, ["D", "E"]).sum()); rec[f"KR|{wn}"] = int(np.isin(seg, ["K", "R"]).sum())
                recs.append(rec)
        P = pd.DataFrame(recs)
        say(f"  replicate {r} {tp}: {P.gene.nunique()} genes, {len(P):,} positions")
        for meas in ("counts", "counts5"):
            for k, v in features(P[meas].values, P).items():
                rows.append(dict(kind="library", measure=meas, feature=k, replicate=r, hour=int(tp[:-1]), value=v))
L_ = pd.DataFrame(rows)
for (meas, feat), w in L_.groupby(["measure", "feature"], sort=False):
    v = w.set_index(["replicate", "hour"]).value
    for h in (1, 4, 8):
        d = np.array([v[(r, h)] - v[(r, 0)] for r in (1, 2, 3)])
        rows.append(dict(kind="change", measure=meas, feature=feat, hour=h, change=d.mean(), se=d.std(ddof=1) / np.sqrt(3), p=ttest_1samp(d, 0).pvalue,
                         same_sign=bool((d > 0).all() or (d < 0).all()), per_replicate=" ".join(f"{x:+.4f}" for x in d)))
R = pd.DataFrame(rows); R.to_csv("HelaH2o2Decoding_183.csv", index=False)
ref = pd.read_csv("TablesAndScripts/LibraryFeatureTest_162.csv", low_memory=False); ref = ref[ref.kind == "test"]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
for meas in ("counts", "counts5"):
    C = R[(R.kind == "change") & (R.measure == meas)].pivot_table(index="feature", columns="hour", values="change")
    C.columns = [f"H2O2 {h} h" for h in C.columns]
    for cell in ("U251", "HEK293"):
        C[cell] = ref[(ref.cell == cell) & (ref.measure == meas)].set_index("feature").difference.reindex(C.index)
    say(f"== {meas}: change per feature (HeLa: each time point − 0 h of the same replicate, mean of 3; U251: 24 h − before; HEK293: Nox4 overexpression − control)")
    say(C.round(4).to_string())
    say(R[(R.kind == "change") & (R.measure == meas) & R.same_sign][["feature", "hour", "change", "se", "p", "per_replicate"]].round(4).to_string(index=False))
