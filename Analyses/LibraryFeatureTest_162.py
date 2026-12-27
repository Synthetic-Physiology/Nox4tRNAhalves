"""162 — Are the main features properties of the perturbation? One value per library, then the groups, with the library as the unit.

Question (user 2026-10-12): the replicates differ too much for codon-wise tests and the Ribo-seq library pairing is unknown; the
design is to analyse every profile on its own and then compare the groups. Features fixed before computing (the claims of the
manuscript): A-site effect of Asp, Glu, Pro, Gly, Ala, Ser (mean of the per-position value at codons with that amino acid in the
A site, minus the gene mean); Asp + Glu and Lys + Arg per window relative to the P site (gene-demeaned least-squares slope);
slope on Asp + Glu and on Pro within ±5 codons (gene-demeaned); guanine signature (G-ending minus C-ending codon of the same amino
acid; synonym with most minus fewest G; from A-site codon means minus gene mean); serine split (AGY minus UCN at the A site); empty A
site (20-22 nt / 28-31 nt reads, from 105 via 152).
Per library, two measures of the per-position value at codon i (P site; A site i + 1), random sets (128), codons 16 to the sixth
before the stop, capture codons of any fit of the gene left out:
  fit     — log2 λ(i) of that library's profile, mean of the two fit starts;
  counts  — −log2(n(i) / mean n + 0.1) of that library (λ ∝ 1 / density), single codon;
  counts5 — the same with the density averaged over codons i−2..i+2.
Group comparison per feature: perturbed mean − control mean, Welch t-test, exact permutation p over all assignments of libraries to
groups (HEK293 3 vs 3: 20; U251 2 vs 3: 10), and whether the groups separate without overlap.
Outputs: LibraryFeatureTest_162.csv (kind library, test), .log, .png, .ipynb.
"""
import glob, gzip, itertools, json, os
import numpy as np, pandas as pd
from scipy.stats import ttest_ind
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
FA = "Ribomodel/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
CODE = {a + b + c: x for (a, b, c), x in zip([(p, q, r) for p in "TCAG" for q in "TCAG" for r in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
log = open("LibraryFeatureTest_162.log", "w", encoding="utf-8"); EPS = 0.1


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


CELLS = {
    "U251": dict(genes="RandomSetBothCellLines_128U251.txt", folders=["RandomSetBothCellLines_128U251Fits", "Gse141013PerCodonFit_073ProductionFits"],
                 libs=[("U251_T0", 1, "before"), ("U251_T0", 2, "before"), ("U251_T24", 1, "24 h"), ("U251_T24", 2, "24 h"), ("U251_T24", 3, "24 h")],
                 prof="Retired001To035/Gse141013GenomeProfiles_006.csv.gz", tp={"U251_T0": "T0", "U251_T24": "T24"}, ctrl="before"),
    "HEK293": dict(genes="RandomSetBothCellLines_128Hek293.txt", folders=["RandomSetBothCellLines_128Hek293Fits", "KS2059PerCodonFit_085ProductionK89Fits"],
                   libs=[("HEK_control", r, "control") for r in (1, 2, 3)] + [("HEK_Nox4", r, "Nox4") for r in (1, 2, 3)],
                   prof="KS2059GenomeProfiles_047.csv.gz", tp={"HEK_control": "control", "HEK_Nox4": "Nox4"}, ctrl="control"),
}
WIN = [("chain i−30 to i−11", -30, -11), ("chain i−10 to i−1", -10, -1), ("P site i", 0, 0), ("A site i+1", 1, 1), ("after i+2 to i+6", 2, 6)]


def fit_file(folders, g, grp, r, s):
    for f in folders:
        p = f"{f}/{g}_{grp}_rep{r}_s{s}.csv"
        if os.path.exists(p):
            return p
    return None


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
    """y: per-position value (log2 λ scale), P: position table of one library. Returns dict of feature values."""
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


rows = []
short = pd.read_csv("Paper1V02Figure5CodonRandom_152.csv", low_memory=False); short = short[short.panel == "d"]
for cell, C in CELLS.items():
    genes = open(C["genes"]).read().split()
    t = pd.read_csv(C["prof"], usecols=["gene", "principal_ENST", "principal_complete", "timepoint", "replicate", "rawRPF_codon_profile"] + (["cell_line"] if cell == "U251" else []))
    t = t[t.principal_complete & t.gene.isin(genes)]
    if cell == "U251":
        t = t[t.cell_line == "U251"]
    tx = t.drop_duplicates("gene").set_index("gene").principal_ENST.str.split(".").str[0].to_dict()
    cod = load_codons(genes, tx)
    counts = {(g, tp, int(r)): np.asarray(v.split(","), float)[:-1] for g, tp, r, v in zip(t.gene, t.timepoint, t.replicate, t.rawRPF_codon_profile)}
    lam, capt = {}, {}
    for g in genes:
        for grp, r, _ in C["libs"]:
            vals = []
            for s in (0, 1):
                f = fit_file(C["folders"], g, grp, r, s)
                if f is None:
                    continue
                d = pd.read_csv(f, low_memory=False); p = d[d.kind == "params"].sort_values("codon")
                vals.append(np.log2(p.lam.values.astype(float)))
                capt.setdefault(g, set()).update(p.codon[p.capture_peak.astype(str) == "True"].astype(int))
            if vals:
                lam[(g, grp, r)] = np.mean(vals, axis=0)
    say(f"== {cell}: {len(genes)} genes, {len(lam)} fitted profiles (two starts averaged), {len(cod)} sequences")
    lib_vals = []
    for grp, r, label in C["libs"]:
        recs = []
        for g in genes:
            if g not in cod or (g, grp, r) not in lam or (g, C["tp"][grp], r) not in counts:
                continue
            y_fit = lam[(g, grp, r)]; n = counts[(g, C["tp"][grp], r)]; L = min(len(y_fit), len(n), len(cod[g]))
            m = n[16:L - 1].mean()
            if m <= 0:
                continue
            dn = n / m; aa = np.array([CODE.get(c.replace("U", "T"), "*") for c in cod[g]])
            for i in range(16, L - 6):
                if i in capt.get(g, ()) or aa[i + 1] == "*":
                    continue
                rec = dict(gene=g, i=i, fit=y_fit[i], counts=-np.log2(dn[i] + EPS), counts5=-np.log2(dn[max(i - 2, 0):i + 3].mean() + EPS),
                           aA=aa[i + 1], cA=cod[g][i + 1], de5=int(np.isin(aa[max(0, i - 5):i + 6], ["D", "E"]).sum()), pro5=int((aa[max(0, i - 5):i + 6] == "P").sum()))
                for wn, a_, b_ in WIN:
                    seg = aa[max(0, i + a_):max(0, i + b_ + 1)]
                    rec[f"DE|{wn}"] = int(np.isin(seg, ["D", "E"]).sum()); rec[f"KR|{wn}"] = int(np.isin(seg, ["K", "R"]).sum())
                recs.append(rec)
        P = pd.DataFrame(recs)
        for meas in ("fit", "counts", "counts5"):
            F = features(P[meas].values, P)
            for k, v in F.items():
                rows.append(dict(kind="library", cell=cell, library=f"{label} {r}", group=label, measure=meas, feature=k, value=v))
        sr = short[(short.data == ("GSE141013" if cell == "U251" else "KS2059"))]
        say(f"  {label} {r}: {P.gene.nunique()} genes, {len(P):,} positions")
    # empty A site per library (105 via 152)
    for r_ in short[short.data == ("GSE141013" if cell == "U251" else "KS2059")].itertuples():
        grp = {"control": "control", "Nox4": "Nox4", "U251 T0": "before", "U251 T24": "24 h"}[r_.group]
        rows.append(dict(kind="library", cell=cell, library=r_.library, group=grp, measure="reads", feature="empty A site (20–22 / 28–31 nt)", value=r_.ratio))
    L_ = pd.DataFrame([x for x in rows if x["kind"] == "library" and x["cell"] == cell])
    ctrl = C["ctrl"]; pert = [g for g in L_.group.unique() if g != ctrl][0]
    for (meas, feat), w in L_.groupby(["measure", "feature"], sort=False):
        a = w[w.group == ctrl].value.values; b = w[w.group == pert].value.values
        if len(a) < 2 or len(b) < 2:
            continue
        diff = b.mean() - a.mean(); tt = ttest_ind(b, a, equal_var=False)
        allv = np.concatenate([a, b]); nb = len(b); perm = []
        for idx in itertools.combinations(range(len(allv)), nb):
            m_ = np.zeros(len(allv), bool); m_[list(idx)] = True; perm.append(allv[m_].mean() - allv[~m_].mean())
        perm = np.array(perm); p_perm = (np.abs(perm) >= abs(diff) - 1e-12).mean()
        sep = (b.min() > a.max()) or (b.max() < a.min())
        rows.append(dict(kind="test", cell=cell, measure=meas, feature=feat, control_mean=a.mean(), perturbed_mean=b.mean(), difference=diff,
                         welch_p=tt.pvalue, perm_p=p_perm, separated=sep, n_control=len(a), n_perturbed=len(b),
                         control_values=" ".join(f"{x:+.4f}" for x in a), perturbed_values=" ".join(f"{x:+.4f}" for x in b)))
    T = pd.DataFrame([x for x in rows if x["kind"] == "test" and x["cell"] == cell])
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    for meas in ("fit", "counts", "counts5", "reads"):
        say(f"-- {cell}, {meas}: {pert} − {ctrl}")
        say(T[T.measure == meas][["feature", "difference", "welch_p", "perm_p", "separated", "control_values", "perturbed_values"]].round(4).to_string(index=False))
pd.DataFrame(rows).to_csv("LibraryFeatureTest_162.csv", index=False)

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos (Office cloud font) if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False})
d = pd.read_csv("LibraryFeatureTest_162.csv", low_memory=False); cm = 1 / 2.54
FEAT = ["A site D", "A site E", "A site P", "A site G", "A site A", "A site S", "DE P site i", "DE A site i+1", "slope Asp + Glu ±5", "slope Pro ±5",
        "guanine: NNG − NNC", "guanine: most − fewest G synonym", "serine: AGY − UCN"]
fig, ax = plt.subplots(1, 2, figsize=(17.4 * cm, 8.2 * cm), layout="constrained", sharey=True)
for a, (cell, ctrl, pert, cc) in zip(ax, (("U251", "before", "24 h", "#b2182b"), ("HEK293", "control", "Nox4", "#2166ac"))):
    L = d[(d.kind == "library") & (d.cell == cell) & (d.measure == "fit")]; T = d[(d.kind == "test") & (d.cell == cell) & (d.measure == "fit")].set_index("feature")
    for k, f in enumerate(FEAT):
        w = L[L.feature == f]; c0 = w[w.group == ctrl].value.values; c1 = w[w.group == pert].value.values; mu = c0.mean()
        a.plot(c0 - mu, np.full(len(c0), k) - 0.12, "o", ms=3, mfc="white", mec="0.35", mew=0.6)
        a.plot(c1 - mu, np.full(len(c1), k) + 0.12, "s", ms=3, color=cc)
        r = T.loc[f]; a.text(1.01, k, f"{r.perm_p:.2f}" + (" sep." if r.separated else ""), transform=a.get_yaxis_transform(), va="center", fontsize=7)
    a.axvline(0, color="0.6", lw=0.5, ls="--"); a.set_yticks(range(len(FEAT))); a.set_yticklabels(FEAT); a.invert_yaxis()
    a.set_xlabel("feature value per library, log2 λ scale," + chr(10) + "minus the control mean (fitted λ)")
    a.set_title(f"{cell}: open = {ctrl}, filled = {pert}; right: permutation p", fontsize=7, loc="left")
fig.canvas.draw()
assert not [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
fig.savefig("LibraryFeatureTest_162.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(PA, "162", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# LibraryFeatureTest_162" + chr(10), "Feature values per library (fitted λ), perturbed against control with the library as the unit. Plots from `LibraryFeatureTest_162.csv`."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + chr(10) for l in PA.strip(chr(10)).split(chr(10))])])
json.dump(nb, open("LibraryFeatureTest_162.ipynb", "w", encoding="utf-8", newline=chr(10)), indent=1)
say("figure and notebook written")
