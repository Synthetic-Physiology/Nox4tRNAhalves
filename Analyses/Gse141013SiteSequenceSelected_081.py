"""081: sequence features of the local changes of the elongation rate between U251 T0 and T24 (080, counted regions).

Why (goal of Paper 1, user 2026-10-01/03): collect the local changes over the population of mRNAs and ask whether sites that become
faster or slower after irradiation share sequence features — the first step towards a reason for the changes.
Sites: every counted region of 080 (capture artefacts excluded) gives one site, its codon with the lowest FDR (the P-site codon);
E site = codon before, A site = codon after. Background: every codon of the same genes that was tested in 080 at single-codon
resolution and is not in any region (codons 16 to the last sense codon).
Features: amino acid and codon in the E, P and A site; in the window of 5 codons upstream and 5 downstream of the P site the
counts of proline, positive (K, R), negative (D, E) and aromatic (F, W, Y) residues.
Tests: faster sites against background and slower sites against background, Fisher's exact test per amino acid and site,
odds ratio as enrichment; window counts by Mann-Whitney U; Benjamini-Hochberg FDR over all tests of one site class.
Sequence: CDS of the principal transcript (006 export, principal_ENST) from GENCODE v46 pc_transcripts.
Outputs: Gse141013SiteSequenceSelected_081.csv (kind site: every site with its sequence context; kind aa: per amino acid and site the
counts, odds ratio, p, FDR; kind window), figure _081a (amino-acid enrichment at E, P and A sites of faster and slower sites)
with its notebook.
"""
import gzip, json, os
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
FA = "Ribomodel/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
CODE = {a + b + c: aa for (a, b, c), aa in zip([(x, y, z) for x in "TCAG" for y in "TCAG" for z in "TCAG"],
        "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
AAS = "ACDEFGHIKLMNPQRSTVWY"


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


reg = pd.read_csv("Gse141013LocalChangeSelected_080Regions.csv"); reg = reg[reg.counted]
pos = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False)
pos = pos[(pos.kind == "position") & (pos.determinant == "log2 lambda") & (pos.resolution == 1)]
tx = pd.read_csv("Retired001To035/Gse141013GenomeProfiles_006.csv", usecols=["gene", "principal_ENST", "principal_complete"])
tx = tx[tx.principal_complete].drop_duplicates("gene").set_index("gene").principal_ENST.to_dict()
need = {tx[g].split(".")[0]: g for g in set(pos.gene)}
cds = {}
with gzip.open(FA, "rt") as h:
    name, seq = None, []
    for line in h:
        if line.startswith(">"):
            if name:
                cds[name[0]] = "".join(seq)[name[1]:name[2]]
            f = line[1:].split("|"); e = f[0].split(".")[0]; name = None; seq = []
            if e in need:
                c = [x for x in f if x.startswith("CDS:")][0][4:].split("-"); name = (need[e], int(c[0]) - 1, int(c[1]))
        elif name:
            seq.append(line.strip())
    if name:
        cds[name[0]] = "".join(seq)[name[1]:name[2]]
codons = {g: [s[i:i + 3] for i in range(0, len(s) - 2, 3)] for g, s in cds.items()}
aa = {g: [CODE.get(c, "X") for c in cs] for g, cs in codons.items()}

# sites: the lowest-FDR codon of each counted region
sites = []
for r in reg.itertuples():
    if "site" in reg.columns and r.site >= 0:  # 2026-10-06 (090): lowest-FDR non-capture codon of the region
        i = int(r.site)
    else:
        i = int(pos[(pos.gene == r.gene) & (pos.start >= r.start) & (pos.start <= r.end)].sort_values("fdr").iloc[0].start)
    a = aa[r.gene]
    sites.append(dict(kind="site", gene=r.gene, codon=i, direction=r.direction, E=a[i - 1], P=a[i], A=a[i + 1], codonP=codons[r.gene][i],
                      codonA=codons[r.gene][i + 1], window="".join(a[i - 5:i + 6]), log2_lambda_change=r.log2_lambda_change))
S = pd.DataFrame(sites)
inreg = {(r.gene, c) for r in pd.read_csv("Gse141013LocalChangeSelected_080Regions.csv").itertuples() for c in range(r.start, r.end + 1)}
bg = [(g, int(i)) for g, i in zip(pos.gene, pos.start) if (g, int(i)) not in inreg and 6 <= int(i) < len(aa[g]) - 6]
B = pd.DataFrame([dict(gene=g, codon=i, E=aa[g][i - 1], P=aa[g][i], A=aa[g][i + 1], window="".join(aa[g][i - 5:i + 6])) for g, i in bg])
print(f"genes {len(cds)}; sites: faster {int((S.direction == 'faster at T24').sum())}, slower {int((S.direction == 'slower at T24').sum())}; background codons {len(B)}")

rows = []
for cls in ("faster at T24", "slower at T24"):
    s = S[S.direction == cls]; tests = []
    for site in ("E", "P", "A"):
        for x in AAS:
            a_, b_ = int((s[site] == x).sum()), int((s[site] != x).sum()); c_, d_ = int((B[site] == x).sum()), int((B[site] != x).sum())
            orr, p = fisher_exact([[a_, b_], [c_, d_]])
            tests.append(dict(kind="aa", sites=cls, site=site, amino_acid=x, count=a_, n=len(s), share=a_ / max(len(s), 1),
                              background_share=c_ / max(len(B), 1), odds_ratio=(a_ + 0.5) * (d_ + 0.5) / ((b_ + 0.5) * (c_ + 0.5)), p=p))
    for nm, grp in (("proline", "P"), ("positive K R", "KR"), ("negative D E", "DE"), ("aromatic F W Y", "FWY")):
        f = lambda w: sum(ch in grp for ch in w)
        xs, xb = s.window.map(f), B.window.map(f)
        p = mannwhitneyu(xs, xb).pvalue if len(xs) else 1.0
        tests.append(dict(kind="window", sites=cls, site="window -5..+5", amino_acid=nm, n=len(s), share=xs.mean(), background_share=xb.mean(),
                          odds_ratio=(xs.mean() + 0.05) / (xb.mean() + 0.05), p=p))
    q = bh([t["p"] for t in tests])
    for t, qq in zip(tests, q):
        t["fdr"] = qq; rows.append(t)
R = pd.DataFrame(rows)
pd.concat([S, R], ignore_index=True).to_csv("Gse141013SiteSequenceSelected_081.csv", index=False)
pd.set_option("display.width", 200)
print(R[R.p < 0.05].sort_values("p")[["sites", "site", "amino_acid", "count", "share", "background_share", "odds_ratio", "p", "fdr"]].round(3).to_string(index=False))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("Gse141013SiteSequenceSelected_081.csv", low_memory=False); r = d[d.kind == "aa"]
AAS = "ACDEFGHIKLMNPQRSTVWY"; cm = 1 / 2.54
fig, ax = plt.subplots(1, 2, figsize=(9.3 * cm, 6.5 * cm), sharey=True)
for a, cls in zip(ax, ["faster at T24", "slower at T24"]):
    v = r[r.sites == cls]; M = np.full((20, 3), np.nan); Q = np.ones((20, 3))
    for j, site in enumerate("EPA"):
        w = v[v.site == site].set_index("amino_acid")
        M[:, j] = np.log2(w.loc[list(AAS), "odds_ratio"]); Q[:, j] = w.loc[list(AAS), "fdr"]
    im = a.imshow(M, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    for i in range(20):
        for j in range(3):
            if Q[i, j] < 0.1:
                a.text(j, i, "*", ha="center", va="center", fontsize=7)
    n = int(v.n.iloc[0]); a.set_title(f"{cls} ({n} sites)", fontsize=6.5)
    a.set_xticks(range(3)); a.set_xticklabels(["E", "P", "A"]); a.set_yticks(range(20)); a.set_yticklabels(list(AAS), fontsize=6)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("log2 odds ratio\nagainst background", fontsize=6); cb.ax.tick_params(labelsize=6)
fig.text(0.01, -0.01, "* FDR < 0.1 (Fisher's exact test, Benjamini-Hochberg)", fontsize=5.5)
fig.savefig("Gse141013SiteSequenceSelected_081a.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(PA, "a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# Gse141013SiteSequenceSelected_081a\n", "Amino-acid enrichment at the E, P and A sites of the sites that become faster or slower at T24 (U251). Plots from `Gse141013SiteSequenceSelected_081.csv` (made by `Gse141013SiteSequenceSelected_081.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("Gse141013SiteSequenceSelected_081a.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
