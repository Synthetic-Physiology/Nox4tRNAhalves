"""086: codon choice at the local changes of GSE141013 (test of a postulated reason for the acidic slower sites of 081).

Why (goal of Paper 1: postulate and test the reason for the local changes): sites that become slower at T24 sit in acidic stretches
(Asp in the E site, Glu in the P site, 081). Postulate: irradiation (oxidative stress) changes tRNA modifications at the wobble
position. Queuosine (Q34) on tRNA-Asp, -His, -Asn, -Tyr acts on the decoding of the NAU codons (GAU, CAU, AAU, UAU) against NAC;
mcm5s2U34 on tRNA-Glu, -Lys, -Gln acts on the NAA codons (GAA, AAA, CAA) against NAG. A change of a modification would make the
effect codon-specific, not only amino-acid-specific.
Test: for each of these seven amino acids and each site (E, P, A) of the slower and of the faster sites (081 sites, one per
counted region of 080), the share of the modification-sensitive codon (NAU or NAA) among the codons of that amino acid, against the
same share in the background (all codons of the same genes tested in 080 and outside any region); Fisher's exact test, odds ratio,
Benjamini-Hochberg FDR within each site class. Also pooled over the queuosine group (D, H, N, Y) and the mcm5s2U group (E, K, Q).
Outputs: Gse141013CodonChoiceSelected_086.csv (kind test), figure _086a (log2 odds ratio of the sensitive codon per amino acid and site,
slower and faster sites) with its notebook.
"""
import gzip, json, os
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
FA = "Ribomodel/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
PAIRS = {"D": ("GAT", "GAC"), "H": ("CAT", "CAC"), "N": ("AAT", "AAC"), "Y": ("TAT", "TAC"), "E": ("GAA", "GAG"), "K": ("AAA", "AAG"), "Q": ("CAA", "CAG")}
GROUPS = {"queuosine (D H N Y): NAU": "DHNY", "mcm5s2U (E K Q): NAA": "EKQ"}


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


site = pd.read_csv("Gse141013SiteSequenceSelected_081.csv", low_memory=False); site = site[site.kind == "site"]
pos = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False)
pos = pos[(pos.kind == "position") & (pos.determinant == "log2 lambda") & (pos.resolution == 1)]
reg = pd.read_csv("Gse141013LocalChangeSelected_080Regions.csv")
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
cod = {g: [s[i:i + 3] for i in range(0, len(s) - 2, 3)] for g, s in cds.items()}
inreg = {(r.gene, c) for r in reg.itertuples() for c in range(r.start, r.end + 1)}
bg = [(g, int(i)) for g, i in zip(pos.gene, pos.start) if (g, int(i)) not in inreg and 1 <= int(i) < len(cod[g]) - 1]
offs = {"E": -1, "P": 0, "A": 1}
B = {k: [cod[g][i + o] for g, i in bg] for k, o in offs.items()}
S = {(cls, k): [cod[r.gene][int(r.codon) + o] for r in site[site.direction == cls].itertuples()] for cls in ("slower at T24", "faster at T24") for k, o in offs.items()}
rows = []
for cls in ("slower at T24", "faster at T24"):
    tests = []
    for k in offs:
        s_, b_ = pd.Series(S[(cls, k)]).value_counts(), pd.Series(B[k]).value_counts()
        for aa, (sens, other) in list(PAIRS.items()) + [(gname, (None, None)) for gname in GROUPS]:
            if other is None:
                ps = [PAIRS[a] for a in GROUPS[aa]]
                a1 = sum(s_.get(x[0], 0) for x in ps); a2 = sum(s_.get(x[1], 0) for x in ps); b1 = sum(b_.get(x[0], 0) for x in ps); b2 = sum(b_.get(x[1], 0) for x in ps)
            else:
                a1, a2, b1, b2 = s_.get(sens, 0), s_.get(other, 0), b_.get(sens, 0), b_.get(other, 0)
            p = fisher_exact([[a1, a2], [b1, b2]])[1] if a1 + a2 > 0 else 1.0
            tests.append(dict(kind="test", sites=cls, site=k, amino_acid=aa, sensitive_codon=sens if other else "pooled", sensitive=int(a1), other=int(a2),
                              share=a1 / max(a1 + a2, 1), background_share=b1 / max(b1 + b2, 1),
                              odds_ratio=(a1 + 0.5) * (b2 + 0.5) / ((a2 + 0.5) * (b1 + 0.5)), p=p))
    q = bh([t["p"] for t in tests])
    for t, qq in zip(tests, q):
        t["fdr"] = qq; rows.append(t)
R = pd.DataFrame(rows); R.to_csv("Gse141013CodonChoiceSelected_086.csv", index=False)
pd.set_option("display.width", 220)
print(f"sites: slower {len(S[('slower at T24', 'P')])}, faster {len(S[('faster at T24', 'P')])}; background codons {len(bg)}")
print(R[(R.p < 0.1) | R.sensitive_codon.eq("pooled")][["sites", "site", "amino_acid", "sensitive_codon", "sensitive", "other", "share", "background_share", "odds_ratio", "p", "fdr"]].round(3).to_string(index=False))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
d = pd.read_csv("Gse141013CodonChoiceSelected_086.csv"); aas = ["D", "H", "N", "Y", "E", "K", "Q"]
lab = ["Asp GAU", "His CAU", "Asn AAU", "Tyr UAU", "Glu GAA", "Lys AAA", "Gln CAA"]
cm = 1 / 2.54; fig, ax = plt.subplots(1, 2, figsize=(9.6 * cm, 5.8 * cm), sharey=True)
for a, cls in zip(ax, ["slower at T24", "faster at T24"]):
    v = d[(d.sites == cls) & d.amino_acid.isin(aas)]
    M = np.array([[np.log2(v[(v.amino_acid == x) & (v.site == s)].odds_ratio.iloc[0]) for s in "EPA"] for x in aas])
    Q = np.array([[v[(v.amino_acid == x) & (v.site == s)].fdr.iloc[0] for s in "EPA"] for x in aas])
    im = a.imshow(M, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    for i in range(len(aas)):
        for j in range(3):
            if Q[i, j] < 0.1:
                a.text(j, i, "*", ha="center", va="center", fontsize=7)
    a.set_xticks(range(3)); a.set_xticklabels(["E", "P", "A"]); a.set_title(cls, fontsize=6.5)
    a.axhline(3.5, color="k", lw=0.5)
ax[0].set_yticks(range(len(aas))); ax[0].set_yticklabels(lab, fontsize=6)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("log2 odds ratio of the\nsensitive codon vs background", fontsize=5.5); cb.ax.tick_params(labelsize=6)
fig.text(0.01, -0.02, "above the line: queuosine tRNAs (NAU vs NAC); below: mcm5s2U tRNAs (NAA vs NAG); * FDR < 0.1", fontsize=5.2)
fig.savefig("Gse141013CodonChoiceSelected_086a.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(PA, "a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# Gse141013CodonChoiceSelected_086a\n", "Choice of the modification-sensitive codon (NAU for queuosine tRNAs, NAA for mcm5s2U tRNAs) at the E, P and A sites of the local changes (GSE141013 U251 T0 vs T24). Plots from `Gse141013CodonChoiceSelected_086.csv` (made by `Gse141013CodonChoiceSelected_086.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("Gse141013CodonChoiceSelected_086a.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
