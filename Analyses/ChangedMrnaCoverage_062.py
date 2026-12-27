"""062: of the mRNAs whose expression changes, how many are covered well enough by footprints for a per-codon fit?
GSE141013 and KS2059, and the KS2064 protein changes against the KS2059 mRNA changes.

Why: the user asked (2026-09-25) how the genome-wide mRNA changes relate to the well-loaded mRNAs (KS2059: 466 changed
genome-wide vs 244 in the selection), to see the same for GSE141013, to name the changed mRNAs without footprints, and to
have figures for all of it.
mRNA changed genome-wide: GSE141013 = Gse141013ExpressionChangeAllGenes_062.csv (the 023 / 058 DESeq2, BH over all 27,563
tested genes), per contrast T1 / T24 vs T0 per cell line, and any of the four; KS2059 = the paired DESeq2 of the RNA pipeline
(DE_TvsE_paired.csv, padj over all genes).
Categories of each changed gene:
  well loaded       = in the well-loaded selection (GSE141013: 039, 5,795; KS2059: 047 rule, 2,118)
  thin profile      = protein-coding with a Ribo profile (principal transcript with a complete CDS >= 100 codons in the 006 /
                      047 export) but not well loaded
  no Ribo profile   = protein-coding, but no such profile in the export
  non-coding        = no protein-coding transcript in GENCODE v46 (pc_transcripts) -> cannot carry footprints
Additional = changed only when the correction runs over the selection (058 / 059), not genome-wide.
KS2064: protein changed = limma FDR < 0.05 (KS2064ProteinDE.csv); overlap with the genome-wide KS2059 mRNA changes over the
genes measured on both levels, expected overlap if unrelated, Fisher exact test, direction.
Outputs: ChangedMrnaCoverage_062.csv (kind category / gene / protein), .log.
"""
import gzip, numpy as np, pandas as pd
from scipy.stats import fisher_exact

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
RS = "Ribomodel/RiboSeq"
OUT = f"{A}/ChangedMrnaCoverage_062"
log = open(f"{OUT}.log", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + chr(10)); log.flush()


def bh(pv):
    pv = np.asarray(pv, float); n = len(pv); o = np.argsort(pv)
    q = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]; out = np.empty(n); out[o] = np.minimum(q, 1); return out


coding = set()
with gzip.open(f"{RS}/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz", "rt") as fh:
    for line in fh:
        if line[0] == ">":
            coding.add(line[1:].split("|")[5])
rows = []


def classify(ds, contrast, changed, profiled, well, extra):
    cats = {}
    for g in changed:
        cats[g] = "well loaded" if g in well else ("thin profile" if g in profiled else ("no Ribo profile" if g in coding else "non-coding"))
    for c in ["well loaded", "thin profile", "no Ribo profile", "non-coding"]:
        rows.append(dict(kind="category", dataset=ds, contrast=contrast, category=c, genes=sum(v == c for v in cats.values())))
    rows.append(dict(kind="category", dataset=ds, contrast=contrast, category="additional with correction over the selection", genes=len(extra - changed)))
    for g, c in cats.items():
        if c in ("no Ribo profile",):
            rows.append(dict(kind="gene", dataset=ds, contrast=contrast, gene=g, category=c))
    n = {c: sum(v == c for v in cats.values()) for c in ["well loaded", "thin profile", "no Ribo profile", "non-coding"]}
    say(f"{ds} {contrast}: changed genome-wide {len(changed)}: well loaded {n['well loaded']}, thin profile {n['thin profile']}, "
        f"no Ribo profile {n['no Ribo profile']}, non-coding {n['non-coding']}; additional with the correction over the selection {len(extra - changed)}")
    return cats


# ---------------- GSE141013
ga = pd.read_csv(f"{A}/Gse141013ExpressionChangeAllGenes_062.csv").query("layer == 'rna' and not contrast.str.startswith('interaction')")
gs = pd.read_csv(f"{A}/Gse141013ExpressionChange_058.csv").query("layer == 'rna' and not contrast.str.startswith('interaction')")
e6 = pd.read_csv(f"{A}/Retired001To035/Gse141013GenomeProfiles_006.csv", usecols=["gene", "principal_complete", "n_codons"])
prof6 = set(e6[e6.principal_complete & (e6.n_codons >= 100)].gene)
sel = pd.read_csv(f"{A}/Gse141013GroupTables_039Selection.csv"); well6 = set(sel[sel.selected].gene)
for con in ["U251_T1vsT0", "U251_T24vsT0", "U343_T1vsT0", "U343_T24vsT0", "any"]:
    x = ga if con == "any" else ga[ga.contrast == con]; y = gs if con == "any" else gs[gs.contrast == con]
    classify("GSE141013", con, set(x[x.padj < 0.05].gene), prof6, well6, set(y[y.padj < 0.05].gene))
# ---------------- KS2059
rn = pd.read_csv(f"{RS}/KS2059RNASeq/results/DE_TvsE_paired.csv")
e47 = pd.read_csv(f"{A}/KS2059GenomeProfiles_047.csv", usecols=["gene", "principal_complete", "n_codons", "timepoint", "psites_profile"])
e47 = e47[e47.principal_complete & (e47.n_codons >= 100)]; prof47 = set(e47.gene)
k = pd.read_csv(f"{A}/KS2059ExpressionProfileChange_059.csv", low_memory=False); well47 = set(k[k.kind == "gene"].gene)
rs = rn[rn.SYMBOL.isin(well47) & rn.pvalue.notna()].drop_duplicates("SYMBOL").copy(); rs["q"] = bh(rs.pvalue)
cats = classify("KS2059", "Nox4vscontrol", set(rn[rn.padj < 0.05].SYMBOL.dropna()), prof47, well47, set(rs[rs.q < 0.05].SYMBOL))
nop = sorted(g for g, c in cats.items() if c == "no Ribo profile")
lfc = rn.drop_duplicates("SYMBOL").set_index("SYMBOL")
say("KS2059 mRNA changed, protein-coding, no Ribo profile: " + ", ".join(f"{g} ({lfc.log2FoldChange[g]:+.2f})" for g in nop))
nc = sorted(g for g, c in cats.items() if c == "non-coding"); say("KS2059 mRNA changed, non-coding: " + ", ".join(nc))
# ---------------- KS2064 protein vs KS2059 mRNA
pr = pd.read_csv(f"{RS}/KS2059RiboSeq/results/KS2064ProteinDE.csv"); pr = pr[pr.FDR_limma.notna()].copy()
pr["gene"] = pr.Genes.astype(str).str.split(";").str[0]; pr = pr.drop_duplicates("gene")
rn1 = rn[rn.pvalue.notna()].drop_duplicates("SYMBOL")
U = set(pr.gene) & set(rn1.SYMBOL)
P = set(pr[pr.FDR_limma < 0.05].gene) & U; R = set(rn1[rn1.padj < 0.05].SYMBOL) & U; both = P & R
odds, pf = fisher_exact([[len(U - (P | R)), len(R - P)], [len(P - R), len(both)]])
pl = pr.set_index("gene").log2FC_limma; rl = rn1.set_index("SYMBOL").log2FoldChange
for g in sorted(both):
    rows.append(dict(kind="protein", dataset="KS2064xKS2059", gene=g, protein_log2FC=pl[g], mRNA_log2FC=rl[g]))
rows.append(dict(kind="protein_summary", dataset="KS2064xKS2059", genes=len(U), protein_changed=len(P), mRNA_changed=len(R), both=len(both),
                 both_expected=len(P) * len(R) / len(U), fisher_p=pf))
say(f"KS2064 x KS2059 (genes measured on both levels {len(U)}): protein changed {len(P)}, mRNA changed {len(R)}, both {len(both)} "
    f"(expected {len(P) * len(R) / len(U):.1f}, Fisher p {pf:.2g}): " + ", ".join(sorted(both)))
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
log.close()
