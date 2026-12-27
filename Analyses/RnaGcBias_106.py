"""106: GC bias of the RNA libraries and its effect on the RNA and protein-per-mRNA comparisons.

Why (user 2026-10-08: "check everything you think you did not check"): protein per mRNA with Nox4 (102) followed the GC content of the
CDS (Spearman +0.54); the Results draft called this possibly technical without a test. Tests: (1) which side carries the GC trend:
Spearman of CDS GC with the KS2059 RNA log2 fold change (DESeq2 paired), the KS2064 protein log2 fold change (limma) and their
difference, over the genes measured in both; and with the RNA log2 fold change over all genes; the same for GSE141013 (058, U251 T24
vs T0). (2) per RNA library: Spearman of transcript GC with the deviation of the library's log2 TPM from the mean of all libraries of
the data set (salmon quant.sf, transcripts with TPM > 5 in every library) — a technical bias differs between libraries of the same
condition. (3) the RNA links of 082 and 088 with the GC content held constant: partial Spearman of the net direction of the local
changes with the RNA log2 fold change (Pearson of the rank residuals after regressing both ranks on the rank of CDS GC; t test with
n − 3 degrees of freedom).
Output: RnaGcBias_106.csv (kind side, library, link).
"""
import gzip, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, t as tdist
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); RS = "Ribomodel/RiboSeq"
FA = f"{RS}/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
gcg, gct = {}, {}
with gzip.open(FA, "rt") as h:
    hd, seq = None, []
    def done():
        if hd and seq:
            f = hd.split("|"); s = "".join(seq); gct[f[0]] = (s.count("G") + s.count("C")) / len(s)
            c = [x for x in f if x.startswith("CDS:")]
            if c and len(f) > 5:
                a, b = (int(x) for x in c[0][4:].split("-")); cs = s[a - 1:b]
                if len(cs) >= 150 and (f[5] not in gcg or len(cs) > gcg[f[5]][0]):
                    gcg[f[5]] = (len(cs), (cs.count("G") + cs.count("C")) / len(cs))
    for line in h:
        if line.startswith(">"):
            done(); hd = line[1:].strip(); seq = []
        else:
            seq.append(line.strip())
    done()
G = pd.Series({k: v[1] for k, v in gcg.items()}); rows = []
ksr = pd.read_csv(f"{RS}/KS2059RNASeq/results/DE_TvsE_paired.csv").dropna(subset=["SYMBOL", "log2FoldChange"]).drop_duplicates("SYMBOL").set_index("SYMBOL")
pro = pd.read_csv(f"{RS}/KS2059RiboSeq/results/KS2064ProteinDE.csv").dropna(subset=["Genes", "log2FC_limma"]); pro = pro.assign(gene=pro.Genes.astype(str).str.split(";").str[0]).drop_duplicates("gene").set_index("gene")
rn = pd.read_csv("Gse141013ExpressionChange_058.csv", low_memory=False); rn = rn[rn.contrast.astype(str).str.contains("U251_T24vsT0") & (rn.layer == "rna")].dropna(subset=["log2FC"]).drop_duplicates("gene").set_index("gene")
both = pro.index.intersection(ksr.index).intersection(G.index)
for lab, s in (("KS2059 RNA log2FC (genes with protein)", ksr.log2FoldChange.reindex(both)), ("KS2064 protein log2FC", pro.log2FC_limma.reindex(both)),
               ("KS2064/KS2059 protein per mRNA", pro.log2FC_limma.reindex(both) - ksr.log2FoldChange.reindex(both))):
    r, p = spearmanr(G.reindex(both), s); rows.append(dict(kind="side", data=lab, n=len(both), spearman_gc=r, p=p))
for lab, s in (("KS2059 RNA log2FC (all genes)", ksr.log2FoldChange), ("GSE141013 RNA log2FC U251 T24 vs T0 (all tested genes)", rn.log2FC)):
    b = s.index.intersection(G.index); r, p = spearmanr(G.reindex(b), s.reindex(b)); rows.append(dict(kind="side", data=lab, n=len(b), spearman_gc=r, p=p))
st = pd.read_csv(f"{RS}/KS2059RNASeq/results/sample_table.tsv", sep="\t")
Q = {r.sample: pd.read_csv(f"{RS}/KS2059RNASeq/quant/{r.sample}/quant.sf", sep="\t", index_col=0).TPM for r in st.itertuples()}
M = pd.DataFrame(Q); M.index = M.index.str.split("|").str[0]; M = M[M.index.isin(gct.keys())]; M = M[(M > 5).all(axis=1)]
dev = np.log2(M).sub(np.log2(M).mean(axis=1), axis=0); gt = pd.Series({t: gct[t] for t in M.index})
cond = dict(zip(st["sample"], st.condition.map({"T": "Nox4", "E": "control"})))
for l in M.columns:
    r, p = spearmanr(gt, dev[l]); rows.append(dict(kind="library", data="KS2059 RNA", library=l, condition=cond[l], n=len(M), spearman_gc=r, p=p))
gsq = sorted(d for d in os.listdir(f"{RS}/GSE141013/quant") if os.path.exists(f"{RS}/GSE141013/quant/{d}/quant.sf")) if os.path.isdir(f"{RS}/GSE141013/quant") else []
if gsq:
    Qg = {d: pd.read_csv(f"{RS}/GSE141013/quant/{d}/quant.sf", sep="\t", index_col=0).TPM for d in gsq}
    Mg = pd.DataFrame(Qg); Mg.index = Mg.index.str.split("|").str[0]; Mg = Mg[Mg.index.isin(gct.keys())]; Mg = Mg[(Mg > 5).all(axis=1)]
    devg = np.log2(Mg).sub(np.log2(Mg).mean(axis=1), axis=0); gg = pd.Series({t: gct[t] for t in Mg.index})
    for l in Mg.columns:
        r, p = spearmanr(gg, devg[l]); rows.append(dict(kind="library", data="GSE141013 RNA", library=l, n=len(Mg), spearman_gc=r, p=p))
rk = lambda x: pd.Series(np.asarray(x)).rank().to_numpy(); res = lambda y, x: y - np.polyval(np.polyfit(x, y, 1), x)
for lab, f in (("GSE141013 (082): net direction vs RNA log2FC", "Gse141013LocalChangeExpressionSelected_082.csv"), ("KS2059 (088): net direction vs RNA log2FC", "KS2059SiteSequenceExpressionSelected_088.csv")):
    g = pd.read_csv(f, low_memory=False); g = g[g.kind == "gene"].dropna(subset=["net_direction", "rna_log2FC"]); g["gc"] = g.gene.map(G); g = g.dropna(subset=["gc"])
    a = res(rk(g.net_direction), rk(g.gc)); b = res(rk(g.rna_log2FC), rk(g.gc)); r = np.corrcoef(a, b)[0, 1]; n = len(g); tt = r * np.sqrt((n - 3) / (1 - r * r))
    rows.append(dict(kind="link", data=lab, n=n, spearman_raw=spearmanr(g.net_direction, g.rna_log2FC)[0], p_raw=spearmanr(g.net_direction, g.rna_log2FC)[1], partial_gc=r, p=2 * tdist.sf(abs(tt), n - 3)))
R = pd.DataFrame(rows); R.to_csv("RnaGcBias_106.csv", index=False)
pd.set_option("display.width", 220); print(R.round(4).to_string(index=False))
