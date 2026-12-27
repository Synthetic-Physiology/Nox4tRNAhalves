"""141 — Do the local elongation-rate changes go with the RNA (and protein) change of the same mRNA in the RANDOM sets (128/129)?

Version-02 counterpart of 082 (U251, irradiation), 088/092 (HEK293, Nox4) and the GC-held part of 106. Code copied from those scripts; only the
inputs change: LocalChangeRandomSet_129U251.csv / _129Hek293.csv instead of 080/087, the 128 HEK293 fit inputs instead of 083.
Per gene (all 300 random genes of each cell line): counted regions, faster and slower in the perturbed condition, net direction
(faster − slower) / (faster + slower).
U251 (as 082): RNA change T24 vs T0 (058 DESeq2, layer rna). Spearman of the net direction and of the number of regions with the RNA log2 fold
  change; Mann–Whitney of the RNA log2 fold change between genes with more faster and genes with more slower regions.
HEK293 (as 088 and 092): RNA change Nox4 vs control (KS2059 paired DESeq2), protein change (KS2064 limma), protein per mRNA = protein log2FC −
  RNA log2FC; protein per ribosome = protein per mRNA − log2 (RpfRNA_cov Nox4 / control) (mean over replicates per condition, 128 inputs);
  footprints per codon (mean over the 6 profiles). Spearman and Mann–Whitney tests exactly as 088/092.
GC held constant (as 106): partial Spearman of the net direction with the RNA log2 fold change, controlling for the GC content of the CDS
  (Pearson of rank residuals after regressing both ranks on the rank of CDS GC; t test with n − 3 degrees of freedom); also for protein per mRNA.
Added (standing rule: every estimate with an interval): 95 % interval of each Spearman from a gene bootstrap (2,000 resamples).
Each test row carries the Selected value of version 01 (082, 088, 092, 106 csvs) next to the Random value.
Output: ChangeExpressionRandom_141.csv (kind gene, test), ChangeExpressionRandom_141.log.
"""
import gzip, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, t as tdist
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); RS = "Ribomodel/RiboSeq"
FA = f"{RS}/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
rng = np.random.default_rng(141)
log = open("ChangeExpressionRandom_141.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


# ---- CDS GC per gene (106 code)
gcg = {}
with gzip.open(FA, "rt") as h:
    hd, seq = None, []
    def done():
        if hd and seq:
            f = hd.split("|"); s = "".join(seq)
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
GC = pd.Series({k: v[1] for k, v in gcg.items()})


def boot_ci(x, y, B=2000):
    x, y = np.asarray(x, float), np.asarray(y, float); n = len(x); r = []
    for _ in range(B):
        i = rng.integers(0, n, n); r.append(spearmanr(x[i], y[i])[0])
    return np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)


def spear(G, x, y, label, sel):
    w = G.dropna(subset=[x, y]); rho, p = spearmanr(w[x], w[y]); lo, hi = boot_ci(w[x], w[y])
    return dict(kind="test", test=label, n=len(w), statistic=rho, lo=lo, hi=hi, p=p, **sel)


def mw(G, y, label, sel):
    w = G.dropna(subset=[y]); a, b = w[w.net_direction > 0][y], w[w.net_direction < 0][y]
    # 95 % interval of the difference of medians from a gene bootstrap
    d = [np.median(rng.choice(a.values, len(a))) - np.median(rng.choice(b.values, len(b))) for _ in range(2000)]
    return dict(kind="test", test=label, n=len(a) + len(b), statistic=a.median() - b.median(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                p=mannwhitneyu(a, b).pvalue, detail=f"medians {a.median():.3f} ({len(a)}) vs {b.median():.3f} ({len(b)})", **sel)


def partial_gc(G, y, label, sel):
    g = G.dropna(subset=["net_direction", y]).copy(); g["gc"] = g.gene.map(GC); g = g.dropna(subset=["gc"])
    rk = lambda x: pd.Series(np.asarray(x)).rank().to_numpy(); res = lambda yy, xx: yy - np.polyval(np.polyfit(xx, yy, 1), xx)
    a = res(rk(g.net_direction), rk(g.gc)); b = res(rk(g[y]), rk(g.gc)); r = np.corrcoef(a, b)[0, 1]; n = len(g); tt = r * np.sqrt((n - 3) / (1 - r * r))
    # bootstrap interval of the partial correlation
    bs = []
    for _ in range(2000):
        i = rng.integers(0, n, n); gi = g.iloc[i]
        aa = res(rk(gi.net_direction), rk(gi.gc)); bb = res(rk(gi[y]), rk(gi.gc)); bs.append(np.corrcoef(aa, bb)[0, 1])
    return dict(kind="test", test=label, n=n, statistic=r, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5), p=2 * tdist.sf(abs(tt), n - 3), **sel)


def per_gene(cell):
    d = pd.read_csv(f"LocalChangeRandomSet_129{cell}.csv", low_memory=False)
    reg = d[(d.kind == "region") & (d.counted.astype(str) == "True")]
    pos = d[(d.kind == "position") & (d.determinant == "log2 lambda") & (d.resolution == 1)]
    rows = []
    for g in sorted(pos.gene.unique()):
        r = reg[reg.gene == g]; f, s = int((r.direction == "faster").sum()), int((r.direction == "slower").sum())
        rows.append(dict(kind="gene", cell=cell, gene=g, regions=f + s, faster=f, slower=s, net_direction=(f - s) / (f + s) if f + s else np.nan,
                         changed_share=float((pos[pos.gene == g].fdr < 0.1).mean())))
    return pd.DataFrame(rows)


T = []
# ================= U251 (082) =================
old82 = pd.read_csv("Gse141013LocalChangeExpressionSelected_082.csv", low_memory=False); old82 = old82[old82.kind == "test"].set_index("test")
old106 = pd.read_csv("RnaGcBias_106.csv"); old106 = old106[old106.kind == "link"].set_index("data")
GU = per_gene("U251")
ex = pd.read_csv("Gse141013ExpressionChange_058.csv", low_memory=False); ex = ex[ex.contrast == "U251_T24vsT0"]
for layer in ("rna", "ribo"):
    e = ex[ex.layer == layer].drop_duplicates("gene").set_index("gene")
    GU[f"{layer}_log2FC"] = GU.gene.map(e.log2FC); GU[f"{layer}_padj"] = GU.gene.map(e.padj)
say("U251 random: genes", len(GU), "with a counted region", int((GU.regions > 0).sum()), "with RNA change tested", int(GU.rna_log2FC.notna().sum()),
    "RNA padj < 0.05:", int((GU.rna_padj < 0.05).sum()), "(up", int(((GU.rna_padj < 0.05) & (GU.rna_log2FC > 0)).sum()), ")")
o = lambda k: dict(selected_n=old82.n.get(k, np.nan), selected_statistic=old82.statistic.get(k, np.nan), selected_p=old82.p.get(k, np.nan))
T.append(spear(GU, "net_direction", "rna_log2FC", "U251: Spearman net direction vs RNA log2FC (082)", o("Spearman net_direction vs RNA log2FC")))
T.append(spear(GU, "regions", "rna_log2FC", "U251: Spearman regions vs RNA log2FC (082)", o("Spearman regions vs RNA log2FC")))
T.append(mw(GU, "rna_log2FC", "U251: RNA log2FC, more faster vs more slower (Mann-Whitney, 082)", o("RNA log2FC: more faster vs more slower sites (Mann-Whitney)")))
r6 = old106.loc["GSE141013 (082): net direction vs RNA log2FC"]
T.append(partial_gc(GU, "rna_log2FC", "U251: partial Spearman net direction vs RNA log2FC, CDS GC held (106)",
                    dict(selected_n=r6.n, selected_statistic=r6.partial_gc, selected_p=r6.p)))

# ================= HEK293 (088, 092) =================
old88 = pd.read_csv("KS2059SiteSequenceExpressionSelected_088.csv", low_memory=False); old88 = old88[old88.kind == "test"].set_index("test")
old92 = pd.read_csv("KS2059SitesProteinRnaSelected_092.csv", low_memory=False); old92 = old92[old92.kind == "test"].set_index("test")
o88 = lambda k: dict(selected_n=old88.n.get(k, np.nan), selected_statistic=old88.statistic.get(k, np.nan), selected_p=old88.p.get(k, np.nan))
o92 = lambda k: dict(selected_n=old92.n.get(k, np.nan), selected_statistic=old92.statistic.get(k, np.nan), selected_p=old92.p.get(k, np.nan))
GH = per_gene("Hek293")
rna = pd.read_csv(f"{RS}/KS2059RNASeq/results/DE_TvsE_paired.csv").dropna(subset=["SYMBOL"]).drop_duplicates("SYMBOL").set_index("SYMBOL")
pro = pd.read_csv(f"{RS}/KS2059RiboSeq/results/KS2064ProteinDE.csv").dropna(subset=["Genes", "log2FC_limma"])
pro = pro.assign(gene=pro.Genes.astype(str).str.split(";").str[0]).drop_duplicates("gene").set_index("gene")
GH["rna_log2FC"] = GH.gene.map(rna.log2FoldChange); GH["rna_padj"] = GH.gene.map(rna.padj); GH["protein_log2FC"] = GH.gene.map(pro.log2FC_limma)
GH["dlog2_protein_per_mrna"] = GH.protein_log2FC - GH.rna_log2FC
fi = pd.read_csv("RandomSetBothCellLines_128Hek293Inputs.csv", low_memory=False); fi = fi[fi.kind == "profile"]
GH["fp_per_codon"] = GH.gene.map(fi.groupby("gene").per_codon.mean())
rl = fi.groupby(["gene", "group"]).RpfRNA_cov.mean().unstack()
GH["rpf_log2FC"] = GH.gene.map(np.log2(rl["HEK_Nox4"] / rl["HEK_control"]))
GH["dlog2_protein_per_ribosome"] = GH.dlog2_protein_per_mrna - GH.rpf_log2FC
GH["cls"] = np.select([GH.regions == 0, GH.net_direction > 0, GH.net_direction < 0], ["no local change", "more faster", "more slower"], "balanced")
say("HEK293 random: genes", len(GH), "with a counted region", int((GH.regions > 0).sum()), "with RNA", int(GH.rna_log2FC.notna().sum()),
    "with protein", int(GH.protein_log2FC.notna().sum()), "with both", int(GH.dlog2_protein_per_mrna.notna().sum()), "classes", GH.cls.value_counts().to_dict())
T.append(spear(GH, "net_direction", "rna_log2FC", "HEK293: Spearman net direction vs RNA log2FC (088)", o88("Spearman net direction vs rna_log2FC")))
T.append(mw(GH, "rna_log2FC", "HEK293: RNA log2FC, more faster vs more slower (Mann-Whitney, 088)", o88("rna_log2FC: more faster vs more slower sites (Mann-Whitney)")))
T.append(spear(GH, "net_direction", "protein_log2FC", "HEK293: Spearman net direction vs protein log2FC (088)", o88("Spearman net direction vs protein_log2FC")))
T.append(mw(GH, "protein_log2FC", "HEK293: protein log2FC, more faster vs more slower (Mann-Whitney, 088)", o88("protein_log2FC: more faster vs more slower sites (Mann-Whitney)")))
v = GH.dropna(subset=["dlog2_protein_per_mrna"])
for x in ("net_direction", "faster", "slower", "changed_share"):
    T.append(spear(v, x, "dlog2_protein_per_mrna", f"HEK293: Spearman {x} vs delta log2 (protein / mRNA) (092)", o92(f"Spearman {x} vs delta log2 (protein / mRNA)")))
for a_, b_ in (("more faster", "more slower"), ("no local change", "more faster"), ("no local change", "more slower")):
    a, b = v[v.cls == a_].dlog2_protein_per_mrna, v[v.cls == b_].dlog2_protein_per_mrna
    k = f"Mann-Whitney delta log2 (protein / mRNA): {a_} vs {b_}"
    d = [np.median(rng.choice(a.values, len(a))) - np.median(rng.choice(b.values, len(b))) for _ in range(2000)]
    T.append(dict(kind="test", test="HEK293: " + k + " (092)", n=len(a) + len(b), statistic=a.median() - b.median(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                  p=mannwhitneyu(a, b).pvalue, detail=f"medians {a.median():.3f} ({len(a)}) vs {b.median():.3f} ({len(b)})", **o92(k)))
for x in ("net_direction", "faster", "slower"):
    T.append(spear(GH, x, "dlog2_protein_per_ribosome", f"HEK293: Spearman {x} vs delta log2 (protein per ribosome) (092)", o92(f"Spearman {x} vs delta log2 (protein per ribosome)")))
T.append(spear(GH, "net_direction", "fp_per_codon", "HEK293: Spearman net direction vs footprints per codon (092)", o92("Spearman net_direction vs footprints per codon")))
r6 = old106.loc["KS2059 (088): net direction vs RNA log2FC"]
T.append(partial_gc(GH, "rna_log2FC", "HEK293: partial Spearman net direction vs RNA log2FC, CDS GC held (106)", dict(selected_n=r6.n, selected_statistic=r6.partial_gc, selected_p=r6.p)))
T.append(partial_gc(GH, "dlog2_protein_per_mrna", "HEK293: partial Spearman net direction vs delta log2 (protein / mRNA), CDS GC held (new)", {}))
T = pd.DataFrame(T)


def verdict(r):
    sp, rp, ss, rs = r.selected_p, r.p, r.selected_statistic, r.statistic
    if pd.isna(sp):
        return "new in Random" if rp < 0.05 else "no link (new test)"
    if sp >= 0.05 and rp >= 0.05:
        return "holds (no link in either)"
    if sp >= 0.05 and rp < 0.05:
        return "new in Random"
    if rp < 0.05 and np.sign(ss) == np.sign(rs):
        return "holds"
    if rp < 0.05:
        return "reversed"
    return "holds weaker" if np.sign(ss) == np.sign(rs) and rp < 0.1 else "not reproduced"


T["verdict"] = T.apply(verdict, axis=1)
pd.concat([GU, GH, T], ignore_index=True).to_csv("ChangeExpressionRandom_141.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 95)
say(T[["test", "selected_n", "selected_statistic", "selected_p", "n", "statistic", "lo", "hi", "p", "verdict"]].round(4).to_string(index=False))
log.close()
