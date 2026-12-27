"""136 — Codon-level tests of 103 (parts a-c) and the codon-choice test of 086, rerun on the random mRNA sets (128/129).

Why (2026-10-10, version 02): the selected sets of version 01 were not chosen by the identical method in both cell lines; the random sets (128)
are. Same tests as 103 (a: synonymous codons per amino acid at the A and P site, Kruskal-Wallis on positions and on gene means (one value per
gene and codon), Benjamini-Hochberg false discovery rate (FDR) over amino acids; b: codon rarity, relative synonymous codon usage (RSCU) vs
change; c: Ma et al. 2025 stalling codons) and as 086 (share of the modification-sensitive codon NAU (queuosine) or NAA (mcm5s2U) at the E, P
and A site of the slower and faster sites, one site per counted region, against the background; Fisher's exact test, BH within a site class).
086 was U251 only; here also HEK293 (new in Random). Part (d) of 103 (tRNA machinery RNA/protein) is gene-set expression, independent of the
mRNA set, and is not rerun.
Added contrasts for the version-01 claims (same positions, change of log2 λ): Ser AGY − UCN, Ile AUA − AUU/AUC, Gly GGG − other Gly,
Thr ACC − other Thr, Asp GAC − GAU (P site); pooled difference with a gene-bootstrap SE (1,000 resamples) and per-gene paired difference (Wilcoxon).
Code copied from CodonTrnaTestsSelected_103.py and Gse141013CodonChoiceSelected_086.py; the selected outputs are only read for the comparison.
Input: LocalChangeRandomSet_129U251.csv, LocalChangeRandomSet_129Hek293.csv (columns control/perturbed; difference = perturbed − control);
CDS of the principal transcript (006 / 047 exports) from GENCODE v46.
Outputs: CodonTestsRandom_136.csv (kinds codon, aa_test, test, contrast, choice_test, compare), CodonTestsRandom_136.log.
"""
import gzip, os
import numpy as np, pandas as pd
from scipy.stats import kruskal, spearmanr, mannwhitneyu, wilcoxon, fisher_exact
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); RS = "Ribomodel/RiboSeq"
FA = f"{RS}/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
CODE = {a + b + c: x for (a, b, c), x in zip([(p, q, r) for p in "TCAG" for q in "TCAG" for r in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
MA = {"AGA", "AAT", "AAC", "TGT", "TGC", "CAA", "CAG", "AAA", "AAG", "TTC", "CCC", "AGT", "ACA", "ACC", "ACT"}
LOCAL = {"GSE141013": "LocalChangeRandomSet_129U251.csv", "KS2059": "LocalChangeRandomSet_129Hek293.csv"}   # data names kept as in 103 for the comparison


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


sel = lambda d: d[(d.kind == "position") & (d.determinant == "log2 lambda") & (d.resolution == 1)][["gene", "start", "difference", "control", "fdr"]].assign(start=lambda x: x.start.astype(int))
RAW = {n: pd.read_csv(f, low_memory=False) for n, f in LOCAL.items()}
pos = {n: sel(d) for n, d in RAW.items()}
REG = {n: d[d.kind == "region"].copy() for n, d in RAW.items()}
cap = {n: r[r.counted.astype(str) != "True"] for n, r in REG.items()}
txg = pd.read_csv("Retired001To035/Gse141013GenomeProfiles_006.csv.gz", usecols=["gene", "principal_ENST", "principal_complete"])
txk = pd.read_csv("KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_ENST", "principal_complete"])
tx = {n: t[t.principal_complete].drop_duplicates("gene").set_index("gene").principal_ENST.to_dict() for n, t in (("GSE141013", txg), ("KS2059", txk))}
need = {}
for n in pos:
    for g in set(pos[n].gene):
        if g in tx[n]:
            need.setdefault(tx[n][g].split(".")[0], []).append((n, g))
cod = {}; usage = {}; longest = {}
with gzip.open(FA, "rt") as h:
    name, seq, gname, cds = None, [], None, None
    def done():
        if seq and cds:
            s = "".join(seq)[cds[0]:cds[1]]; cs = [s[i:i + 3] for i in range(0, len(s) - 2, 3)]
            if name:
                for k in name:
                    cod[k] = np.array(cs)
            if gname and len(cs) >= 50 and (gname not in longest or len(cs) > len(longest[gname])):
                longest[gname] = cs
    for line in h:
        if line.startswith(">"):
            done(); f = line[1:].split("|"); e = f[0].split(".")[0]; seq = []; name = need.get(e); gname = f[5] if len(f) > 5 else None
            c = [x for x in f if x.startswith("CDS:")]; cds = (int(c[0][4:].split("-")[0]) - 1, int(c[0][4:].split("-")[1])) if c else None
        else:
            seq.append(line.strip())
    done()
for cs in longest.values():
    for c in cs:
        usage[c] = usage.get(c, 0) + 1
aa_cods = {}
for c, a in CODE.items():
    if a != "*":
        aa_cods.setdefault(a, []).append(c)
RSCU = {c: usage.get(c, 0) / (sum(usage.get(x, 0) for x in aa_cods[CODE[c]]) / len(aa_cods[CODE[c]])) for c in CODE if CODE[c] != "*"}
P = {}; MISSING = {}
for n, p in pos.items():
    cs_ = {(r.gene, c) for r in cap[n].itertuples() for c in range(int(r.start), int(r.end) + 1)}
    MISSING[n] = sorted(set(p.gene) - {g for (m, g) in cod if m == n})
    p = p[p.gene.map(lambda g: (n, g) in cod)].copy()
    p = p[[(g, i) not in cs_ and 16 <= i < len(cod[(n, g)]) - 6 for g, i in zip(p.gene, p.start)]]
    p["cP"] = [cod[(n, g)][i] for g, i in zip(p.gene, p.start)]; p["cA"] = [cod[(n, g)][i + 1] for g, i in zip(p.gene, p.start)]
    p = p[p.cP.map(lambda c: CODE.get(c, "*") != "*") & p.cA.map(lambda c: CODE.get(c, "*") != "*")]
    p["aA"] = p.cA.map(CODE); p["aP"] = p.cP.map(CODE); p["rA"] = p.cA.map(RSCU); p["rP"] = p.cP.map(RSCU); P[n] = p
# ---- end of shared preparation (137, 139, 140 exec the part above) ----

if __name__ == "__main__":
    log = open("CodonTestsRandom_136.log", "w", encoding="utf-8")
    def say(*a):
        s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()
    for n in P:
        say(f"{n} random: {P[n].gene.nunique()} genes, {len(P[n])} positions; genes without CDS: {len(MISSING[n])} {MISSING[n][:5]}")
    rows = []
    for n, p in P.items():
        for site, cc, ac in (("A", "cA", "aA"), ("P", "cP", "aP")):
            for c, v in p.groupby(cc):
                rows.append(dict(kind="codon", data=n, site=site, codon=c.replace("T", "U"), amino_acid=CODE[c], rscu=RSCU[c], n=len(v), mean_change=v.difference.mean(),
                                 se=v.difference.std() / np.sqrt(len(v)), ma_stall=c in MA))
            tests = []
            for a, cl in aa_cods.items():
                if len(cl) < 2:
                    continue
                groups = [p.loc[p[cc] == c, "difference"].values for c in cl if (p[cc] == c).sum() > 20]
                gm = p[p[ac] == a].groupby(["gene", cc]).difference.mean().reset_index()
                ggroups = [gm.loc[gm[cc] == c, "difference"].values for c in cl if (gm[cc] == c).sum() > 10]
                tests.append(dict(kind="aa_test", data=n, site=site, amino_acid=a, codons=len(cl), n=int((p[ac] == a).sum()),
                                  p=kruskal(*groups).pvalue if len(groups) > 1 else np.nan, p_gene_means=kruskal(*ggroups).pvalue if len(ggroups) > 1 else np.nan))
            for t, q, qg in zip(tests, bh([t["p"] for t in tests]), bh([t["p_gene_means"] for t in tests])):
                t["fdr"] = q; t["fdr_gene_means"] = qg; rows.append(t)
            r_, pp = spearmanr(p[f"r{site}"], p.difference)
            per = [spearmanr(v[f"r{site}"], v.difference)[0] for g, v in p.groupby("gene") if len(v) > 50 and v[f"r{site}"].nunique() > 3]
            per = np.array([x for x in per if np.isfinite(x)])
            rows.append(dict(kind="test", data=n, test=f"codon rarity: Spearman change vs RSCU of the {site}-site codon, pooled", n=len(p), statistic=r_, p=pp))
            rows.append(dict(kind="test", data=n, test=f"codon rarity: per-gene Spearman vs RSCU of the {site}-site codon, median (Wilcoxon)", n=len(per), statistic=np.median(per), p=wilcoxon(per).pvalue))
        inma = p.cA.isin(MA); same_aa = p.aA.isin({CODE[c] for c in MA})
        a1, a2 = p[inma].difference, p[same_aa & ~inma].difference; a3 = p[~inma].difference
        rows.append(dict(kind="test", data=n, test="Ma et al. stalling codons at the A site vs other codons of the same amino acids (Mann-Whitney)", n=len(a1) + len(a2), statistic=a1.mean() - a2.mean(), p=mannwhitneyu(a1, a2).pvalue))
        rows.append(dict(kind="test", data=n, test="Ma et al. stalling codons at the A site vs all other codons (Mann-Whitney)", n=len(a1) + len(a3), statistic=a1.mean() - a3.mean(), p=mannwhitneyu(a1, a3).pvalue))
        gd = p.assign(ma=inma).groupby(["gene", "ma"]).difference.mean().unstack().dropna()
        rows.append(dict(kind="test", data=n, test="Ma et al. stalling codons: per-gene mean difference (stall − other), median (Wilcoxon)", n=len(gd), statistic=(gd[True] - gd[False]).median(), p=wilcoxon(gd[True] - gd[False]).pvalue))
        # contrasts for the version-01 claims
        CON = [("Ser AGY − UCN", "A", lambda c: c in ("AGT", "AGC"), lambda c: c.startswith("TC")), ("Ser AGY − UCN", "P", lambda c: c in ("AGT", "AGC"), lambda c: c.startswith("TC")),
               ("Ile AUA − AUU/AUC", "A", lambda c: c == "ATA", lambda c: c in ("ATT", "ATC")), ("Gly GGG − GGU/GGC/GGA", "A", lambda c: c == "GGG", lambda c: c in ("GGT", "GGC", "GGA")),
               ("Thr ACC − ACU/ACA/ACG", "A", lambda c: c == "ACC", lambda c: c in ("ACT", "ACA", "ACG")), ("Asp GAC − GAU", "P", lambda c: c == "GAC", lambda c: c == "GAT"),
               ("Asp GAC − GAU", "A", lambda c: c == "GAC", lambda c: c == "GAT")]
        rng = np.random.default_rng(136); genes = p.gene.unique(); gidx = {g: np.where(p.gene.values == g)[0] for g in genes}
        for name_, site, fa, fb in CON:
            cc = "cA" if site == "A" else "cP"; ma_, mb_ = p[cc].map(fa).values, p[cc].map(fb).values
            d_ = p.difference.values
            obs = d_[ma_].mean() - d_[mb_].mean(); bs = []
            for _ in range(1000):
                ix = np.concatenate([gidx[g] for g in rng.choice(genes, len(genes))]); bs.append(d_[ix][ma_[ix]].mean() - d_[ix][mb_[ix]].mean())
            ga = p[ma_].groupby("gene").difference.mean(); gb = p[mb_].groupby("gene").difference.mean(); gg = (ga - gb).dropna()
            rows.append(dict(kind="contrast", data=n, site=site, test=name_, n=int(ma_.sum() + mb_.sum()), statistic=obs, se=np.std(bs, ddof=1),
                             p=mannwhitneyu(d_[ma_], d_[mb_]).pvalue, n_genes=len(gg), gene_median_diff=gg.median(), p_genes=wilcoxon(gg).pvalue))
    # 086: codon choice at the slower / faster sites (one site per counted region)
    PAIRS = {"D": ("GAT", "GAC"), "H": ("CAT", "CAC"), "N": ("AAT", "AAC"), "Y": ("TAT", "TAC"), "E": ("GAA", "GAG"), "K": ("AAA", "AAG"), "Q": ("CAA", "CAG")}
    GROUPS = {"queuosine (D H N Y): NAU": "DHNY", "mcm5s2U (E K Q): NAA": "EKQ"}
    offs = {"E": -1, "P": 0, "A": 1}
    for n in P:
        reg = REG[n]; pz = pos[n]; cg = {g: cod[(m, g)] for (m, g) in cod if m == n}
        inreg = {(r.gene, c) for r in reg.itertuples() for c in range(int(r.start), int(r.end) + 1)}
        bg = [(g, int(i)) for g, i in zip(pz.gene, pz.start) if g in cg and (g, int(i)) not in inreg and 1 <= int(i) < len(cg[g]) - 1]
        B = {k: [cg[g][i + o] for g, i in bg] for k, o in offs.items()}
        st = reg[(reg.counted.astype(str) == "True") & reg.gene.isin(cg.keys())]
        S = {(cls, k): [cg[r.gene][int(r.site) + o] for r in st[st.direction == cls].itertuples()] for cls in ("slower", "faster") for k, o in offs.items()}
        say(f"086 {n}: sites slower {len(S[('slower', 'P')])}, faster {len(S[('faster', 'P')])}; background codons {len(bg)}")
        for cls in ("slower", "faster"):
            tests = []
            for k in offs:
                s_, b_ = pd.Series(S[(cls, k)]).value_counts(), pd.Series(B[k]).value_counts()
                for aa, (sens, other) in list(PAIRS.items()) + [(gname, (None, None)) for gname in GROUPS]:
                    if other is None:
                        ps = [PAIRS[a] for a in GROUPS[aa]]
                        a1 = sum(s_.get(x[0], 0) for x in ps); a2 = sum(s_.get(x[1], 0) for x in ps); b1 = sum(b_.get(x[0], 0) for x in ps); b2 = sum(b_.get(x[1], 0) for x in ps)
                    else:
                        a1, a2, b1, b2 = s_.get(sens, 0), s_.get(other, 0), b_.get(sens, 0), b_.get(other, 0)
                    pv = fisher_exact([[a1, a2], [b1, b2]])[1] if a1 + a2 > 0 else 1.0
                    sh = a1 / max(a1 + a2, 1)
                    tests.append(dict(kind="choice_test", data=n, sites=f"{cls} at T24" if n == "GSE141013" else f"{cls} with Nox4", site=k, amino_acid=aa, sensitive_codon=sens if other else "pooled",
                                      sensitive=int(a1), other=int(a2), share=sh, share_se=np.sqrt(sh * (1 - sh) / max(a1 + a2, 1)), background_share=b1 / max(b1 + b2, 1),
                                      odds_ratio=(a1 + 0.5) * (b2 + 0.5) / ((a2 + 0.5) * (b1 + 0.5)), p=pv))
            for t, qq in zip(tests, bh([t["p"] for t in tests])):
                t["fdr"] = qq; rows.append(t)
    R = pd.DataFrame(rows)
    # comparison with the selected sets
    old = pd.read_csv("CodonTrnaTestsSelected_103.csv", low_memory=False); o86 = pd.read_csv("Gse141013CodonChoiceSelected_086.csv")
    cmp_ = []
    oa = old[old.kind == "aa_test"].set_index(["data", "site", "amino_acid"]); ra = R[R.kind == "aa_test"].set_index(["data", "site", "amino_acid"])
    for k in ra.index:
        cmp_.append(dict(kind="compare", data=k[0], site=k[1], test=f"synonymous codons {k[2]}", selected=oa.fdr.get(k, np.nan), random=ra.fdr[k],
                         selected_p=oa.fdr_gene_means.get(k, np.nan), random_p=ra.fdr_gene_means[k], note="selected/random = FDR positions; *_p = FDR gene means"))
    oc = old[old.kind == "codon"].set_index(["data", "site", "codon"]); rc = R[R.kind == "codon"].set_index(["data", "site", "codon"])
    for k in rc.index:
        cmp_.append(dict(kind="compare", data=k[0], site=k[1], test=f"codon {k[2]} mean change", selected=oc.mean_change.get(k, np.nan), selected_se=oc.se.get(k, np.nan),
                         random=rc.mean_change[k], random_se=rc.se[k]))
    ot = old[old.kind == "test"].set_index(["data", "test"]); rt = R[R.kind == "test"].set_index(["data", "test"])
    for k in rt.index:
        cmp_.append(dict(kind="compare", data=k[0], test=k[1], selected=ot.statistic.get(k, np.nan), selected_p=ot.p.get(k, np.nan), random=rt.statistic[k], random_p=rt.p[k]))
    o86 = o86.assign(data="GSE141013", sites=o86.sites).set_index(["sites", "site", "amino_acid"])
    r86 = R[(R.kind == "choice_test") & (R.data == "GSE141013")].set_index(["sites", "site", "amino_acid"])
    for k in r86.index:
        cmp_.append(dict(kind="compare", data="GSE141013", site=k[1], test=f"086 {k[0]} {k[2]} share of sensitive codon", selected=o86.share.get(k, np.nan), selected_p=o86.p.get(k, np.nan),
                         selected_fdr=o86.fdr.get(k, np.nan), random=r86.share[k], random_se=r86.share_se[k], random_p=r86.p[k], random_fdr=r86.fdr[k], background_random=r86.background_share[k]))
    # contrasts: the same pooled difference from the per-codon rows of 103 (selected) and of this run (random); SE from the position SEs
    def from_codons(t, n, site, a_, b_):
        v = t[(t.kind == "codon") & (t.data == n) & (t.site == site)].set_index("codon")
        va, vb = v.loc[[c for c in a_ if c in v.index]], v.loc[[c for c in b_ if c in v.index]]
        ma = (va.mean_change * va.n).sum() / va.n.sum(); mb = (vb.mean_change * vb.n).sum() / vb.n.sum()
        sa = np.sqrt(((va.se * va.n) ** 2).sum()) / va.n.sum(); sb = np.sqrt(((vb.se * vb.n) ** 2).sum()) / vb.n.sum()
        return ma - mb, np.sqrt(sa ** 2 + sb ** 2)
    CS = {"Ser AGY − UCN": (["AGU", "AGC"], ["UCU", "UCC", "UCA", "UCG"]), "Ile AUA − AUU/AUC": (["AUA"], ["AUU", "AUC"]), "Gly GGG − GGU/GGC/GGA": (["GGG"], ["GGU", "GGC", "GGA"]),
          "Thr ACC − ACU/ACA/ACG": (["ACC"], ["ACU", "ACA", "ACG"]), "Asp GAC − GAU": (["GAC"], ["GAU"])}
    for i in R.index[R.kind == "contrast"]:
        a_, b_ = CS[R.at[i, "test"]]
        R.at[i, "selected"], R.at[i, "selected_se"] = from_codons(old, R.at[i, "data"], R.at[i, "site"], a_, b_)
        R.at[i, "random"], R.at[i, "random_se"] = from_codons(R, R.at[i, "data"], R.at[i, "site"], a_, b_)
    R = pd.concat([R, pd.DataFrame(cmp_)], ignore_index=True); R.to_csv("CodonTestsRandom_136.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 100); pd.set_option("display.max_rows", 500)
    C = R[R.kind == "compare"]
    say("== synonymous-codon tests (FDR positions | FDR gene means), selected -> random, rows with any FDR < 0.1")
    s = C[C.test.str.startswith("synonymous")]; say(s[(s[["selected", "random", "selected_p", "random_p"]] < 0.1).any(axis=1)][["data", "site", "test", "selected", "random", "selected_p", "random_p"]].round(5).to_string(index=False))
    say("== codon means (named codons)")
    s = C[C.test.isin([f"codon {c} mean change" for c in ["AGC", "AGU", "UCA", "UCC", "UCG", "UCU", "AUA", "GGG", "ACC", "GAU", "GAC"]])]
    say(s[["data", "site", "test", "selected", "selected_se", "random", "random_se"]].round(4).to_string(index=False))
    say("== tests (rarity, Ma)"); s = C[C.kind == "compare"].dropna(subset=["random_p"]); s = s[~s.test.str.startswith(("086", "synonymous"))]
    say(s[["data", "test", "selected", "selected_p", "random", "random_p"]].to_string(index=False))
    say("== contrasts: pooled difference selected ± position SE -> random ± position SE; random gene-bootstrap SE (se), Mann-Whitney p; random gene median paired difference, Wilcoxon p")
    say(R[R.kind == "contrast"][["data", "site", "test", "selected", "selected_se", "random", "random_se", "se", "p", "n_genes", "gene_median_diff", "p_genes"]].round(5).to_string(index=False))
    say("== 086 codon choice (U251: selected -> random), rows with p < 0.1 in either or pooled")
    s = C[C.test.str.startswith("086")]; s = s[(s.selected_p < 0.1) | (s.random_p < 0.1) | s.test.str.contains("NAU|NAA")]
    say(s[["site", "test", "selected", "selected_p", "selected_fdr", "random", "random_se", "background_random", "random_p", "random_fdr"]].round(4).to_string(index=False))
    say("== 086 HEK293 random (new): p < 0.1 or pooled")
    s = R[(R.kind == "choice_test") & (R.data == "KS2059")]; s = s[(s.p < 0.1) | (s.sensitive_codon == "pooled")]
    say(s[["sites", "site", "amino_acid", "sensitive", "other", "share", "background_share", "odds_ratio", "p", "fdr"]].round(4).to_string(index=False))
    log.close()
