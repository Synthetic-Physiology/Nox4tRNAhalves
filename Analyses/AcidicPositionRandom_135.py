"""135 — Random counterpart of 110, both cell lines: where along the ribosome do Asp + Glu (and Lys + Arg) act, and do ribosomes drop off after acidic stretches?

Why (version 02, 2026-10-10): 110 was run on the Selected HEK293 set only; U251 had only the two-window model of 101 (Figure 2G). Same tests
as 110 on the Random sets (129) of both cell lines and on the Selected sets (Selected HEK293 must reproduce 110.csv; same random-number order;
Selected U251 is computed here for the first time with the 110 windows).
Data: per codon the change of log2 λ (perturbed − control), resolution 1, capture regions out, codons 30 to the last 7; drop-off per 10-codon block.
(A) Position: change ~ counts of Asp + Glu (and separately Lys + Arg, and both together) in five windows relative to the P site (i): tunnel far
    i−30..i−11, tunnel near i−10..i−1, P site i, A site i+1, downstream i+2..i+6; least squares with the gene mean removed; 95 % interval and
    two-sided p from a gene bootstrap (1,000 resamples of genes; seed 101 as in the run of 110). The bootstrap sums per-gene cross-products (identical to refitting the
    resampled rows).
(B) Drop-off: per 10-codon block the change of drop-off against Asp + Glu and Lys + Arg in the block and in the 30 codons before it, gene mean
    removed, gene bootstrap.
(C) N-terminal (new here; 110 relied on 101): the Asp + Glu window model fitted in codons 30-115 and in codons 116 to the end, the difference
    per window; each fit with a gene bootstrap (500), the difference with the two bootstrap SEs combined (normal approximation).
Usage: python AcidicPositionRandom_135.py. Output: AcidicPositionRandom_135.csv (kind position, drop-off, nterminal, compare), .log.
"""
# ---- shared loader (same block in 132-135; copied from 081/088/089/101/110/130, no import of the old scripts) ----
import gzip, os
import numpy as np, pandas as pd
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
FA = "Ribomodel/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
CODE = {a + b + c: x for (a, b, c), x in zip([(p, q, r) for p in "TCAG" for q in "TCAG" for r in "TCAG"], "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
AAS = "ACDEFGHIKLMNPQRSTVWY"
DATA = {"U251": "GSE141013", "HEK293": "KS2059"}
SETS = [("U251", "Selected"), ("U251", "Random"), ("HEK293", "Selected"), ("HEK293", "Random")]
_TX = {}


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def transcripts(cell):
    if cell not in _TX:
        f = "KS2059GenomeProfiles_047.csv.gz" if cell == "HEK293" else "Retired001To035/Gse141013GenomeProfiles_006.csv.gz"
        t = pd.read_csv(f, usecols=["gene", "principal_ENST", "principal_complete"])
        _TX[cell] = t[t.principal_complete].drop_duplicates("gene").set_index("gene").principal_ENST.str.split(".").str[0].to_dict()
    return _TX[cell]


def load(cell, which):
    """Per-codon change of log2 λ (resolution 1), drop-off blocks, all regions (direction faster/slower, counted, site) and amino-acid
    sequences of one cell line and one mRNA set. Selected: 080 (U251, t0/t24) or 087 (HEK293, control/nox4); Random: 129."""
    if which == "Random":
        d = pd.read_csv(f"LocalChangeRandomSet_129{'Hek293' if cell == 'HEK293' else 'U251'}.csv", low_memory=False); c0, c1 = "control", "perturbed"
        reg = d[d.kind == "region"].copy()
    elif cell == "U251":
        d = pd.read_csv("Gse141013LocalChangeSelected_080.csv", low_memory=False); c0, c1 = "t0", "t24"
        reg = pd.read_csv("Gse141013LocalChangeSelected_080Regions.csv")
    else:
        d = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False); c0, c1 = "control", "nox4"
        reg = d[d.kind == "region"].copy()
    pos = d[(d.kind == "position") & (d.determinant == "log2 lambda") & (d.resolution == 1)][["gene", "start", "difference", "z", "fdr"]].copy()
    pos["start"] = pos.start.astype(int)
    drop = d[(d.kind == "position") & (d.determinant == "drop-off")][["gene", "start", "end", c0, c1]].rename(columns={c0: "control", c1: "perturbed"}).copy()
    reg["counted"] = reg.counted.astype(str) == "True"
    reg["direction"] = reg.direction.astype(str).str.split().str[0]  # "faster at T24" / "faster with Nox4" / "faster" -> "faster"
    reg[["start", "end", "site"]] = reg[["start", "end", "site"]].astype(int)
    tx = transcripts(cell); need = {tx[g]: g for g in pos.gene.unique() if g in tx}; aa = {}
    with gzip.open(FA, "rt") as h:
        name, seq, cds = None, [], None
        def done():
            if name and seq and cds:
                s = "".join(seq)[cds[0]:cds[1]]; aa[name] = np.array([CODE.get(s[i:i + 3], "X") for i in range(0, len(s) - 2, 3)])
        for line in h:
            if line.startswith(">"):
                done(); f = line[1:].split("|"); name = need.get(f[0].split(".")[0]); seq = []
                c = [x for x in f if x.startswith("CDS:")]; cds = (int(c[0][4:].split("-")[0]) - 1, int(c[0][4:].split("-")[1])) if c else None
            elif name:
                seq.append(line.strip())
        done()
    pos = pos[pos.gene.isin(aa.keys())].reset_index(drop=True)
    return dict(pos=pos, drop=drop[drop.gene.isin(aa.keys())].reset_index(drop=True), reg=reg[reg.gene.isin(aa.keys())].reset_index(drop=True), aa=aa, tx=tx)


def capture_codons(reg):
    return {(r.gene, c) for r in reg[~reg.counted].itertuples() for c in range(int(r.start), int(r.end) + 1)}


def all_region_codons(reg):
    return {(r.gene, c) for r in reg.itertuples() for c in range(int(r.start), int(r.end) + 1)}


class Log:
    def __init__(self, path):
        self.h = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s); self.h.write(s + "\n"); self.h.flush()


def verdict(sel, sel_p, ran, ran_p, alpha=0.05, ran_raw_p=None):
    """Both significant (p or FDR < alpha), same sign: holds, or holds weaker if |Random| < half |Selected|; Selected significant and Random
    only nominally (raw p < 0.05, same sign; for FDR-based claims): holds weaker; Selected significant, Random not: not reproduced; opposite
    sign, both significant: reversed; Random significant only: new in Random; neither: neither significant."""
    if not np.isfinite(sel) or not np.isfinite(ran):
        return "n/a"
    s_sig, r_sig = sel_p < alpha, ran_p < alpha
    if s_sig and r_sig:
        if np.sign(sel) != np.sign(ran):
            return "reversed"
        return "holds weaker" if abs(ran) < 0.5 * abs(sel) else "holds"
    if s_sig and ran_raw_p is not None and ran_raw_p < 0.05 and np.sign(sel) == np.sign(ran):
        return "holds weaker"
    if s_sig and not r_sig:
        return "not reproduced" + (" (opposite sign)" if np.sign(sel) != np.sign(ran) else " (same sign)")
    if r_sig and not s_sig:
        return "new in Random"
    return "neither significant"
# ---- end of shared loader ----
log = Log("AcidicPositionRandom_135.log"); rng = np.random.default_rng(101)  # 110 ran with seed 101: its exec of the 101 header reset the generator
WIN = {"tunnel far (i−30..i−11)": (-30, -10), "tunnel near (i−10..i−1)": (-10, 0), "P site (i)": (0, 1), "A site (i+1)": (1, 2), "downstream (i+2..i+6)": (2, 7)}
rows = []


def fit(df, cols, y, label, tag, kind="position", nboot=1000):
    """Least squares on gene-mean-removed columns; gene bootstrap via per-gene cross-products."""
    X = df[cols].astype(float); Xc = (X - X.groupby(df.gene).transform("mean")).values
    beta = np.linalg.lstsq(Xc, y, rcond=None)[0]
    genes = list(dict.fromkeys(df.gene)); gix = pd.Categorical(df.gene, categories=genes).codes; k = len(cols)
    XtX = np.zeros((len(genes), k, k)); Xty = np.zeros((len(genes), k))
    np.add.at(XtX, gix, Xc[:, :, None] * Xc[:, None, :]); np.add.at(Xty, gix, Xc * y[:, None])
    gpos = {g: j for j, g in enumerate(genes)}; bb = []
    for _ in range(nboot):
        c = np.bincount([gpos[g] for g in rng.choice(genes, len(genes), replace=True)], minlength=len(genes)).astype(float)
        bb.append(np.linalg.lstsq(np.tensordot(c, XtX, 1), c @ Xty, rcond=None)[0])
    bb = np.array(bb); out = []
    for j, c in enumerate(cols):
        out.append(dict(kind=kind, **tag, model=label, residues=c.split("|")[0], window=c.split("|")[1], n=len(y), n_genes=len(genes), slope=beta[j], se=bb[:, j].std(),
                        lo=np.percentile(bb[:, j], 2.5), hi=np.percentile(bb[:, j], 97.5), p=max(2 * min((bb[:, j] >= 0).mean(), (bb[:, j] <= 0).mean()), 1 / nboot)))
    return out, beta, bb


for cell, w in [SETS[2], SETS[0], SETS[1], SETS[3]]:  # Selected HEK293 first (110 order), then U251 Selected, Random
    D = load(cell, w); aa, reg, pos = D["aa"], D["reg"], D["pos"]; tag = dict(mrna_set=w, cell=cell, data=DATA[cell])
    csx = capture_codons(reg)
    p = pos[[(g, i) not in csx and 30 <= i < len(aa[g]) - 7 for g, i in zip(pos.gene, pos.start)]][["gene", "start", "difference"]].reset_index(drop=True)
    for res, lab in ((["D", "E"], "DE"), (["K", "R"], "KR")):
        for wn, (a0, a1) in WIN.items():
            p[f"{lab}|{wn}"] = [np.isin(aa[g][i + a0:i + a1], res).sum() for g, i in zip(p.gene, p.start)]
    yc = (p.difference - p.difference.groupby(p.gene).transform("mean")).values
    de = [c for c in p.columns if c.startswith("DE|")]; kr = [c for c in p.columns if c.startswith("KR|")]
    for cols, lab in ((de, "D + E alone"), (kr, "K + R alone"), (de + kr, "D + E and K + R together")):
        rows += fit(p, cols, yc, lab, tag)[0]
    log(f"{w} {cell}: {p.gene.nunique()} genes, {len(p)} codons")
    d = D["drop"].copy(); d[["start", "end"]] = d[["start", "end"]].astype(int)
    d = d[[e < len(aa[g]) for g, e in zip(d.gene, d.end)]].reset_index(drop=True)
    d["dd"] = d.perturbed - d.control
    for res, lab in ((["D", "E"], "DE"), (["K", "R"], "KR")):
        d[f"{lab}|in block"] = [np.isin(aa[g][s:e + 1], res).sum() for g, s, e in zip(d.gene, d.start, d.end)]
        d[f"{lab}|30 codons before"] = [np.isin(aa[g][max(0, s - 30):s], res).sum() for g, s in zip(d.gene, d.start)]
    d = d[d.groupby("gene").dd.transform(lambda x: x.abs().sum() > 0)].reset_index(drop=True)
    if d.gene.nunique() >= 10:
        ycd = (d.dd - d.dd.groupby(d.gene).transform("mean")).values
        rows += fit(d, ["DE|in block", "DE|30 codons before", "KR|in block", "KR|30 codons before"], ycd, "drop-off per 10-codon block", tag, kind="drop-off")[0]
    else:
        log(f"  drop-off: only {d.gene.nunique()} genes with any change of drop-off; not fitted")
        rows.append(dict(kind="drop-off", **tag, model="drop-off per 10-codon block", residues="DE", window="not fitted", n=len(d), n_genes=d.gene.nunique()))
    # (C) N-terminal: D + E alone in codons 30-115 against 116 to the end
    nt, rest = p[p.start < 116].reset_index(drop=True), p[p.start >= 116].reset_index(drop=True)
    o1, b1, bb1 = fit(nt, de, (nt.difference - nt.difference.groupby(nt.gene).transform("mean")).values, "D + E alone, codons 30-115", tag, kind="nterminal", nboot=500)
    o2, b2, bb2 = fit(rest, de, (rest.difference - rest.difference.groupby(rest.gene).transform("mean")).values, "D + E alone, codons 116 to the end", tag, kind="nterminal", nboot=500)
    rows += o1 + o2
    # difference: bootstrap the two fits with the same resampled genes would need a joint resample; use independent bootstrap SEs (normal approximation)
    from scipy.stats import norm
    for j, c in enumerate(de):
        dif = b1[j] - b2[j]; se = np.hypot(bb1[:, j].std(), bb2[:, j].std())
        rows.append(dict(kind="nterminal", **tag, model="difference codons 30-115 minus 116 to the end", residues="DE", window=c.split("|")[1], n=len(p), slope=dif, se=se,
                         lo=dif - 1.96 * se, hi=dif + 1.96 * se, p=2 * norm.sf(abs(dif / se))))
R = pd.DataFrame(rows)
o = pd.read_csv("KS2059AcidicMechanismTestsSelected_110.csv")
m = o.merge(R[(R.mrna_set == "Selected") & (R.cell == "HEK293")], on=["kind", "model", "residues", "window"])
log(f"check against 110: {len(m)} rows matched; max |slope old − new| {np.abs(m.slope_x - m.slope_y).max():.2e}; max |lo| diff {np.abs(m.lo_x - m.lo_y).max():.2e}; max |p| diff {np.abs(m.p_x - m.p_y).max():.3f}")
C = []
for (cell, kind, model, res, win), v in R[R.window != "not fitted"].groupby(["cell", "kind", "model", "residues", "window"], sort=False):
    a, b = v[v.mrna_set == "Selected"], v[v.mrna_set == "Random"]
    if not len(a) or not len(b):
        continue
    a, b = a.iloc[0], b.iloc[0]
    C.append(dict(kind="compare", cell=cell, test=kind, model=model, residues=res, window=win, slope_sel=a.slope, lo_sel=a.lo, hi_sel=a.hi, p_sel=a.p, n_genes_sel=a.n_genes,
                  slope_ran=b.slope, lo_ran=b.lo, hi_ran=b.hi, p_ran=b.p, n_genes_ran=b.n_genes, verdict=verdict(a.slope, a.p, b.slope, b.p)))
C = pd.DataFrame(C); R = pd.concat([R, C], ignore_index=True); R.to_csv("AcidicPositionRandom_135.csv", index=False)
pd.set_option("display.width", 280); pd.set_option("display.max_colwidth", 60)
log(C.drop(columns="kind").round(4).to_string(index=False))
