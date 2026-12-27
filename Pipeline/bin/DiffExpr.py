#!/usr/bin/env python
"""Aggregate quant -> gene counts per group, run pydeseq2 DE per contrast, and
(when both assays are present) translation efficiency. RNA arm validated on
KS2059 + GSE141013; Ribo/TE arms activate once Ribo CDS counts exist.

NOTE (hardened on GSE141013): the VALIDATED Ribo DE + TE path is `RiboRnaDE_TE.py`,
which does RNA DE, Ribo DE, and TE = deltaTE (DESeq2 `~assay + condition + assay:condition`
interaction; the interaction is the last coefficient, so it is version-robust) per cell
line for each timecourse contrast, plus the redox panel. Ribo CDS counts come from
`RiboPsiteCounts.py` (P-site in CDS). This generic aggregator groups by (cell_line,timepoint);
for a control-vs-timepoint TIMECOURSE (one condition per timepoint) prefer `RiboRnaDE_TE.py`,
which pairs each later timepoint against the T0 control explicitly.

Usage: DiffExpr.py --samplesheet SHEET.tsv --outdir OUT
  Reads OUT/quant/<run>/quant.sf (RNA, salmon) and OUT/ribo/<run>/counts.txt (Ribo, featureCounts).
  Groups samples by (assay, condition[, timepoint]) from the sheet; contrasts every
  non-reference condition vs the reference (control-like) within each cell line / timepoint.
Env: TX2GENE (default = KS2059 tx2gene.tsv).
"""
import argparse, os, sys, warnings
import pandas as pd, numpy as np
warnings.simplefilter("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--samplesheet", required=True)
ap.add_argument("--outdir", required=True)
ap.add_argument("--ref", default="control", help="reference condition label")
a = ap.parse_args()
OUT = a.outdir; RES = os.path.join(OUT, "results"); os.makedirs(RES, exist_ok=True)
TX2GENE = os.environ.get("TX2GENE", "RiboSeq/KS2059RNASeq/ref/tx2gene.tsv")

def read_sheet(p):
    rows = [l.rstrip("\n").split("\t") for l in open(p) if l.strip() and not l.lstrip().startswith("#")]
    df = pd.DataFrame(rows[1:], columns=rows[0])
    for c in ("timepoint", "batch"):
        if c in df: df[c] = df[c].replace(".", "")
    return df

def load_tx2gene():
    t = pd.read_csv(TX2GENE, sep="\t", header=None, dtype=str).rename(columns={0:"ENST",1:"ENSG",2:"SYMBOL"})
    t["ENST0"] = t.ENST.str.split(".").str[0]; t["ENSG0"] = t.ENSG.str.split(".").str[0]
    return dict(zip(t.ENST0, t.ENSG0)), dict(zip(t.ENSG0, t.SYMBOL))

def agg_rna(runs, enst2ensg):
    m = {}
    for r in runs:
        f = os.path.join(OUT, "quant", r, "quant.sf")
        if not os.path.exists(f): print("  missing quant.sf:", r); continue
        q = pd.read_csv(f, sep="\t", usecols=["Name","NumReads"])
        q["g"] = q.Name.str.split(".").str[0].map(enst2ensg)
        m[r] = q.dropna(subset=["g"]).groupby("g").NumReads.sum()
    return pd.DataFrame(m).fillna(0).round().astype(int) if m else pd.DataFrame()

def agg_ribo(runs):
    m = {}
    for r in runs:
        f = os.path.join(OUT, "ribo", r, "counts.txt")
        if not os.path.exists(f): continue
        c = pd.read_csv(f, sep="\t", comment="#")
        gid = c.columns[0]; val = c.columns[-1]
        m[r] = c.set_index(c[gid].str.split(".").str[0])[val]
    return pd.DataFrame(m).fillna(0).round().astype(int) if m else pd.DataFrame()

def run_de(counts, meta, sym, tag):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    design = "~batch + condition" if ("batch" in meta and meta["batch"].nunique() > 1 and meta.groupby("condition")["batch"].nunique().min() > 1) else "~condition"
    conds = [c for c in meta["condition"].unique() if c != a.ref]
    for test in conds:
        sub = meta[meta.condition.isin([a.ref, test])]
        cc = counts[[s for s in counts.columns if s in sub.index]]
        sub = sub.loc[cc.columns]
        dds = DeseqDataSet(counts=cc.T, metadata=sub[[c for c in ("batch","condition") if c in sub and (c!="batch" or "batch" in design)]], design=design, quiet=True)
        dds.deseq2()
        ds = DeseqStats(dds, contrast=["condition", test, a.ref], quiet=True); ds.summary()
        res = ds.results_df.copy(); res["SYMBOL"] = [sym.get(g, "") for g in res.index]
        res = res.sort_values("padj")
        out = os.path.join(RES, f"DE_{tag}_{test}_vs_{a.ref}.csv"); res.to_csv(out)
        sig = res[res.padj < 0.05]
        print(f"[{tag}] {test} vs {a.ref}: {len(sig)} DEG (up {int((sig.log2FoldChange>0).sum())}, dn {int((sig.log2FoldChange<0).sum())}) [{design}] -> {os.path.basename(out)}")
        yield tag, test, res

def main():
    sh = read_sheet(a.samplesheet)
    enst2ensg, sym = load_tx2gene()
    # group key: cell line if an 'accession'/'cell_line' col exists, else just condition/timepoint
    keycols = [c for c in ("cell_line","timepoint") if c in sh.columns]
    for assay, agg in (("rnaseq", lambda r: agg_rna(r, enst2ensg)), ("riboseq", agg_ribo)):
        sub = sh[sh.assay == assay]
        if sub.empty: continue
        for key, grp in (sub.groupby(keycols) if keycols else [("all", sub)]):
            counts = agg(list(grp.run))
            if counts.empty: continue
            tag = assay + ("_" + "_".join(np.atleast_1d(key).astype(str)) if keycols else "")
            counts2 = counts.copy(); counts2["SYMBOL"] = [sym.get(g, "") for g in counts2.index]
            counts2.to_csv(os.path.join(RES, f"counts_{tag}.tsv"), sep="\t")
            meta = grp.set_index("run")[[c for c in ("condition","timepoint","batch") if c in grp.columns]]
            meta = meta.loc[[s for s in counts.columns if s in meta.index]]
            if meta["condition"].nunique() < 2:
                print(f"[{tag}] only one condition -> counts written, no DE"); continue
            list(run_de(counts, meta, sym, tag))
    print("DiffExpr done. TE (RPF/RNA via deltaTE) runs once both rnaseq and riboseq CDS counts exist for a group.")

if __name__ == "__main__":
    main()
