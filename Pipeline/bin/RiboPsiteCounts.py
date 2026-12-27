#!/usr/bin/env python
"""Ribo-seq P-site offset + 3-nt periodicity QC + CDS gene counts from transcriptome BAMs.
Alignment target = GENCODE pc_transcripts; each BAM reference name carries CDS:start-end, ENST, ENSG,
symbol (pipe-delimited GENCODE header), so no GTF is needed.

For each run:
  pass1: estimate a P-site offset per read length from a metagene of 5' ends around annotated start codons.
  pass2: assign P-sites, tally 3-nt frame (periodicity QC), and count P-sites falling in the CDS per gene.
Outputs (under <outdir>):
  ribo/<run>/counts.tsv                      gene<TAB>count (ENSG, no version)
  results/counts_ribo_<cellline>.tsv         gene x run matrix (+SYMBOL)
  results/ribo_qc.tsv                        per-run: aligned, in-CDS, offsets, frame0/1/2 %
  results/qc_ribo_periodicity.png            per-run frame fractions
  results/qc_ribo_metagene_<run>.png         5'-end metagene around start (offset sanity)
Env: run with the ribo env python (pysam).  Usage: RiboPsiteCounts.py <outdir> <ribo_sample_map.tsv>
"""
import os, sys, re, json, collections
import numpy as np, pandas as pd
import pysam
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = sys.argv[1]; SHEET = sys.argv[2]
RES = os.path.join(OUT, "results"); os.makedirs(RES, exist_ok=True)
LEN_MIN, LEN_MAX = 26, 34            # footprint lengths used for counting
OFF_WIN = range(-20, -8)            # search window for 5'->P offset (dominant ~ -12)

sm = pd.read_csv(SHEET, sep="\t", dtype=str)

def parse_refs(bam):
    """map ref index -> (ensg, symbol, cds_start, cds_end) parsed from GENCODE pc header names."""
    info = {}
    for i, name in enumerate(bam.references):
        f = name.split("|")
        m = re.search(r"CDS:(\d+)-(\d+)", name)
        if not m: continue
        info[i] = (f[1].split(".")[0], f[5], int(m.group(1)), int(m.group(2)))
    return info

def process(run):
    bampath = os.path.join(OUT, "ribo", run, "Aligned.bam")
    if not os.path.exists(bampath): return None
    bam = pysam.AlignmentFile(bampath, "rb")
    refinfo = parse_refs(bam)
    # pass1: offset histogram per length near start codons
    hist = collections.defaultdict(lambda: collections.Counter())   # L -> {d: n}
    for r in bam.fetch(until_eof=True):
        if r.is_unmapped or r.is_secondary or r.is_supplementary: continue
        ri = r.reference_id
        if ri not in refinfo: continue
        L = r.query_length
        if L < LEN_MIN or L > LEN_MAX: continue
        cds_start = refinfo[ri][2]
        d = (r.reference_start + 1) - cds_start     # 5'end(1-based) - cds_start
        if -30 <= d <= 30: hist[L][d] += 1
    offsets = {}
    for L in range(LEN_MIN, LEN_MAX + 1):
        h = hist.get(L, {})
        best = max(OFF_WIN, key=lambda d: h.get(d, 0)) if h else -12
        offsets[L] = -best if h and h.get(best, 0) > 0 else 12
    # pass2: frame tally + CDS counts
    bam.reset()
    frames = collections.Counter(); frames_byL = collections.defaultdict(collections.Counter)
    gene_counts = collections.Counter()
    n_aln = 0; n_cds = 0
    meta = collections.Counter()   # 5'-end position relative to start, for QC plot (best length)
    for r in bam.fetch(until_eof=True):
        if r.is_unmapped or r.is_secondary or r.is_supplementary: continue
        n_aln += 1
        ri = r.reference_id
        if ri not in refinfo: continue
        L = r.query_length
        if L < LEN_MIN or L > LEN_MAX: continue
        ensg, sym, cds_start, cds_end = refinfo[ri]
        five = r.reference_start + 1
        d0 = five - cds_start
        if -30 <= d0 <= 30: meta[d0] += 1
        psite = five + offsets[L]
        if cds_start <= psite <= cds_end:
            fr = (psite - cds_start) % 3
            frames[fr] += 1; frames_byL[L][fr] += 1
            gene_counts[ensg] += 1; n_cds += 1
    bam.close()
    # write per-run counts
    d = os.path.join(OUT, "ribo", run); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "counts.tsv"), "w") as fh:
        fh.write("gene\tcount\n")
        for g, c in sorted(gene_counts.items()): fh.write(f"{g}\t{c}\n")
    tot = sum(frames.values()) or 1
    qc = {"run": run, "n_aligned": n_aln, "n_in_cds": n_cds,
          "frame0_pct": 100*frames[0]/tot, "frame1_pct": 100*frames[1]/tot, "frame2_pct": 100*frames[2]/tot,
          "offsets": json.dumps(offsets)}
    return qc, gene_counts, meta, frames_byL

def main():
    runs = list(sm["run_accession"])
    qcs = []; percounts = {}; metas = {}
    for run in runs:
        out = process(run)
        if out is None: print("  no BAM yet:", run); continue
        qc, gc, meta, _ = out; qcs.append(qc); percounts[run] = gc; metas[run] = meta
        print(f"[{run}] aln={qc['n_aligned']} inCDS={qc['n_in_cds']} frame0={qc['frame0_pct']:.1f}%", flush=True)
    if not qcs: print("No BAMs processed."); return
    qcdf = pd.DataFrame(qcs); qcdf.to_csv(os.path.join(RES, "ribo_qc.tsv"), sep="\t", index=False)

    # symbol map from any BAM's refs (reuse cds_annotation if present)
    g2sym = {}
    ann = os.path.join(OUT, "ribo", "ref", "cds_annotation.tsv")
    if os.path.exists(ann):
        a = pd.read_csv(ann, sep="\t", dtype=str); g2sym = dict(zip(a["ensg"], a["symbol"]))

    # per-cell-line count matrices
    for line in sorted(sm["cell_line"].unique()):
        lruns = [r for r in sm[sm.cell_line==line]["run_accession"] if r in percounts]
        if not lruns: continue
        mat = pd.DataFrame({r: pd.Series(percounts[r]) for r in lruns}).fillna(0).round().astype(int)
        mat["SYMBOL"] = [g2sym.get(g, "") for g in mat.index]; mat.index.name = "ENSG"
        mat.to_csv(os.path.join(RES, f"counts_ribo_{line}.tsv"), sep="\t")
        print(f"[{line}] counts_ribo_{line}.tsv: {mat.shape[0]} genes x {len(lruns)} runs")

    # periodicity barplot
    fig, ax = plt.subplots(figsize=(max(6, 0.5*len(qcdf)), 4))
    x = np.arange(len(qcdf)); w = 0.27
    for k, off, c in [("frame0_pct", -w, "#2a9d8f"), ("frame1_pct", 0, "#e9c46a"), ("frame2_pct", w, "#e76f51")]:
        ax.bar(x+off, qcdf[k], w, label=k.replace("_pct",""), color=c)
    ax.set_xticks(x); ax.set_xticklabels(qcdf["run"].str[-4:], rotation=90, fontsize=7)
    ax.set_ylabel("% of in-CDS P-sites"); ax.set_title("Ribo-seq 3-nt periodicity (frame of P-site)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(RES, "qc_ribo_periodicity.png"), dpi=130); plt.close(fig)

    # one metagene plot (first run) as offset sanity check
    for run, meta in list(metas.items())[:4]:
        xs = sorted(meta); ys = [meta[d] for d in xs]
        fig, ax = plt.subplots(figsize=(6,3))
        ax.bar(xs, ys, color="#264653"); ax.axvline(0, color="r", lw=0.8)
        ax.set_xlabel("5' end position relative to CDS start (nt)"); ax.set_ylabel("reads")
        ax.set_title(f"{run}: 5'-end metagene at start"); fig.tight_layout()
        fig.savefig(os.path.join(RES, f"qc_ribo_metagene_{run}.png"), dpi=120); plt.close(fig)
    print("RiboPsiteCounts done.")

if __name__ == "__main__":
    main()
