#!/usr/bin/env python
"""Assemble results/FINDINGS.md from the DE / TE / redox tables and QC. Robust to missing files.
Usage: MakeFindings.py <outdir>
"""
import os, sys, json, glob
import pandas as pd, numpy as np

OUT=sys.argv[1]; RES=os.path.join(OUT,"results")
def rd(p, **k):
    try: return pd.read_csv(p, **k)
    except Exception: return None

NRF2=["NQO1","HMOX1","GCLC","GCLM","GSR","TXN","TXNRD1","SRXN1","SOD2","G6PD","FTL","FTH1"]
L=[]
def w(s=""): L.append(s)

w("# GSE141013 (glioblastoma irradiation) — Ribo-seq + RNA-seq reanalysis")
w()
w("U251 and U343; timepoints T0 (0 Gy control), T1 (1 h post 5 Gy), T24 (24 h). "
  "RNA-seq quantified with salmon (GENCODE v46); Ribo-seq footprints aligned to the GENCODE protein-coding "
  "transcriptome with bowtie2 (RAM-feasible route; WSL here sees ~15 GB so no STAR genome), P-sites and CDS "
  "counts via a 5'-end metagene offset model. DE with pydeseq2; TE = deltaTE (DESeq2 assay:condition interaction).")
w()

# ---- Ribo QC ----
qc=rd(os.path.join(RES,"ribo_qc.tsv"), sep="\t")
w("## Ribo-seq QC (P-site periodicity)")
if qc is not None:
    w()
    w("| run | aligned | in-CDS | frame0% | frame1% | frame2% |")
    w("|---|--:|--:|--:|--:|--:|")
    for _,r in qc.iterrows():
        w(f"| {r['run']} | {int(r['n_aligned']):,} | {int(r['n_in_cds']):,} | {r['frame0_pct']:.1f} | {r['frame1_pct']:.1f} | {r['frame2_pct']:.1f} |")
    w()
    w(f"Median frame0 = {qc['frame0_pct'].median():.1f}% (dominant frame => genuine 3-nt periodicity). "
      "Periodicity barplot: `results/qc_ribo_periodicity.png`; 5'-end metagenes: `results/qc_ribo_metagene_*.png`.")
else:
    w("_ribo_qc.tsv not found yet._")
w()

# ---- DE counts ----
w("## Differential expression (irradiated vs T0 control), padj<0.05")
w()
w("| cell line | contrast | RNA sig | Ribo sig | TE(deltaTE) sig |")
w("|---|---|--:|--:|--:|")
summ=None
try: summ=json.load(open(os.path.join(RES,"de_te_summary.json")))
except Exception: pass
for line in ["U251","U343"]:
    for later in ["T1","T24"]:
        s=(summ or {}).get(line,{}).get(later,{})
        w(f"| {line} | {later} vs T0 | {s.get('rna_sig','–')} | {s.get('ribo_sig','–')} | {s.get('te_sig','–')} |")
w()
w("Full tables: `results/DE_rna_<line>_<c>.csv`, `DE_ribo_<line>_<c>.csv`, `TE_<line>_<c>.csv`.")
w()

# ---- Redox panel ----
w("## Redox / antioxidant (NRF2) panel — acute (T1) vs 24 h")
rp=rd(os.path.join(RES,"redox_panel_table.tsv"), sep="\t")
if rp is not None:
    for line in ["U251","U343"]:
        sub=rp[rp.cell_line==line]
        if sub.empty: continue
        w()
        w(f"### {line}")
        w()
        w("| gene | RNA T1 lfc | RNA T1 padj | RNA T24 lfc | RNA T24 padj | TE T1 lfc | TE T24 lfc |")
        w("|---|--:|--:|--:|--:|--:|--:|")
        def f(x): return "" if (x is None or (isinstance(x,float) and np.isnan(x))) else (f"{x:.2f}" if abs(x)<100 else f"{x:.1e}")
        def p(x): return "" if (x is None or (isinstance(x,float) and np.isnan(x))) else (f"{x:.1e}" if x<0.01 else f"{x:.2f}")
        for _,r in sub.iterrows():
            w(f"| {r['gene']} | {f(r['rna_T1_lfc'])} | {p(r['rna_T1_padj'])} | {f(r['rna_T24_lfc'])} | {p(r['rna_T24_padj'])} | {f(r['te_T1_lfc'])} | {f(r['te_T24_lfc'])} |")
    w()
    # quick acute-vs-late summary at RNA level
    for line in ["U251","U343"]:
        sub=rp[rp.cell_line==line]
        if sub.empty: continue
        t1=sub["rna_T1_lfc"].dropna(); t24=sub["rna_T24_lfc"].dropna()
        t1sig=int(((sub["rna_T1_padj"]<0.05)&(sub["rna_T1_lfc"]>0)).sum())
        t24sig=int(((sub["rna_T24_padj"]<0.05)&(sub["rna_T24_lfc"]>0)).sum())
        w(f"- {line}: NRF2 panel median RNA log2FC T1 = {t1.median():.2f} ({t1sig}/12 sig up), "
          f"T24 = {t24.median():.2f} ({t24sig}/12 sig up).")
    w()
    w("Heatmap: `results/redox_panel_RNA_heatmap.png`. Interpretation of whether the antioxidant response is "
      "acute (T1) and missed by 24 h is in the numbers above (compare T1 vs T24 columns).")
else:
    w("_redox_panel_table.tsv not found yet._")
w()

# ---- RPF profiles ----
w("## RPF profiles (per-transcript footprint coverage along CDS)")
prof=sorted(glob.glob(os.path.join(RES,"rpf_profile_*.png")))
if prof:
    for p_ in prof: w(f"- `results/{os.path.basename(p_)}`")
else:
    w("_No profile plots found yet._")
w()
w("## Caveats")
w("- Ribo footprints aligned to the protein-coding transcriptome (RAM constraint: WSL ~15 GB, no STAR genome). "
  "Transcriptome alignment has high multimapping across isoforms; gene-level CDS counts use the primary alignment. "
  "This is appropriate for gene-level DE/TE and RPF profiles, not for isoform-resolved analysis.")
w("- U251 Ribo T0 has 2 replicates (others 3). deltaTE per contrast uses ~4–6 RNA + ~4–6 Ribo libraries.")
w("- rRNA depletion index is built from GENCODE biotypes (+GtRNAdb); residual rRNA that escapes simply fails to "
  "map to coding transcripts and is dropped, so it does not inflate CDS counts.")

open(os.path.join(RES,"FINDINGS.md"),"w",encoding="utf-8").write("\n".join(L)+"\n")
print("wrote", os.path.join(RES,"FINDINGS.md"))
