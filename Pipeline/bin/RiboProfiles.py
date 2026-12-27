#!/usr/bin/env python
"""Per-transcript ribosome-footprint (P-site) coverage profiles along the CDS, for a gene list.
For each gene, pick the principal transcript (most in-CDS P-sites summed across the given BAMs),
build per-nucleotide P-site coverage, and plot condition-averaged profiles (T0 vs T1 vs T24).
Run with the ribo env python (pysam).
Usage: RiboProfiles.py <outdir> <ribo_sample_map.tsv> <gene1,gene2,...>
"""
import os, sys, re, collections
import numpy as np, pandas as pd, pysam
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT=sys.argv[1]; SHEET=sys.argv[2]; GENES=[g.strip() for g in sys.argv[3].split(",") if g.strip()]
RES=os.path.join(OUT,"results"); os.makedirs(RES,exist_ok=True)
LMIN,LMAX=26,34
qc=pd.read_csv(os.path.join(RES,"ribo_qc.tsv"),sep="\t")
import json as _j
OFFS={r["run"]:_j.loads(r["offsets"]) for _,r in qc.iterrows()}
sm=pd.read_csv(SHEET,sep="\t",dtype=str)

# gene -> set of (refname, ensg, sym, cds_start, cds_end)
def build_ref_lookup(bam):
    d={}
    for i,name in enumerate(bam.references):
        f=name.split("|"); m=re.search(r"CDS:(\d+)-(\d+)",name)
        if not m: continue
        d[i]=(name,f[1].split(".")[0],f[5],int(m.group(1)),int(m.group(2)))
    return d

runs=[r for r in sm["run_accession"] if os.path.exists(os.path.join(OUT,"ribo",r,"Aligned.bam"))]
if not runs: print("no BAMs"); sys.exit(0)

# choose principal transcript per gene = the transcript ref with most in-CDS psites over all runs
tx_psites=collections.defaultdict(lambda: collections.defaultdict(collections.Counter))  # gene->refname->{pos:count} aggregated across runs (for selection only)
tx_meta={}
for run in runs:
    bam=pysam.AlignmentFile(os.path.join(OUT,"ribo",run,"Aligned.bam"),"rb")
    ref=build_ref_lookup(bam); off=OFFS[run]
    want={i for i,v in ref.items() if v[2] in GENES}
    for r in bam.fetch(until_eof=True):
        if r.is_unmapped or r.is_secondary or r.is_supplementary: continue
        if r.reference_id not in want: continue
        L=r.query_length
        if L<LMIN or L>LMAX: continue
        name,ensg,sym,cs,ce=ref[r.reference_id]
        ps=r.reference_start+1+off.get(str(L),off.get(L,12))
        if cs<=ps<=ce:
            tx_psites[sym][name][ps-cs]+=1; tx_meta[name]=(sym,cs,ce)
    bam.close()

principal={}
for sym in GENES:
    if sym not in tx_psites: print("no footprints for",sym); continue
    best=max(tx_psites[sym], key=lambda n: sum(tx_psites[sym][n].values()))
    principal[sym]=best
    print(f"{sym}: principal {best.split('|')[0]}  total in-CDS P-sites={sum(tx_psites[sym][best].values())}")

# per-run, per-principal-transcript coverage, then average within timepoint (CDS-length-normalised reads-per-run)
cond_of=dict(zip(sm.run_accession, sm.timepoint)); line_of=dict(zip(sm.run_accession,sm.cell_line))
for sym,name in principal.items():
    _,cs,ce=tx_meta[name]; Lcds=ce-cs+1
    for line in sorted(set(line_of[r] for r in runs)):
        percond={}
        for tp in ["T0","T1","T24"]:
            rr=[r for r in runs if line_of[r]==line and cond_of[r]==tp]
            if not rr: continue
            acc=np.zeros(Lcds)
            for run in rr:
                bam=pysam.AlignmentFile(os.path.join(OUT,"ribo",run,"Aligned.bam"),"rb")
                off=OFFS[run]; cov=np.zeros(Lcds)
                for r in bam.fetch(name):     # reads on this transcript only (BAM is indexed)
                    if r.is_unmapped or r.is_secondary or r.is_supplementary: continue
                    L=r.query_length
                    if L<LMIN or L>LMAX: continue
                    ps=r.reference_start+1+off.get(str(L),off.get(L,12))
                    if cs<=ps<=ce: cov[ps-cs]+=1
                bam.close(); acc+=cov
            percond[tp]=acc/max(1,len(rr))
        if not percond: continue
        fig,ax=plt.subplots(figsize=(10,3.2))
        colors={"T0":"#4C72B0","T1":"#DD8452","T24":"#C44E52"}
        for tp,cov in percond.items():
            ax.plot(np.arange(Lcds), cov, color=colors[tp], lw=0.7, label=f"{tp} (n={sum(1 for r in runs if line_of[r]==line and cond_of[r]==tp)})")
        ax.set_title(f"{sym} RPF P-site coverage along CDS — {line} ({name.split('|')[0]}, CDS {Lcds} nt)")
        ax.set_xlabel("CDS position (nt from start codon)"); ax.set_ylabel("mean P-sites/replicate")
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(RES,f"rpf_profile_{sym}_{line}.png"),dpi=130); plt.close(fig)
        print(f"wrote rpf_profile_{sym}_{line}.png")
print("RiboProfiles done.")
