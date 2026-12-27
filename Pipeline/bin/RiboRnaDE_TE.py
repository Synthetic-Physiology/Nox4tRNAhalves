#!/usr/bin/env python
"""Per cell line, per contrast (T1 vs T0 and T24 vs T0):
   - RNA DE  (irradiated vs control)  from salmon gene counts
   - Ribo DE (irradiated vs control)  from Ribo CDS gene counts
   - TE (deltaTE): DESeq2 interaction assay:condition on the combined RNA+Ribo matrix.
     deltaTE(log2FC) > 0  => footprints rise more (or fall less) than mRNA = translationally up.
   - Redox/antioxidant NRF2 panel at RNA level and TE level, T1 vs T24.
Run with the ks2059 env python (pydeseq2 0.5.x).  Usage: RiboRnaDE_TE.py <outdir>
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.simplefilter("ignore")
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

OUT = sys.argv[1]
BASE = OUT; KS = "RiboSeq/KS2059RNASeq"
QUANT = os.path.join(BASE, "quant"); RES = os.path.join(BASE, "results"); os.makedirs(RES, exist_ok=True)
NRF2 = ["NQO1","HMOX1","GCLC","GCLM","GSR","TXN","TXNRD1","SRXN1","SOD2","G6PD","FTL","FTH1"]

# tx2gene + symbol
t2 = pd.read_csv(os.path.join(KS,"ref","tx2gene.tsv"), sep="\t", names=["ENST","ENSG","SYMBOL"], dtype=str)
t2["ENST"] = t2["ENST"].str.replace(r"\.\d+$","",regex=True)
t2g = dict(zip(t2["ENST"], t2["ENSG"].str.replace(r"\.\d+$","",regex=True)))
g2sym = {}
for g,s in zip(t2["ENSG"].str.replace(r"\.\d+$","",regex=True), t2["SYMBOL"]): g2sym.setdefault(g,s)

rna_sm  = pd.read_csv(os.path.join(RES,"sample_map.tsv"), sep="\t", dtype=str)
ribo_sm = pd.read_csv(os.path.join(RES,"ribo_sample_map.tsv"), sep="\t", dtype=str)

def rna_counts(runs):
    cols={}
    for s in runs:
        sf=os.path.join(QUANT,s,"quant.sf")
        if not os.path.isfile(sf): print("  missing quant.sf",s); continue
        df=pd.read_csv(sf,sep="\t",usecols=["Name","NumReads"])
        df["ENSG"]=df["Name"].str.replace(r"\.\d+$","",regex=True).map(t2g)
        df=df.dropna(subset=["ENSG"]); cols[s]=df.groupby("ENSG")["NumReads"].sum()
    return pd.DataFrame(cols).fillna(0).round().astype(int)

def ribo_counts(line):
    f=os.path.join(RES,f"counts_ribo_{line}.tsv")
    if not os.path.isfile(f): return pd.DataFrame()
    d=pd.read_csv(f,sep="\t",dtype={"ENSG":str}).set_index("ENSG")
    if "SYMBOL" in d: d=d.drop(columns=["SYMBOL"])
    return d.fillna(0).round().astype(int)

def de(counts, cond_map, tag, ref="control", test="irradiated"):
    runs=list(counts.columns); meta=pd.DataFrame({"condition":[cond_map[s] for s in runs]},index=runs)
    keep=counts.sum(axis=1)>=10; c=counts.loc[keep].T
    dds=DeseqDataSet(counts=c, metadata=meta, design="~condition", quiet=True, refit_cooks=True)
    dds.deseq2(); st=DeseqStats(dds, contrast=["condition",test,ref], quiet=True); st.summary()
    r=st.results_df.copy(); r["SYMBOL"]=[g2sym.get(g,"") for g in r.index]; r.index.name="ENSG"
    r=r.sort_values("padj"); r.to_csv(os.path.join(RES,f"DE_{tag}.csv"))
    sig=r[r.padj<0.05]
    print(f"[DE {tag}] padj<0.05 = {len(sig)} (up {int((sig.log2FoldChange>0).sum())}, dn {int((sig.log2FoldChange<0).sum())})", flush=True)
    return r

def te(rna_c, ribo_c, rna_cond, ribo_cond, tag):
    genes=rna_c.index.intersection(ribo_c.index)
    rna_c=rna_c.loc[genes]; ribo_c=ribo_c.loc[genes]
    # relabel so alphabetical reference = rna, control; interaction is last coefficient
    lab={"control":"1control","irradiated":"2irr"}
    cols=[]; meta_rows=[]
    for s in rna_c.columns:  cols.append(("rna_"+s, rna_c[s]));  meta_rows.append(("rna_"+s,"1rna",lab[rna_cond[s]]))
    for s in ribo_c.columns: cols.append(("ribo_"+s,ribo_c[s])); meta_rows.append(("ribo_"+s,"2ribo",lab[ribo_cond[s]]))
    mat=pd.DataFrame({n:v for n,v in cols}).fillna(0).round().astype(int)
    meta=pd.DataFrame(meta_rows,columns=["sample","assay","condition"]).set_index("sample")
    keep=mat.sum(axis=1)>=10; m=mat.loc[keep].T
    meta=meta.loc[m.index]
    dds=DeseqDataSet(counts=m, metadata=meta, design="~assay + condition + assay:condition", quiet=True, refit_cooks=True)
    dds.deseq2()
    # deltaTE = interaction: (ribo_irr - ribo_ctrl) - (rna_irr - rna_ctrl). Build the contrast VECTOR
    # via dds.cond arithmetic and pass it as an ndarray (pydeseq2 0.5.x supports ndarray contrasts).
    vec=np.asarray(
        dds.cond(assay="2ribo", condition="2irr") - dds.cond(assay="2ribo", condition="1control")
        - dds.cond(assay="1rna", condition="2irr") + dds.cond(assay="1rna", condition="1control"),
        dtype=float)
    st=DeseqStats(dds, contrast=vec, quiet=True); st.summary()
    r=st.results_df.copy(); r["SYMBOL"]=[g2sym.get(g,"") for g in r.index]; r.index.name="ENSG"
    r=r.sort_values("padj"); r.to_csv(os.path.join(RES,f"TE_{tag}.csv"))
    sig=r[r.padj<0.05]
    print(f"[TE {tag}] deltaTE padj<0.05 = {len(sig)} (up {int((sig.log2FoldChange>0).sum())}, dn {int((sig.log2FoldChange<0).sum())})", flush=True)
    return r

def panel(res, genes):
    out={}
    for sym in genes:
        sub=res[res["SYMBOL"]==sym]
        if len(sub)==0: out[sym]=(None,None); continue
        rr=sub.iloc[0]; out[sym]=(float(rr["log2FoldChange"]), None if pd.isna(rr["padj"]) else float(rr["padj"]))
    return out

summary={}
redox={}
for line in ["U251","U343"]:
    rsub=rna_sm[rna_sm.cell_line==line]; tp_r=dict(zip(rsub.run_accession,rsub.timepoint))
    bsub=ribo_sm[ribo_sm.cell_line==line]; tp_b=dict(zip(bsub.run_accession,bsub.timepoint))
    ribo_all=ribo_counts(line)
    summary[line]={}
    for later in ["T1","T24"]:
        # RNA DE
        rruns=[r for r in rsub.run_accession if tp_r[r] in ("T0",later) and os.path.isfile(os.path.join(QUANT,r,"quant.sf"))]
        rc=rna_counts(rruns); rcond={s:("control" if tp_r[s]=="T0" else "irradiated") for s in rruns}
        rna_res=de(rc, rcond, f"rna_{line}_{later}vsT0") if len(set(rcond.values()))==2 else None
        # Ribo DE
        te_res=None; ribo_res=None
        if not ribo_all.empty:
            bruns=[r for r in bsub.run_accession if tp_b[r] in ("T0",later) and r in ribo_all.columns]
            bc=ribo_all[bruns]; bcond={s:("control" if tp_b[s]=="T0" else "irradiated") for s in bruns}
            if len(set(bcond.values()))==2 and len(bruns)>=4:
                ribo_res=de(bc, bcond, f"ribo_{line}_{later}vsT0")
                if rna_res is not None:
                    te_res=te(rc, bc, rcond, bcond, f"{line}_{later}vsT0")
        summary[line][later]={
            "rna_sig": None if rna_res is None else int((rna_res.padj<0.05).sum()),
            "ribo_sig": None if ribo_res is None else int((ribo_res.padj<0.05).sum()),
            "te_sig": None if te_res is None else int((te_res.padj<0.05).sum()),
        }
        redox[f"{line}_{later}"]={
            "rna": panel(rna_res,NRF2) if rna_res is not None else {},
            "te":  panel(te_res,NRF2)  if te_res  is not None else {},
        }

json.dump(summary, open(os.path.join(RES,"de_te_summary.json"),"w"), indent=2)
json.dump(redox,   open(os.path.join(RES,"redox_panel.json"),"w"), indent=2)

# redox panel table (RNA + TE log2FC, T1 & T24, both lines)
rows=[]
for line in ["U251","U343"]:
    for sym in NRF2:
        row={"cell_line":line,"gene":sym}
        for later in ["T1","T24"]:
            for lvl in ["rna","te"]:
                d=redox[f"{line}_{later}"][lvl].get(sym,(None,None))
                row[f"{lvl}_{later}_lfc"]=d[0]; row[f"{lvl}_{later}_padj"]=d[1]
        rows.append(row)
pd.DataFrame(rows).to_csv(os.path.join(RES,"redox_panel_table.tsv"),sep="\t",index=False)

# redox heatmap (RNA lfc) T1 vs T24 per line
fig,axes=plt.subplots(1,2,figsize=(8,5),sharey=True)
for ax,line in zip(axes,["U251","U343"]):
    M=np.array([[ (redox[f"{line}_T1"]["rna"].get(s,(np.nan,))[0] if redox[f"{line}_T1"]["rna"].get(s) else np.nan),
                  (redox[f"{line}_T24"]["rna"].get(s,(np.nan,))[0] if redox[f"{line}_T24"]["rna"].get(s) else np.nan)]
                for s in NRF2], dtype=float)
    im=ax.imshow(M, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks([0,1]); ax.set_xticklabels(["T1","T24"]); ax.set_yticks(range(len(NRF2))); ax.set_yticklabels(NRF2,fontsize=8)
    ax.set_title(f"{line} RNA log2FC (irr vs ctrl)")
    for i in range(len(NRF2)):
        for j in range(2):
            if not np.isnan(M[i,j]): ax.text(j,i,f"{M[i,j]:.1f}",ha="center",va="center",fontsize=7)
fig.colorbar(im,ax=axes,shrink=0.6,label="log2FC")
fig.savefig(os.path.join(RES,"redox_panel_RNA_heatmap.png"),dpi=130,bbox_inches="tight"); plt.close(fig)
print("RiboRnaDE_TE done. summary:", json.dumps(summary))
