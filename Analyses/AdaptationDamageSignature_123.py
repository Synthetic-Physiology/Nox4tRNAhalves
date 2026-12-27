"""123 — Damage after irradiation, adaptation with Nox4? Expression signatures of both perturbations.

Question (user 2026-10-09): Nox4 does not damage but leads to adaptation, while irradiation-induced ROS cause damage that needs repair. Can the data show that?
Prediction: irradiation (U251, 24 h after 5 Gy) raises DNA-damage and repair programmes (DNA repair, p53 pathway, G2/M arrest) and the interferon/
  inflammatory response to DNA damage; proliferation programmes (E2F, G2/M) fall. Nox4 (HEK293, 3 days tetracycline) raises the antioxidant
  NRF2 programme without the damage programmes.
Gene sets fixed before testing (MSigDB 2024.1): hallmarks DNA_REPAIR, P53_PATHWAY, UV_RESPONSE_UP, APOPTOSIS, G2M_CHECKPOINT, E2F_TARGETS,
  INTERFERON_ALPHA_RESPONSE, INTERFERON_GAMMA_RESPONSE, TNFA_SIGNALING_VIA_NFKB, INFLAMMATORY_RESPONSE, REACTIVE_OXYGEN_SPECIES_PATHWAY,
  UNFOLDED_PROTEIN_RESPONSE, HYPOXIA, GLYCOLYSIS, OXIDATIVE_PHOSPHORYLATION, MTORC1_SIGNALING; NRF2 targets IBRAHIM_NRF2_UP (C2 CGP).
  All 50 hallmarks are tested and written to the csv; BH FDR over all tested sets per data set.
Data: U251 RNA T24 vs T0 (DESeq2, 058); HEK293 RNA Nox4 vs control (DESeq2 paired by date); HEK293 protein Nox4 vs control (limma).
Statistic: per set mean log2 fold change ± SE minus the mean of all genes; set against all other genes (Mann-Whitney).
Outputs: AdaptationDamageSignature_123.csv; figure _123a with notebook (plots from the csv).
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
RS = "Ribomodel/RiboSeq"
gmt = {}
for f in ("GeneSets/MsigdbHshall.gmt", "GeneSets/MsigdbHsc2cgp.gmt"):
    for line in open(f, encoding="utf-8"):
        p = line.rstrip("\n").split("\t"); gmt[p[0]] = set(p[2:])
SETS = {k: v for k, v in gmt.items() if k.startswith("HALLMARK_")}
SETS["IBRAHIM_NRF2_UP"] = gmt["IBRAHIM_NRF2_UP"]
ksr = pd.read_csv(f"{RS}/KS2059RNASeq/results/DE_TvsE_paired.csv").dropna(subset=["SYMBOL", "log2FoldChange"]); ksr["g"] = ksr.SYMBOL.str.upper()
pro = pd.read_csv(f"{RS}/KS2059RiboSeq/results/KS2064ProteinDE.csv").dropna(subset=["Genes"]); pro["g"] = pro.Genes.astype(str).str.split(";").str[0].str.upper()
rn = pd.read_csv("Gse141013ExpressionChange_058.csv", low_memory=False)
rn = rn[(rn.contrast == "U251_T24vsT0") & (rn.layer == "rna")].dropna(subset=["log2FC"]); rn["g"] = rn.gene.astype(str).str.upper()
DATA = {"irradiation, U251 RNA": rn.drop_duplicates("g").set_index("g").log2FC,
        "Nox4, HEK293 RNA": ksr[ksr.baseMean >= 10].drop_duplicates("g").set_index("g").log2FoldChange,
        "Nox4, HEK293 protein": pro.drop_duplicates("g").set_index("g").log2FC_limma.dropna()}
rows = []
for dn, x in DATA.items():
    for s, gs in SETS.items():
        a = x[x.index.isin(gs)]; o = x[~x.index.isin(gs)]
        if len(a) < 5: continue
        rows.append(dict(data=dn, set=s, n=len(a), shift=a.mean() - x.mean(), se=a.std(ddof=1) / np.sqrt(len(a)), p=mannwhitneyu(a, o).pvalue))
S = pd.DataFrame(rows)
S["fdr"] = S.groupby("data").p.transform(lambda p: multipletests(p, method="fdr_bh")[1])
S.to_csv("AdaptationDamageSignature_123.csv", index=False)
PANEL = ["HALLMARK_DNA_REPAIR", "HALLMARK_P53_PATHWAY", "HALLMARK_UV_RESPONSE_UP", "HALLMARK_APOPTOSIS", "HALLMARK_G2M_CHECKPOINT", "HALLMARK_E2F_TARGETS",
         "HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_INFLAMMATORY_RESPONSE",
         "HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY", "IBRAHIM_NRF2_UP", "HALLMARK_UNFOLDED_PROTEIN_RESPONSE", "HALLMARK_HYPOXIA", "HALLMARK_GLYCOLYSIS",
         "HALLMARK_OXIDATIVE_PHOSPHORYLATION", "HALLMARK_MTORC1_SIGNALING"]
pd.set_option("display.width", 250)
t = S[S.set.isin(PANEL)].pivot(index="set", columns="data", values=["shift", "fdr"]).round(3).reindex(PANEL); print(t.to_string())

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False})
S = pd.read_csv("AdaptationDamageSignature_123.csv"); cm = 1 / 2.54
PANEL = ["HALLMARK_DNA_REPAIR", "HALLMARK_P53_PATHWAY", "HALLMARK_UV_RESPONSE_UP", "HALLMARK_APOPTOSIS", "HALLMARK_G2M_CHECKPOINT", "HALLMARK_E2F_TARGETS",
         "HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_INFLAMMATORY_RESPONSE",
         "HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY", "IBRAHIM_NRF2_UP", "HALLMARK_UNFOLDED_PROTEIN_RESPONSE", "HALLMARK_HYPOXIA", "HALLMARK_GLYCOLYSIS",
         "HALLMARK_OXIDATIVE_PHOSPHORYLATION", "HALLMARK_MTORC1_SIGNALING"]
lab = {s: s.replace("HALLMARK_", "").replace("IBRAHIM_NRF2_UP", "NRF2 targets").replace("_", " ").lower().replace("dna", "DNA").replace("p53", "p53")
       .replace("uv", "UV").replace("g2m", "G2/M").replace("e2f", "E2F").replace("tnfa", "TNFα").replace("nfkb", "NF-κB").replace("mtorc1", "mTORC1").replace("nrf2", "NRF2")
       for s in PANEL}
DATA = [("irradiation, U251 RNA", "U251, irradiation: RNA", "#b2182b", "o", -0.25), ("Nox4, HEK293 RNA", "HEK293, Nox4: RNA", "#2166ac", "s", 0.0),
        ("Nox4, HEK293 protein", "HEK293, Nox4: protein", "#e08214", "^", 0.25)]
fig, ax = plt.subplots(figsize=(9.5 * cm, 9.5 * cm), layout="constrained"); ax.axvline(0, color="0.6", lw=0.5, ls="--")
for i, st in enumerate(PANEL):
    if i % 2 == 0: ax.axhspan(i - 0.5, i + 0.5, color="0.93", lw=0, zorder=0)
    for dn, nm, c, mk, off in DATA:
        r = S[(S.data == dn) & (S.set == st)]
        if not len(r): continue
        r = r.iloc[0]; filled = r.fdr < 0.05
        ax.errorbar(r["shift"], i + off, xerr=r.se, fmt=mk, ms=3.2, color=c, mfc=c if filled else "white", mec=c, mew=0.7, elinewidth=0.7, capsize=1.2)
ax.set_yticks(range(len(PANEL))); ax.set_yticklabels([lab[s] for s in PANEL]); ax.set_ylim(len(PANEL) - 0.5, -0.5)
ax.set_xlabel("mean log2 fold change of the set\nminus mean of all genes (± SE)")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker=mk, ls="", ms=3.5, color=c, label=nm) for dn, nm, c, mk, off in DATA]
h += [Line2D([], [], marker="o", ls="", ms=3.5, color="0.3", label="filled: FDR < 0.05"), Line2D([], [], marker="o", ls="", ms=3.5, color="0.3", mfc="white", label="open: FDR ≥ 0.05")]
ax.tick_params(axis="y", length=0)
fig.legend(handles=h, loc="outside upper center", ncol=2, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=0.8)
fig.canvas.draw()
txt = [x for x in fig.findobj(matplotlib.text.Text) if x.get_visible() and x.get_text().strip()]
small = [(x.get_text(), x.get_fontsize()) for x in txt if x.get_fontsize() < 7]
assert not small, small
print("minimum font size: %.1f pt" % min(x.get_fontsize() for x in txt))
fig.savefig("AdaptationDamageSignature_123a.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(PA, "a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# AdaptationDamageSignature_123a\n", "Damage, repair, stress and metabolic programmes after irradiation (U251 RNA, 24 h after 5 Gy) and with Nox4 (HEK293 RNA and protein). Dots: mean log2 fold change of the set minus the mean of all genes ± SE; filled: FDR < 0.05 (set against all other genes, Mann-Whitney, BH over all 50 hallmarks + NRF2 set). Plots from `AdaptationDamageSignature_123.csv` (made by `AdaptationDamageSignature_123.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("AdaptationDamageSignature_123a.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
