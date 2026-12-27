"""184 (figures) — RNA and protein of HeLa cells after 60 µM H2O2: (a) programme and tRNA-set scores, change against 0 h of the same replicate at
1, 4 and 8 h, RNA (3 replicates) and protein (replicates 1 and 3), mean ± standard error (SE), points per replicate; rows in the order of
the irradiation figure (163). (b) tRNA-handling and stress genes per replicate over time (RNA): RNH1 (angiogenin inhibitor), ANG, YRDC
(t6A), DDIT3 (CHOP), log2 relative to 0 h of the same replicate, one line per replicate (libraries of a replicate collected the same day).
Reads HelaH2o2Expression_184.csv; writes the small panel table HelaH2o2ExpressionPanels_184.csv; one notebook per figure, each ≤ 10 cm wide.
"""
import json, os
import numpy as np, pandas as pd
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
d = pd.read_csv("HelaH2o2Expression_184.csv", low_memory=False)
ORDER = ["HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_P53_PATHWAY", "HALLMARK_E2F_TARGETS", "HALLMARK_HYPOXIA",
         "HALLMARK_G2M_CHECKPOINT", "HALLMARK_APOPTOSIS", "HALLMARK_INFLAMMATORY_RESPONSE", "HALLMARK_GLYCOLYSIS", "IBRAHIM_NRF2_UP",
         "HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY", "HALLMARK_UNFOLDED_PROTEIN_RESPONSE", "HALLMARK_MTORC1_SIGNALING", "HALLMARK_DNA_REPAIR",
         "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_UV_RESPONSE_UP", "HALLMARK_OXIDATIVE_PHOSPHORYLATION",
         "aminoacyl-tRNA synthetases (cytosolic)", "tRNA modification", "t6A and m3C32 enzymes"]   # order of the irradiation figure (163), then tRNA sets
rows = []
S = d[d.kind == "score"]
for (data, item), w in S.groupby(["data", "set"]):
    v = w.set_index(["replicate", "hour"]).value
    for t in (1, 4, 8):
        for r in (1, 2, 3):
            if (r, t) in v.index and (r, 0) in v.index:
                rows.append(dict(kind="set_change", data=data, item=item, hour=t, replicate=r, change=v[(r, t)] - v[(r, 0)]))
Gv = d[(d.kind == "gene_value") & (d.data == "HeLa RNA") & d.gene.isin(["RNH1", "ANG", "YRDC", "DDIT3"])]
for (g, r), w in Gv.groupby(["gene", "replicate"]):
    v = w.set_index("hour").value
    for t in (0, 1, 4, 8):
        rows.append(dict(kind="gene_course", item=g, replicate=r, hour=t, change=v[t] - v[0]))
P = pd.DataFrame(rows); P["order"] = P.item.map({k: i for i, k in enumerate(ORDER)}); P.to_csv("HelaH2o2ExpressionPanels_184.csv", index=False)

STYLE = '''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos (Office cloud font) if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
d = pd.read_csv("HelaH2o2ExpressionPanels_184.csv"); cm = 1 / 2.54
'''
FIT = '''for _ in range(10):
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
    if bb.width * 2.54 <= 10.0: break
    fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - 9.8) / 2.54, fig.get_size_inches()[1])
fig.canvas.draw()
assert not [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
'''
PA = STYLE + r'''W = d[d.kind == "set_change"].dropna(subset=["order"]); items = W.drop_duplicates("item").sort_values("order").item.tolist()
lab = lambda s: s.replace("HALLMARK_", "").replace("IBRAHIM_NRF2_UP", "NRF2 targets").replace("_", " ").lower()
fig, axs = plt.subplots(1, 2, figsize=(10 * cm, 9.5 * cm), layout="constrained", sharey=True)
for ax, data in zip(axs, ("HeLa RNA", "HeLa protein")):
    for t, off, col in ((1, -0.25, "#a1d99b"), (4, 0.0, "#41ab5d"), (8, 0.25, "#006d2c")):
        for k, it in enumerate(items):
            v = W[(W.data == data) & (W.item == it) & (W.hour == t)].change.values
            if not len(v): continue
            ax.plot(v, np.full(len(v), k + off), ".", ms=2, color=col, alpha=0.6)
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
            ax.errorbar(v.mean(), k + off, xerr=se, fmt="o", ms=2.8, color=col, lw=0.6, capsize=1, label=f"{t} h" if k == 0 else None)
    ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.axhline(16.5, color="0.85", lw=0.5)
    ax.set_title(data + (" (3 replicates)" if "RNA" in data else " (replicates 1, 3)"), loc="left", fontsize=7)
axs[0].set_yticks(range(len(items))); axs[0].set_yticklabels([lab(i) for i in items]); axs[0].invert_yaxis()
axs[0].legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncol=3, fontsize=7, handletextpad=0.2, columnspacing=0.8)
fig.supxlabel("score change against 0 h of the same replicate (mean ± SE; dots replicates)", fontsize=7)
''' + FIT + '''fig.savefig("HelaH2o2Expression_184a.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
PB = STYLE + r'''W = d[d.kind == "gene_course"]; genes = [("RNH1", "RNH1 (angiogenin inhibitor)"), ("ANG", "ANG (angiogenin)"), ("YRDC", "YRDC (t6A)"), ("DDIT3", "DDIT3 (CHOP)")]
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 4.2 * cm), layout="constrained", sharey=True)
for ax, (g, title) in zip(axs, genes):
    for r, col in zip((1, 2, 3), ("0.25", "0.5", "0.7")):
        x = W[(W.item == g) & (W.replicate == r)].sort_values("hour")
        ax.plot(x.hour, x.change, "-o", color=col, ms=2.5, lw=0.7)   # one replicate = samples collected the same day
    ax.axhline(0, color="0.6", lw=0.5, ls="--"); ax.set_xticks([0, 1, 4, 8]); ax.set_title(title, loc="left", fontsize=7)
axs[0].set_ylabel("RNA, log2 relative to" + chr(10) + "0 h of the same replicate")
fig.supxlabel("hours after 60 µM H2O2; one line per replicate", fontsize=7)
''' + FIT + '''fig.savefig("HelaH2o2Expression_184b.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
for letter, code, text in (("a", PA, "Programme and tRNA-set scores after H2O2, RNA and protein."), ("b", PB, "RNH1, ANG, YRDC and DDIT3 RNA after H2O2, per replicate.")):
    exec(compile(code, "184" + letter, "exec"), {})
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
              cells=[dict(cell_type="markdown", id="m", metadata={}, source=[f"# HelaH2o2Expression_184{letter}" + chr(10), text + " Plots from `HelaH2o2ExpressionPanels_184.csv`."]),
                     dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + chr(10) for l in code.strip(chr(10)).split(chr(10))])])
    json.dump(nb, open(f"HelaH2o2Expression_184{letter}.ipynb", "w", encoding="utf-8", newline=chr(10)), indent=1)
print("figures and notebooks written")
