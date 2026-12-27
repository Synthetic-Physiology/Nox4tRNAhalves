"""183 (figure) — Decoding features in the count measure of 162 (−log2 of the footprint density at one codon, λ ∝ 1 / density) for the three
treatments side by side: U251 24 h after 5 Gy and HEK293 with Nox4 overexpression (per library minus the control mean, from
TablesAndScripts/LibraryFeatureTest_162.csv) and HeLa after 60 µM H2O2 (each replicate minus its own 0-h library, from HelaH2o2Decoding_183.csv).
All 21 features of 162, in 162's order. Writes HelaH2o2DecodingPanels_183.csv and figure _183a with its notebook (≤ 10 cm wide).
"""
import json, os
import numpy as np, pandas as pd
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
ref = pd.read_csv("TablesAndScripts/LibraryFeatureTest_162.csv", low_memory=False)
L = ref[(ref.kind == "library") & (ref.measure == "counts")]
rows = []
for cell, ctrl in (("U251", "before"), ("HEK293", "control")):
    w = L[L.cell == cell]
    for feat, x in w.groupby("feature", sort=False):
        mu = x[x.group == ctrl].value.mean()
        for r in x.itertuples():
            rows.append(dict(data=cell, feature=feat, group="control" if r.group == ctrl else "perturbed", library=r.library, hour=None, value=r.value - mu))
H = pd.read_csv("HelaH2o2Decoding_183.csv"); H = H[(H.kind == "library") & (H.measure == "counts")]
for feat, x in H.groupby("feature", sort=False):
    v = x.set_index(["replicate", "hour"]).value
    mu0 = np.mean([v[(r, 0)] for r in (1, 2, 3)])    # HeLa like HEK293 and U251 (user 2026-12-15): the three 0-h
    for r in (1, 2, 3):                              # libraries are the control group, every library minus their mean
        rows.append(dict(data="HeLa", feature=feat, group="control", library=f"replicate {r}", hour=0, value=v[(r, 0)] - mu0))
        for h in (1, 4, 8):
            rows.append(dict(data="HeLa", feature=feat, group="perturbed", library=f"replicate {r}", hour=h, value=v[(r, h)] - mu0))
P = pd.DataFrame(rows); P["order"] = P.feature.map({f: i for i, f in enumerate(H.feature.drop_duplicates())})
P.to_csv("HelaH2o2DecodingPanels_183.csv", index=False)

CODE = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos (Office cloud font) if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
d = pd.read_csv("HelaH2o2DecodingPanels_183.csv"); cm = 1 / 2.54
feats = d.drop_duplicates("feature").sort_values("order").feature.tolist()
lab = {"DE": "Asp+Glu", "KR": "Lys+Arg"}
def name(f):
    for k, v in lab.items():
        if f.startswith(k + " "): return v + " " + f[3:]
    return f.replace("guanine: most − fewest G synonym", "guanine: most − fewest G").replace("after i+2 to i+6", "i+2 to i+6").replace("chain ", "")
fig, axs = plt.subplots(1, 3, figsize=(10 * cm, 10 * cm), layout="constrained", sharey=True)
for ax, (ds, title, col) in zip(axs, (("U251", "U251, 5 Gy" + chr(10) + "24 h − before", "#b2182b"),
                                      ("HEK293", "HEK293" + chr(10) + "Nox4 OE − ctrl", "#2166ac"))):
    for k, f in enumerate(feats):
        w = d[(d.data == ds) & (d.feature == f)]
        c0 = w[w.group == "control"].value.values; c1 = w[w.group == "perturbed"].value.values
        ax.plot(c0, np.full(len(c0), k) - 0.15, "o", ms=2.5, mfc="white", mec="0.35", mew=0.5)
        ax.plot(c1, np.full(len(c1), k) + 0.15, "s", ms=2.5, color=col)
        ax.errorbar(c1.mean(), k + 0.38, xerr=c1.std(ddof=1) / np.sqrt(len(c1)), fmt="|", ms=4, color="k", lw=0.7, capsize=1.2)
    ax.set_title(title, loc="left", fontsize=7)
ax = axs[2]
for h, off, col in ((1, -0.25, "#a1d99b"), (4, 0.0, "#41ab5d"), (8, 0.25, "#006d2c")):
    for k, f in enumerate(feats):
        v = d[(d.data == "HeLa") & (d.feature == f) & (d.hour == h)].value.values
        ax.plot(v, np.full(len(v), k + off), ".", ms=2, color=col, alpha=0.6)
        ax.errorbar(v.mean(), k + off, xerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="o", ms=2.3, color=col, lw=0.6, capsize=1, label=f"{h} h" if k == 0 else None)
ax.set_title("HeLa, H2O2" + chr(10) + "t − 0 h", loc="left", fontsize=7)
ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.0), fontsize=7, handletextpad=0.1, labelspacing=0.2, borderaxespad=0)
for ax in axs:
    ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_xlim(-0.35, 0.3)
axs[0].set_yticks(range(len(feats))); axs[0].set_yticklabels([name(f) for f in feats]); axs[0].invert_yaxis()
fig.supxlabel("change of feature (−log2 footprint density); negative = slower" + chr(10) + "HeLa: each replicate minus its 0-h library", fontsize=7)
for _ in range(10):
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
    if bb.width * 2.54 <= 10.0: break
    fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - 9.8) / 2.54, fig.get_size_inches()[1])
fig.canvas.draw()
assert not [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
fig.savefig("HelaH2o2Decoding_183a.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(CODE, "183a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# HelaH2o2Decoding_183a" + chr(10), "Decoding features, count measure, three treatments side by side. Plots from `HelaH2o2DecodingPanels_183.csv`."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + chr(10) for l in CODE.strip(chr(10)).split(chr(10))])])
json.dump(nb, open("HelaH2o2Decoding_183a.ipynb", "w", encoding="utf-8", newline=chr(10)), indent=1)
print(P.groupby("data").value.agg(["min", "max"]).round(3)); print("figure and notebook written")
