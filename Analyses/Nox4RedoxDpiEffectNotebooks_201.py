"""201 — writes and runs the two notebooks of Figure 5 (V05, reworked 2026-12-21) from Nox4RedoxDpiEffect_201.csv.

a  selected proteins: Nox4 overexpression - (Nox4 overexpression + DPI) (dark blue) and (Nox4 overexpression + DPI) - control (light blue),
   log2 difference of the captured protein ± SE; filled = Benjamini-Hochberg q < 0.05 over the whole proteome.
b  one point per protein (tRNA enzymes, proteins that make or rejoin tRNA halves, peroxiredoxins and thioredoxins): x = (Nox4 OE + DPI) - control,
   y = Nox4 OE - (Nox4 OE + DPI), ± SE on both axes; dashed line y = -x, where Nox4 overexpression equals control.
Run: python TablesAndScripts/Nox4RedoxDpiEffectNotebooks_201.py (in Nox4tRNAAnalyses).
"""
import os, subprocess, sys
import nbformat as nbf

os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")

HEAD = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "lines.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
cm = 1 / 2.54
d = pd.read_csv("Nox4RedoxDpiEffect_201.csv", low_memory=False); P = d[d.kind == "protein"].set_index("gene")
C_N4D, C_DC = "#2166ac", "#6baed6"   # user [417]: one colour, dark and light shade for the two contrasts; filled = significant
LAB_N4D = "Nox4 OE − (Nox4 OE + DPI)"   # short labels, ctl (user 2026-12-26, V05f rules)
LAB_DC = "(Nox4 OE + DPI) − ctl"
GROUPS = ["peroxiredoxins, thioredoxins", "tRNA halves", "cytosolic synthetases", "mitochondrial synthetases", "tRNA modification", "tRNA processing, export"]
GLAB = {"peroxiredoxins, thioredoxins": "peroxiredoxins, thioredoxins", "tRNA halves": "make or rejoin tRNA halves", "cytosolic synthetases": "cytosolic synthetases",
        "mitochondrial synthetases": "mitochondrial synthetases", "tRNA modification": "tRNA modification", "tRNA processing, export": "tRNA processing, export"}


def finish(fig, name, maxw=10.0):
    for _ in range(10):
        fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
        if bb.width * 2.54 <= maxw: break
        fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - (maxw - 0.2)) / 2.54, fig.get_size_inches()[1])
    fig.canvas.draw()
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
    assert not small, small
    fig.savefig(name + ".png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    bb = fig.get_tightbbox(fig.canvas.get_renderer()); print(f"{name}: {bb.width * 2.54:.1f} x {bb.height * 2.54:.1f} cm")
'''

FIGS = {
    "a": ("Selected proteins: Nox4 overexpression − (Nox4 overexpression + DPI) and (Nox4 overexpression + DPI) − control.", r'''
S = P[P.selected.astype(bool)]
genes, seps = [], []
for g in GROUPS:   # groups in a fixed logical order (direct H2O2 targets first, then the tRNA-half proteins), proteins by the Nox4-activity contrast
    genes += S[S.set == g].sort_values("N4_D", ascending=False).index.tolist(); seps.append(len(genes) - 0.5)
w = S.loc[genes]; y = np.arange(len(genes))
fig, ax = plt.subplots(figsize=(8 * cm, 11.5 * cm), layout="constrained")
for j, (k, col, lab) in enumerate((("N4_D", C_N4D, LAB_N4D), ("D_C", C_DC, LAB_DC))):
    yy = y + (j - 0.5) * 0.32; sig = (w[f"q_{k}"] < 0.05).values
    ax.errorbar(w[k], yy, xerr=w[f"se_{k}"], fmt="none", ecolor=col, lw=0.7, capsize=1.2)
    ax.plot(w[k][sig], yy[sig], "o", ms=3, color=col, mew=0.7)
    ax.plot(w[k][~sig], yy[~sig], "o", ms=3, mfc="white", mec=col, mew=0.7)
for s_ in seps[:-1]: ax.axhline(s_, color="0.85", lw=0.5)
starts = [0] + [int(s_ + 0.5) for s_ in seps[:-1]]
for g, s0, s1 in zip(GROUPS, starts, seps):
    ax.text(1.01, (s0 + s1) / 2, GLAB[g], transform=ax.get_yaxis_transform(), va="center", ha="left")
ax.axvline(0, color="0.6", lw=0.5, ls="--")
ax.set_yticks(y); ax.set_yticklabels(genes); ax.invert_yaxis(); ax.set_ylim(len(genes) - 0.5, -0.5)
ax.set_xlabel("oxidised cysteines captured, log2 difference")   # significance in the key, not in the label (user 2026-12-26, V05f rules)
from matplotlib.lines import Line2D
H_ = [Line2D([], [], marker="s", ls="", ms=4, color=C_N4D), Line2D([], [], marker="s", ls="", ms=4, color=C_DC),
      Line2D([], [], marker="o", ls="", ms=3, color="0.35"), Line2D([], [], marker="o", ls="", ms=3, mfc="white", mec="0.35")]
fig.legend(H_, [LAB_N4D, LAB_DC, "q < 0.05", "not significant"], loc="outside upper center", ncol=2, fontsize=7, handletextpad=0.2, columnspacing=1.0)   # the one key of Figure 4 (user 2026-12-26, V05f rules)
finish(fig, "Nox4RedoxDpiEffect_201a")'''),
    "b": ("One point per protein: (Nox4 overexpression + DPI) − control against Nox4 overexpression − (Nox4 overexpression + DPI).", r'''
S = P[P.in_scatter.astype(bool)]
prx = S[S.set == "peroxiredoxins, thioredoxins"]; half = S[S.set == "tRNA halves"]; enz = S[~S.set.isin(["peroxiredoxins, thioredoxins", "tRNA halves"])]
fig, ax = plt.subplots(figsize=(8.5 * cm, 7.5 * cm), layout="constrained")
lim = np.nanmax(np.abs(np.r_[S.D_C + S.se_D_C, S.D_C - S.se_D_C, S.N4_D + S.se_N4_D, S.N4_D - S.se_N4_D])) * 1.05
ax.axhline(0, color="0.8", lw=0.5); ax.axvline(0, color="0.8", lw=0.5)
ax.plot([-lim, lim], [lim, -lim], ls="--", color="0.5", lw=0.6)
ax.text(-lim * 0.97, lim * 0.97, "Nox4 OE = ctl",   # direct label of the line (user 2026-12-26, V05f rules)
        rotation=-45, rotation_mode="anchor", ha="left", va="bottom", color="0.4", transform_rotates_text=True)
for w, col, lab in ((enz, "0.55", "tRNA enzymes"), (half, "k", "proteins that make or rejoin tRNA halves"), (prx, C_N4D, "peroxiredoxins, thioredoxins")):
    sig = (w.q_N4_D < 0.05).values
    ax.errorbar(w.D_C, w.N4_D, xerr=w.se_D_C, yerr=w.se_N4_D, fmt="none", ecolor=col, lw=0.5, capsize=0, alpha=0.7)
    ax.plot(w.D_C[~sig], w.N4_D[~sig], "o", ms=3, mfc="white", mec=col, mew=0.7)
    ax.plot(w.D_C[sig], w.N4_D[sig], "o", ms=3, color=col, mew=0.7)
for g in ["PRDX1", "PRDX3", "PRDX5", "TXN", "RNH1", "RTCB", "ELP3", "AARS", "METTL2B"]:
    if g in S.index:
        ax.annotate(g, (S.loc[g, "D_C"], S.loc[g, "N4_D"]), xytext=(3, 2), textcoords="offset points", fontsize=7)
r1, r2 = pearsonr(pd.concat([enz, half]).D_C, pd.concat([enz, half]).N4_D)[0], pearsonr(prx.D_C, prx.N4_D)[0]
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
ax.set_xlabel(LAB_DC + ", log2 difference")
ax.set_ylabel(LAB_N4D + "," + chr(10) + "log2 difference")
print(f"Pearson r, tRNA proteins {r1:+.2f} (n {len(enz) + len(half)}); peroxiredoxins, thioredoxins {r2:+.2f} (n {len(prx)})")   # for the legend, not in the plot (user 2026-12-26, V05f rules)
for k_, (lab_, col_) in enumerate((("tRNA enzymes", "0.55"), ("make or rejoin tRNA halves", "k"), ("peroxiredoxins, thioredoxins", C_N4D))):
    ax.text(0.0, 1.02 + 0.075 * (2 - k_), lab_, transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color=col_)   # direct group labels, no key (user 2026-12-26, V05f rules)
finish(fig, "Nox4RedoxDpiEffect_201b")'''),
}

for k, (title, code) in FIGS.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(f"# Nox4RedoxDpiEffect_201{k}\n{title} Plots from `Nox4RedoxDpiEffect_201.csv` (analysis 201)."),
                nbf.v4.new_code_cell(HEAD + code)]
    fn = f"Nox4RedoxDpiEffect_201{k}.ipynb"; nbf.write(nb, fn)
    r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", fn], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = nbf.read(fn, as_version=4).cells[1].get("outputs", [])
    txt = " ".join(o.get("text", "") for o in out if o.get("output_type") == "stream").strip()
    err = [o for o in out if o.get("output_type") == "error"]
    print(fn, "OK" if r.returncode == 0 and not err else "FAILED", txt[-300:], (err[0]["evalue"] if err else r.stderr[-800:] if r.returncode else ""))
