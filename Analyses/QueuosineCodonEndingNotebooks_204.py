"""204 figures — writes and executes QueuosineCodonEnding_204a.ipynb and _204b.ipynb from QueuosineCodonEnding_204.csv.

204a: queuosine (Q) codons split by the third base, pooled over Asp, Asn, His, Tyr: NAC − non-Q codons, NAU − non-Q codons, NAC − NAU, at the A and P site.
204b: the same C − U contrast per amino acid (Asp GAC − GAU, Asn AAC − AAU, His CAC − CAU, Tyr UAC − UAU), A and P site.
x: change of the log2 elongation rate (treated − ctl) of the first group minus the second, median over mRNAs ± bootstrap SE; filled p < 0.05 (Wilcoxon over mRNAs), open p ≥ 0.05.
Four lanes HEK293 Nox4 OE | HeLa H2O2 1 h | HeLa H2O2 8 h | U251 5 Gy (user 2026-12-26, V05f rules).
Run: python TablesAndScripts/QueuosineCodonEndingNotebooks_204.py (in Nox4tRNAAnalyses).
"""
import os, sys, subprocess
import nbformat as nbf

os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
# the notebooks are this script's own output and are rewritten (user 2026-12-26, V05f rules: four lanes, key only on 204a)

HEAD = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "lines.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
cm = 1 / 2.54
D = pd.read_csv("QueuosineCodonEnding_204.csv")
HEK, U251, H1, H8 = "#2166ac", "#b2182b", "#a1d99b", "#006d2c"
# four lanes, one per cell line and treatment, no "prelim." (user 2026-12-26, V05f rules)
COLS = (("HEK293" + chr(10) + "Nox4 OE", [("HEK293 Nox4 OE", HEK)]), ("HeLa" + chr(10) + "H\u2082O\u2082 1 h", [("HeLa H2O2 1 h", H1)]),
        ("HeLa" + chr(10) + "H\u2082O\u2082 8 h", [("HeLa H2O2 8 h", H8)]), ("U251" + chr(10) + "5 Gy", [("U251 24 h", U251)]))


def finish(fig, name, maxw=10.0):
    for _ in range(12):
        fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
        if bb.width * 2.54 <= maxw: break
        fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - (maxw - 0.2)) / 2.54, fig.get_size_inches()[1])
    fig.canvas.draw()
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
    assert not small, small
    fig.savefig(name + ".png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    bb = fig.get_tightbbox(fig.canvas.get_renderer()); print(f"{name}: {bb.width * 2.54:.1f} x {bb.height * 2.54:.1f} cm")


def panel(rows, labels, name, h, with_key):
    y = np.arange(len(rows))[::-1].astype(float)
    fig, axs = plt.subplots(1, 4, figsize=(9.8 * cm, h * cm), layout="constrained", sharey=True, sharex=True)   # four lanes (user 2026-12-26, V05f rules)
    for a, (title, sets) in zip(axs, COLS):
        a.axvline(0, color="0.5", lw=0.5, ls="--")
        for k, (data, c) in enumerate(sets):
            off = (k - (len(sets) - 1) / 2) * 0.28
            for yy, (site, test) in zip(y, rows):
                r = D[(D.data == data) & (D.site == site) & (D.test == test)].iloc[0]
                a.errorbar(r.gene_median_diff, yy + off, xerr=r.gene_median_se, fmt="o", ms=2.8, color=c, lw=0.6, capsize=1.0,
                           mfc=c if r.p_genes < 0.05 else "white", mec="0.2" if c == H1 else c, mew=0.6)
        a.set_title(title, fontsize=7)
    fig.supxlabel("elongation rate, log2 \u2212 ctl: first \u2212 second group" + chr(10) + "(median over mRNAs \u00b1 SE)", fontsize=7)   # shared x label (user 2026-12-26, V05f rules)
    from matplotlib.ticker import MaxNLocator; axs[0].xaxis.set_major_locator(MaxNLocator(3))
    sep = [y[i] - 0.5 for i in range(len(rows) - 1) if rows[i][0] != rows[i + 1][0]]
    for a in axs:
        for s in sep: a.axhline(s, color="0.8", lw=0.5)
    axs[0].set_yticks(y); axs[0].set_yticklabels(labels); axs[0].set_ylim(y.min() - 0.6, y.max() + 0.6)
    from matplotlib.lines import Line2D
    if with_key: fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=2.8, color="0.35", label="p < 0.05"), Line2D([], [], marker="o", ls="", ms=2.8, mfc="white", mec="0.35", label="not significant")],
               loc="outside upper center", ncol=2, fontsize=7, handletextpad=0.1, columnspacing=1.0)
    finish(fig, name)
'''
A = r'''
T = ["NAC vs non-Q codons", "NAU vs non-Q codons", "NAC vs NAU (D, N, H, Y)"]
rows = [(s, t) for s in ("A", "P") for t in T]
labels = [f"{s} site  {l}" for s in ("A", "P") for l in ("NAC \u2212 other", "NAU \u2212 other", "NAC \u2212 NAU")]
panel(rows, labels, "QueuosineCodonEnding_204a", 5.6, True)
'''
B = r'''
T = [("Asp GAC vs GAU", "Asp GAC \u2212 GAU"), ("Asn AAC vs AAU", "Asn AAC \u2212 AAU"), ("His CAC vs CAU", "His CAC \u2212 CAU"), ("Tyr UAC vs UAU", "Tyr UAC \u2212 UAU")]
rows = [(s, t) for s in ("A", "P") for t, _ in T]
labels = [f"{s} site  {l}" for s in ("A", "P") for _, l in T]
panel(rows, labels, "QueuosineCodonEnding_204b", 6.0, False)
'''
DESC = {"a": ("Queuosine codons split by the third base, pooled over Asp, Asn, His and Tyr: C-ending (NAC) and U-ending (NAU) codons each against all non-queuosine codons, and NAC against NAU, at the A and P site.", A),
        "b": ("C-ending minus U-ending codon per queuosine amino acid (Asp, Asn, His, Tyr), at the A and P site.", B)}
log = open("QueuosineCodonEndingNotebooks_204.log", "w", encoding="utf-8")
for k, (txt, code) in DESC.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(f"# QueuosineCodonEnding_204{k}\n{txt} x: change of the log2 elongation rate (treated − ctl, positive = faster) of the first codon group minus the second, per mRNA; median over mRNAs ± bootstrap SE (1,000 resamples); filled p < 0.05, open p ≥ 0.05 (Wilcoxon over mRNAs). HEK293 (Nox4 overexpression) and U251 (24 h after 5 Gy): 300 random mRNAs; HeLa 1 h and 8 h after 60 µM H₂O₂: the random mRNAs whose fits are complete. Plots from `QueuosineCodonEnding_204.csv` (analysis 204)."),
                nbf.v4.new_code_cell(HEAD + code)]
    fn = f"QueuosineCodonEnding_204{k}.ipynb"; nbf.write(nb, fn)
    r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", fn], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = nbf.read(fn, as_version=4).cells[1].get("outputs", [])
    t = " ".join(o.get("text", "") for o in out if o.get("output_type") == "stream").strip()
    err = [o for o in out if o.get("output_type") == "error"]
    s = f"{fn} {'OK' if r.returncode == 0 and not err else 'FAILED'} {t} {(err[0]['evalue'] if err else r.stderr[-800:] if r.returncode else '')}"
    print(s); log.write(s + "\n")
log.close()
