"""199 — Figure panels for the leucine and arginine codons that lie in two unrelated codon boxes, drawn as Figure 3B (serine).

User 2026-12-26: "if there is a change, we may want to include a figure for those finding". The serine panel (Figure 3B,
DecodingAndEnzymesThreeTreatments_200a) shows the change of the fitted elongation rate (λ) at each serine codon, A site and P site,
HEK293 | HeLa 1 h, 8 h | U251 on one shared y axis. These two panels show the same for leucine (UUA, UUG against CUN) and arginine
(AGA, AGG against CGN), from SplitBoxCodonsThreeTreatments294_199.csv (kind codon: mean change of log2 λ per codon ± SE over all its
positions; HeLa: the 294 of 300 random mRNAs whose fits are complete, preliminary). No key (user 2026-12-26: "Please omit the keys in
the Hela pngs this time"); the legend names the symbols: circles A site (data-set colour), squares P site (grey), grey band the codons of
the second box (UUR, read by tRNA-Leu(UAA) and tRNA-Leu(CAA); AGR, read by tRNA-Arg(UCU) and tRNA-Arg(CCU)).
Since 2026-12-26 (V05f rules): four lanes HEK293 Nox4 OE | HeLa H2O2 1 h | HeLa H2O2 8 h | U251 5 Gy, no "prelim." or mRNA counts in
the plot, one key (A site, P site) on panel a, P site squares grey in every lane.
Writes and executes SplitBoxCodonsThreeTreatments294_199a.ipynb (leucine) and _199b.ipynb (arginine), each plotting from the csv by bare name.
Run: python TablesAndScripts/SplitBoxCodonsThreeTreatmentsPlot_199.py (in Nox4tRNAAnalyses).
"""
import os, subprocess, sys
import nbformat as nbf

os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses")
HEAD = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "lines.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
cm = 1 / 2.54
D = pd.read_csv("SplitBoxCodonsThreeTreatments294_199.csv")
D = D[D.kind == "codon"]
HEK, U251 = "#2166ac", "#b2182b"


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


def split_panel(test, order, name, with_key):
    """Four lanes, one per cell line and treatment, shared y; circles A site (lane colour), squares P site (grey); grey band = the first
    two codons (the second box). No "prelim."/"294"/mRNA counts in the plot; the one key of the figure on panel a (user 2026-12-26, V05f rules)."""
    from matplotlib.lines import Line2D
    v = D[D.test == test]
    pick = lambda s_: [d for d in v.data.unique() if d.startswith(s_)][0]
    LANES = (("HEK293" + chr(10) + "Nox4 OE", pick("HEK293"), HEK), ("HeLa" + chr(10) + "H\u2082O\u2082 1 h", pick("HeLa, 1 h"), "#a1d99b"),
             ("HeLa" + chr(10) + "H\u2082O\u2082 8 h", pick("HeLa, 8 h"), "#006d2c"), ("U251" + chr(10) + "5 Gy", pick("U251"), U251))   # (user 2026-12-26, V05f rules)
    fig, axs = plt.subplots(1, 4, figsize=(9.8 * cm, 5.4 * cm), layout="constrained", sharey=True)
    for a, (title, data, col) in zip(axs, LANES):
        a.axvspan(-0.5, 1.5, color="0.9", lw=0); a.axhline(0, color="0.5", lw=0.5, ls="--")
        a.set_xticks(range(6)); a.set_xticklabels(order, rotation=90); a.set_xlim(-0.5, 5.5); a.set_title(title, fontsize=7, loc="center")
        for k, (site, mk, cc) in enumerate((("A", "o", col), ("P", "s", "0.45"))):
            w = v[(v.data == data) & (v.site == site)].set_index("codon").reindex(order)
            a.errorbar(np.arange(6) + (k - 0.5) * 0.3, w.effect, yerr=w.se.astype(float), fmt=mk, ms=2.6, lw=0.6, capsize=1.0, color=cc, ecolor=cc,
                       mec="0.2" if cc == "#a1d99b" else cc, mew=0.5)
    axs[0].set_ylabel("elongation rate (\u03bb), log2 \u2212 ctl (\u00b1 SE)")   # (user 2026-12-26, V05f rules)
    if with_key:
        fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=2.6, color="0.2", label="A site"), Line2D([], [], marker="s", ls="", ms=2.6, color="0.45", label="P site")],
                   loc="outside upper center", ncol=2, fontsize=7, handletextpad=0.1, columnspacing=1.0)
    fig.canvas.draw(); rr = fig.canvas.get_renderer(); tb = [a.title.get_window_extent(rr) for a in axs]
    assert all(tb[i].x1 < tb[i + 1].x0 for i in range(3)), "panel titles overlap"
    finish(fig, name)
'''
FIGS = {
    "a": ("Leucine: change of the fitted elongation rate at the six leucine codons, A site (circles) and P site (squares); grey band UUA and UUG, read by tRNA-Leu(UAA) and tRNA-Leu(CAA), against CUN.",
          'split_panel("leucine UUR - CUN", ["UUA", "UUG", "CUA", "CUC", "CUG", "CUU"], "SplitBoxCodonsThreeTreatments294_199a", True)'),
    "b": ("Arginine: change of the fitted elongation rate at the six arginine codons, A site (circles) and P site (squares); grey band AGA and AGG, read by tRNA-Arg(UCU) and tRNA-Arg(CCU), against CGN.",
          'split_panel("arginine AGR - CGN", ["AGA", "AGG", "CGA", "CGC", "CGG", "CGU"], "SplitBoxCodonsThreeTreatments294_199b", False)'),
}
for k, (title, code) in FIGS.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(f"# SplitBoxCodonsThreeTreatments294_199{k}\n{title} HEK293 (Nox4 overexpression) and U251 (24 h after 5 Gy): 300 random mRNAs; HeLa 1 h and 8 h after 60 µM H₂O₂: the random mRNAs whose fits are complete. Mean ± SE over all positions of the codon. Plots from `SplitBoxCodonsThreeTreatments294_199.csv` (analysis 199)."),
                nbf.v4.new_code_cell(HEAD + code)]
    fn = f"SplitBoxCodonsThreeTreatments294_199{k}.ipynb"; nbf.write(nb, fn)
    r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", fn], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = nbf.read(fn, as_version=4).cells[1].get("outputs", [])
    txt = " ".join(o.get("text", "") for o in out if o.get("output_type") == "stream").strip()
    err = [o for o in out if o.get("output_type") == "error"]
    print(fn, "OK" if r.returncode == 0 and not err else "FAILED", txt, (err[0]["evalue"] if err else r.stderr[-800:] if r.returncode else ""))
