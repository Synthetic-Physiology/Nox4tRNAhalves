"""189 (figures) — writes and executes one self-contained notebook per figure (TrnaNucleasesThreeTreatments_189a, _189b)
that plots from TrnaNucleasesThreeTreatments_189.csv.

User 2026-12-16 (comment C236 in Nox4tRNAPaperManuscriptV05.docx): "All that is not shown in the figures right now.
It should." Manuscript Figure 2E = 189a (the candidate nucleases), Figure 2F = 189b (the halves of every isoacceptor).

Run: python TablesAndScripts/TrnaNucleasesThreeTreatmentsNotebooks_189.py (in Nox4tRNAAnalyses).
"""
import os, subprocess, sys
import nbformat as nbf

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)

HEAD = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "lines.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
cm = 1 / 2.54
D = pd.read_csv("TrnaNucleasesThreeTreatments_189.csv", low_memory=False)
COL = {"HEK293": "#2166ac", "U251": "#b2182b", 1: "#a1d99b", 4: "#41ab5d", 8: "#006d2c"}
# four lanes, one per cell line and treatment (user 2026-12-26, V05f rules)
LANES = (("HEK293", None, "#2166ac", "HEK293" + chr(10) + "Nox4 OE"), ("HeLa", 1, "#a1d99b", "HeLa" + chr(10) + "H\u2082O\u2082 1 h"),
         ("HeLa", 8, "#006d2c", "HeLa" + chr(10) + "H\u2082O\u2082 8 h"), ("U251", None, "#b2182b", "U251" + chr(10) + "5 Gy"))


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


def rows_panel(axs, items, label_of, note_of=None):
    """One row per item, four lanes HEK293 Nox4 OE | HeLa 1 h | HeLa 8 h | U251 5 Gy. Filled = the treated and the ctl libraries do not overlap
    (column consistent, the rule of the Methods; user 2026-12-26: no switch to Welch p), open = they overlap; "\u2013" = not measured or too rare in that data set (user 2026-12-26, V05f rules)."""
    S = D[D.kind == "change"].copy()
    for ax, (data, hr, col, title) in zip(axs, LANES):
        L = S[(S.data == data) & ((S.hour == hr) if hr else S.hour.isna())]
        light = col == "#a1d99b"
        for k, it in enumerate(items):
            w = L[L.measure == it]
            if not len(w):
                ax.text(0.5, k, "\u2013", ha="center", va="center", fontsize=7, color="0.45", transform=ax.get_yaxis_transform()); continue
            r = w.iloc[0]; sig = bool(r.consistent)   # no overlap with ctl (user 2026-12-26: keep the old criterion)
            ax.errorbar(r.change, k, xerr=r.se, fmt="none", ecolor="0.3" if light else col, lw=0.7, capsize=1)
            ax.plot(r.change, k, "o", ms=3.0, mfc=col if sig else "white", mec="0.2" if light else col, mew=0.7)
        ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_title(title, loc="left", fontsize=7)
    axs[0].set_yticks(range(len(items))); axs[0].set_yticklabels([label_of(i) for i in items]); axs[0].invert_yaxis()
    axs[0].tick_params(axis="y", length=0)

# user 2026-12-21, comment [74] in V05b: "The figures should show, which enzyme cuts". Su et al. 2019 (angiogenin knock-out HEK293T): the 5'-tiRNA
# of tRNA-His-GTG and the 3'-tiRNA of tRNA-Asp-GTC are lost without angiogenin, those of tRNA-Glu, -Gly, -Lys and -Val still form; SLFN11 and
# SLFN14 cut the leucine and serine tRNAs (Li 2018, Ding 2026), SLFN12 tRNA-Leu-TAA (Lee 2023), as in Table 1. Other tRNAs: no enzyme mapped.
def cut_by(m):
    end, iso = m.split()[0], m.split(None, 2)[2]; aa = iso.split("-")[0]
    if (end == "5'" and iso == "His-GTG") or (end == "3'" and iso == "Asp-GTC"): return "angiogenin"
    if aa in ("Glu", "Gly", "Lys", "Val"): return "not angiogenin"
    if iso == "Leu-TAA": return "SLFN11, 12, 14"
    if aa in ("Leu", "Ser"): return "SLFN11, SLFN14"
    return "not mapped"


def cut_column(axs, items):
    ax = axs[-1]   # right of the last lane (user 2026-12-26, V05f rules)
    ax.text(1.04, 1.0, "cut by", transform=ax.transAxes, va="bottom", ha="left", fontsize=7)
    for k, it in enumerate(items):
        ax.text(1.04, k, cut_by(it), transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7,
                color="0.45" if cut_by(it) == "not mapped" else "k")

'''

FIGS = {
"a": ("Manuscript Figure 2E. RNA of the candidate tRNA-cutting nucleases in the three data sets; genes ordered by the change with Nox4 overexpression.", r'''
GL = {"RNA ANG": "ANG (angiogenin)", "RNA RNASE4": "RNASE4", "RNA RNASEL": "RNASEL", "RNA SLFN5": "SLFN5", "RNA SLFN11": "SLFN11",
      "RNA SLFN12": "SLFN12", "RNA SLFN12L": "SLFN12L", "RNA SLFN13": "SLFN13", "RNA SLFN14": "SLFN14"}
S = D[D.kind == "change"]
hk = S[S.data == "HEK293"].set_index("measure").change
items = sorted(GL, key=lambda m: -hk.get(m, -99))          # order by the change with Nox4 overexpression
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 6.0 * cm), layout="constrained", sharey=True, sharex=True)
NE = set(D[D.kind == "not_expressed"].apply(lambda r: (r.data, r.measure), axis=1))
rows_panel(axs, items, lambda m: GL[m], lambda data, m: "below 10 CPM" if (data, m) in NE else "not measured")
fig.supxlabel("RNA, log2 \u2212 ctl", fontsize=7)   # (user 2026-12-26, V05f rules)
finish(fig, "TrnaNucleasesThreeTreatments_189a")'''),

"b": ("Manuscript Figure 2F. 5\u2032 and 3\u2032 tiRNAs of every isoacceptor that can be measured in at least two of the three data sets.", r'''
MIN_SETS, NAME = 2, "TrnaNucleasesThreeTreatments_189b"
S = D[(D.kind == "change") & D.measure.str.contains("half")]
hk = S[S.data == "HEK293"].set_index("measure").change
nset = S.groupby("measure").data.nunique()
MIN = MIN_SETS      # main figure: measurable in at least two data sets; supplement: all (MIN = 1)
items = sorted([m for m in sorted(set(S.measure)) if nset[m] >= MIN], key=lambda m: -hk.get(m, -99))   # ties in alphabetical order, so the rows do not change between runs (2026-12-27)
LAB = lambda m: ("5\u2032-tiRNA " if m.startswith("5' half") else "3\u2032-tiRNA ") + m.split(None, 2)[2]
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, (0.42 * len(items) + 2.4) * cm), layout="constrained", sharey=True, sharex=True)
rows_panel(axs, items, LAB, lambda data, m: "too rare")
cut_column(axs, items)
fig.supxlabel("tiRNA reads, log2 \u2212 ctl", fontsize=7)   # (user 2026-12-26, V05f rules)
finish(fig, NAME)'''),

"c": ("Supplement. The same as 189b for every isoacceptor that reaches 10 tiRNAs per million in any one data set.", r'''
MIN_SETS, NAME = 1, "TrnaNucleasesThreeTreatments_189c"
S = D[(D.kind == "change") & D.measure.str.contains("half")]
hk = S[S.data == "HEK293"].set_index("measure").change
nset = S.groupby("measure").data.nunique()
MIN = MIN_SETS      # main figure: measurable in at least two data sets; supplement: all (MIN = 1)
items = sorted([m for m in sorted(set(S.measure)) if nset[m] >= MIN], key=lambda m: -hk.get(m, -99))   # ties in alphabetical order, so the rows do not change between runs (2026-12-27)
LAB = lambda m: ("5\u2032-tiRNA " if m.startswith("5' half") else "3\u2032-tiRNA ") + m.split(None, 2)[2]
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, (0.42 * len(items) + 2.4) * cm), layout="constrained", sharey=True, sharex=True)
rows_panel(axs, items, LAB, lambda data, m: "too rare")
cut_column(axs, items)
fig.supxlabel("tiRNA reads, log2 \u2212 ctl", fontsize=7)   # (user 2026-12-26, V05f rules)
fig.legend([Line2D([], [], marker="o", ls="", ms=3, color="0.35"), Line2D([], [], marker="o", ls="", ms=3, mfc="white", mec="0.35")],
           ["no overlap with ctl", "overlap"], loc="outside upper center", ncol=2, fontsize=7, handletextpad=0.2, columnspacing=1.0)   # the one key of Figure S2 (user 2026-12-26, V05f rules)
finish(fig, NAME)'''),
}

for k, (title, code) in FIGS.items():
    if len(sys.argv) > 1 and k not in sys.argv[1]: continue
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(f"# TrnaNucleasesThreeTreatments_189{k}\n{title} Plots from `TrnaNucleasesThreeTreatments_189.csv` (analysis 189)."),
                nbf.v4.new_code_cell(HEAD + code)]
    fn = f"TrnaNucleasesThreeTreatments_189{k}.ipynb"; nbf.write(nb, fn)
    r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", fn],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = nbf.read(fn, as_version=4).cells[1].get("outputs", [])
    txt = " ".join(o.get("text", "") for o in out if o.get("output_type") == "stream").strip()
    err = [o for o in out if o.get("output_type") == "error"]
    print(fn, "OK" if r.returncode == 0 and not err else "FAILED", txt, (err[0]["evalue"] if err else r.stderr[-800:] if r.returncode else ""))
