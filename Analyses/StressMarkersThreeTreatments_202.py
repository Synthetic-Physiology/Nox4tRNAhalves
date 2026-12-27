"""202 — Figure 7C of manuscript V05c: RNA of general stress-response marker genes in the three data sets (2026-12-22).

User, comment in Nox4tRNAPaperManuscriptV05c.docx at the DDIT3 sentence of Section 2.5: "This should go to figure 7, We do not need that in
figure 2C. And we may find other markers for a general stress response to be depicted in Figure 7". DDIT3 (CHOP) leaves Figure 2C (200f) and
joins a panel of marker genes of the general stress responses, chosen before looking at the data, grouped by the response they report:
  integrated stress response  ATF4, ATF3, DDIT3 (CHOP), PPP1R15A (GADD34), ASNS, TRIB3
  unfolded-protein response   HSPA5 (BiP), XBP1, HERPUD1
  heat shock                  HSPA1A, DNAJB1
  NRF2 (antioxidant)          HMOX1, NQO1, SRXN1
  p53 (DNA damage)            CDKN1A (p21), GADD45A, MDM2
Measure: as Figures 2C, 2D and 4C (analysis 200): DESeq2 log2 fold change ± lfcSE and adjusted p. HEK293 = KS2059 paired DESeq2
(DE_TvsE_paired, ~ pair + condition); U251 = DESeq2 of 062 (~ group, all genes, U251_T24vsT0); HeLa = DESeq2 ~ time of 200, 1 and 8 h against
0 h. A gene with a mean normalised count below 10 in a data set is marked there. Within a group, genes are ordered by the change with Nox4
overexpression.
Outputs: StressMarkersThreeTreatments_202.csv, .log, notebook and PNG _202a (Figure 7C).
Run: python TablesAndScripts/StressMarkersThreeTreatments_202.py (in Nox4tRNAAnalyses).
"""
import os, subprocess, sys
import pandas as pd
import nbformat as nbf

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); RS = "Ribomodel/RiboSeq"
T = "TablesAndScripts/"
OUT = "StressMarkersThreeTreatments_202"
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


GROUPS = [("integrated stress response", ["ATF4", "ATF3", "DDIT3", "PPP1R15A", "ASNS", "TRIB3"]),
          ("unfolded-protein response", ["HSPA5", "XBP1", "HERPUD1"]),
          ("heat shock", ["HSPA1A", "DNAJB1"]),
          ("NRF2", ["HMOX1", "NQO1", "SRXN1"]),
          ("p53", ["CDKN1A", "GADD45A", "MDM2"])]
dek = pd.read_csv(f"{RS}/KS2059RNASeq/results/DE_TvsE_paired.csv").dropna(subset=["SYMBOL"]).drop_duplicates("SYMBOL").set_index("SYMBOL")
deu = pd.read_csv(T + "Gse141013ExpressionChangeAllGenes_062.csv", low_memory=False)
deu = deu[(deu.contrast == "U251_T24vsT0") & (deu.layer == "rna")].drop_duplicates("gene").set_index("gene")
hd = pd.read_csv("DecodingAndEnzymesThreeTreatmentsHelaDeseq2_200.csv"); hu = hd[hd.design == "~time"]
rows = []
for grp, genes in GROUPS:
    for g in genes:
        src = [("HEK293", None, dek.loc[g, ["baseMean", "log2FoldChange", "lfcSE", "padj"]].values if g in dek.index else None),
               ("U251", None, deu.loc[g, ["baseMean", "log2FC", "lfcSE", "padj"]].values if g in deu.index else None)]
        for hr in (1, 8):
            w = hu[(hu.gene == g) & (hu.hour == hr)]
            src += [("HeLa", hr, w[["baseMean", "log2FoldChange", "lfcSE", "padj"]].values[0] if len(w) else None)]
        for data, hr, v in src:
            base = dict(group=grp, gene=g, data=data, hour=hr)
            if v is None or v[0] < 10:
                rows.append(dict(base, expressed=False, baseMean=None if v is None else v[0])); continue
            rows.append(dict(base, expressed=True, baseMean=v[0], change=v[1], se=v[2], padj=v[3],
                             measure={"HEK293": "DESeq2 ~ pair + condition", "U251": "DESeq2 ~ group (062)", "HeLa": "DESeq2 ~ time (200)"}[data]))
D = pd.DataFrame(rows); D.to_csv(f"{OUT}.csv", index=False)
for g in D.gene.unique():
    say(g, "; ".join(f"{r.data}{'' if pd.isna(r.hour) else ' %d h' % r.hour} {r.change:+.2f} ± {r.se:.2f} padj {r.padj:.2g}" if r.expressed
                     else f"{r.data}{'' if pd.isna(r.hour) else ' %d h' % r.hour} below 10" for r in D[D.gene == g].itertuples()))

CODE = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "lines.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
cm = 1 / 2.54
D = pd.read_csv("StressMarkersThreeTreatments_202.csv")
COL = {"HEK293": "#2166ac", "U251": "#b2182b", 1: "#a1d99b", 8: "#006d2c"}
GL = {"DDIT3": "DDIT3 (CHOP)", "PPP1R15A": "PPP1R15A (GADD34)", "HSPA5": "HSPA5 (BiP)", "CDKN1A": "CDKN1A (p21)"}
hk = D[(D.data == "HEK293") & D.expressed.astype(bool)].set_index("gene").change
groups = list(dict.fromkeys(D.group))
G, SEPS, LAB = [], [], []
for grp in groups:                                     # groups in their fixed order; genes within a group by the change with Nox4 overexpression
    gg = sorted(dict.fromkeys(D[D.group == grp].gene), key=lambda g: -hk.get(g, -99))
    LAB.append((len(G) + (len(gg) - 1) / 2, grp)); G += gg; SEPS.append(len(G) - 0.5)
SEPS = SEPS[:-1]
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 9.6 * cm), layout="constrained", sharey=True, sharex=True)   # four lanes (user 2026-12-26, V05f rules)
N = chr(10); LG = COL[1]
LANES = (("HEK293", None, "HEK293" + N + "Nox4 OE"), ("HeLa", 1, "HeLa" + N + "H\u2082O\u2082 1 h"), ("HeLa", 8, "HeLa" + N + "H\u2082O\u2082 8 h"), ("U251", None, "U251" + N + "5 Gy"))   # (user 2026-12-26, V05f rules)
for ax, (data, hr, title) in zip(axs, LANES):
    for k, g in enumerate(G):
        w = D[(D.data == data) & (D.gene == g)]
        r = (w[w.hour == hr] if hr else w).iloc[0]
        if not bool(r.expressed):   # below 10 counts: a dash, the legend says so (user 2026-12-26, V05f rules)
            ax.text(0.5, k, "\u2013", ha="center", va="center", fontsize=7, color="0.45", transform=ax.get_yaxis_transform()); continue
        cc = COL[hr] if hr else COL[data]; sig = bool(r.padj < 0.05) if pd.notna(r.padj) else False
        ax.errorbar(r.change, k, xerr=r.se, fmt="o", ms=3, color=cc, mfc=cc if sig else "white", mec="0.2" if cc == LG else cc, mew=0.6, lw=0.7, capsize=1)
    ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_title(title, loc="left", fontsize=7)
    for y_ in SEPS: ax.axhline(y_, color="0.85", lw=0.5)
axs[0].set_yticks(range(len(G))); axs[0].set_yticklabels([GL.get(g, g) for g in G]); axs[0].invert_yaxis(); axs[0].tick_params(axis="y", length=0)
from matplotlib.ticker import MaxNLocator; axs[0].xaxis.set_major_locator(MaxNLocator(3, symmetric=True))   # narrow lanes: three ticks (user 2026-12-26, V05f rules)
rr_ = fig.canvas.get_renderer(); fig.canvas.draw()
for ax_ in axs:
    bbs = [t.get_window_extent(rr_) for t in ax_.get_xticklabels() if t.get_visible() and t.get_text().strip()]
    if any(a.overlaps(b) for i_, a in enumerate(bbs) for b in bbs[i_ + 1:]): print("WARNING overlapping x tick labels")
for y_, grp in LAB:
    axs[3].text(1.03, y_, grp, transform=axs[3].get_yaxis_transform(), va="center", ha="left", fontsize=7, color="0.3")
fig.supxlabel("RNA, log2 \u2212 ctl (\u00b1 SE)", fontsize=7)   # no key: Figure 6 has its key in 6A (user 2026-12-26, V05f rules)
fig.canvas.draw()
for _ in range(12):
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    if bb.width * 2.54 <= 10.0: break
    fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - 9.8) / 2.54, fig.get_size_inches()[1]); fig.canvas.draw()
small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
assert not small, small
fig.savefig("StressMarkersThreeTreatments_202a.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
bb = fig.get_tightbbox(fig.canvas.get_renderer()); print(f"StressMarkersThreeTreatments_202a: {bb.width * 2.54:.1f} x {bb.height * 2.54:.1f} cm")
'''
nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell("# StressMarkersThreeTreatments_202a\nFigure 7C. RNA of general stress-response marker genes, HEK293 Nox4 overexpression | "
                                     "HeLa H₂O₂ 1 h | HeLa H₂O₂ 8 h | U251 5 Gy (four lanes), DESeq2 log2 fold change ± SE, filled = adjusted p < 0.05. Plots from `StressMarkersThreeTreatments_202.csv` (analysis 202)."),
            nbf.v4.new_code_cell(CODE)]
fn = f"{OUT}a.ipynb"; nbf.write(nb, fn)
r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", fn], capture_output=True, text=True, encoding="utf-8", errors="replace")
out = nbf.read(fn, as_version=4).cells[1].get("outputs", [])
err = [o for o in out if o.get("output_type") == "error"]
say(fn, "OK" if r.returncode == 0 and not err else "FAILED", " ".join(o.get("text", "") for o in out if o.get("output_type") == "stream").strip(),
    (err[0]["evalue"] if err else r.stderr[-800:] if r.returncode else ""))
