"""163 (figure, update 2026-12-04) — Programme scores per sample for the three treatments side by side: U251 RNA after irradiation, HEK293 RNA and
protein with Nox4 overexpression (from ProgrammeSampleTest_163.csv; per sample minus the control mean), and HeLa RNA after 60 µM H2O2 (from
../HelaH2o2Expression_184.csv; same competitive score; each replicate minus its own 0-h sample at 1, 4 and 8 h).
Rows: one shared order, by the size of the change after irradiation (largest at the top). Right of each column: permutation p (sep. = groups
separated); for HeLa the one-sample t-test p at 1, 4 and 8 h. Writes ../ProgrammeSampleTest_163.png and ProgrammeSampleTest_163.ipynb (run in
TablesAndScripts). User 2026-12-04: HeLa as fourth column so the programmes are directly comparable.
"""
import json, os
os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses/TablesAndScripts")
PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from scipy.stats import ttest_1samp
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos (Office cloud font) if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
d = pd.read_csv("ProgrammeSampleTest_163.csv", low_memory=False); cm = 1 / 2.54
h = pd.read_csv("../HelaH2o2Expression_184.csv", low_memory=False); h = h[(h.kind == "score") & (h.data == "HeLa RNA")]
DATA = [("U251 RNA, irradiation", "U251 RNA" + chr(10) + "irradiation", "#b2182b"), ("HEK293 RNA, Nox4", "HEK293 RNA" + chr(10) + "Nox4 overexpression", "#2166ac"),
        ("HEK293 protein, Nox4", "HEK293 protein" + chr(10) + "Nox4 overexpression", "#e08214")]
HOURS = ((1, -0.22, "#a1d99b"), (4, 0.0, "#41ab5d"), (8, 0.22, "#006d2c"))
sets = list(dict.fromkeys(d[d.kind == "sample"].set))
U = d[(d.kind == "sample") & (d.data == "U251 RNA, irradiation")]  # one shared order: size of the programme change after irradiation, largest at the top
eff = U[U.group == "perturbed"].groupby("set").score.mean() - U[U.group == "control"].groupby("set").score.mean()
sets = sorted(sets, key=lambda s_: -abs(eff.get(s_, 0)))
fig, ax = plt.subplots(1, 4, figsize=(17.4 * cm, 9.5 * cm), layout="constrained", sharey=True)
for a, (name, title, col) in zip(ax, DATA):
    S = d[(d.kind == "sample") & (d.data == name)]; T = d[(d.kind == "test") & (d.data == name)].set_index("set")
    for k, st in enumerate(sets):
        w = S[S.set == st]; mu = w[w.group == "control"].score.mean()
        c0 = w[w.group == "control"].score - mu; c1 = w[w.group == "perturbed"].score - mu
        a.plot(c0, np.full(len(c0), k) - 0.13, "o", ms=3, mfc="white", mec="0.35", mew=0.6); a.plot(c1, np.full(len(c1), k) + 0.13, "s", ms=3, color=col)
        if st in T.index:
            r = T.loc[st]; a.text(1.01, k, f"{r.perm_p:.2f}" + (" sep." if r.separated else ""), transform=a.get_yaxis_transform(), va="center")
    a.set_title(title, fontsize=7, loc="left"); a.set_xlabel("score per sample" + chr(10) + "minus control mean (log2)")
a = ax[3]
for k, st in enumerate(sets):
    v = h[h.set == st].set_index(["replicate", "hour"]).value; ps = []
    for t_, off, col in HOURS:
        c = np.array([v[(r_, t_)] - v[(r_, 0)] for r_ in (1, 2, 3)]); ps.append(ttest_1samp(c, 0).pvalue)
        a.plot(c, np.full(3, k + off), "o", ms=2.2, color=col, alpha=0.55, mew=0)
        a.errorbar(c.mean(), k + off, xerr=c.std(ddof=1) / np.sqrt(3), fmt="|", ms=4, color=col, lw=0.7, capsize=1.2, label=f"{t_} h" if k == 0 else None)
    a.text(1.01, k, " ".join(f"{p_:.2f}" for p_ in ps), transform=a.get_yaxis_transform(), va="center")
a.set_title("HeLa RNA, H2O2" + chr(10) + "p at 1 / 4 / 8 h", fontsize=7, loc="left"); a.set_xlabel("score change against 0 h" + chr(10) + "of the same replicate (log2)")
a.legend(loc="lower right", fontsize=7, handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)
for a in ax:
    a.axvline(0, color="0.6", lw=0.5, ls="--")
ax[0].set_yticks(range(len(sets))); ax[0].set_yticklabels([s.replace("HALLMARK_", "").replace("IBRAHIM_NRF2_UP", "NRF2 targets").replace("_", " ").lower() for s in sets]); ax[0].invert_yaxis()
fig.canvas.draw()
assert not [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
fig.savefig("../ProgrammeSampleTest_163.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
bb = fig.get_tightbbox(fig.canvas.get_renderer()); print(f"figure {bb.width * 2.54:.2f} x {bb.height * 2.54:.2f} cm")
'''
exec(compile(PA, "163", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# ProgrammeSampleTest_163" + chr(10), "Expression programme scores per sample, four columns: U251 RNA (irradiation), HEK293 RNA and protein (Nox4 overexpression): open control, filled perturbed, minus control mean, right: permutation p. HeLa RNA (H2O2): each replicate minus its own 0-h sample at 1, 4, 8 h, mean ± SE, right: one-sample t-test p. Rows ordered by the change after irradiation. Plots from `ProgrammeSampleTest_163.csv` and `../HelaH2o2Expression_184.csv`; run in TablesAndScripts."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + chr(10) for l in PA.strip(chr(10)).split(chr(10))])])
json.dump(nb, open("ProgrammeSampleTest_163.ipynb", "w", encoding="utf-8", newline=chr(10)), indent=1)
print("figure and notebook written")
