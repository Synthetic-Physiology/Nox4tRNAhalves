"""185 — Treatment contrasts as a butterfly (diverging bar) plot: the responses that differ between irradiation, Nox4 overexpression and H2O2.

Question (user 2026-12-04): turn the contrast table (NRF2 targets, p53 pathway, interferon α and γ, collision sensors, hypoxia, glycolysis) into
a butterfly plot.
Values, all at RNA level (the one level all three data sets share):
- programmes: competitive score per sample of 163 (U251, HEK293; TablesAndScripts/ProgrammeSampleTest_163.csv) and 184 (HeLa; HelaH2o2Expression_184.csv);
- collision sensors: mean log2 expression of EDF1, GCN1, MAP3K20 and RACK1 per sample (164: TablesAndScripts/CollisionSignsPerSample_164.csv; HeLa: 184 gene values).
Change and standard error (SE): U251 24 h after 5 Gy minus before (2 and 3 samples, Welch SE); HEK293 Nox4 overexpression minus control (mean of
the three date pairs, SE of the pair differences); HeLa at 1, 4 and 8 h minus the 0-h sample of the same replicate (mean of three, SE).
Outputs: TreatmentContrastButterfly_185.csv, .log, figure _185a with notebook (≤ 10 cm wide).
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import ttest_1samp, ttest_ind, ttest_rel
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
log = open("TreatmentContrastButterfly_185.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


ROWS = [("IBRAHIM_NRF2_UP", "NRF2 targets"), ("HALLMARK_P53_PATHWAY", "p53 pathway"), ("HALLMARK_INTERFERON_ALPHA_RESPONSE", "interferon α"),
        ("HALLMARK_INTERFERON_GAMMA_RESPONSE", "interferon γ"), ("sensors", "collision sensors"), ("HALLMARK_HYPOXIA", "hypoxia"), ("HALLMARK_GLYCOLYSIS", "glycolysis")]
SENS = ["EDF1", "GCN1", "MAP3K20", "RACK1"]
P = pd.read_csv("TablesAndScripts/ProgrammeSampleTest_163.csv", low_memory=False); P = P[P.kind == "sample"]
C = pd.read_csv("TablesAndScripts/CollisionSignsPerSample_164.csv", low_memory=False); C = C[(C.kind == "gene") & C.gene.astype(str).str.startswith("mean of sensors")]
H = pd.read_csv("HelaH2o2Expression_184.csv", low_memory=False); H = H[H.data == "HeLa RNA"]
Hs = H[(H.kind == "gene_value") & H.gene.isin(SENS)].groupby(["replicate", "hour"]).value.mean()
out = []
for key, lab in ROWS:
    for treat, data in (("irradiation", "U251 RNA"), ("Nox4 overexpression", "HEK293 RNA")):
        if key == "sensors":
            r = C[C.data == data].iloc[0]; a = np.array(str(r.control).split(), float); b = np.array(str(r.perturbed).split(), float)
        else:
            w = P[(P.data == ("U251 RNA, irradiation" if treat == "irradiation" else "HEK293 RNA, Nox4")) & (P.set == key)]
            a = w[w.group == "control"].score.values; b = w[w.group == "perturbed"].score.values
        if treat == "irradiation":
            ch, se, p = b.mean() - a.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)), ttest_ind(b, a, equal_var=False).pvalue
            per = ""
        else:   # date pairs: replicate k of Nox4 overexpression with replicate k of the control (163, 164)
            dd = b - a; ch, se, p = dd.mean(), dd.std(ddof=1) / np.sqrt(3), ttest_rel(b, a).pvalue; per = " ".join(f"{x:+.3f}" for x in dd)
        out.append(dict(row=lab, treatment=treat, hour=np.nan, change=ch, se=se, p=p, per_replicate=per))
    v = Hs if key == "sensors" else H[(H.kind == "score") & (H.set == key)].set_index(["replicate", "hour"]).value
    # HeLa, since 2026-12-15 analysed like HEK293 and U251 (user): the three 0-h samples are the control group, the three
    # samples of one time point the treated group; Welch t-test. Before: one-sample t over the three same-day differences.
    c0 = np.array([v[(r_, 0)] for r_ in (1, 2, 3)])
    for t_ in (1, 4, 8):
        b_ = np.array([v[(r_, t_)] for r_ in (1, 2, 3)]); dd = b_ - c0
        se = np.sqrt(c0.var(ddof=1) / 3 + b_.var(ddof=1) / 3)
        out.append(dict(row=lab, treatment="H2O2", hour=t_, change=b_.mean() - c0.mean(), se=se,
                        p=ttest_ind(b_, c0, equal_var=False).pvalue, per_replicate=" ".join(f"{x:+.3f}" for x in dd),
                        paired_p=ttest_1samp(dd, 0).pvalue))
O = pd.DataFrame(out); O["order"] = O.row.map({l: i for i, (_, l) in enumerate(ROWS)}); O.to_csv("TreatmentContrastButterfly_185.csv", index=False)
pd.set_option("display.width", 200); say(O.drop(columns="order").round(4).to_string(index=False))

CODE = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos (Office cloud font) if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
d = pd.read_csv("TreatmentContrastButterfly_185.csv"); cm = 1 / 2.54
rows = d.drop_duplicates("row").sort_values("order").row.tolist()
BARS = [("irradiation", None, "#b2182b", "irradiation (U251)"), ("Nox4 overexpression", None, "#2166ac", "Nox4 overexpression (HEK293)"),
        ("H2O2", 1, "#a1d99b", "H2O2 1 h (HeLa)"), ("H2O2", 4, "#41ab5d", "H2O2 4 h"), ("H2O2", 8, "#006d2c", "H2O2 8 h")]
hgt = 0.16; fig, ax = plt.subplots(figsize=(9.5 * cm, 8.5 * cm), layout="constrained")
for j, (tr, hr, col, lab) in enumerate(BARS):
    w = d[(d.treatment == tr) & ((d.hour == hr) if hr else d.hour.isna())].set_index("row").reindex(rows)
    y = np.arange(len(rows)) + (j - 2) * hgt
    ax.barh(y, w.change, height=hgt * 0.92, color=col, label=lab, lw=0)
    ax.errorbar(w.change, y, xerr=w.se, fmt="none", ecolor="k", elinewidth=0.5, capsize=0.8, capthick=0.5)
for k in range(len(rows) - 1):
    ax.axhline(k + 0.5, color="0.88", lw=0.4)
ax.axvline(0, color="0.3", lw=0.6)
ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
lo = (d.change - d.se).min(); hi = (d.change + d.se).max(); ax.set_xlim(lo - 0.03, hi + 0.03)
ax.set_xlabel("change in RNA score (log2), mean ± SE" + chr(10) + "← down        up →")
ax.legend(loc="lower left", bbox_to_anchor=(-0.3, 1.0), ncol=2, fontsize=7, handlelength=1, columnspacing=0.8, labelspacing=0.25, borderaxespad=0.2)
fig.canvas.draw()
assert not [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
bb = fig.get_tightbbox(fig.canvas.get_renderer()); assert bb.width * 2.54 <= 10.0, bb.width * 2.54
fig.savefig("TreatmentContrastButterfly_185a.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
print(f"figure {bb.width * 2.54:.2f} x {bb.height * 2.54:.2f} cm")
'''
exec(compile(CODE, "185a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# TreatmentContrastButterfly_185a" + chr(10), "Responses that differ between the treatments, RNA level, change ± SE. Plots from `TreatmentContrastButterfly_185.csv`."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + chr(10) for l in CODE.strip(chr(10)).split(chr(10))])])
json.dump(nb, open("TreatmentContrastButterfly_185a.ipynb", "w", encoding="utf-8", newline=chr(10)), indent=1)
say("figure and notebook written")
