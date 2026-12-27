"""182 — Panels missing for manuscript version 04 (user 2026-11-27): (a) proline tRNA reads per U251 library as fold over the mean before
irradiation (Figure 4B), (b) 5' tRNA halves per amino acid in both data sets (complements Figure 3C, which shows all tRNA reads), (c) collision
sensors and ribosome quality-control genes per sample (Figure 6B; data of 164).
Inputs: per-read tables of 166 (HEK293, Nox4 overexpression) and 167 (U251, irradiation) and the trimmed-read counts in their bowtie2 logs;
CollisionSignsPerSample_164.csv. Every library or sample on its own; group summaries are mean ± standard error (SE) over libraries.
(a) proline reads (all three proline isoacceptors) per million trimmed reads, divided by the mean of the two libraries before irradiation, log2.
(b) 5' halves = reads starting at tRNA position 1-2, 30-36 nt, ending at least 10 nt before the 3' end; per amino acid per million trimmed reads;
    change = perturbed mean − control mean of log2 (per million + 1), Welch SE, exact permutation p, separation without overlap.
(c) log2 expression per sample minus the control mean of that gene, three data sets side by side; fourth column HeLa RNA after H2O2 (data of 184),
    each replicate minus its own 0-h sample at 1, 4 and 8 h (paired design), mean ± SE.
Outputs: TrnaPaperV04Panels_182.csv (kind pro_library, halves_library, halves_change, sensor_sample), figures _182a, _182b, _182c (each ≤ 10 cm
wide) with one notebook each, .log.
"""
import itertools, json, os, re
import numpy as np, pandas as pd
from scipy.stats import ttest_ind
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
REF = "Ribomodel/RiboSeq/GSE141013/ribo/ref/hg38-tRNAs.fa"
log = open("TrnaPaperV04Panels_182.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


length, name = {}, None
for line in open(REF):
    if line.startswith(">"):
        name = line[1:].split()[0].replace("Homo_sapiens_", ""); length[name] = 3
    elif name:
        length[name] += len(line.strip())
rx = re.compile(r"(?:nm-)?tRNA-(\w+?)-(\w{3})-")
DATA = {"U251": ("TrnaFragmentsU251_167Reads", {"SRR10533453": "before 1", "SRR10533456": "before 2", "SRR10533455": "24 h 1", "SRR10533458": "24 h 2",
                                                  "SRR10533460": "24 h 3"}, "before", "24 h"),
        "HEK293": ("TrnaFragmentsHek293_166Reads", {"XN24114037": "control 1", "XN24114038": "control 2", "XN24114039": "control 3",
                                                    "XN24114034": "Nox4 OE 1", "XN24114035": "Nox4 OE 2", "XN24114036": "Nox4 OE 3"}, "control", "Nox4 OE")}
rows = []
for ds, (folder, libs, c0, c1) in DATA.items():
    per = {}
    for run, lab in libs.items():
        n = float(re.search(r"(\d+) reads; of these", open(f"{folder}/{run}.bt2.log").read()).group(1)); f = 1e6 / n
        d = pd.read_csv(f"{folder}/{run}.tsv.gz", sep="\t", header=None, names=["trna", "pos", "len"])
        m = d.trna.str.extract(rx); d["aa"] = m[0]; d = d.dropna(subset=["aa"]); d["L"] = d.trna.map(length)
        grp = c0 if lab.startswith(c0) else c1
        if ds == "U251":
            rows.append(dict(kind="pro_library", data=ds, library=lab, group=grp, value=f * (d.aa == "Pro").sum()))
        h = d[(d.pos <= 2) & d.len.between(30, 36) & (d.pos + d.len - 1 < d.L - 10)]
        cnt = h.aa.value_counts() * f; per[lab] = (grp, cnt)
        for aa, v in cnt.items():
            rows.append(dict(kind="halves_library", data=ds, library=lab, group=grp, aa=aa, value=v))
    AA = pd.DataFrame({lab: s for lab, (g, s) in per.items()}).fillna(0)
    a_l = [l for l, (g, _) in per.items() if g == c0]; b_l = [l for l, (g, _) in per.items() if g == c1]
    for aa in AA.index:
        a, b = np.log2(AA.loc[aa, a_l].values + 1), np.log2(AA.loc[aa, b_l].values + 1)
        diff = b.mean() - a.mean(); se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)); allv = np.concatenate([a, b]); perm = []
        for idx in itertools.combinations(range(len(allv)), len(b)):
            mk = np.zeros(len(allv), bool); mk[list(idx)] = True; perm.append(allv[mk].mean() - allv[~mk].mean())
        rows.append(dict(kind="halves_change", data=ds, aa=aa, log2_difference=diff, se=se, perm_p=(np.abs(perm) >= abs(diff) - 1e-12).mean(),
                         welch_p=ttest_ind(b, a, equal_var=False).pvalue, separated=bool(b.min() > a.max() or b.max() < a.min()), mean_per_million=AA.loc[aa].mean()))
S = pd.read_csv("TablesAndScripts/CollisionSignsPerSample_164.csv"); S = S[S.kind == "gene"]
for r in S.itertuples():
    c = np.array(str(r.control).split(), float); p_ = np.array(str(r.perturbed).split(), float); mu = c.mean()
    for i, v in enumerate(c):
        rows.append(dict(kind="sensor_sample", data=r.data, gene=r.gene.split(" (")[0], group="control", sample=i + 1, value=v - mu))
    for i, v in enumerate(p_):
        rows.append(dict(kind="sensor_sample", data=r.data, gene=r.gene.split(" (")[0], group="perturbed", sample=i + 1, value=v - mu))
Hx = pd.read_csv("HelaH2o2Expression_184.csv", low_memory=False); Hx = Hx[(Hx.kind == "gene_value") & (Hx.data == "HeLa RNA")]
SENS = ["EDF1", "GCN1", "MAP3K20", "RACK1"]
Hm = Hx[Hx.gene.isin(SENS)].groupby(["replicate", "hour"]).value.mean().reset_index().assign(gene="mean of sensors")
for g, w in pd.concat([Hx[["gene", "replicate", "hour", "value"]], Hm]).groupby("gene"):
    v = w.set_index(["replicate", "hour"]).value
    for r_ in (1, 2, 3):
        for t_ in (1, 4, 8):   # HeLa: paired to the 0-h sample of the same replicate (samples of a replicate collected the same day)
            rows.append(dict(kind="sensor_change", data="HeLa RNA", gene=g, replicate=r_, hour=t_, value=v[(r_, t_)] - v[(r_, 0)]))
R = pd.DataFrame(rows); R.to_csv("TrnaPaperV04Panels_182.csv", index=False)
P = R[R.kind == "pro_library"]; mu0 = P[P.group == "before"].value.mean()
say("(a) proline reads per million and fold over the mean before irradiation (", round(mu0), "):", "; ".join(f"{l} {v:.0f} ({v / mu0:.1f}-fold)" for l, v in zip(P.library, P.value)))
H = R[R.kind == "halves_change"].sort_values(["data", "log2_difference"])
pd.set_option("display.width", 200); say("(b) 5' halves per amino acid"); say(H[["data", "aa", "log2_difference", "se", "perm_p", "separated", "mean_per_million"]].round(3).to_string(index=False))

STYLE = '''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos (Office cloud font) if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
d = pd.read_csv("TrnaPaperV04Panels_182.csv", low_memory=False); cm = 1 / 2.54
'''
FIT = '''for _ in range(10):  # saved figure at most 10 cm wide
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
    if bb.width * 2.54 <= 10.0: break
    fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - 9.8) / 2.54, fig.get_size_inches()[1])
fig.canvas.draw()
assert not [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 7]
'''
PA = STYLE + r'''P = d[d.kind == "pro_library"].copy(); mu0 = P[P.group == "before"].value.mean(); P["fold"] = np.log2(P.value / mu0)
fig, ax = plt.subplots(figsize=(5 * cm, 5.5 * cm), layout="constrained")
for k, (g, mk, fc) in enumerate((("before", "o", "white"), ("24 h", "s", "#b2182b"))):
    v = P[P.group == g].fold.values
    ax.plot(np.full(len(v), k) + np.linspace(-0.1, 0.1, len(v)), v, mk, ms=4, mfc=fc, mec="0.3" if fc == "white" else "#b2182b", mew=0.6, zorder=3)
    ax.errorbar(k + 0.28, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="_", ms=8, color="k", lw=0.8, capsize=2)
    for x_, (lab, fv) in zip(np.full(len(v), k) + np.linspace(-0.1, 0.1, len(v)), P[P.group == g][["library", "fold"]].values):
        if g == "24 h": ax.text(x_ - 0.12, fv, f"{2 ** fv:.0f}×", ha="right", va="center", fontsize=7, color="#b2182b")
ax.axhline(0, color="0.6", lw=0.5, ls="--"); ax.set_xticks([0, 1]); ax.set_xticklabels(["before", "24 h after 5 Gy"]); ax.set_xlim(-0.5, 1.6)
ax.set_ylabel("proline tRNA reads per library," + chr(10) + "log2 fold over mean before")
ax.set_title("U251: points libraries, bars mean ± SE", loc="left", fontsize=7)
''' + FIT + '''fig.savefig("TrnaPaperV04Panels_182a.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
PB = STYLE + r'''H = d[d.kind == "halves_change"]; order = H.groupby("aa").mean_per_million.mean().sort_values(ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=(9 * cm, 8.5 * cm), layout="constrained")
for ds, off, col, lab in (("U251", -0.17, "#b2182b", "U251: 24 h after 5 Gy − before"), ("HEK293", 0.17, "#2166ac", "HEK293: Nox4 overexpression − control")):
    c = H[H.data == ds].set_index("aa").reindex(order); y = np.arange(len(order)) + off
    ax.errorbar(c.log2_difference, y, xerr=c.se, fmt="o", ms=2.8, color=col, lw=0.7, capsize=1.5, label=lab)
    for yy, (a_, r) in zip(y, c.iterrows()):
        if r.separated: ax.text(r.log2_difference + r.se + 0.1, yy, "*", va="center", color=col)
ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_yticks(range(len(order))); ax.set_yticklabels(order); ax.invert_yaxis()
ax.set_xlabel("change of 5′ tRNA halves (30–36 nt) per amino acid," + chr(10) + "log2 (per million + 1), ± SE; * groups do not overlap")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7); ax.set_ylabel("amino acid (ordered by abundance of halves)")
''' + FIT + '''fig.savefig("TrnaPaperV04Panels_182b.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
PC = STYLE + r'''S = d[d.kind == "sensor_sample"]
GENES = ["EDF1", "GCN1", "MAP3K20", "RACK1", "mean of sensors", "ZNF598", "ASCC3", "NEMF", "LTN1", "PELO", "HBS1L"]
DS = [("U251 RNA", "U251 RNA" + chr(10) + "24 h − 0 h", "#b2182b"), ("HEK293 RNA", "HEK293 RNA" + chr(10) + "Nox4 OE − ctrl", "#2166ac"),
      ("HEK293 protein", "HEK293 prot." + chr(10) + "Nox4 OE − ctrl", "#e08214")]
fig, axs = plt.subplots(1, 4, figsize=(10 * cm, 7.5 * cm), layout="constrained", sharey=True)
for ax, (ds, title, col) in zip(axs, DS):
    for k, g in enumerate(GENES):
        w = S[(S.data == ds) & (S.gene == g)]
        if not len(w): continue
        c0 = w[w.group == "control"].value.values; c1 = w[w.group == "perturbed"].value.values
        ax.plot(c0, np.full(len(c0), k) - 0.15, "o", ms=2.8, mfc="white", mec="0.35", mew=0.5)
        ax.plot(c1, np.full(len(c1), k) + 0.15, "s", ms=2.8, color=col)
        ax.errorbar(c1.mean(), k + 0.38, xerr=c1.std(ddof=1) / np.sqrt(len(c1)), fmt="|", ms=5, color="k", lw=0.7, capsize=1.5)
    ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_title(title, loc="left", fontsize=7); ax.axhline(4.5, color="0.85", lw=0.5)
ax = axs[3]; Hc = d[d.kind == "sensor_change"]   # HeLa: change against 0 h of the same replicate (other normalisation, named in the title)
for t, off, col in ((1, -0.25, "#a1d99b"), (4, 0.0, "#41ab5d"), (8, 0.25, "#006d2c")):
    for k, g in enumerate(GENES):
        v = Hc[(Hc.gene == g) & (Hc.hour == t)].value.values
        if not len(v): continue
        ax.plot(v, np.full(len(v), k + off), ".", ms=2, color=col, alpha=0.6)
        ax.errorbar(v.mean(), k + off, xerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="o", ms=2.5, color=col, lw=0.6, capsize=1, label=f"{t} h" if k == 0 else None)
ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.axhline(4.5, color="0.85", lw=0.5)
ax.set_title("HeLa RNA, H2O2" + chr(10) + "− 0 h, same replicate", loc="left", fontsize=7)
ax.legend(loc="lower left", bbox_to_anchor=(-0.1, -0.02), fontsize=7, handletextpad=0.1, labelspacing=0.2, borderaxespad=0)
axs[0].set_yticks(range(len(GENES))); axs[0].set_yticklabels(GENES); axs[0].invert_yaxis()
fig.supxlabel("log2 expression; U251, HEK293: per sample minus control mean," + chr(10) + "open control, filled perturbed, bar mean ± SE;" + chr(10) + "HeLa: each replicate minus its 0-h sample (small dots), mean ± SE", fontsize=7)
''' + FIT + '''fig.savefig("TrnaPaperV04Panels_182c.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
for letter, code, text in (("a", PA, "Proline tRNA reads per U251 library as fold over the mean before irradiation."),
                           ("b", PB, "5′ tRNA halves per amino acid, both data sets."), ("c", PC, "Collision sensors and ribosome quality-control genes per sample.")):
    exec(compile(code, "182" + letter, "exec"), {})
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
              cells=[dict(cell_type="markdown", id="m", metadata={}, source=[f"# TrnaPaperV04Panels_182{letter}" + chr(10), text + " Plots from `TrnaPaperV04Panels_182.csv`."]),
                     dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + chr(10) for l in code.strip(chr(10)).split(chr(10))])])
    json.dump(nb, open(f"TrnaPaperV04Panels_182{letter}.ipynb", "w", encoding="utf-8", newline=chr(10)), indent=1)
say("figures and notebooks written")
