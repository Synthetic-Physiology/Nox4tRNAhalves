"""168 — Batch check: do the two Ribo-seq findings with Nox4 overexpression (more empty-A-site footprints, 162/105; more tRNA reads, 166)
follow library properties that also vary between the control libraries?

Question (user 2026-10-13, "run all checks"): 066 found the three Nox4 overexpression Ribo-seq libraries more alike than the three control
libraries (possible processing batch). If a finding is a batch effect, it should go with a library property (digestion, size selection,
contaminant load, mapping, frame) and not be specific.
Per library (KS2059 Ribo-seq, XN24114034-36 Nox4 overexpression, XN24114037-39 control):
  pipeline logs (RiboSeq/KS2059RiboSeq/logs): raw reads; share of reads shorter than 18 nt after adapter removal; share of trimmed reads
  aligning to the contaminant index (rRNA, tRNA, snRNA ...); share of the remaining reads aligning to protein-coding transcripts; share of
  those that are multi-mappers; QC table: share of aligned reads in the CDS, P sites in frame 0.
  CDS read-length distribution (105): median length; shares of 18-19, 20-22, 23-25, 26-27, 28-31, 32-35, 36-45 nt; P sites in frame 0 for
  20-22 nt and for 28-31 nt reads.
  tRNA (166): tRNA reads per million trimmed reads (>= 15 nt); 5' halves per million; non-tRNA contaminant share (contaminant-aligned reads
  minus tRNA reads of >= 18 nt, per trimmed read >= 18 nt; approximate, the two alignments use different settings).
Findings tested: empty-A-site ratio (20-22 / 28-31 nt, as 162), and three variants that remove a possible denominator or digestion effect:
20-22 nt share of all CDS reads; 20-22 nt against the neighbouring 18-19 + 23-25 nt (a local excess, not a shift of the whole short tail);
in-frame 20-22 against in-frame 28-31 reads.
Tests: Nox4 overexpression minus control (log2 of shares), Welch, exact permutation p (20 assignments, min 0.1), separation without
overlap; Pearson correlation of each finding with each property over the six libraries and the sign of the slope within the three
control libraries.
Outputs: Nox4OverexpressionBatchCheck_168.csv (kind library, property_test, correlation), .log, figure _168.png with notebook.
"""
import itertools, json, os, re
import numpy as np, pandas as pd
from scipy.stats import ttest_ind, pearsonr
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A); LOGS = "Ribomodel/RiboSeq/KS2059RiboSeq"
log = open("Nox4OverexpressionBatchCheck_168.log", "w", encoding="utf-8")
LIBS = {"XN24114037": "control 1", "XN24114038": "control 2", "XN24114039": "control 3",
        "XN24114034": "Nox4 overexpression 1", "XN24114035": "Nox4 overexpression 2", "XN24114036": "Nox4 overexpression 3"}
CTRL = [l for l in LIBS.values() if l.startswith("control")]; NOX = [l for l in LIBS.values() if l.startswith("Nox4")]


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


def test(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); diff = b.mean() - a.mean(); allv = np.concatenate([a, b]); perm = []
    for idx in itertools.combinations(range(len(allv)), len(b)):
        mk = np.zeros(len(allv), bool); mk[list(idx)] = True; perm.append(allv[mk].mean() - allv[~mk].mean())
    return diff, ttest_ind(b, a, equal_var=False).pvalue, (np.abs(perm) >= abs(diff) - 1e-12).mean(), bool(b.min() > a.max() or b.max() < a.min())


qc = pd.read_csv(f"{LOGS}/results/KS2059RiboQC.tsv", sep="\t").set_index("run")
d105 = pd.read_csv("KS2059ShortFootprints_105.csv", low_memory=False)
LEN = d105[d105.kind == "length"].pivot(index="length", columns="run", values="reads"); FR = d105[d105.kind == "frame"]
P = {}
for run, lab in LIBS.items():
    cut = open(f"{LOGS}/logs/{run}.cutadapt.log").read(); con = open(f"{LOGS}/logs/{run}.contam.log").read(); ali = open(f"{LOGS}/logs/{run}.align.log").read()
    raw = int(re.search(r"Total reads processed:\s+([\d,]+)", cut).group(1).replace(",", "")); short = int(re.search(r"too short:\s+([\d,]+)", cut).group(1).replace(",", ""))
    trimmed = int(re.search(r"(\d+) reads; of these", con).group(1)); con_rate = float(re.search(r"([\d.]+)% overall", con).group(1)) / 100
    nc = int(re.search(r"(\d+) reads; of these", ali).group(1)); uni = int(re.search(r"(\d+) \([\d.]+%\) aligned exactly 1", ali).group(1))
    multi = int(re.search(r"(\d+) \([\d.]+%\) aligned >1", ali).group(1))
    t = pd.read_csv(f"TrnaFragmentsHek293_166Reads/{run}.tsv.gz", sep="\t", header=None, names=["trna", "pos", "len"])
    bt = open(f"TrnaFragmentsHek293_166Reads/{run}.bt2.log").read(); trim15 = int(re.search(r"(\d+) reads; of these", bt).group(1))
    v = LEN[run]; tot = v.sum(); cls = lambda a, b: v.loc[a:b].sum() / tot
    fr = FR[FR.run == run]; f0 = lambda lo, hi: np.average(fr[(fr.length >= lo) & (fr.length <= hi)].frame0, weights=fr[(fr.length >= lo) & (fr.length <= hi)].reads)
    inf = lambda lo, hi: (fr[(fr.length >= lo) & (fr.length <= hi)].reads * fr[(fr.length >= lo) & (fr.length <= hi)].frame0).sum()
    cum = v.cumsum() / tot
    P[lab] = {
        "raw reads (million)": raw / 1e6,
        "reads < 18 nt after adapter removal (share)": short / raw,
        "contaminant-aligned (share of trimmed reads)": con_rate,
        "non-tRNA contaminant (share of trimmed reads, approx.)": con_rate - (t.len >= 18).sum() / trimmed,
        "aligned to coding transcripts (share of non-contaminant reads)": (uni + multi) / nc,
        "multi-mappers (share of aligned)": multi / (uni + multi),
        "aligned reads in the CDS (share)": qc.loc[run, "n_in_cds"] / qc.loc[run, "n_aligned"],
        "P sites in frame 0, all lengths (%)": qc.loc[run, "frame0_pct"],
        "median CDS read length (nt)": float(cum[cum >= 0.5].index[0]),
        "CDS reads 18-19 nt (share)": cls(18, 19), "CDS reads 20-22 nt (share)": cls(20, 22), "CDS reads 23-25 nt (share)": cls(23, 25),
        "CDS reads 26-27 nt (share)": cls(26, 27), "CDS reads 28-31 nt (share)": cls(28, 31), "CDS reads 32-35 nt (share)": cls(32, 35),
        "CDS reads 36-45 nt (share)": cls(36, 45),
        "20-22 nt reads in frame 0 (share)": f0(20, 22), "28-31 nt reads in frame 0 (share)": f0(28, 31),
        # findings
        "FINDING empty A site: 20-22 / 28-31 nt": v.loc[20:22].sum() / v.loc[28:31].sum(),
        "FINDING empty A site: 20-22 nt / (18-19 + 23-25 nt)": v.loc[20:22].sum() / (v.loc[18:19].sum() + v.loc[23:25].sum()),
        "FINDING empty A site: in-frame 20-22 / in-frame 28-31": inf(20, 22) / inf(28, 31),
        "FINDING tRNA reads per million trimmed reads": 1e6 * len(t) / trim15,
        "FINDING tRNA 5' halves (30-36 nt) per million trimmed reads": 1e6 * ((t.pos <= 2) & t.len.between(30, 36)).sum() / trim15,
    }
D = pd.DataFrame(P)[CTRL + NOX]
rows = [dict(kind="library", property=k, library=l, value=D.loc[k, l]) for k in D.index for l in D.columns]
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
say("== per library"); say(D.round(4).to_string())
say("== Nox4 overexpression − control (log2 of the value; library as the unit)")
for k in D.index:
    a, b = np.log2(D.loc[k, CTRL].astype(float)), np.log2(D.loc[k, NOX].astype(float)); diff, wp, pp, sep = test(a, b)
    rows.append(dict(kind="property_test", property=k, log2_difference=diff, welch_p=wp, perm_p=pp, separated=sep))
    say(f"  {k:66s} {diff:+.3f}  Welch p {wp:.3f}  perm p {pp:.2f}  {'SEPARATED' if sep else ''}")
say("== correlation of each finding with each property (Pearson r over 6 libraries; slope sign within the 3 control libraries)")
FIND = [k for k in D.index if k.startswith("FINDING")]; PROP = [k for k in D.index if not k.startswith("FINDING")]
for f in FIND:
    say(f"-- {f}")
    for p_ in PROP:
        x, y = D.loc[p_].astype(float).values, D.loc[f].astype(float).values; r, pr = pearsonr(x, y)
        xc, yc = D.loc[p_, CTRL].astype(float).values, D.loc[f, CTRL].astype(float).values
        sc = np.polyfit(xc, yc, 1)[0] if np.ptp(xc) > 0 else np.nan
        rows.append(dict(kind="correlation", finding=f, property=p_, r=r, p=pr, control_slope_sign=np.sign(sc), same_sign_in_controls=bool(np.sign(sc) == np.sign(r))))
        if abs(r) >= 0.7:
            say(f"  r {r:+.2f} (p {pr:.3f}), control slope {'same' if np.sign(sc) == np.sign(r) else 'opposite'} sign: {p_}")
pd.DataFrame(rows).to_csv("Nox4OverexpressionBatchCheck_168.csv", index=False)

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False})
d = pd.read_csv("Nox4OverexpressionBatchCheck_168.csv"); cm = 1 / 2.54
L = d[d.kind == "library"]; T = d[d.kind == "property_test"].set_index("property")
SHOW = ["reads < 18 nt after adapter removal (share)", "contaminant-aligned (share of trimmed reads)", "non-tRNA contaminant (share of trimmed reads, approx.)",
        "aligned to coding transcripts (share of non-contaminant reads)", "multi-mappers (share of aligned)", "P sites in frame 0, all lengths (%)",
        "CDS reads 18-19 nt (share)", "CDS reads 20-22 nt (share)", "CDS reads 23-25 nt (share)", "CDS reads 28-31 nt (share)", "CDS reads 32-35 nt (share)",
        "20-22 nt reads in frame 0 (share)",
        "FINDING empty A site: 20-22 / 28-31 nt", "FINDING empty A site: 20-22 nt / (18-19 + 23-25 nt)", "FINDING empty A site: in-frame 20-22 / in-frame 28-31",
        "FINDING tRNA reads per million trimmed reads", "FINDING tRNA 5' halves (30-36 nt) per million trimmed reads"]
fig, ax = plt.subplots(figsize=(17.0 * cm, 11.0 * cm), layout="constrained")
for k, p in enumerate(SHOW):
    w = L[L.property == p]; c = w[w.library.str.startswith("control")]; n = w[w.library.str.startswith("Nox4")]; mu = np.log2(c.value).mean()
    ax.plot(np.log2(c.value) - mu, np.full(len(c), k) - 0.13, "o", ms=3, mfc="white", mec="0.35", mew=0.6)
    ax.plot(np.log2(n.value) - mu, np.full(len(n), k) + 0.13, "s", ms=3, color="#2166ac")
    r = T.loc[p]; ax.text(1.01, k, f"{r.perm_p:.2f}" + (" sep." if r.separated else ""), transform=ax.get_yaxis_transform(), va="center", fontsize=7)
ax.axvline(0, color="0.6", lw=0.5, ls="--"); ax.set_yticks(range(len(SHOW)))
import textwrap; ax.set_yticklabels([textwrap.fill(s.replace("FINDING ", "finding: "), 46) for s in SHOW]); ax.invert_yaxis()
ax.set_xlabel("value per library, log2, minus the mean of the control libraries")
ax.set_title("open circles: control libraries; filled squares: Nox4 overexpression libraries; right: exact permutation p", fontsize=7, loc="left")
for _ in range(10):  # shrink until the saved figure is at most 17.3 cm wide
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
    if bb.width * 2.54 <= 17.3: break
    fig.set_size_inches(fig.get_size_inches()[0] - (bb.width * 2.54 - 17.1) / 2.54, fig.get_size_inches()[1])
fig.canvas.draw()
rend = fig.canvas.get_renderer(); bad = []
def shown_ticklabels(x):
    out = []
    for axis, lim in ((x.xaxis, x.get_xlim()), (x.yaxis, x.get_ylim())):
        lo, hi = min(lim), max(lim)
        for tk in axis.get_major_ticks():
            if lo - 1e-9 <= tk.get_loc() <= hi + 1e-9 and tk.label1.get_visible() and tk.label1.get_text().strip(): out.append(tk.label1)
    return out
tick_all = set(); tick_shown = []
for x in fig.axes:
    for axis in (x.xaxis, x.yaxis):
        for tk in axis.get_major_ticks() + axis.get_minor_ticks(): tick_all.add(id(tk.label1)); tick_all.add(id(tk.label2))
    tick_shown += shown_ticklabels(x)
tx = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and id(t) not in tick_all] + tick_shown
for x in fig.axes:
    lg = x.get_legend()
    if lg is not None:
        lb = lg.get_window_extent(rend)
        for y in fig.axes:
            inter = lb.intersection(lb, y.get_window_extent(rend))
            if inter is not None and inter.width * inter.height > 4: bad.append(("legend over axes", x.get_title(loc="left")[:30], y.get_title(loc="left")[:30]))
bbs = [(t, t.get_window_extent(rend)) for t in tx]
for i in range(len(bbs)):
    for k in range(i + 1, len(bbs)):
        inter = bbs[i][1].intersection(bbs[i][1], bbs[k][1])
        if inter is not None and inter.width * inter.height > 6: bad.append(("text", bbs[i][0].get_text()[:25], bbs[k][0].get_text()[:25]))
print("OVERLAPS", len(bad)); [print("  ", b) for b in bad[:30]]
fig.savefig("Nox4OverexpressionBatchCheck_168.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
'''
exec(compile(PA, "168", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# Nox4OverexpressionBatchCheck_168" + chr(10), "Library properties and the two Ribo-seq findings with Nox4 overexpression, per library. Plots from `Nox4OverexpressionBatchCheck_168.csv`."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + chr(10) for l in PA.strip(chr(10)).split(chr(10))])])
json.dump(nb, open("Nox4OverexpressionBatchCheck_168.ipynb", "w", encoding="utf-8", newline=chr(10)), indent=1)
say("figure and notebook written")
