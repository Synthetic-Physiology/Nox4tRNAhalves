"""203 — Share of collided ribosomes per mRNA, control against treated, over mRNA length, in all three data sets.

Why (user 2026-12-26): "The H2O2 treatment and Nox4 overexpression have more collided ribosomes, but less collision detectors and
reactors. Is that right?" A first check (all mRNAs together) gave more collided ribosomes after H2O2, slightly fewer with Nox4
overexpression and no change after irradiation. User: "Can you make a figure for the collision control vs. treated over mRNA length?
With standard error please."
Measure: collided share of one fit = 1 - simulated monosome ribosomes / all simulated ribosomes (the measure of 145 and 199); per gene
and condition the mean over replicates and the two starts. HEK293 (control, Nox4 overexpression) and U251 (control, 24 h after 5 Gy):
the 300 random mRNAs, per-fit values read from TablesAndScripts/FitQualityRandom_145.csv (set Random). HeLa (control = 0 h, 1 h and
8 h after 60 uM H2O2): computed here from HelaPerCodonFit_199Fits, the 294 of 300 mRNAs with all 18 fits (preliminary).
Length: coding sequence in codons. Common bin edges for all three data sets: the quintiles of the pooled 894 mRNAs.
Per bin: mean collided share +- SE over genes per condition (kind bin), and the per-gene difference treated - control, mean +- SE,
Wilcoxon signed-rank p (kind diff); all lengths together in bin "all". Per gene values: kind gene.
Writes CollidedShareByLength_203.csv / .log and the notebooks CollidedShareByLength_203a.ipynb (levels) and _203b.ipynb (difference),
which plot from the csv and are executed here.
Run: python TablesAndScripts/CollidedShareByLength_203.py (in Nox4tRNAAnalyses).
"""
import glob, os, re, subprocess, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
import nbformat as nbf
from scipy.stats import wilcoxon

A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
PAT = r"(.+)_(HeLa_\d+h)_rep(\d)_s(\d)$"


def one(f):
    tag = os.path.basename(f)[:-4]; g, grp, rep, s = re.match(PAT, tag).groups()
    d = pd.read_csv(f, low_memory=False, usecols=["kind", "sim_mono", "sim_total"]); p = d[d.kind == "params"]
    return dict(gene=g, group=grp, replicate=int(rep), start=int(s), codons=len(p), collided=1 - p.sim_mono.sum() / p.sim_total.sum())


if __name__ == "__main__":
    os.chdir(A); log = open("CollidedShareByLength_203.log", "a" if "--plots" in sys.argv else "w", encoding="utf-8")   # --plots keeps the compute log (user 2026-12-26, V05f rules)
    def say(*a):
        s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()
    R = None
    if "--plots" in sys.argv:   # notebooks only, from the existing csv (user 2026-12-26, V05f rules)
        pass
    else:
     fl = [f for f in glob.glob(f"{A}/HelaPerCodonFit_199Fits/*.csv") if re.match(PAT, os.path.basename(f)[:-4])]
     with Pool(12) as pool:
         H = pd.DataFrame(pool.map(one, fl, chunksize=8))
     n = H.groupby("gene").size(); H = H[H.gene.isin(n[n == 18].index)]
     H["data"] = "HeLa"; H["condition"] = H.group.map({"HeLa_0h": "ctl", "HeLa_1h": "1 h", "HeLa_8h": "8 h"})
     F = pd.read_csv(f"{A}/TablesAndScripts/FitQualityRandom_145.csv"); F = F[(F.kind == "fit") & (F.set == "Random")].copy()
     F["data"] = F.cell
     F["condition"] = F.group.map({"HEK_control": "ctl", "HEK_Nox4": "Nox4 OE", "U251_T0": "ctl", "U251_T24": "24 h"})
     X = pd.concat([F[["data", "gene", "condition", "codons", "collided"]], H[["data", "gene", "condition", "codons", "collided"]]])
     G = X.groupby(["data", "gene", "condition"]).agg(codons=("codons", "first"), collided=("collided", "mean"), fits=("collided", "size")).reset_index()
     say("fits per data set and condition:", X.groupby(["data", "condition"]).size().to_dict())
     say("genes per data set:", G.groupby("data").gene.nunique().to_dict())
     L = G.drop_duplicates(["data", "gene"]).codons
     edges = np.quantile(L, [0, 0.2, 0.4, 0.6, 0.8, 1.0]); edges[0] -= 1; edges[-1] += 1
     labs = [f"{int(round(edges[0] + 1))}\u2013{int(round(edges[1]))}"] + [f"{int(round(edges[i]))}\u2013{int(round(edges[i + 1]))}" for i in range(1, 4)] \
         + [f"{int(round(edges[4]))}\u2013{int(round(edges[5] - 1))}"]
     G["bin"] = pd.cut(G.codons, edges, labels=labs).astype(str)
     say("common bin edges (codons, quintiles of the pooled", len(L), "mRNAs):", [int(round(e)) for e in edges])
     rows = [dict(kind="gene", **r) for r in G.to_dict("records")]
     PAIRS = {"HEK293": ["Nox4 OE"], "HeLa": ["1 h", "8 h"], "U251": ["24 h"]}
     for data, treats in PAIRS.items():
         g = G[G.data == data]
         for b in labs + ["all"]:
             gb = g if b == "all" else g[g.bin == b]
             for cond in ["ctl"] + treats:
                 v = gb[gb.condition == cond].collided.to_numpy()
                 rows.append(dict(kind="bin", data=data, bin=b, condition=cond, n=len(v), mean=v.mean(), se=v.std(ddof=1) / np.sqrt(len(v)),
                                  codons_median=gb[gb.condition == cond].codons.median()))
             w = gb.pivot(index="gene", columns="condition", values="collided")
             for t in treats:
                 dd = (w[t] - w["ctl"]).dropna().to_numpy()
                 p = wilcoxon(dd).pvalue if len(dd) >= 6 else np.nan
                 rows.append(dict(kind="diff", data=data, bin=b, condition=t, n=len(dd), mean=dd.mean(), se=dd.std(ddof=1) / np.sqrt(len(dd)),
                                  median=np.median(dd), share_higher=np.mean(dd > 0), p_wilcoxon=p))
                 say(f"{data:7s} {t:8s} {b:10s} n {len(dd):3d}  ctl {w['ctl'].mean():.3f}  treated {w[t].mean():.3f}  "
                     f"diff {dd.mean():+.4f} +- {dd.std(ddof=1) / np.sqrt(len(dd)):.4f} (SE)  higher {np.mean(dd > 0) * 100:3.0f} %  Wilcoxon p {p:.2g}")
     R = pd.DataFrame(rows); R.to_csv("CollidedShareByLength_203.csv", index=False)
     say("written CollidedShareByLength_203.csv", R.shape, "bins:", labs)

    HEAD = r'''import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import glob, os; from matplotlib import font_manager; [font_manager.fontManager.addfont(f_) for f_ in glob.glob(os.path.expandvars("$LOCALAPPDATA/Microsoft/FontCache/4/CloudFonts/Aptos/*.ttf"))]  # Aptos if present, else Arial
plt.rcParams.update({"font.family": ["Aptos", "Arial"], "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "lines.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
cm = 1 / 2.54
D = pd.read_csv("CollidedShareByLength_203.csv", low_memory=False)
HEK, U251, H1, H8 = "#2166ac", "#b2182b", "#a1d99b", "#006d2c"
# four lanes, one per cell line and treatment, no "prelim." (user 2026-12-26, V05f rules)
COLS = (("HEK293" + chr(10) + "Nox4 OE", "HEK293", [("Nox4 OE", HEK)]), ("HeLa" + chr(10) + "H\u2082O\u2082 1 h", "HeLa", [("1 h", H1)]),
        ("HeLa" + chr(10) + "H\u2082O\u2082 8 h", "HeLa", [("8 h", H8)]), ("U251" + chr(10) + "5 Gy", "U251", [("24 h", U251)]))
def mkf(col, filled):
    return dict(mfc=col if filled else "white", mec="0.2" if col == H1 else col, mew=0.6)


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


def bins():
    b = D[(D.kind == "bin") & (D.bin != "all")]
    return sorted(b.bin.unique(), key=lambda s: int(s.split("\u2013")[0]))
'''
    LEVELS = r'''
# V05f rules (user 2026-12-26): four lanes, shared x label, the one key of Figure S7 on top (covers 203b: filled p < 0.05, open not significant)
B = bins(); x = np.arange(len(B))
fig, axs = plt.subplots(1, 4, figsize=(9.8 * cm, 5.4 * cm), layout="constrained", sharey=True)
for a, (title, data, treats) in zip(axs, COLS):
    w = D[(D.kind == "bin") & (D.data == data)].set_index(["condition", "bin"])
    series = [("ctl", "o", "white", "0.35")] + [(t, "s", c, "0.2" if c == H1 else c) for t, c in treats]
    for k, (cond, mk, fc, ec) in enumerate(series):
        v = w.loc[cond].reindex(B); off = (k - 0.5) * 0.3
        a.errorbar(x + off, v["mean"], yerr=v.se, fmt=mk, ms=2.8, mfc=fc, mec=ec, color=ec, ecolor=fc if mk == "s" else ec, lw=0.6, capsize=1.0, mew=0.6)
    a.set_xticks(x); a.set_xticklabels(B, rotation=90); a.set_xlim(-0.5, len(B) - 0.5); a.set_title(title, fontsize=7)
fig.supxlabel("mRNA length (codons)", fontsize=7)
axs[0].set_ylabel("collided ribosomes, share" + chr(10) + "per mRNA (mean \u00b1 SE)")
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=2.8, mfc="white", mec="0.35", label="ctl"), Line2D([], [], marker="s", ls="", ms=2.8, color="0.35", label="treated"),
                    Line2D([], [], marker="o", ls="", ms=2.8, color="0.35", label="p < 0.05"), Line2D([], [], marker="o", ls="", ms=2.8, mfc="white", mec="0.35", label="not significant")],
           loc="outside upper center", ncol=4, fontsize=7, handletextpad=0.1, columnspacing=1.0)
finish(fig, "CollidedShareByLength_203a")
'''
    DIFF = r'''
# V05f rules (user 2026-12-26): four lanes, shared x label, no key; filled = Wilcoxon p < 0.05 over mRNAs, open = not significant
B = bins(); x = np.arange(len(B))
fig, axs = plt.subplots(1, 4, figsize=(9.8 * cm, 5.0 * cm), layout="constrained", sharey=True)
for a, (title, data, treats) in zip(axs, COLS):
    w = D[(D.kind == "diff") & (D.data == data)].set_index(["condition", "bin"])
    a.axhline(0, color="0.5", lw=0.5, ls="--")
    for t, c in treats:
        v = w.loc[t].reindex(B)
        for xx, m_, se_, p_ in zip(x, v["mean"], v.se, v.p_wilcoxon):
            a.errorbar(xx, m_, yerr=se_, fmt="o", ms=2.8, color=c, ecolor=c, lw=0.6, capsize=1.0, **mkf(c, p_ < 0.05))
    a.set_xticks(x); a.set_xticklabels(B, rotation=90); a.set_xlim(-0.5, len(B) - 0.5); a.set_title(title, fontsize=7)
fig.supxlabel("mRNA length (codons)", fontsize=7)
axs[0].set_ylabel("collided share, treated \u2212 ctl" + chr(10) + "per mRNA (mean \u00b1 SE)")
finish(fig, "CollidedShareByLength_203b")
'''
    DESC = {"a": ("Share of collided ribosomes per mRNA in five length bins (quintiles of all 894 mRNAs), mean ± SE over the mRNAs of a bin; open circles ctl, filled squares treated.", LEVELS),
            "b": ("Per-mRNA difference treated − control of the collided share in the same length bins, mean ± SE over the mRNAs of a bin.", DIFF)}
    for k, (txt, code) in DESC.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(f"# CollidedShareByLength_203{k}\n{txt} Collided share of a fit = 1 − simulated monosome ribosomes / all simulated ribosomes; per mRNA the mean over replicates and the two starts. HEK293 (Nox4 overexpression) and U251 (24 h after 5 Gy): 300 random mRNAs; HeLa 1 h and 8 h after 60 µM H₂O₂: the random mRNAs with all 18 fits. Plots from `CollidedShareByLength_203.csv` (analysis 203)."),
                    nbf.v4.new_code_cell(HEAD + code)]
        fn = f"CollidedShareByLength_203{k}.ipynb"; nbf.write(nb, fn)
        r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", fn], capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = nbf.read(fn, as_version=4).cells[1].get("outputs", [])
        t = " ".join(o.get("text", "") for o in out if o.get("output_type") == "stream").strip()
        err = [o for o in out if o.get("output_type") == "error"]
        say(fn, "OK" if r.returncode == 0 and not err else "FAILED", t, (err[0]["evalue"] if err else r.stderr[-800:] if r.returncode else ""))
