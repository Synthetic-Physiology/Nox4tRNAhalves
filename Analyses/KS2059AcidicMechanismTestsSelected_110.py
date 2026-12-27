"""110 — Nox4 (KS2059): where along the ribosome do acidic residues act, do basic residues mirror them, and do ribosomes drop off after acidic stretches?

Why (user 2026-10-08, after 109): two candidate mechanisms for "acidic stretches faster with Nox4" make different predictions.
  Nascent-chain mechanisms (acidic chains destabilise the ribosome, Chadani et al. 2022; electrostatics in the exit tunnel, uL4 oxidised in 109)
  need the residue already in the nascent chain, i.e. upstream of the P site, in the tunnel (about 30 residues).
  Decoding or mRNA mechanisms act at the A site or downstream.
  Electrostatics predicts a mirror image for lysine + arginine (K + R). Destabilisation predicts more drop-off after acidic stretches.
  101 found for KS2059: D + E at i+1..i+5 +0.020 per residue (gene bootstrap p < 0.002), i−5..i +0.005 (p 0.30); no N-terminal difference (p 0.83).
Data: per codon the change of the log2 elongation rate (λ), Nox4 − control (087, mean of starts, resolution 1), codons 6 to the last 6, capture regions
  out (as 101); drop-off per 10-codon block (087, control and Nox4).
(A) Position: change ~ counts of D + E (and, separately, K + R; and both together) in five windows relative to the P site (i):
    tunnel far i−30..i−11, tunnel near i−10..i−1, P site i, A site i+1, downstream i+2..i+6; least squares with the gene mean removed; 95 % intervals
    and two-sided p from a gene bootstrap (1,000 resamples of genes). Codons with fewer than 30 codons upstream are left out.
(B) Drop-off: per 10-codon block the change of drop-off (Nox4 − control) against the D + E count in the block and in the 30 codons before it (the
    nascent chain in the tunnel), gene mean removed, gene bootstrap; the same for K + R.
Outputs: KS2059AcidicMechanismTestsSelected_110.csv, figure _110a with notebook.
"""
import json, os
import numpy as np, pandas as pd
os.chdir("Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"); rng = np.random.default_rng(110)
src = open("AcidicSlowingTestsSelected_101.py", encoding="utf-8").read().split("rows = []; T = {}")[0]
exec(src)
n = "KS2059"; p = pos[n]; rows = []
csx = {(r.gene, c) for r in cap[n].itertuples() for c in range(int(r.start), int(r.end) + 1)}
p = p[p.gene.map(lambda g: (n, g) in aa)].copy()
p = p[[(g, i) not in csx and 30 <= i < len(aa[(n, g)]) - 7 for g, i in zip(p.gene, p.start)]].reset_index(drop=True)
WIN = {"tunnel far (i−30..i−11)": (-30, -10), "tunnel near (i−10..i−1)": (-10, 0), "P site (i)": (0, 1), "A site (i+1)": (1, 2), "downstream (i+2..i+6)": (2, 7)}
for res, lab in ((["D", "E"], "DE"), (["K", "R"], "KR")):
    for w, (a0, a1) in WIN.items():
        p[f"{lab}|{w}"] = [np.isin(aa[(n, g)][i + a0:i + a1], res).sum() for g, i in zip(p.gene, p.start)]
genes = p.gene.unique(); gi = {g: np.where(p.gene.values == g)[0] for g in genes}
yc = (p.difference - p.difference.groupby(p.gene).transform("mean")).values

def fit(cols, y, grp_index, label):
    X = p[cols].astype(float); Xc = (X - X.groupby(p.gene).transform("mean")).values
    beta = np.linalg.lstsq(Xc, y, rcond=None)[0]; bb = []
    for _ in range(1000):
        idx = np.concatenate([grp_index[g] for g in rng.choice(list(grp_index), len(grp_index), replace=True)])
        bb.append(np.linalg.lstsq(Xc[idx], y[idx], rcond=None)[0])
    bb = np.array(bb)
    for k, c in enumerate(cols):
        rows.append(dict(kind="position", model=label, residues=c.split("|")[0], window=c.split("|")[1], n=len(y), slope=beta[k], lo=np.percentile(bb[:, k], 2.5),
                         hi=np.percentile(bb[:, k], 97.5), p=max(2 * min((bb[:, k] >= 0).mean(), (bb[:, k] <= 0).mean()), 1 / 1000)))

de = [c for c in p.columns if c.startswith("DE|")]; kr = [c for c in p.columns if c.startswith("KR|")]
fit(de, yc, gi, "D + E alone"); fit(kr, yc, gi, "K + R alone"); fit(de + kr, yc, gi, "D + E and K + R together")

k87 = pd.read_csv("KS2059LocalChangeSelected_087.csv", low_memory=False)
d = k87[(k87.kind == "position") & (k87.determinant == "drop-off")][["gene", "start", "end", "control", "nox4"]].copy()
d = d[d.gene.map(lambda g: (n, g) in aa)]; d[["start", "end"]] = d[["start", "end"]].astype(int)
d = d[[e < len(aa[(n, g)]) for g, e in zip(d.gene, d.end)]].reset_index(drop=True)
d["dd"] = d.nox4 - d.control
for res, lab in ((["D", "E"], "DE"), (["K", "R"], "KR")):
    d[f"{lab}|in block"] = [np.isin(aa[(n, g)][s:e + 1], res).sum() for g, s, e in zip(d.gene, d.start, d.end)]
    d[f"{lab}|30 codons before"] = [np.isin(aa[(n, g)][max(0, s - 30):s], res).sum() for g, s in zip(d.gene, d.start)]
d = d[d.groupby("gene").dd.transform(lambda x: x.abs().sum() > 0)].reset_index(drop=True)
dg = d.gene.unique(); dgi = {g: np.where(d.gene.values == g)[0] for g in dg}
ycd = (d.dd - d.dd.groupby(d.gene).transform("mean")).values
pp_ = p; p = d
fit(["DE|in block", "DE|30 codons before", "KR|in block", "KR|30 codons before"], ycd, dgi, "drop-off per 10-codon block")
p = pp_
for r in rows:
    if r["model"] == "drop-off per 10-codon block":
        r["kind"] = "drop-off"; r["n_genes"] = len(dg)
    else:
        r["n_genes"] = len(genes)
R = pd.DataFrame(rows)
R.to_csv("KS2059AcidicMechanismTestsSelected_110.csv", index=False)
pd.set_option("display.width", 250); print(R[["kind", "model", "residues", "window", "n", "n_genes", "slope", "lo", "hi", "p"]].round(4).to_string(index=False))

PA = r'''
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.titlesize": 7})
d = pd.read_csv("KS2059AcidicMechanismTestsSelected_110.csv"); cm = 1 / 2.54
fig, ax = plt.subplots(1, 2, figsize=(10 * cm, 5.5 * cm), gridspec_kw=dict(width_ratios=[1.6, 1]))
v = d[d.model == "D + E and K + R together"]; wins = list(dict.fromkeys(v.window)); x = np.arange(len(wins))
for j, (res, col, lab) in enumerate((("DE", "C3", "Asp + Glu"), ("KR", "C0", "Lys + Arg"))):
    w = v[v.residues == res].set_index("window").reindex(wins)
    ax[0].errorbar(x + (j - 0.5) * 0.25, w.slope, yerr=[w.slope - w.lo, w.hi - w.slope], fmt="o", ms=3, lw=0.8, color=col, label=lab)
ax[0].axhline(0, color="0.7", lw=0.5); ax[0].set_xticks(x); ax[0].set_xticklabels([s.replace(" (", "\n(") for s in wins], fontsize=5.5)
ax[0].set_ylabel("change of log2 λ per residue\n(Nox4 − control)"); ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
ax[0].text(-0.2, 1.12, "a", transform=ax[0].transAxes, fontsize=9, fontweight="bold")
w = d[d.kind == "drop-off"]; x = np.arange(len(w))
ax[1].errorbar(x, w.slope, yerr=[w.slope - w.lo, w.hi - w.slope], fmt="o", ms=3, lw=0.8, color="k")
ax[1].axhline(0, color="0.7", lw=0.5); ax[1].set_xticks(x)
ax[1].set_xticklabels([f"{'D+E' if r == 'DE' else 'K+R'}\n{wd.replace('30 codons before', '30 before')}" for r, wd in zip(w.residues, w.window)], fontsize=5.5)
ax[1].set_ylabel("change of drop-off per residue\n(10-codon block)"); ax[1].set_title("drop-off", loc="left")
ax[1].text(-0.35, 1.12, "b", transform=ax[1].transAxes, fontsize=9, fontweight="bold")
fig.tight_layout(); fig.savefig("KS2059AcidicMechanismTestsSelected_110a.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
'''
exec(compile(PA, "a", "exec"), {})
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
          cells=[dict(cell_type="markdown", id="m", metadata={}, source=["# KS2059AcidicMechanismTestsSelected_110a\n", "Nox4: change of log2 λ per Asp/Glu and per Lys/Arg residue in windows relative to the P site (i), and change of drop-off per residue; 95 % gene-bootstrap intervals. Plots from `KS2059AcidicMechanismTestsSelected_110.csv` (made by `KS2059AcidicMechanismTestsSelected_110.py`)."]),
                 dict(cell_type="code", id="c", metadata={}, execution_count=None, outputs=[], source=[l + "\n" for l in PA.strip("\n").split("\n")])])
json.dump(nb, open("KS2059AcidicMechanismTestsSelected_110a.ipynb", "w", encoding="utf-8", newline="\n"), indent=1)
print("figure and notebook written")
