"""128: random mRNA sets for both cell lines, chosen by the identical method; the per-codon fits then find the changes.

Why (user decision 2026-10-09, supersedes the matched control design of 124): U251 and HEK293 get mRNA sets chosen by the same
rule, without any selection on a profile change. The fits are the same as in production (073 for U251, 085 run ProductionK89 for
HEK293).
Steps, identical for U251 and HEK293:
1. Eligible pool: the pool rule of KS2059ProfileChangeTwoReplicates_059b.py on each cell line's own compared conditions:
   principal transcript with complete CDS, >= 100 codons, minimum over the replicates of one condition of the footprints per
   codon (codons 16..n-2) >= 1 in at least one condition. U251: T0 and T24 of GSE141013 (006 profiles; as
   U251SelectionHekRule_127.py, pool 5,015); HEK293: control and Nox4 of KS2059 (047 profiles; pool 2,118).
2. Fittability (rules of KS2059FitInputs_083.py, for both): all fitted profiles present (U251 T0 rep 1-2, T24 rep 1-3; HEK293
   control and Nox4 rep 1-3); unusable ribosome load = replication-dependent histone (083 name pattern) or no RNA coverage
   (ribosome load per RNA coverage (RpfRNA_cov) missing in any fitted profile); ribosome target above full packing = median over
   the fitted profiles of the ribosome scale (k) x RpfRNA_cov / ((codons - 1) / 10) > 1. Each cell line keeps its own production
   load and k: U251 RpfRNA_cov of 039 (no GC3 correction) with k 6.2, computed here with the 083 formula (the U251 production
   never applied these exclusions; they are applied now); HEK293 the 083 code itself (GC3-corrected load, k 8.9), run on the
   whole pool.
3. Draw: 300 mRNAs per cell line uniformly at random without replacement from the sorted eligible, fittable pool (numpy
   default_rng(128), U251 drawn first). No matching, no stratification.
4. Reuse: a drawn gene with complete production fits (U251: all 10 in Gse141013PerCodonFit_073ProductionFits; HEK293: all 12 in
   KS2059PerCodonFit_085ProductionK89Fits) is reused only if its inputs in the new build equal the production inputs exactly
   (U251: drop-off rows of 072 and capture peaks of 074; HEK293: profile rows of 083 and common capture set; profiles and the U251
   load come from the same genome-wide files) and the settings recorded in every production fit log equal the 128 settings.
5. Inputs by the production scripts (RandomControlGenes_124Builders: 069, 072, 074 for U251; 083 for HEK293), task files of the
   non-reused genes (longest gene first; U251 genes over 2,500 codons on 4-node workers), cluster scripts generated from the 124
   scripts with the 128 names, cost from the production logs.
6. Comparison of the drawn sets with their eligible pools (medians, Mann-Whitney U test): the draw is random.
Outputs: RandomSetBothCellLines_128.csv (kind gene: one row per pool gene; kind comparison; kind reusecheck; kind cost),
RandomSetBothCellLines_128.log, gene lists RandomSetBothCellLines_128U251.txt / ...Hek293.txt (the 300 drawn, sorted), inputs
RandomSetBothCellLines_128U251Inputs*.csv, RandomSetBothCellLines_128Hek293Inputs.csv, ...InputsPeakSet.csv,
RandomSetBothCellLines_128Hek293Pool.csv (083 code on the HEK293 pool), fit code RandomSetBothCellLines_128Hek293Fit.py, task
files, worker/submit/release/status scripts.
"""
import os, re, sys, glob, hashlib
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"
sys.path.insert(0, A)
from RandomControlGenes_124Builders import build_u251, build_hek, md5, compare

P = "RandomSetBothCellLines_128"; OUT = f"{A}/{P}"
SEED, NDRAW, SKIP, NLONG = 128, 300, 16, 2500
HIST = re.compile(r"^H(1|2A|2B|3|4)C\d|^H1-[0-5]$|^H3-7$")                  # 083 pattern
LINES = {"U251": dict(k=6.2, groups=[("U251_T0", (1, 2)), ("U251_T24", (1, 2, 3))], conds=("T0", "T24"),
                      prodfits="Gse141013PerCodonFit_073ProductionFits", prodgenes="Gse141013PerCodonFit_067Genes.txt"),
         "HEK293": dict(k=8.9, groups=[("HEK_control", (1, 2, 3)), ("HEK_Nox4", (1, 2, 3))], conds=("control", "Nox4"),
                        prodfits="KS2059PerCodonFit_085ProductionK89Fits", prodgenes="KS2059PerCodonFit_083Genes.txt")}
SET = dict(NSD067="0.2", NIT067="60", NTRAJ067="256", LIK067="poisson", DCAP067="on", CHXF067="1.5", PATIENCE067="3", THR067="1.6",
           DROP067="value", DGRID067="10", REGION067="all", PEAKX067="4", UPWIN067="30", STOPTOL067="0.02", REUSE067="3", CKPT067="on",
           MPI067="on", DVMODE067="body", LAMMIN067="0.01", LAMMAX067="5", TUNIT067="dwell", COLL067="none", COLLSD067="0.693", UNITMIN067="10")
PRODFILES = {"U251": dict(K067="6.2", DSTART067="file:Gse141013DropoffTotal_072.csv", CAPTURE067="file:Gse141013PeakCheckSelected_074.csv"),
             "HEK293": dict(K067="8.9", DSTART067="file:KS2059FitInputs_083.csv", CAPTURE067="file:KS2059PeakSet_083.csv")}
log = open(f"{OUT}.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


def pool_rule(p, conds):
    """059b pool rule on the given conditions (p: profiles of one cell line, principal_complete, all replicates)."""
    q = p[p.principal_complete & (p.n_codons >= 100) & p.timepoint.isin(conds)].copy()
    q["fpc"] = [np.asarray(v.split(","), float)[SKIP:-1].sum() for v in q.rawRPF_codon_profile] / (q.n_codons - 1 - SKIP)
    mn = q.pivot_table(index="gene", columns="timepoint", values="fpc", aggfunc="min")
    return sorted(mn.index[(mn >= 1).any(axis=1)])


def per_gene(p, groups):
    """codons (sense), mean footprints per codon (16..n-2) over the fitted profiles, number of fitted profiles, median TPM."""
    want = {(g, r) for g, reps in groups for r in reps}; rows = {}
    for g, grp, rep, v, tpm in zip(p.gene, p.group, p.replicate, p.rawRPF_codon_profile, p.RNA_TPM):
        if (grp, int(rep)) in want:
            x = np.asarray(v.split(","), float)[:-1]; rows.setdefault(g, []).append((len(x), x[SKIP:len(x) - 1].mean(), tpm))
    return pd.DataFrame([dict(gene=g, codons=v[0][0], fp_per_codon=float(np.mean([b for _, b, _ in v])), profiles=len(v),
                              tpm=float(np.median([c for _, _, c in v]))) for g, v in rows.items()]).set_index("gene")


genetab, comp, reuse_rows = [], [], []
drawn, info = {}, {}
rng = np.random.default_rng(SEED)

# ---------------- U251: pool, fittability (083 rules with the U251 load and k 6.2), draw
L = LINES["U251"]
p = pd.read_csv(f"{A}/Retired001To035/Gse141013GenomeProfiles_006.csv.gz",
                usecols=["gene", "principal_complete", "n_codons", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile", "RNA_TPM"])
p = p[p.cell_line == "U251"]; p["group"] = "U251_" + p.timepoint
poolU = pool_rule(p, L["conds"])
dU = per_gene(p[p.principal_complete & p.gene.isin(poolU)], L["groups"])
t39 = pd.read_csv(f"{A}/Gse141013GroupTables_039.csv", usecols=["gene", "cell_line", "timepoint", "replicate", "RpfRNA_cov"])
t39 = t39[(t39.cell_line == "U251") & t39.gene.isin(poolU)]
t39 = t39[[(f"U251_{t}", int(r)) in {(g, r_) for g, rs in L["groups"] for r_ in rs} for t, r in zip(t39.timepoint, t39.replicate)]]
ld = t39.groupby("gene").RpfRNA_cov.agg(list)
U = pd.DataFrame(index=poolU); U["cell_line"] = "U251"; U = U.join(dU)
U["profiles"] = U.profiles.fillna(0).astype(int)
U["histone"] = [bool(HIST.match(g)) for g in U.index]
U["nocov"] = [g not in ld.index or len(ld[g]) < 5 or not np.all(np.isfinite(ld[g])) for g in U.index]
U["packing_median"] = [float(np.median([L["k"] * v / ((U.codons[g] - 1) / 10) for v in ld[g]])) if g in ld.index and not U.nocov[g] else np.nan for g in U.index]
U["exclusion"] = ["missing fitted profile" if U.profiles[g] < 5 else
                  ("unusable load: replication-dependent histone (no poly(A))" if U.histone[g] else
                   ("unusable load: no RNA coverage" if U.nocov[g] else ("ribosome target above full packing" if U.packing_median[g] > 1 else "")))
                  for g in U.index]
assert len(poolU) == 5015, f"U251 pool {len(poolU)} differs from 127 (5,015)"
prodU = set(open(f"{A}/{L['prodgenes']}").read().split())
eligU = sorted(U.index[U.exclusion == ""])
say(f"U251: pool (059b rule, T0 and T24) {len(poolU)} genes (= 127); exclusions: " +
    ", ".join(f"{k} {v}" for k, v in U.exclusion[U.exclusion != ""].value_counts().items()) + f"; eligible and fittable {len(eligU)}")
say(f"U251: the production (073) never applied these exclusions; of the 292 production genes {len(prodU & set(poolU))} are in the pool, and "
    f"{sorted(g for g in prodU & set(poolU) if U.exclusion[g] != '')} of them would now be excluded; production genes outside the pool {len(prodU - set(poolU))}")
dr = sorted(rng.choice(eligU, NDRAW, replace=False)); drawn["U251"] = dr

# ---------------- HEK293: pool, 083 code on the whole pool, draw
L = LINES["HEK293"]
ph = pd.read_csv(f"{A}/KS2059GenomeProfiles_047.csv.gz", usecols=["gene", "principal_complete", "n_codons", "timepoint", "replicate", "rawRPF_codon_profile", "RNA_TPM"])
ph["group"] = "HEK_" + ph.timepoint
poolH = pool_rule(ph, L["conds"])
assert set(poolH) == set(pd.read_csv(f"{A}/KS2059ChangedSets_059.csv").gene), "HEK293 pool differs from 059"
dH = per_gene(ph[ph.principal_complete & ph.gene.isin(poolH)], L["groups"])
build_hek(poolH, f"{A}/{P}Hek293Pool", f"{A}/{P}Hek293PoolGenes.txt")
tmp = os.environ.get("TEMP", A)
os.replace(f"{A}/{P}Hek293PoolPeakSet.csv", f"{tmp}/RandomSetBothCellLines128Hek293PoolPeakSet.csv")    # large; the drawn genes get their own
pt = pd.read_csv(f"{A}/{P}Hek293Pool.csv", low_memory=False); pt = pt[pt.kind == "profile"]
H = pd.DataFrame(index=poolH); H["cell_line"] = "HEK293"; H = H.join(dH)
H["profiles"] = H.profiles.fillna(0).astype(int)
H["packing_median"] = pt.groupby("gene").packing.median()
ex = pt.groupby("gene").exclusion.first().fillna("")
H["exclusion"] = ["missing fitted profile" if H.profiles[g] < 6 else ex.get(g, "no load row") for g in H.index]
eligH = sorted(H.index[H.exclusion == ""])
prodH = set(open(f"{A}/{L['prodgenes']}").read().split())
say(f"HEK293: pool (059b rule, control and Nox4) {len(poolH)} genes (= 059); exclusions (083 code): " +
    ", ".join(f"{k} {v}" for k, v in H.exclusion[H.exclusion != ""].value_counts().items()) + f"; eligible and fittable {len(eligH)} "
    f"(the 327 production genes all eligible: {prodH <= set(eligH)})")
dr = sorted(rng.choice(eligH, NDRAW, replace=False)); drawn["HEK293"] = dr

for line, tab in (("U251", U), ("HEK293", H)):
    tab["eligible"] = True; tab["fittable"] = tab.exclusion == ""; tab["drawn"] = tab.index.isin(drawn[line])
    tab["production_gene"] = tab.index.isin(prodU if line == "U251" else prodH)
    info[line] = tab
    name = "U251" if line == "U251" else "Hek293"
    open(f"{OUT}{name}.txt", "w", newline="\n").write("\n".join(drawn[line]) + "\n")
    el = tab[tab.fittable]; d = tab[tab.drawn]
    for v, lab in (("codons", "CDS length (codons)"), ("fp_per_codon", "footprints per codon"), ("tpm", "RNA (TPM, median over profiles)")):
        pmw = mannwhitneyu(d[v], el[v], alternative="two-sided").pvalue
        comp.append(dict(kind="comparison", cell_line=line, variable=v, n_drawn=len(d), n_pool=len(el), median_drawn=d[v].median(),
                         q25_drawn=d[v].quantile(.25), q75_drawn=d[v].quantile(.75), median_pool=el[v].median(), q25_pool=el[v].quantile(.25),
                         q75_pool=el[v].quantile(.75), mannwhitney_p=pmw))
        say(f"{line} {lab}: drawn median {d[v].median():.2f} ({d[v].quantile(.25):.2f}-{d[v].quantile(.75):.2f}), eligible pool "
            f"{el[v].median():.2f} ({el[v].quantile(.25):.2f}-{el[v].quantile(.75):.2f}); Mann-Whitney p {pmw:.2f}")
    say(f"{line}: drawn {len(d)}; of them production genes {int(d.production_gene.sum())}; over {NLONG} codons {int((d.codons + 1 > NLONG).sum())}")

# ---------------- inputs for the drawn genes (production code)
build_u251(f"{OUT}U251.txt", f"{A}/{P}U251Inputs")
build_hek(drawn["HEK293"], f"{A}/{P}Hek293Inputs", f"{tmp}/RandomSetBothCellLines128Hek293FitGenes.txt")
assert open(f"{tmp}/RandomSetBothCellLines128Hek293FitGenes.txt").read().split() == drawn["HEK293"], "083 excluded a drawn HEK293 gene"

# ---------------- reuse check
def settings_of(logf):
    first = next((l for l in open(logf, encoding="utf-8", errors="ignore") if " settings: " in l), "")
    return dict(re.findall(r"(\w+067)=([^,;]*)", first))


dtU_new = pd.read_csv(f"{A}/{P}U251InputsDropoffTotal.csv"); dtU_old = pd.read_csv(f"{A}/Gse141013DropoffTotal_072.csv")
pkU_new = pd.read_csv(f"{A}/{P}U251InputsPeakCheck.csv", low_memory=False); pkU_old = pd.read_csv(f"{A}/Gse141013PeakCheckSelected_074.csv", low_memory=False)
pkU_new, pkU_old = pkU_new[pkU_new.kind == "peak"], pkU_old[pkU_old.kind == "peak"]
inH_new = pd.read_csv(f"{A}/{P}Hek293Inputs.csv", low_memory=False); inH_old = pd.read_csv(f"{A}/KS2059FitInputs_083.csv", low_memory=False)
inH_new, inH_old = inH_new[inH_new.kind == "profile"], inH_old[inH_old.kind == "profile"]
psH_new = pd.read_csv(f"{A}/{P}Hek293InputsPeakSet.csv", low_memory=False); psH_old = pd.read_csv(f"{A}/KS2059PeakSet_083.csv", low_memory=False)
psH_new, psH_old = psH_new[psH_new.kind == "peak"], psH_old[psH_old.kind == "peak"]
reused = {}
for line in ("U251", "HEK293"):
    L = LINES[line]; tab = info[line]; reused[line] = []
    want = dict(SET, **PRODFILES[line])
    for g in [x for x in drawn[line] if tab.production_gene[x]]:
        tags = [f"{g}_{grp}_rep{r}_s{s}" for grp, reps in L["groups"] for r in reps for s in (0, 1)]
        complete = all(os.path.exists(f"{A}/{L['prodfits']}/{t}.csv") for t in tags)
        sett = [settings_of(f"{A}/{L['prodfits']}/{t}.log") for t in tags] if complete else []
        same_set = complete and all(all(s.get(k) == v for k, v in want.items()) for s in sett)
        if line == "U251":
            c1 = compare(dtU_new[dtU_new.gene == g], dtU_old[dtU_old.gene == g], ["gene", "group", "replicate"], g)
            c2 = compare(pkU_new[pkU_new.gene == g], pkU_old[pkU_old.gene == g], ["gene", "timepoint", "replicate", "codon"], g) if (pkU_old.gene == g).any() or (pkU_new.gene == g).any() else "no peaks in both, all columns identical"
        else:
            c1 = compare(inH_new[inH_new.gene == g], inH_old[inH_old.gene == g], ["gene", "group", "replicate"], g)
            c2 = compare(psH_new[psH_new.gene == g], psH_old[psH_old.gene == g], ["gene", "timepoint", "replicate", "codon"], g)
        same_in = "all columns identical" in c1 and "all columns identical" in c2
        ok = complete and same_set and same_in
        reuse_rows.append(dict(kind="reusecheck", cell_line=line, gene=g, production_complete=complete, settings_identical=same_set,
                               dropoff_or_inputs=c1, peaks=c2, reused=ok))
        if ok:
            reused[line].append(g)
    say(f"{line}: drawn production genes {len([x for x in drawn[line] if tab.production_gene[x]])}; reused (complete fits, identical inputs and "
        f"settings) {len(reused[line])}" + ("" if all(r['reused'] for r in reuse_rows if r['cell_line'] == line) else
        "; NOT reused: " + "; ".join(f"{r['gene']} (complete {r['production_complete']}, settings {r['settings_identical']}, {r['dropoff_or_inputs']}; {r['peaks']})" for r in reuse_rows if r['cell_line'] == line and not r['reused'])))
    tab["reused"] = tab.index.isin(reused[line])

# ---------------- HEK293 fit code (085 with the load file of 128)
src = open(f"{A}/KS2059PerCodonFit_085.py", encoding="utf-8").read()
assert md5("KS2059PerCodonFit_085.py") == "25a9e9d508a62bc66898c4af34e21368"
old = 'tab = pd.read_csv(f"{A}/KS2059FitInputs_083.csv", low_memory=False)'; assert src.count(old) == 1
src = src.replace(old, f'tab = pd.read_csv(f"{{A}}/{P}Hek293Inputs.csv", low_memory=False)   # 128: only change to 085')
head = (f"# 128 (2026-10-09): copy of KS2059PerCodonFit_085.py (md5 25a9e9d5) for the random HEK293 set. The only code change: the ribosome\n"
        f"# load is read from {P}Hek293Inputs.csv (083 code, RandomControlGenes_124Builders.py) instead of KS2059FitInputs_083.csv.\n"
        f"# Written by {P}.py; do not edit by hand.\n")
open(f"{A}/{P}Hek293Fit.py", "w", encoding="utf-8", newline="\n").write(head + src)
FITMD5 = md5(f"{P}Hek293Fit.py")

# ---------------- tasks of the non-reused genes
ntask = {}
for line, name in (("U251", "U251"), ("HEK293", "Hek293")):
    tab = info[line]; genes = drawn[line]
    order = sorted(range(len(genes)), key=lambda i: (-(tab.codons[genes[i]] + 1), genes[i]))
    short, long_ = [], []
    for i in order:
        if genes[i] in reused[line]:
            continue
        ls = [f"{i} {grp} {r} {s}" for grp, reps in LINES[line]["groups"] for r in reps for s in (0, 1)]
        (long_ if (line == "U251" and tab.codons[genes[i]] + 1 > NLONG) else short).extend(ls)
    open(f"{OUT}{name}Tasks.txt", "w", newline="\n").write("\n".join(short) + "\n")
    if line == "U251":
        open(f"{OUT}{name}LongTasks.txt", "w", newline="\n").write("\n".join(long_) + ("\n" if long_ else ""))
    ntask[line] = (len(short), len(long_))
    say(f"{line}: tasks {len(short)} fits (1 node) + {len(long_)} fits (4 nodes, genes over {NLONG} codons) for "
        f"{len(genes) - len(reused[line])} new genes; reused genes {len(reused[line])} keep their production fits")

# ---------------- cluster scripts from the 124 scripts
def gen(src_name, dst_name, subs):
    s = open(f"{A}/{src_name}", encoding="utf-8").read()
    for a, b in subs:
        s = s.replace(a, b)
    open(f"{A}/{dst_name}", "w", encoding="utf-8", newline="\n").write(s)


base = [("RandomControlGenes_124", P), ("decodon124", "decodon128"), ("# 124 (2026-10-09)", "# 128 (2026-10-09)"), ("124 status", "128 status"),
        ("random control genes", "random set (128)"), ("random-control", "random-set (128)"), ("124 U251", "128 U251"), ("124 HEK293", "128 HEK293"),
        ("for 124", "for 128"), ("the 124 claims", "the 128 claims"), ("# 124 (U251 controls)", "# 128 (U251 random set)"), ("# 124 (HEK293 controls)", "# 128 (HEK293 random set)")]
nU, nUL = ntask["U251"]; nH, _ = ntask["HEK293"]
gen("RandomControlGenes_124U251Worker.sbatch", f"{P}U251Worker.sbatch", base + [("Genes RandomSetBothCellLines_128U251.txt (100)", "Genes RandomSetBothCellLines_128U251.txt (300 drawn; reused genes have no task)")])
gen("RandomControlGenes_124U251Release.sh", f"{P}U251Release.sh", base)
gen("RandomControlGenes_124Hek293Release.sh", f"{P}Hek293Release.sh", base)
gen("RandomControlGenes_124Status.sh", f"{P}Status.sh", base)
gen("RandomControlGenes_124Hek293Worker.sbatch", f"{P}Hek293Worker.sbatch", base + [("Genes RandomSetBothCellLines_128Hek293.txt (100)", "Genes RandomSetBothCellLines_128Hek293.txt (300 drawn; reused genes have no task)")])
gen("RandomControlGenes_124U251Submit.sh", f"{P}U251Submit.sh", base + [
    ("95 genes x 5 profiles x 2 starts = 950 fits", f"{nU // 10} new genes x 5 profiles x 2 starts = {nU} fits"), ("estimated ~275 node-hours", "cost in RandomSetBothCellLines_128.csv (kind cost)"), (" (RandomSetBothCellLines_128Cost.csv)", ""),
    ("(5 genes, 50 fits)", f"({nUL // 10} genes, {nUL} fits)"), ("-eq 1000 ]", f"-eq {nU + nUL} ]"), ("do not hold 1,000 fits", f"do not hold {nU + nUL} fits")])
gen("RandomControlGenes_124U251SubmitLong.sh", f"{P}U251SubmitLong.sh", base + [
    ("(5 genes, 50 fits,", f"({nUL // 10} genes, {nUL} fits,"), ("set -u\n", "set -u\n[ -s RandomSetBothCellLines_128U251LongTasks.txt ] || { echo \"no long-gene fits in this run; nothing submitted\"; exit 0; }\n"),("Estimated ~680 node-hours\n# (RandomSetBothCellLines_128Cost.csv; longest fit about 6 h on 4 nodes).", "Cost in RandomSetBothCellLines_128.csv (kind cost).")])
gen("RandomControlGenes_124Hek293Submit.sh", f"{P}Hek293Submit.sh", base + [
    ("100 genes x 6 profiles x 2 starts = 1,200 fits", f"{nH // 12} new genes x 6 profiles x 2 starts = {nH} fits"), ("estimated ~37 node-hours\n# (RandomSetBothCellLines_128Cost.csv)", "cost in RandomSetBothCellLines_128.csv (kind cost)"),
    ("4a833298c0dc98756442cc861d899627", FITMD5), ("-eq 1200 ]", f"-eq {nH} ]"), ("does not hold 1,200 fits", f"does not hold {nH} fits"),
    ("no gene over 2,500 codons, and the 085", "all on one node as the 085")])
for f in glob.glob(f"{A}/{P}*.sh") + glob.glob(f"{A}/{P}*.sbatch"):
    assert "124" not in open(f).read().replace("RandomControlGenes_124Builders", ""), f"124 left in {f}"

# ---------------- cost from the production logs (method of RandomControlGenes_124Cost.py: nearest-length production genes)
st = re.compile(r"^(\d\d):(\d\d):(\d\d) ")


def fit_hours(f):
    segs, cur, prev = [], None, None
    for line in open(f, encoding="utf-8", errors="ignore"):
        m = st.match(line)
        if not m:
            continue
        t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        if " settings: " in line:
            if cur is not None:
                segs.append(cur)
            cur, prev = 0.0, t; continue
        if cur is None:
            cur, prev = 0.0, t
        d = t - prev; cur += d + 86400 if d < 0 else d; prev = t
    if cur is not None:
        segs.append(cur)
    return sum(segs) / 3600


cost = []
layout = {"U251": (7, 5 * 4), "HEK293": (7, 0)}
for line in ("U251", "HEK293"):
    L = LINES[line]; prodg = sorted(prodU if line == "U251" else prodH); nfit = 10 if line == "U251" else 12
    prof_len = (U if line == "U251" else H).codons
    lens = {}
    if line == "U251":                                                    # production genes outside the 128 pool: length from 039
        lens = pd.read_csv(f"{A}/Gse141013GroupTables_039.csv", usecols=["gene", "n_codons"]).drop_duplicates("gene").set_index("gene").n_codons - 1
    pg = []
    for g in prodg:
        cod = prof_len.get(g, np.nan) if g in prof_len.index and np.isfinite(prof_len.get(g, np.nan)) else lens.get(g, np.nan)
        lg = line == "U251" and cod + 1 > NLONG
        hs = [fit_hours(f) for f in glob.glob(f"{A}/{L['prodfits']}/{g}_*.log")]
        pg.append(dict(gene=g, codons=cod, long=lg, wall=np.mean(hs), nh=np.mean(hs) * (4 if lg else 1)))
    pg = pd.DataFrame(pg)
    tab = info[line]; new = [g for g in drawn[line] if g not in reused[line]]
    nh_s = nh_l = 0.0; longest = 0.0
    for g in new:
        cod = tab.codons[g]; lg = line == "U251" and cod + 1 > NLONG
        q = pg[pg.long == lg]; o = np.argsort(np.abs(np.log(q.codons.to_numpy()) - np.log(cod)))[:3]
        nh = q.nh.iloc[o].mean() * nfit; longest = max(longest, q.wall.iloc[o].mean())
        if lg:
            nh_l += nh
        else:
            nh_s += nh
    wall = max(longest, nh_s / layout[line][0], nh_l / layout[line][1] if layout[line][1] else 0)
    cost.append(dict(kind="cost", cell_line=line, new_genes=len(new), new_fits=len(new) * nfit, node_hours=nh_s + nh_l, node_hours_long=nh_l,
                     longest_fit_hours=longest, wall_clock_hours=wall, layout=f"{layout[line][0]} one-node chains" + (f" + 5 four-node chains" if layout[line][1] else "")))
    say(f"{line} cost: {len(new)} new genes, {len(new) * nfit} fits, about {nh_s + nh_l:.0f} node-hours (long genes {nh_l:.0f}); longest fit about "
        f"{longest:.1f} h; wall-clock about {wall:.0f} h ({wall / 24:.1f} days) with {cost[-1]['layout']}, queue time not included")

# ---------------- table
G = pd.concat([info["U251"], info["HEK293"]]).reset_index().rename(columns={"index": "gene"})
G["kind"] = "gene"
G = G[["kind", "gene", "cell_line", "eligible", "fittable", "exclusion", "drawn", "production_gene", "reused", "codons", "fp_per_codon", "tpm", "profiles", "packing_median"]]
pd.concat([G, pd.DataFrame(comp), pd.DataFrame(reuse_rows), pd.DataFrame(cost)], ignore_index=True).to_csv(f"{OUT}.csv", index=False)
say(f"written {OUT}.csv; HEK293 fit code md5 {FITMD5}; seed {SEED}")
log.close()
