# 128 (2026-10-09): copy of KS2059PerCodonFit_085.py (md5 25a9e9d5) for the random HEK293 set. The only code change: the ribosome
# load is read from RandomSetBothCellLines_128Hek293Inputs.csv (083 code, RandomControlGenes_124Builders.py) instead of KS2059FitInputs_083.csv.
# Written by RandomSetBothCellLines_128.py; do not edit by hand.
"""085: the per-codon fit of 067 applied to KS2059 (HEK293 Nox4 vs control), 2026-10-04. Identical to
Gse141013PerCodonFit_067.py (md5 f059abc2) except the data section: profiles from KS2059GenomeProfiles_047.csv.gz (GROUP067 =
HEK_control or HEK_Nox4), ribosome load RpfRNA_cov (GC3-corrected) from KS2059FitInputs_083.csv, rnb = 1e6 (Poisson). Drop-off
totals: DSTART067 = file:KS2059FitInputs_083.csv; capture peaks: CAPTURE067 = file:KS2059PeakSet_083.csv (common set per gene).

067: per-codon Gillespie fit of single measured RPF profiles (production version).

Goal (Nox4tRNAProjectRules 1): for one measured RPF profile (one replicate of one mRNA) the initiation rate lambda_ini and, per
codon, the elongation rate lambda(i), the drop-off rate kappa(i), the restart rate r(i) and the footprint f(i), plus the
termination rate lambda_exit, such that the Gillespie TASEP (riboPy), read out as a monosome library, reproduces the profile.
Rules applied: Nox4tRNAAgentRules 1-10 and Nox4tRNAProjectRules 1-10. In particular: one fit per profile (FITREP), no pull on
lambda(i) (agent rule 10), no codon-type or sequence information anywhere, every setting explicit (agent rule 2), two starts
per fit are run as two jobs (SEEDOFF 0 and 1, agent rule 6).

Model and data
  Lattice: sites = P-site codons 0..n-2 (n includes the stop codon); the last site hops with lambda_exit.
  Measured RPF profile: rawRPF footprint counts per codon of the fitted replicate, codons 0..n-2; all codons enter the
    likelihood (user, 2026-09-25: drop-off is allowed from the start codon on, and the first codons are fitted, accepting that
    cycloheximide makes them less accurate).
  Monosome view: a trailing ribosome at q and a leader at j touch when j - q = fd(q) + fu(j) + 1 (riboPy rule; fu = int(0.4 f),
    fd = f - fu); both are removed.
  Likelihood (LIK067): poisson = counting noise only (user, 2026-09-25: one mRNA and its measured RPF profile at a time, small
    changes count); nb = negative binomial with the group's size r (040; the version tested in 068). Mean E x monosome shape, E =
    the profile's footprints on the mRNA.
  Drop-off limits (DCAP067, CHXF067): after the first 30 codons, the drop-off is at most the fall of footprints per codon from the
    first to the last 30 codons (codons 0-15 divided by the cycloheximide factor CHXF; lower 95 % end of the ratio); see
    dropoff_limit(). Inside the first 30 codons, where that measure cannot see a loss, the survival is at least the flux leaving
    the window divided by the entry capacity measured in the simulation; see entry_capacity_limit().
  THR067 (user, 2026-09-26): threshold in natural-log likelihood for a restart codon or a footprint block to enter the model
    (3.0 = 20 times, 2.3 = 10 times, 1.6 = 5 times better explanation of the profile than without it, after the elongation rates
    and initiation adjust); none = the version of 068 run 2 (restart free wherever ribosomes collide, footprint kept at a local
    gain above 2). Every candidate, also below the threshold, is recorded with its evidence (gain in natural-log likelihood) and
    its standard error, so small changes are kept as results with their uncertainty (user, 2026-09-26).
  DROP067: limit = drop-off totals only limited (068 run 2); value (user, 2026-09-26) = the total drop-off is a value per mRNA
    from the measured RPF profile, in two parts: start loss (codons 16-29 against codons 0-15 divided by the cycloheximide
    factor) and end loss (last 30 against first 30 codons, codons 0-15 corrected); the drop-off blocks of each part sum to that
    part's value; the placement along the mRNA follows the simplest-explanation evidence (never an even spread).
  DGRID067 (user, 2026-09-26): the drop-off is fitted per codon (1): kappa(i) for every codon, its sensitivity measured in one
    simulation per codon, its evidence and standard error per codon; the four drop-off numbers per mRNA are additional values
    that the per-codon drop-off of each part sums to. 10 = the blocks of 10 codons of 068 runs 1-3 (block total spread over its
    codons).
  REGION067, PEAKX067, UPWIN067 (user, 2026-09-26): peaks = codons whose count in the measured RPF profile is at least PEAKX
    times the median count of codons 16..n-2, fixed before the fit; with REGION067 = peaks, drop-off, restart and footprint
    changes are allowed only on the peak codon and the UPWIN codons upstream of it (where queues form), and the drop-off of the
    start part anywhere in the first 30 codons (cycloheximide, user 2026-09-25); REGION067 = all = no such restriction (runs 1-4).
  STOPTOL067 (user, 2026-09-26): the fit stops when the objective has improved by less than STOPTOL x (number of codons) in
    natural-log likelihood over the last three rounds (0.02 per codon; 0 = off, the rule of runs 1-5).
  REUSE067 (user, 2026-09-26): the sensitivities are measured every REUSE-th round and reused in between (1 = every round, runs
    1-5); a step is still accepted only if the objective improves.
  CKPT067 (2026-09-27): on = the state is saved after every round in <tag>.ckpt.pkl and a new job with the same settings
    resumes from it (Trillium jobs are limited to 24 h and can be cancelled by the system); a lock file <tag>.lock with the
    Slurm job id stops a second job from fitting the same profile while the first is still running. off = no checkpoint.
  MPI067 (2026-09-27): on = one fit spread over several nodes (mpi4py, one rank per node): all ranks run the same fit; the
    sensitivity simulations of a round are split among the ranks and gathered (a simulation with a given seed gives the same
    result on any node and thread count, tested 2026-09-27); rank 0 decides every step and broadcasts it; only rank 0 writes
    files. off = one node.
  Best state (2026-09-27): the fit keeps the best state reached (objective at that round's seed), stops by STOPTOL when the
    best objective has improved by less than STOPTOL x codons over three rounds, and returns the best state; a footprint sweep
    is kept only if the objective of the whole profile does not fall.
  DVMODE067 (user, 2026-09-27): w30 = the drop-off numbers as before (end loss: last 30 against the first 30 codons, codons
    0-15 divided by the cycloheximide factor; start loss: codons 16-29 against 0-15); body = the end loss from codon 30 on
    only: footprints per codon in the last 150 sense codons (the last one left out) against codons 30-179 (below 360 codons: the
    last and the first third of codons 30..n-2), so the cycloheximide start peak no longer enters; the start loss (inside the
    first 30 codons) comes from outside, DSTART067 = a value of D (-ln survival over codons 0-29) from the translation-rate
    check, or none (start part 0, recorded as not determined by the profile).
  DSTART067 = file:<Gse141013DropoffTotal_072.csv> (2026-09-28): per profile the start part D_start and the end part capped by
    the protein maximum (D_end_used) from the translation-rate check with U251 protein; profiles without protein data keep the
    end part from the profile and a start part of 0 (recorded as not determined).
  LAMMIN067, LAMMAX067 (user, 2026-09-28, option 1): physical limits of every elongation rate and of lambda_exit, relative to
    the gene's mean (mean log lambda = 0): at about 1 footprint per codon the fit otherwise made each lambda(i) the inverse of its
    count (codons with 0 footprints at the code's bound 100, others 20-500 times slower, 36-46 % of ribosomes collided).
    LAMMAX 5: codon dwell times span nearly 10-fold between the fastest and slowest codon types in mammals (Gobet et al. 2020,
    PNAS 117:9630), i.e. about 3.2 x around the mean, plus codon-pair effects; LAMMIN 0.01: pauses of at least 25 x the gene
    median are common (Ingolia et al. 2011), 100 x leaves margin. Limits pull no codon towards any value; they cut unphysical
    extremes. 1e-4 and 100 = the code's former bounds (no physical limit).
  TUNIT067 (2026-09-28): the time unit. log = mean log lambda over codons 0..n-2 is 0 (runs 1-8); dwell = the mean dwell time
    per codon, mean of 1 / lambda, is 1, so that the transit time equals the number of codons, which is what an elongation speed
    in codons per second measures (Yan et al. 2016) and what 069 uses. With log, codons without footprints at the upper limit
    forced all counted codons down (pilot 2: 11-22 % of codons at 5, the others near 0.1, 36-73 % of ribosomes collided).
  COLL067, COLLSD067 (2026-09-28): outside constraint on the share of collided ribosomes (codons 16..n-2, simulated total vs
    monosome ribosomes): log-normal term around COLL with sd COLLSD on the log scale, like the ribosome-number term; none = off.
    Value: about 10 % of translating ribosomes are in disomes in mouse liver for high-TE transcripts, measured with spike-in
    RNA (Arpat et al. 2020, Genome Res 30:985; ~20 % queuing in budding yeast), so COLL 0.10 with COLLSD ln 2 (5-20 %).
    Reason: at ~1 footprint per codon the fits otherwise kept 16-52 % of ribosomes collided (noise-driven slow codons).
    The term enters the objective (steps are accepted only if it improves); the step directions do not use it.
  UNITMIN067 (user, 2026-09-29: test adaptive units for lambda): 0 = one elongation rate per codon; > 0 = adaptive units fixed
    from the measured RPF profile before the fit: a codon with at least UNITMIN footprints is its own unit (strong pauses stay
    single codons); neighbouring codons with fewer are joined until the unit holds at least UNITMIN footprints; the last sense
    codon (lambda_exit) is always its own unit. All codons of a unit share one elongation rate; the step is solved in the unit
    parameters (sensitivity of a unit = sum of its codons' sensitivities, g_r = T' g, H_r = T' H T), and the evidence for
    drop-off and restart is computed against the units. Not a pull: the resolution follows the depth of the profile.
  CAPTURE067 (user, 2026-09-29, option 1): file:<Gse141013PeakCheckSelected_074.csv> = the peak codons of this profile (>= 10
    footprints and >= 5 x the profile mean, codons 16..n-2) get a capture factor c(i) >= 1, more footprints per ribosome:
    mu_i = E m_i c_i / sum_k m_k c_k. Reason (074): 87 % of such peaks are raised in every library of the same condition, but the
    mean profile around them shows no queue upstream and no depletion downstream, and the strongest imply more than one
    ribosome per codon (EEA1 codon 33: 55 x the mean = 1.6 ribosomes at N 40), so they are not dwell-time bottlenecks. Given the
    simulated shape, c has the exact solution c_j = y_j S / (E m_j) with S = sum over unflagged m / (1 - Y_F / E), i.e. each
    peak's count is explained by capture; its elongation rate is that of its unit (a peak codon does not form its own unit),
    and the ribosome-number target is lowered by the peaks' excess footprints. none = no capture factors.
  PATIENCE067: rounds in a row without improvement before the fit stops (1 = the version tested in 068).
  Parameters: log lambda(i) (all sites, lambda(L-1) = lambda_exit); drop-off in blocks of 10 codons (block total D_b spread over
    its codons, dL(i) = kappa(i) / lambda(i) >= 0), from the start codon on; restart excess rho(i) = log(r(i) / lambda(i)) >= 0
    (0 = no restart); footprint f(i), an integer from 6 (7 codons per ribosome, user 2026-09-25) to 12, changed in blocks of 10
    codons; log lambda_ini.
  Drop-off, simplest explanation (user, 2026-09-25): a single profile cannot separate drop-off from the elongation rates, so a
    block receives drop-off only if drop-off there explains the profile better than the elongation rates, restart and initiation
    can after adjusting (score test with the Schur complement; gain > 0.5 ln(codons), the Bayesian information criterion for one
    parameter). Uncertainty: per block the standard error of its drop-off given that the other parameters adjust; per codon the
    standard error of log lambda. Large values mark what the profile does not determine.
  Restart (user, 2026-09-25): determinable only where ribosomes collide in the simulated total density (at least 5 % of the
    ribosomes at the codon collided; this includes silent queues that the monosome view removes, e.g. in regions of high
    drop-off); fitted there, elsewhere set to no restart and reported as not determinable.
  Ribosome number: the monosome ribosomes on codons 16..n-2 are held near N = k x RpfRNA_cov of the replicate (039; k = 4.44,
    the value settled for this project) with a log-normal term of sd NSD, so that drop-off cannot lower the ribosome number to
    unrealistically small values (user, 2026-09-25). This is the only prior; its reason is stated here (agent rule 1).
  Time unit: after every accepted step all rates are rescaled together so that mean log lambda over codons 0..n-3 is 0 (the
    profile does not change; rates are relative to the gene's own average).
Fit
  Each round: sensitivities of the log monosome profile measured in the simulation with the grouped rule (codons SPACING apart
    changed together; a codon's elongation rate and restart act only on codons i-BAND_UP..i+BAND_DN; rows outside all bands of a
    run give the run's global shift, shared out equally; drop-off measured every KSTEP-th codon and shifted), then a
    Levenberg-Marquardt step with a floor (damping 0.01 .. 1000 tried in turn until the objective improves; the damping changes
    the path, not the objective); the drop-off may change log survival by at most 0.2 per round. Every FP_EVERY rounds the footprint of every codon is tried one step smaller and one step larger (codons
    SPACING apart together) and a change is kept where the local log-likelihood (codons within the codon's band) improves.
  The fit stops when no damping improves the objective, or after NIT rounds.
Settings (all required, environment variables): GROUP067, K067, NSD067, NIT067, NTRAJ067, SEEDOFF067, FITREP067, GENES067
  (file with one gene per line) and GENEIDX067 (which line), OUTDIR067, NTHREADS067; optional SYNTH067 / NTARGET067 (tests).
Outputs per fit: <OUTDIR>/<gene>_<group>_rep<FITREP>_s<SEEDOFF>.csv (kind trace, params, score), .log.
"""
import os, sys, time, zlib, gzip, pickle, subprocess
REQ = ["GROUP067", "K067", "NSD067", "NIT067", "NTRAJ067", "SEEDOFF067", "FITREP067", "GENES067", "GENEIDX067", "OUTDIR067", "NTHREADS067",
       "LIK067", "DCAP067", "CHXF067", "PATIENCE067", "THR067", "DROP067", "DGRID067",
       "REGION067", "PEAKX067", "UPWIN067", "STOPTOL067", "REUSE067", "CKPT067", "MPI067", "DVMODE067", "DSTART067", "LAMMIN067", "LAMMAX067", "TUNIT067", "COLL067", "COLLSD067", "UNITMIN067", "CAPTURE067"]
miss = [k for k in REQ if k not in os.environ]
if miss:
    sys.exit("Stopped (Nox4tRNAAgentRules 2): required settings missing: " + ", ".join(miss))
os.environ["NUMBA_NUM_THREADS"] = os.environ["NTHREADS067"]
ROOT = os.environ.get("RIBOMODEL_ROOT", "Ribomodel")
sys.path.insert(0, f"{ROOT}/riboPy")
import numpy as np, pandas as pd
from scipy.special import gammaln
from ribo import run_gillespie_restart

A = f"{ROOT}/DecodonAnalyses"                                         # 199: the Trillium folder kept its old name
GROUP, K, NSD = os.environ["GROUP067"], float(os.environ["K067"]), float(os.environ["NSD067"])
NIT, NTRAJ, SEEDOFF, FITREP = int(os.environ["NIT067"]), int(os.environ["NTRAJ067"]), int(os.environ["SEEDOFF067"]), int(os.environ["FITREP067"])
NTHREADS = int(os.environ["NTHREADS067"])
LIK, DCAP, CHXF, PATIENCE = os.environ["LIK067"], os.environ["DCAP067"], float(os.environ["CHXF067"]), int(os.environ["PATIENCE067"])
THR = None if os.environ["THR067"] == "none" else float(os.environ["THR067"]); DROP = os.environ["DROP067"]
DGRID = int(os.environ["DGRID067"])
STOPTOL = float(os.environ["STOPTOL067"]); REUSE = int(os.environ["REUSE067"]); CKPT = os.environ["CKPT067"]
if os.environ["MPI067"] == "on":                                           # one fit spread over several nodes (2026-09-27)
    from mpi4py import MPI
    COMM = MPI.COMM_WORLD; RANK, SIZE = COMM.Get_rank(), COMM.Get_size()
else:
    COMM, RANK, SIZE = None, 0, 1
MAIN = RANK == 0
DVMODE, DSTARTX = os.environ["DVMODE067"], os.environ["DSTART067"]
LAMMIN, LAMMAX = float(os.environ["LAMMIN067"]), float(os.environ["LAMMAX067"])
TUNIT = os.environ["TUNIT067"]
COLL = None if os.environ["COLL067"] == "none" else float(os.environ["COLL067"]); COLLSD = float(os.environ["COLLSD067"])
UNITMIN = float(os.environ["UNITMIN067"]); CAPTUREX = os.environ["CAPTURE067"]
if TUNIT not in ("log", "dwell"):
    sys.exit("Stopped (Nox4tRNAAgentRules 2): TUNIT067 must be log or dwell")
if DVMODE not in ("w30", "body"):
    sys.exit("Stopped (Nox4tRNAAgentRules 2): DVMODE067 must be w30 or body")
REGION = os.environ["REGION067"]; PEAKX = float(os.environ["PEAKX067"]); UPWIN = int(os.environ["UPWIN067"])
if REGION not in ("all", "peaks"):
    sys.exit("Stopped (Nox4tRNAAgentRules 2): REGION067 must be all or peaks")                                   # drop-off unit in codons: 1 = per codon (user, 2026-09-26); 10 = runs 1-3
if LIK not in ("poisson", "nb") or DCAP not in ("on", "off") or DROP not in ("limit", "value"):
    sys.exit("Stopped (Nox4tRNAAgentRules 2): LIK067 must be poisson or nb, DCAP067 on or off, DROP067 limit or value")
GENE = [l.strip() for l in open(os.environ["GENES067"]) if l.strip()][int(os.environ["GENEIDX067"])]
OUTD = os.environ["OUTDIR067"]; os.makedirs(OUTD, exist_ok=True)
TAG = f"{OUTD}/{GENE}_{GROUP}_rep{FITREP}_s{SEEDOFF}"
BAND_UP, BAND_DN, SPACING, KSTEP, FP_EVERY, FMIN, FMAX = 80, 10, 91, 10, 5, 6, 12
EPS_L, EPS_K, EPS_R, NSKIP_N, KTOT, CF_MIN = 0.3, 0.02, 0.5, 16, 0.2, 0.05
RESUME = CKPT == "on" and os.path.exists(TAG + ".ckpt.pkl")
if CKPT == "on" and MAIN:
    lk = TAG + ".lock"; me = os.environ.get("SLURM_JOB_ID", "local")
    if os.path.exists(lk):
        other = open(lk).read().strip()
        try:
            alive = other != me and other != "local" and other in subprocess.run(["squeue", "-h", "-o", "%i", "-j", other], capture_output=True, text=True, timeout=60).stdout
        except Exception:
            alive = True                                                 # scheduler not answering: do not risk a second writer
        if alive:
            sys.exit(f"Stopped: {TAG} is being fitted by job {other} (lock file); no second fit of the same profile")
    open(lk, "w").write(me)
log = open(TAG + ".log", "a" if RESUME else "w") if MAIN else open(os.devnull, "w")


def say(*a):
    if not MAIN:
        return
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()


say("settings: " + ", ".join(f"{k}={os.environ.get(k)}" for k in REQ + ["SYNTH067", "NTARGET067", "RIBOMODEL_ROOT"]) +
    f"; gene {GENE}; band -{BAND_UP}..+{BAND_DN}, spacing {SPACING}, drop-off unit {os.environ["DGRID067"]} codon(s), footprint {FMIN}..{FMAX} every {FP_EVERY} rounds")

# ---------------- data
if os.environ.get("SYNTH067"):
    z = np.load(os.environ["SYNTH067"]); prof = z[f"rep{FITREP}"].astype(float); L = len(prof)
    others = {int(k[3:]): z[k].astype(float) for k in z.files if k.startswith("rep") and int(k[3:]) != FITREP}
    N = float(os.environ["NTARGET067"]); rnb = float(z["r_nb"]) if "r_nb" in z.files else 1e6
else:
    # 199 HeLa: profiles of the HeLa export (183; cell_line HeLa, timepoint 0h/1h/8h), ribosome load of 198 (no GC3 correction)
    p = pd.read_csv(f"{A}/HelaH2o2Profiles_183.csv.gz",
                    usecols=["gene", "principal_complete", "cell_line", "timepoint", "replicate", "rawRPF_codon_profile"])
    p = p[p.principal_complete & (p.gene == GENE) & ((p.cell_line + "_" + p.timepoint) == GROUP)]
    pr = {int(r): np.asarray(v.split(","), float) for r, v in zip(p.replicate, p.rawRPF_codon_profile)}
    L = len(pr[FITREP]) - 1; prof = pr[FITREP][:L]; others = {r: v[:L] for r, v in pr.items() if r != FITREP}
    tab = pd.read_csv(f"{A}/HelaFitInputs_198.csv", low_memory=False)   # 199: HeLa inputs (198) instead of the 128 HEK293 inputs
    load = tab[(tab.kind == "profile") & (tab.gene == GENE) & (tab.group == GROUP) & (tab.replicate == FITREP)].RpfRNA_cov.iloc[0]
    N = K * float(load)
    rnb = 1e6                                                          # Poisson likelihood; no negative-binomial size for KS2059
E = prof.sum(); RN = np.arange(NSKIP_N, L); ALL = np.arange(L)


def make_units(p, m):
    """Adaptive units of the elongation rate (UNITMIN067): see the settings above. A run of low codons that is cut short by a
    following high codon, or left at the end, joins the preceding low-codon unit (a unit never merges with a single high
    codon); the last sense codon is its own unit."""
    if m <= 0:
        return [[i] for i in range(L)]
    units, high, cur, tot = [], [], [], 0.0

    def close(force):
        nonlocal cur, tot
        if not cur:
            return
        if tot < m and units and not high[-1]:
            units[-1] = units[-1] + cur                                 # too few footprints: join the previous low unit
        elif tot >= m or force or not units or high[-1]:
            units.append(cur); high.append(False)
        cur, tot = [], 0.0

    for i in range(L - 1):
        if p[i] >= m:
            close(True); units.append([i]); high.append(True); continue
        cur.append(i); tot += p[i]
        if tot >= m:
            units.append(cur); high.append(False); cur, tot = [], 0.0
    close(True)
    units.append([L - 1])
    return units


FLAG = np.zeros(L, bool); CAPEXCESS = 0.0
if CAPTUREX.startswith("file:"):
    pk_ = pd.read_csv(CAPTUREX[5:], low_memory=False)
    tp_ = GROUP.split("_")[-1]
    pk_ = pk_[(pk_.kind == "peak") & (pk_.gene == GENE) & (pk_.timepoint == tp_) & (pk_.replicate == FITREP)]
    for c_ in pk_.codon.astype(int):
        if NSKIP_N <= c_ < L - 1:
            FLAG[c_] = True
prof_u = prof.copy()                                                   # for the units: peak codons at their local level
LOCAL = np.zeros(L)
for c_ in np.where(FLAG)[0]:
    w_ = [k for k in range(max(0, c_ - 10), min(L - 1, c_ + 11)) if not FLAG[k]]
    LOCAL[c_] = float(np.median(prof[w_])) if w_ else 0.0; prof_u[c_] = LOCAL[c_]
if FLAG.any():
    CAPEXCESS = float((prof[FLAG] - LOCAL[FLAG]).clip(0).sum() / max(prof[NSKIP_N:L - 1].sum(), 1e-9))
    N = N * (1 - CAPEXCESS)                                            # peaks' excess footprints do not count ribosomes
UNITS = make_units(prof_u, UNITMIN); NU = len(UNITS)
PU = np.zeros((L, NU))
for u_i, cod in enumerate(UNITS):
    PU[cod, u_i] = 1.0
UNIT_OF = PU.argmax(axis=1)
say(f"capture factors: {int(FLAG.sum())} peak codons ({CAPTUREX}); their excess footprints {CAPEXCESS:.1%} of codons {NSKIP_N}..; "
    f"ribosome target lowered to {N:.2f}")
say(f"elongation-rate units: {NU} for {L} codons (UNITMIN {UNITMIN}; single-codon units {sum(len(u_) == 1 for u_ in UNITS)}, "
    f"largest {max(len(u_) for u_ in UNITS)} codons)")
say(f"profile: {L} codons, {E:.0f} footprints, target monosome ribosomes on codons {NSKIP_N}.. N = {N:.3f}, likelihood {LIK}" + (f" (NB size r {rnb:.2f})" if LIK == "nb" else " (counting noise only)") + f"; other replicates {sorted(others)}")


def nb_ll(k, mu):
    mu = np.maximum(mu, 1e-300)
    if LIK == "poisson":                                               # counting noise only (user, 2026-09-25)
        return k * np.log(mu) - mu - gammaln(k + 1)
    return gammaln(k + rnb) - gammaln(rnb) - gammaln(k + 1) + rnb * np.log(rnb / (rnb + mu)) + k * np.log(mu / (rnb + mu))


def simulate(li, lam, dL, rho, f, ntraj, seed):
    kap = lam * dL; rst = lam * np.exp(rho)
    T = (1 / lam).sum(); t_end = max(4000.0, 4 * T); ts = 0.5 * t_end
    G = run_gillespie_restart(np.r_[li, lam], np.maximum(rst, lam), kappa=np.r_[0.0, kap], t_end=t_end, n_traj=ntraj,
                              record_dt=(t_end - ts) / 400, t_start_record=ts, seed=int(seed) % (2**31 - 1), n_threads=NTHREADS,
                              footprint_field=f.astype(float))
    t = np.asarray(G.record_times); x = np.asarray(G.x_traj)[:, 1:L + 1, :][:, :, t >= ts].astype(bool)
    fu = (0.4 * f).astype(int); fd = f - fu; coll = np.zeros_like(x)
    for o in range(int(fd.min() + fu.min()) + 1, int(fd.max() + fu.max()) + 2):
        q = np.arange(L - o); ok = (fd[q] + fu[q + o] + 1) == o
        if ok.any():
            qq = q[ok]; pair = x[:, qq, :] & x[:, qq + o, :]; coll[:, qq, :] |= pair; coll[:, qq + o, :] |= pair
    tot = x.mean(axis=(0, 2)); mono = (x & ~coll).mean(axis=(0, 2))
    return tot, mono


def evaluate(par, seed, ntraj=NTRAJ):
    li, lam, dL, rho, f = par
    tot, mono = simulate(li, lam, dL, rho, f, ntraj, seed)
    m = mono / max(mono.sum(), 1e-300); mu = E * m; cap = np.ones(L)
    if FLAG.any():                                                      # exact capture factors (CAPTURE067)
        YF = prof[FLAG].sum(); S = m[~FLAG].sum() / max(1 - YF / E, 1e-9)
        cap[FLAG] = np.maximum(prof[FLAG] * S / (E * np.maximum(m[FLAG], 1e-300)), 1.0)
        mc = m * cap; mu = E * mc / mc.sum()
    llc = nb_ll(prof, mu); nmono = mono[RN].sum()
    J = llc.sum() - 0.5 * (np.log(max(nmono, 1e-9) / N) / NSD) ** 2
    ttot = tot[RN].sum(); coll = 1 - nmono / ttot if ttot > 0 else 0.0
    if COLL is not None:                                                # measured share of collided ribosomes (COLL067)
        J -= 0.5 * (np.log(max(coll, 1e-4) / COLL) / COLLSD) ** 2
    return J, dict(tot=tot, mono=mono, mu=mu, llc=llc, nmono=nmono, coll=coll, cap=cap)


def held_out_gain_one(mono, c):
    """Validation only (a fit scored on its own profile is circular): gain per codon of the simulated monosome shape over a
    uniform profile for another replicate's profile (c), Poisson, on the codons that are not capture peaks of the fitted
    profile (their capture factors belong to the fitted library). Not used by the fit."""
    keep = ~FLAG; mk = mono[keep] / max(mono[keep].sum(), 1e-300); uk = np.full(keep.sum(), 1 / keep.sum()); ck = c[keep]; Er = ck.sum()
    return float((nb_ll(ck, Er * mk).sum() - nb_ll(ck, Er * uk).sum()) / keep.sum()) if Er > 0 else np.nan


def held_out_gain(mono):
    """Mean of held_out_gain_one over the other replicates of the same condition."""
    g_ = [held_out_gain_one(mono, c) for c in others.values()]
    g_ = [x for x in g_ if np.isfinite(x)]
    return float(np.mean(g_)) if g_ else np.nan


def rescale(par):
    """Time unit: mean log lambda over codons 0..n-2 = 0. Then the physical limits (LAMMIN067, LAMMAX067, relative to that
    mean; 2026-09-28, user option 1): every lambda(i) and lambda_exit is kept within [LAMMIN, LAMMAX]; clipping and rescaling
    are repeated until both hold (a few passes)."""
    li, lam, dL, rho, f = par
    for _ in range(20):
        if TUNIT == "log":
            s = -np.mean(np.log(lam[:L - 1]))
        else:                                                           # mean dwell time per codon = 1 (transit time = codons)
            s = np.log(np.mean(1 / lam[:L - 1]))
        lam = lam * np.exp(s); li = li * np.exp(s)
        lc = np.clip(lam, LAMMIN, LAMMAX)
        if np.allclose(lc, lam):
            break
        lam = lc
    return (li, lam, dL, rho, f)


def sensitivities(par, st, seed, rdet):
    """Measured sensitivities of the log monosome profile. Elongation rate: every codon (grouped). Restart: only codons in
    rdet (where simulated ribosomes collide), grouped the same way. Drop-off: one parameter per unit of DGRID codons (the
    unit's total drop-off, spread over its codons; one codon when DGRID = 1), one run per unit. Initiation: one run.
    With MPI067 = on the runs are split among the ranks and gathered."""
    li, lam, dL, rho, f = par
    y0 = np.log(np.maximum(st["mono"], 1e-12)); n = L
    Jl = np.zeros((n, n)); Jr = np.zeros((n, n)); nb = len(DBLOCKS); Jk = np.zeros((n, nb))
    tasks = []
    for o in range(SPACING):
        js = np.arange(o, n, SPACING)
        for which in ("lam", "rho"):
            jj = js if which == "lam" else js[rdet[js]]
            if len(jj):
                tasks.append(("g", o, which))
    tasks += [("k", k) for k in range(nb)] + [("i",)]

    def run(t):
        if t[0] == "g":
            o, which = t[1], t[2]; js = np.arange(o, n, SPACING); jj = js if which == "lam" else js[rdet[js]]
            eps = EPS_L if which == "lam" else EPS_R; l2, r2 = lam.copy(), rho.copy()
            if which == "lam":
                l2[jj] *= np.exp(eps)
            else:
                r2[jj] += eps
            return (np.log(np.maximum(simulate(li, l2, dL, r2, f, NTRAJ, seed)[1], 1e-12)) - y0) / eps
        if t[0] == "k":
            d2 = dL.copy(); blk = DBLOCKS[t[1]]; d2[blk] += EPS_K / len(blk)
            return (np.log(np.maximum(simulate(li, lam, d2, rho, f, NTRAJ, seed)[1], 1e-12)) - y0) / EPS_K
        return (np.log(np.maximum(simulate(li * np.exp(EPS_L), lam, dL, rho, f, NTRAJ, seed)[1], 1e-12)) - y0) / EPS_L

    mine = {i: run(t) for i, t in enumerate(tasks) if i % SIZE == RANK}
    res = {}
    if COMM is not None:
        for part in COMM.allgather(mine):
            res.update(part)
    else:
        res = mine
    ji = None
    for i, t in enumerate(tasks):
        d = res[i]
        if t[0] == "g":
            o, which = t[1], t[2]; js = np.arange(o, n, SPACING); jj = js if which == "lam" else js[rdet[js]]
            inb = np.zeros(n, bool)
            for j in js:
                inb[max(0, j - BAND_UP):j + BAND_DN + 1] = True
            g0 = np.median(d[~inb]) if (~inb).any() else 0.0
            M = Jl if which == "lam" else Jr
            for j in jj:
                bb = slice(max(0, j - BAND_UP), min(n, j + BAND_DN + 1)); M[bb, j] = d[bb] - g0 + g0 / len(js)
        elif t[0] == "k":
            Jk[:, t[1]] = d
        else:
            ji = d
    return Jl, Jk, Jr, ji


def normal_equations(par, st, J):
    Jl, Jk, Jr, ji = J
    m = st["mono"] / st["mono"].sum(); mu = st["mu"]
    w = rnb / (rnb + mu) if LIK == "nb" else np.ones_like(mu); score = (prof - mu) * w; info = mu * w + 1e-9
    score = np.where(FLAG, 0.0, score); info = np.where(FLAG, 1e-9, info)   # peaks are explained by their capture factor
    Jy = np.hstack([Jl, Jr, ji[:, None], Jk])                         # order: lambda (n), restart (n), initiation (1), drop-off blocks (nb)
    Jmu = Jy - m[None, :] @ Jy                                         # d log mu / d theta (shape normalisation)
    mN = st["mono"][RN] / max(st["mono"][RN].sum(), 1e-300); jN = mN @ Jy[RN]
    logN = np.log(max(st["nmono"], 1e-9) / N)
    g = Jmu.T @ score - (logN / NSD ** 2) * jN
    H = Jmu.T @ (info[:, None] * Jmu) + np.outer(jN, jN) / NSD ** 2
    return g, H


def reduce_units(g, H):
    """Tie the elongation rates to their units: parameters [lambda (L), restart (L), initiation (1), drop-off (nb)] ->
    [lambda units (NU), restart (L), initiation (1), drop-off (nb)]."""
    nrest = len(g) - L
    T = np.zeros((len(g), NU + nrest)); T[:L, :NU] = PU; T[L:, NU:] = np.eye(nrest)
    return T.T @ g, T.T @ H @ T, T


def evidence(g, H, base, test):
    """Per tested parameter: gain in log-likelihood if only that parameter is added after the base parameters have adjusted
    (Schur complement), its score after adjusting, and its standard error given the same."""
    Hxx = H[np.ix_(base, base)] + 1e-6 * np.eye(len(base)); Hkx = H[np.ix_(test, base)]
    X = np.linalg.solve(Hxx, np.c_[Hkx.T, g[base]])
    Hs = np.maximum(H[test, test] - np.einsum("ij,ji->i", Hkx, X[:, :-1]), 1e-12)
    gs = g[test] - Hkx @ X[:, -1]
    return gs ** 2 / (2 * Hs), gs, 1.0 / np.sqrt(Hs)


def restart_evidence(g, H, rdet, nl=None):
    """Per codon where ribosomes collide: evidence for a restart there after the elongation rates (nl parameters: L per
    codon, NU with units) and initiation adjust."""
    n = L; nl = L if nl is None else nl
    gain = np.full(n, np.nan); gs = np.full(n, np.nan); se = np.full(n, np.nan); idx = np.where(rdet)[0]
    if len(idx):
        base = np.r_[np.arange(nl), nl + n]
        a, b, c = evidence(g, H, base, nl + idx); gain[idx], gs[idx], se[idx] = a, b, c
    return gain, gs, se


def dropoff_evidence(g, H, nx):
    """Per drop-off block: gain in log-likelihood if only that block's drop-off is added, after the elongation rates, restart
    and initiation have adjusted (Schur complement), and the standard error of the block's drop-off given the same."""
    Hxx = H[:nx, :nx] + 1e-6 * np.eye(nx); Hkx = H[nx:, :nx]
    X = np.linalg.solve(Hxx, np.c_[Hkx.T, g[:nx]])
    Hs = np.diag(H[nx:, nx:]) - np.einsum("ij,ji->i", Hkx, X[:, :-1])
    gs = g[nx:] - Hkx @ X[:, -1]
    Hs = np.maximum(Hs, 1e-12)
    return gs ** 2 / (2 * Hs), gs, 1.0 / np.sqrt(Hs)


def place_dropoff(D, gs):
    """DROP067 = value: the blocks of the start part and of the end part each sum to their part's value. Blocks already
    carrying drop-off are scaled together; if a part has none yet, the value goes to the blocks with positive evidence score in
    proportion to it, or else to the single block with the largest score (never an even spread)."""
    D = D.copy()
    for R, V in ((~LATE, DSTART), (LATE, DEND)):
        if V <= 0:
            D[R] = 0.0; continue
        if D[R].sum() > 0:
            D[R] = D[R] * V / D[R].sum(); continue
        w = np.maximum(gs[R], 0.0) * DALLOW[R]
        if w.sum() <= 0:
            g_ = np.where(DALLOW[R], gs[R], -np.inf); w = np.zeros(R.sum()); w[int(np.argmax(g_))] = 1.0
        D[R] = V * w / w.sum()
    return D


def set_dropoff(D):
    dL2 = np.zeros(L)
    for k, blk in enumerate(DBLOCKS):
        dL2[blk] = D[k] / len(blk)
    return dL2


def step_builder(par, st, J, rdet, active, rkeep, gsk):
    li, lam, dL, rho, f = par; n = L; nb = len(DBLOCKS); nx = 2 * n + 1
    g, H = normal_equations(par, st, J)
    gr, Hr, T = reduce_units(g, H)                                     # elongation rates tied to their units (UNITMIN067)
    keep = np.r_[np.ones(NU, bool), rkeep, True, active]               # parameters that may move this round
    gk, Hk = gr[keep], Hr[np.ix_(keep, keep)]
    dH = np.diag(Hk); floor = np.median(dH[dH > 0]) if (dH > 0).any() else 1.0

    def build(mu_d):
        # Levenberg-Marquardt with a floor: parameters the data barely move get small steps; the damping changes the path of
        # the fit, not its objective
        sr_ = np.zeros(len(gr)); sr_[keep] = np.linalg.solve(Hk + mu_d * np.diag(dH + floor) + 1e-6 * np.eye(len(gk)), gk)
        st_ = T @ sr_                                                   # back to one value per codon
        sl, sr, si, sk = st_[:n], st_[n:2 * n], st_[2 * n], st_[nx:]
        sl = np.clip(sl, -1, 1); sr = np.clip(sr, -1, 1); si = np.clip(si, -1, 1); sk = np.clip(sk, -0.2, 0.2)
        if np.abs(sk).sum() > KTOT:                                  # at most KTOT change of log survival per round
            sk = sk * KTOT / np.abs(sk).sum()
        D = np.array([dL[blk].sum() for blk in DBLOCKS]); D = np.maximum(D + sk, 0.0) * DALLOW
        if DROP == "value":
            D = place_dropoff(D, gsk)
        elif D[LATE].sum() > DMAX:                                         # drop-off after the first window: limit from the measured RPF profile
            D[LATE] = D[LATE] * DMAX / D[LATE].sum()
        if DROP == "limit" and D[~LATE].sum() > DWIN:                    # drop-off inside the first window: limit from the entry capacity
            D[~LATE] = D[~LATE] * DWIN / D[~LATE].sum()
        rho2 = np.where(rkeep, np.clip(rho + sr, 0.0, 6.0), rho); rho2[~rdet] = 0.0; rho2[~INREG] = 0.0
        return (float(np.clip(li * np.exp(si), 1e-6, 10.0)), np.clip(lam * np.exp(sl), 1e-4, 1e2), set_dropoff(D), rho2, f.copy())
    return build, g, H


def footprint_sweep(par, st, seed):
    """Footprint changed by one step for a whole block of KSTEP codons; blocks at least SPACING codons apart are tried in the
    same run; a change is kept where the log-likelihood over the block's band improves by more than FPTHR. The gain of every
    tried change is recorded per block (evidence; negative = the current footprint explains the profile better)."""
    li, lam, dL, rho, f = par; base = st["llc"]; n = L; changed = 0
    step_b = int(np.ceil(SPACING / KSTEP))
    for delta in (-1, 1):
        for o in range(step_b):
            blks = [BLOCKS[k] for k in range(o, len(BLOCKS), step_b)]
            blks = [bk for bk in blks if (f[bk] + delta >= FMIN).all() and (f[bk] + delta <= FMAX).all() and FALLOW[bk[0] // KSTEP]]
            if not blks:
                continue
            f2 = f.copy()
            for bk in blks:
                f2[bk] += delta
            _, s2 = evaluate((li, lam, dL, rho, f2), seed)
            for bk in blks:
                bb = slice(max(0, bk[0] - BAND_UP), min(n, bk[-1] + BAND_DN + 1)); gn = s2["llc"][bb].sum() - base[bb].sum()
                FPGAIN[0 if delta < 0 else 1][bk[0] // KSTEP] = gn
                if gn > FPTHR:
                    f[bk] += delta; changed += len(bk)
    return (li, lam, dL, rho, f), changed


# ---------------- fit
seed0 = (zlib.crc32(f"{GENE}|{GROUP}|{FITREP}".encode()) + 7919 * SEEDOFF) % (2**31 - 1)
BLOCKS = [np.arange(s_, min(s_ + KSTEP, L)) for s_ in range(0, L, KSTEP)]          # footprint blocks
DBLOCKS = [np.arange(s_, min(s_ + DGRID, L)) for s_ in range(0, L, DGRID)]         # drop-off units: DGRID = 1 is per codon

def dropoff_limit(p, F):
    """Upper limit of the total drop-off (user, 2026-09-25): the loss of ribosomes between the start and the end cannot be larger
    than the fall of footprints per codon from the first to the last 30 codons (first and last third below 60 codons; the last
    sense codon is left out, it carries the stop-codon peak). Codons 0-15 stay in and are divided by the cycloheximide
    knowledge factor F. Counting noise: the lower 95 % end of the ratio end/start is used, so noise cannot forbid real drop-off.
    The limit applies to the drop-off after the first window (user, 2026-09-25: loss inside the first 30 codons is invisible to
    this measure; it is limited by entry_capacity_limit instead).
    Returns the limit on log survival (sum of dL), the ratio and its lower end."""
    w = 30 if L >= 60 else max(L // 3, 1); c = min(16, w)
    s0, s1, a = p[:c].sum(), p[c:w].sum(), p[L - 1 - w:L - 1].sum()
    b = s0 / F + s1
    if a <= 0 or b <= 0:
        return np.inf, np.nan, np.nan
    r = a / b; lo = r * np.exp(-1.96 * np.sqrt(1 / a + (s0 / F ** 2 + s1) / b ** 2))
    return (max(0.0, -np.log(lo)) if DCAP == "on" else np.inf), r, lo


def dropoff_values(p, F):
    """The four drop-off numbers of the measured RPF profile (user, 2026-09-26). Start loss: footprints per codon in codons
    16..w-1 against codons 0..15 divided by the cycloheximide factor F. Cycloheximide effect: share of the footprints in codons
    0..15 attributed to the drug by F (1 - 1/F), and that amount as a share of the first window's footprints. End loss:
    footprints per codon in the last w sense codons (the last one left out) against the first w codons (codons 0..15 divided by
    F). Total ribosome loss = 1 - exp(-(D_start + D_end)). D = -ln(ratio), at least 0; se from counting noise."""
    w = 30 if L >= 60 else max(L // 3, 1); c = min(16, w)
    s0, s1, a = p[:c].sum(), p[c:w].sum(), p[L - 1 - w:L - 1].sum(); b = s0 / F + s1
    out = dict(chx_factor=F, chx_share_codons0_15=1 - 1 / F, chx_share_first_window=(s0 - s0 / F) / max(s0 + s1, 1e-12))
    if w > c and s0 > 0 and s1 > 0:
        rs = (s1 / (w - c)) / ((s0 / F) / c)
        out.update(start_ratio=rs, D_start=max(0.0, -np.log(rs)), D_start_se=np.sqrt(1 / s1 + 1 / s0))
    else:
        out.update(start_ratio=np.nan, D_start=0.0, D_start_se=np.nan)
    if a > 0 and b > 0:
        re = a / b
        out.update(end_ratio=re, D_end=max(0.0, -np.log(re)), D_end_se=np.sqrt(1 / a + (s0 / F ** 2 + s1) / b ** 2))
    else:
        out.update(end_ratio=np.nan, D_end=0.0, D_end_se=np.nan)
    out.update(loss_start=1 - np.exp(-out["D_start"]), loss_end=1 - np.exp(-out["D_end"]),
               loss_total=1 - np.exp(-(out["D_start"] + out["D_end"])))
    return out


WIN = 30 if L >= 60 else max(L // 3, 1)
DMAX, DRATIO, DRATIO_LO = dropoff_limit(prof, CHXF)
DV = dropoff_values(prof, CHXF)
if DVMODE == "body":
    if L - 1 >= 360:
        wa, wb = prof[30:180], prof[L - 151:L - 1]
    else:
        n3 = max((L - 1 - 30) // 3, 1); wa, wb = prof[30:30 + n3], prof[L - 1 - n3:L - 1]
    if wa.sum() > 0 and wb.sum() > 0:
        rb = wb.mean() / wa.mean(); DV.update(end_ratio=rb, D_end=max(0.0, -np.log(rb)), D_end_se=float(np.sqrt(1 / wa.sum() + 1 / wb.sum())))
    else:
        DV.update(end_ratio=np.nan, D_end=0.0, D_end_se=np.nan)
    DV["D_start"] = 0.0; DV["D_start_se"] = np.nan; DV["start_ratio"] = np.nan; DV["start_source"] = "none (not determined by the profile)"
    if DSTARTX.startswith("file:"):                                   # per-profile values from the protein check (072)
        tf = pd.read_csv(DSTARTX[5:]); row = tf[(tf.gene == GENE) & (tf.group == GROUP) & (tf.replicate == FITREP)]
        if len(row) and row.source.iloc[0] != "none":
            r0 = row.iloc[0]
            DV["D_end"] = float(r0.D_end_used); DV["D_start"] = float(r0.D_start)
            DV.update(start_source="translation-rate check (072)", S_protein=float(r0.S_protein), S_low=float(r0.S_low), S_high=float(r0.S_high),
                      D_total_protein=float(r0.D_total), D_max_protein=float(r0.D_max_protein), D_end_profile=float(r0.D_end))
    elif DSTARTX != "none":
        DV["D_start"] = float(DSTARTX); DV["start_source"] = "given value"
    DV.update(loss_start=1 - np.exp(-DV["D_start"]), loss_end=1 - np.exp(-DV["D_end"]), loss_total=1 - np.exp(-(DV["D_start"] + DV["D_end"])))
DV["mode"] = DVMODE
DSTART, DEND = DV["D_start"], DV["D_end"]
FPTHR = 2.0 if THR is None else THR
FPGAIN = [np.full((L + KSTEP - 1) // KSTEP, np.nan), np.full((L + KSTEP - 1) // KSTEP, np.nan)]
if DROP == "value":
    say(f"drop-off values: start loss {DV['loss_start']:.3f} (D {DSTART:.3f} +- {DV['D_start_se']:.3f}), cycloheximide factor {CHXF} "
        f"(share of codons 0-15 {DV['chx_share_codons0_15']:.3f}, of the first window {DV['chx_share_first_window']:.3f}), end loss "
        f"{DV['loss_end']:.3f} (D {DEND:.3f} +- {DV['D_end_se']:.3f}), total ribosome loss {DV['loss_total']:.3f}")
LATE = np.array([blk[0] >= WIN for blk in DBLOCKS]); DWIN = np.inf      # drop-off blocks after the first window
PEAKS = np.where(prof[:L - 1] >= PEAKX * np.median(prof[NSKIP_N:L - 1]))[0]
if REGION == "peaks":
    INREG = np.zeros(L, bool)
    for pk in PEAKS:
        INREG[max(0, pk - UPWIN):pk + 1] = True
else:
    INREG = np.ones(L, bool)
DALLOW = np.array([INREG[blk].any() or blk[0] < WIN for blk in DBLOCKS])    # drop-off units allowed
REGION_FALLBACK = False
if not DALLOW[LATE].any():                                              # no peak after the first window: end part anywhere after it
    DALLOW[LATE] = True; REGION_FALLBACK = True
FALLOW = np.array([INREG[blk].any() for blk in BLOCKS])                 # footprint blocks allowed
say(f"region: {REGION}; peaks (count >= {PEAKX} x median) at codons {PEAKS.tolist()}; allowed: {int(INREG.sum())} codons for restart and "
    f"footprint, {int(DALLOW.sum())} drop-off units" + (" (end part: no peak after the first window, all codons after it)" if REGION_FALLBACK else ""))


def entry_capacity_limit(par, st, seed):
    """Limit of the drop-off inside the first window (user, 2026-09-25: invisible is not 0 and not all). Ribosomes cannot enter
    faster than the start region takes them up: the entry capacity J_cap is the flux at the stop codon in the Gillespie
    simulation with lambda_ini = 10 and no drop-off (current lambda, restart, footprint). The flux leaving the window J_w is the
    current flux at the stop divided by the survival after the window. Survival inside the window >= J_w / J_cap, so the window's
    drop-off (sum of dL) <= ln(J_cap / J_w)."""
    li, lam, dL, rho, f = par
    if DCAP == "off":
        return np.inf, np.nan, np.nan
    tot_c, _ = simulate(10.0, lam, np.zeros(L), rho, f, NTRAJ, seed + 7777)
    jcap = tot_c[L - 1] * lam[L - 1]; jw = st["tot"][L - 1] * lam[L - 1] / np.exp(-dL[WIN:L - 1].sum())
    if jcap <= 0 or jw <= 0:
        return np.inf, jcap, jw
    return max(0.0, np.log(jcap / jw)), jcap, jw
say(f"drop-off limit: footprints per codon last/first window {DRATIO:.3f} (lower 95 % end {DRATIO_LO:.3f}, cycloheximide factor {CHXF}); "
    f"total drop-off (sum of dL) at most {DMAX:.3f}" + (" (limit off)" if DCAP == "off" else ""))
BIC = 0.5 * np.log(L)                                                  # gain needed for one drop-off block (simplest explanation)
placed = DROP != "value"
par = (0.02, np.ones(L), np.zeros(L), np.zeros(L), np.full(L, 9))
active = np.zeros(len(DBLOCKS), bool)
rows = []; fails = 0; Jsave = None; Jhist = []; nsens = 0; it0 = 0; Jbest = -np.inf; parbest = par; JCAP = JW = np.nan
if RESUME:
    ck = pickle.load(open(TAG + ".ckpt.pkl", "rb"))
    par, fails, Jhist, nsens, placed, active, rows, FPGAIN, it0 = (ck[k] for k in ("par", "fails", "Jhist", "nsens", "placed", "active", "rows", "FPGAIN", "it"))
    Jbest, parbest = ck.get("Jbest", -np.inf), ck.get("parbest", par)
    say(f"resumed from the checkpoint before round {it0} (objective history {len(Jhist)} rounds)")
for it in range(it0, NIT + 1):
    seed = seed0 + it
    J0, st = evaluate(par, seed)
    if J0 > Jbest:                                                       # best evaluated state so far (fixed 2026-09-29)
        Jbest, parbest = J0, par
    cf = np.where(st["tot"] > 0, 1 - st["mono"] / np.maximum(st["tot"], 1e-12), 0.0)
    rdet = cf >= CF_MIN                                                  # restart determinable where ribosomes collide
    hog = held_out_gain(st["mono"])
    rows.append(dict(kind="trace", it=it, objective=J0, ll=st["llc"].sum(), N_mono=st["nmono"], N_target=N,
                     collided=1 - st["mono"].sum() / max(st["tot"].sum(), 1e-12), lam_ini=par[0],
                     survival=float(np.exp(-par[2][:L - 1].sum())), dropoff_blocks=int(active.sum()), restart_determinable=int(rdet.sum()),
                     restart_codons=int((par[3] > 0.05).sum()), fp_changed=int((par[4] != 9).sum()), held_out_gain_per_codon=hog))
    say(f"round {it}: objective {J0:.1f}, monosome ribosomes {st['nmono']:.2f} / {N:.2f}, collided {rows[-1]['collided']:.3f}, "
        f"survival {rows[-1]['survival']:.3f}, drop-off blocks {int(active.sum())}, restart determinable at {int(rdet.sum())} codons, "
        f"restart {rows[-1]['restart_codons']}, footprint changed {rows[-1]['fp_changed']}, drop-off first {WIN} codons "
        f"{par[2][:WIN].sum():.3f}, after {par[2][WIN:L - 1].sum():.3f} (limit {DMAX:.3f}), held-out gain per codon {hog:.4f}")
    if it == NIT:
        break
    DWIN, JCAP, JW = entry_capacity_limit(par, st, seed)
    t0 = time.time()
    if it % REUSE == 0 or Jsave is None:
        J = sensitivities(par, st, seed, rdet); Jsave = J; nsens += 1
    else:
        J = Jsave
    g0, H0 = normal_equations(par, st, J); g0, H0, _ = reduce_units(g0, H0)
    gain, gs, se = dropoff_evidence(g0, H0, NU + L + 1)
    rgain, rgs, rse = restart_evidence(g0, H0, rdet, NU)
    rkeep = rdet.copy() if THR is None else (rdet & ((par[3] > 0.05) | ((np.nan_to_num(rgain) > THR) & (np.nan_to_num(rgs) > 0))))
    rkeep = rkeep & INREG
    if not placed:                                                       # first placement of the drop-off values by evidence
        par = (par[0], par[1], set_dropoff(place_dropoff(np.zeros(len(DBLOCKS)), gs)), par[3], par[4]); J0, st = evaluate(par, seed); placed = True
        Dp = np.array([par[2][b].sum() for b in DBLOCKS])
        say(f"   drop-off placed: start part in blocks {np.where(~LATE & (Dp > 0))[0].tolist()}, end part in blocks "
            f"{np.where(LATE & (Dp > 0))[0].tolist()}; objective {J0:.1f}")
    D = np.array([par[2][blk].sum() for blk in DBLOCKS])
    thr_d = BIC if THR is None else THR
    active = ((D > 0) | ((gain > thr_d) & (gs > 0))) & DALLOW           # add a block only if drop-off explains the profile better
    build, g, H = step_builder(par, st, J, rdet, active, rkeep, gs)
    accepted = False
    for mu_d in (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        cand = rescale(build(mu_d)); J1, st1 = evaluate(cand, seed)
        if J1 > J0:
            par, st, J0, accepted = cand, st1, J1, True
            break
    if COMM is not None:
        par, st, J0, accepted = COMM.bcast((par, st, J0, accepted), root=0)
    D = np.array([par[2][blk].sum() for blk in DBLOCKS]); active = D > 0
    if it % FP_EVERY == FP_EVERY - 1:
        par_b, J0_b, st_b = par, J0, st
        par, nchg = footprint_sweep((par[0], par[1].copy(), par[2].copy(), par[3].copy(), par[4].copy()), st, seed); J0, st = evaluate(par, seed)
        if J0 < J0_b:                                                    # keep the sweep only if the whole profile does not get worse (2026-09-27)
            say(f"   footprint sweep reverted: objective {J0:.1f} < {J0_b:.1f}")
            par, J0, st, nchg = par_b, J0_b, st_b, 0
        if COMM is not None:
            par, nchg, J0, st = COMM.bcast((par, nchg, J0, st), root=0)
        say(f"   footprint sweep: {nchg} codons changed")
    say(f"   entry capacity {JCAP:.4f}, flux leaving the first {WIN} codons {JW:.4f}: drop-off there at most {DWIN:.3f}")
    say(f"   round {it} step {'accepted' if accepted else 'not improved'} ({time.time() - t0:.0f} s); drop-off evidence above the "
        f"threshold in {int(((gain > thr_d) & (gs > 0)).sum())} blocks; restart in the model at {int(rkeep.sum())} codons")
    fails = 0 if accepted else fails + 1
    if CKPT == "on" and MAIN:
        Jb_, pb_ = Jbest, parbest
        Jh_ = Jhist + [Jb_]
        pickle.dump(dict(par=par, fails=fails, Jhist=Jh_, nsens=nsens, placed=placed, active=active, rows=rows, FPGAIN=FPGAIN, it=it + 1, Jbest=Jb_, parbest=pb_),
                    open(TAG + ".ckpt.tmp", "wb")); os.replace(TAG + ".ckpt.tmp", TAG + ".ckpt.pkl")
    if fails >= PATIENCE:                                                # stop after PATIENCE rounds in a row without improvement
        break
    Jhist.append(Jbest)
    if STOPTOL > 0 and len(Jhist) >= 4 and Jhist[-1] - Jhist[-4] < STOPTOL * L:
        say(f"   stop: best objective improved by {Jhist[-1] - Jhist[-4]:.2f} over the last three rounds (< {STOPTOL} x {L} codons)")
        break
if np.isfinite(Jbest) and parbest is not par:                          # return the best state reached (2026-09-27)
    say(f"final state: the best round (objective {Jbest:.1f}); last round {J0:.1f}")
    par = parbest
# uncertainty of the drop-off per block (after the other parameters adjust) and of log lambda, at the final state
Jf0, stf = evaluate(par, seed0 + 500)
cf = np.where(stf["tot"] > 0, 1 - stf["mono"] / np.maximum(stf["tot"], 1e-12), 0.0); rdet = cf >= CF_MIN
Jf = sensitivities(par, stf, seed0 + 500, rdet); gF, HF = normal_equations(par, stf, Jf)
gRF, HRF, _ = reduce_units(gF, HF)
gainF, gsF, seF = dropoff_evidence(gRF, HRF, NU + L + 1)
rgainF, rgsF, rseF = restart_evidence(gRF, HRF, rdet, NU)
nx = 2 * L + 1; Hx = HF[:nx, :nx] + 1e-6 * np.eye(nx)
# the time unit is free (all log elongation rates and log lambda_ini shifted together leave the profile unchanged); the rates
# are reported with mean log lambda = 0, so the uncertainty is computed with that shift fixed (2026-09-27: without this the
# standard errors were ~400 on the log scale)
u_ = np.zeros(nx); u_[:L] = 1.0; u_[2 * L] = 1.0; u_ /= np.linalg.norm(u_)
Hx = Hx + 1e6 * np.outer(u_, u_)
if os.environ.get("DUMPH067") and MAIN:                                 # diagnostics only
    np.savez(os.environ["DUMPH067"], H=HF, Hx=Hx, g=gF, rdet=rdet, L=L)
try:
    se_lam = np.sqrt(np.clip(np.diag(np.linalg.inv(Hx))[:L], 0, None))
except np.linalg.LinAlgError:
    se_lam = np.full(L, np.nan)
# ---------------- final
li, lam, dL, rho, f = par
tot, mono = simulate(li, lam, dL, rho, f, 128, seed0 + 999)
m = mono / mono.sum(); u = np.full(L, 1 / L)
# per-codon uncertainty of log lambda (2026-09-27): the counting noise of the codon's own expected count, 1 / sqrt(E m_i);
# on the synthetic mRNA at 1,066 and 4,018 footprints the actual error lies within 2 of these at 85-89 % of codons (95 % if
# exact). The matrix value (se_log_lam_matrix) is kept for diagnostics only: the grouped sensitivities leave near-flat
# directions near the start and simulation noise inflates the information, so it is not a usable uncertainty.
for rep, c in sorted(others.items()):
    Er = c.sum()
    rows.append(dict(kind="score", scored_replicate=rep, footprints=Er, ll_fit=nb_ll(c, Er * m).sum(), ll_uniform=nb_ll(c, Er * u).sum(),
                     gain_per_codon=(nb_ll(c, Er * m).sum() - nb_ll(c, Er * u).sum()) / L, gain_per_codon_without_peaks=held_out_gain_one(mono, c)))
rows.append(dict(kind="score", scored_replicate=FITREP, footprints=E, ll_fit=nb_ll(prof, E * m).sum(), ll_uniform=nb_ll(prof, E * u).sum(),
                 gain_per_codon=(nb_ll(prof, E * m).sum() - nb_ll(prof, E * u).sum()) / L))
cf2 = np.where(tot > 0, 1 - mono / np.maximum(tot, 1e-12), 0.0)
blk_of = np.zeros(L, int)
for k, blk in enumerate(DBLOCKS):
    blk_of[blk] = k
Dfin = np.array([dL[blk].sum() for blk in DBLOCKS])
for i in range(L):
    k = blk_of[i]
    rows.append(dict(kind="params", codon=i, capture_peak=bool(FLAG[i]), capture_factor=float(stf["cap"][i]), lam=lam[i], lam_unit=int(UNIT_OF[i]), lam_unit_codons=len(UNITS[UNIT_OF[i]]),
                     se_log_lam=1 / np.sqrt(max(E * m[UNITS[UNIT_OF[i]]].sum(), 1e-9)), se_log_lam_matrix=se_lam[i], kappa=lam[i] * dL[i], dL=dL[i], dropoff_block=k,
                     dropoff_block_total=Dfin[k], dropoff_block_se=seF[k], dropoff_block_evidence=gainF[k],
                     restart=lam[i] * np.exp(rho[i]) if rdet[i] else np.nan, rho=rho[i] if rdet[i] else np.nan,
                     restart_determinable=bool(rdet[i]), in_region=bool(INREG[i]), restart_evidence=rgainF[i], restart_score=rgsF[i], restart_se=rseF[i],
                     footprint_evidence_minus1=FPGAIN[0][i // KSTEP], footprint_evidence_plus1=FPGAIN[1][i // KSTEP], footprint=int(f[i]), sim_mono=mono[i], sim_total=tot[i], collided=cf2[i], measured=prof[i]))
rows.append(dict(kind="summary", gene=GENE, group=GROUP, fitted_replicate=FITREP, seedoff=SEEDOFF, codons=L, footprints=E, lam_ini=li, lam_exit=lam[-1],
                 N_mono=mono[RN].sum(), N_target=N, survival=float(np.exp(-dL[:L - 1].sum())), restart_codons=int(((rho > 0.05) & rdet).sum()), restart_determinable=int(rdet.sum()), dropoff_blocks=int((Dfin > 0).sum()),
                 fp_changed=int((f != 9).sum()), dropoff_window=float(dL[:WIN].sum()), dropoff_after_window=float(dL[WIN:L - 1].sum()),
                 dropoff_unit_codons=DGRID, dropoff_window_limit=DWIN, entry_capacity=JCAP, flux_leaving_window=JW, dropoff_limit=DMAX, window_ratio=DRATIO, window_ratio_lo=DRATIO_LO,
                 **{f"dv_{k_}": v_ for k_, v_ in DV.items()}, threshold=THR,
                 capture_peaks=int(FLAG.sum()), capture_excess_share=CAPEXCESS, stoptol=STOPTOL, reuse=REUSE, sensitivity_rounds=nsens, region=REGION, peakx=PEAKX, upwin=UPWIN, peaks=" ".join(map(str, PEAKS.tolist())), region_fallback=REGION_FALLBACK, rounds=int(max(r["it"] for r in rows if r["kind"] == "trace"))))
if MAIN:
    pd.DataFrame(rows).to_csv(TAG + ".csv", index=False)
say(f"done: lambda_ini {li:.4f}, lambda_exit {lam[-1]:.3f}, monosome ribosomes {mono[RN].sum():.2f} / {N:.2f}, survival {np.exp(-dL[:L - 1].sum()):.3f}, "
    f"restart codons {(rho > 0.05).sum()}, footprint changed {(f != 9).sum()}")
if CKPT == "on" and MAIN and os.path.exists(TAG + ".lock"):
    os.remove(TAG + ".lock")
log.close()
