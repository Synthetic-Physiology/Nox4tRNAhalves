"""169 — How large an effect can the HEK293 libraries exclude, and how many separated features are expected by chance? From the
per-library feature values of 162 (LibraryFeatureTest_162.csv).

Question (user 2026-10-13, "run all checks"). (1) Size of the null result with Nox4 overexpression: for every feature and measure (fit,
counts, counts5) the difference Nox4 overexpression − control with its Welch 95 % confidence interval (CI); compared with the irradiation
difference (U251 24 h − before) of the same feature: is an effect of the U251 size, in either direction, outside the HEK293 CI?
(2) Chance hits: per data set and measure the number of features whose groups separate without overlap, against the number expected when
the labels carry no information. Expected per feature: 2 of 20 assignments for 3 vs 3 (0.10), 2 of 10 for 2 vs 3 (0.20). Because the
features are correlated, the null is taken from all relabelings of the libraries at once: for each assignment of libraries to groups the
number of separated features is counted (20 assignments HEK293, 10 U251); the real count is compared with that distribution.
Outputs: FeatureTestPowerAndChance_169.csv (kind bound, chance, chance_assignment), .log.
"""
import itertools, os
import numpy as np, pandas as pd
from scipy import stats
A = "Ribomodel/Nox4tRNA/Nox4tRNAAnalyses"; os.chdir(A)
log = open("FeatureTestPowerAndChance_169.log", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()


def welch_ci(a, b, level=0.95):
    a, b = np.asarray(a, float), np.asarray(b, float); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); q = stats.t.ppf(0.5 + level / 2, df)
    diff = b.mean() - a.mean(); return diff, diff - q * se, diff + q * se, se


d = pd.read_csv("LibraryFeatureTest_162.csv", low_memory=False); L = d[(d.kind == "library") & (d.measure != "reads")]
CTRL = {"U251": "before", "HEK293": "control"}; rows = []
# (1) bounds
say("== (1) Nox4 overexpression − control with Welch 95 % CI, against the irradiation difference of the same feature")
for meas in ("fit", "counts", "counts5"):
    say(f"-- measure {meas}")
    for feat in L.feature.unique():
        h = L[(L.cell == "HEK293") & (L.measure == meas) & (L.feature == feat)]; u = L[(L.cell == "U251") & (L.measure == meas) & (L.feature == feat)]
        dh, lo, hi, se = welch_ci(h[h.group == "control"].value, h[h.group != "control"].value)
        du = u[u.group != "before"].value.mean() - u[u.group == "before"].value.mean()
        excl = bool(not (lo <= du <= hi) and not (lo <= -du <= hi))
        rows.append(dict(kind="bound", measure=meas, feature=feat, hek_difference=dh, hek_ci_low=lo, hek_ci_high=hi, hek_se=se, u251_difference=du,
                         u251_size_excluded_both_signs=excl, u251_same_sign_excluded=bool(not (lo <= du <= hi)), ci_half_width=(hi - lo) / 2))
        say(f"  {feat:34s} HEK {dh:+.4f} [{lo:+.4f}, {hi:+.4f}]  U251 {du:+.4f}  U251 size excluded (both signs): {excl}")
# (2) chance hits, joint relabeling
say("== (2) separated features: real count against all relabelings of the libraries (features kept together)")
for cell in ("U251", "HEK293"):
    for meas in ("fit", "counts", "counts5"):
        W = L[(L.cell == cell) & (L.measure == meas)].pivot(index="feature", columns="library", values="value")
        g = L[(L.cell == cell) & (L.measure == meas)].drop_duplicates("library").set_index("library").group
        libs = list(W.columns); nc = int((g[libs] == CTRL[cell]).sum()); real = tuple(sorted(l for l in libs if g[l] == CTRL[cell]))
        counts = {}
        for ctrl in itertools.combinations(libs, nc):
            a = W[list(ctrl)].values; b = W[[l for l in libs if l not in ctrl]].values
            counts[tuple(sorted(ctrl))] = int(((b.min(1) > a.max(1)) | (b.max(1) < a.min(1))).sum())
        n_real = counts[real]; null = np.array(list(counts.values())); n_assign = len(null); p_sep = 2 / n_assign
        p_joint = (null >= n_real).mean()
        rows.append(dict(kind="chance", cell=cell, measure=meas, features=len(W), separated_real=n_real, expected_per_feature=p_sep,
                         expected_count=len(W) * p_sep, relabelings=n_assign, null_mean=null.mean(), null_max=null.max(), p_joint=p_joint,
                         binomial_p=stats.binom.sf(n_real - 1, len(W), p_sep)))
        for k, v in counts.items():
            rows.append(dict(kind="chance_assignment", cell=cell, measure=meas, control_libraries=" | ".join(k), separated=v, real=(k == real)))
        say(f"  {cell} {meas}: {n_real} of {len(W)} separate; expected {len(W) * p_sep:.1f} ({p_sep:.2f} each); relabelings ({n_assign}): mean {null.mean():.1f}, "
            f"max {null.max()}, share with >= {n_real}: {p_joint:.2f} (binomial, ignoring correlation: {stats.binom.sf(n_real - 1, len(W), p_sep):.3f}); "
            f"counts over relabelings: {sorted(null.tolist(), reverse=True)}")
pd.DataFrame(rows).to_csv("FeatureTestPowerAndChance_169.csv", index=False)
