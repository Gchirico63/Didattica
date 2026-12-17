"""
Absorption titration of a dye (or metal complex) with DNA
=========================================================
Biophotonics 2025-26 - exercise on binding constants from absorption spectra.

Model (one binding site, two states, additive absorbances, path l = 1 cm):
    D_free + DNA_free  <->  D_bound,      K = D_b / (D_f [DNA]_f)
    A = l (eps_f D_f + eps_b D_b),         D_0 = D_f + D_b,  P = total DNA

Exact solution (mass balance on BOTH dye and DNA):
    D_b = 0.5 * [ (D0 + P + 1/K) - sqrt((D0 + P + 1/K)^2 - 4 D0 P) ]
Approximation used on the slides ([DNA]_f ~ P, valid only if D0 << 1/K):
    D_b = D0 * P K / (1 + P K)

What the script does
--------------------
1. simulates noisy titrations for two cases:
     case A: D0*K = 0.2  (approximation acceptable)
     case B: D0*K = 20   (approximation fails: DNA depletion)
2. estimates K in two ways:
     (i)  double-reciprocal (Benesi-Hildebrand-type) linear fit of
          (eps_b - eps_f)/(eps - eps_f) = 1 + 1/(K [DNA])   vs 1/[DNA]
     (ii) direct non-linear least-squares fit of A(P) with the exact model
3. repeats each simulated experiment N_MC times (Monte Carlo) to show the
   bias and the spread of the two estimators.

Questions for the students
--------------------------
Q1. Why is the double-reciprocal plot so noisy at low [DNA]? Which points dominate the fit?
Q2. Compare the K histograms of the two methods in case A. Which estimator is biased? Which is more precise?
Q3. In case B the approximation [DNA]_f ~ P fails. By how much is K wrong? Why?
Q4. Change NOISE_A to 0.0005 and 0.005. How do the conclusions change?
Q5. The slide problem uses K = 1e6 M^-1. What dye concentration would satisfy D0*K < 0.1?
    What absorbance would that give with eps ~ 2e4 M^-1 cm^-1? What technique would you use instead?
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

rng = np.random.default_rng(1)

# ---------------- parameters ----------------
EPS_F = 20000.0     # M^-1 cm^-1, free dye
EPS_B = 11000.0     # M^-1 cm^-1, bound dye (hypochromism, as in the Cu-complex data)
L_CM = 1.0          # cm, path length
NOISE_A = 0.002     # absorbance noise (1 sigma), typical of a good spectrophotometer
N_POINTS = 12       # titration points
N_MC = 400          # Monte Carlo repetitions

CASES = {
    "A: D0*K = 0.2": dict(K=1e4, D0=20e-6),
    "B: D0*K = 20":  dict(K=1e6, D0=20e-6),
}


# ---------------- models ----------------
def bound_exact(P, K, D0):
    s = D0 + P + 1.0 / K
    return 0.5 * (s - np.sqrt(s**2 - 4.0 * D0 * P))


def bound_approx(P, K, D0):
    return D0 * P * K / (1.0 + P * K)


def absorbance(P, K, D0, eps_f=EPS_F, eps_b=EPS_B):
    Db = bound_exact(P, K, D0)
    return L_CM * (eps_f * (D0 - Db) + eps_b * Db)


# ---------------- estimators ----------------
def fit_double_reciprocal(P, A, D0):
    """Slide method: eps_b taken as known, [DNA]_f ~ P."""
    eps = A / (L_CM * D0)
    y = (EPS_B - EPS_F) / (eps - EPS_F)
    x = 1.0 / P
    slope, intercept = np.polyfit(x, y, 1)
    return 1.0 / slope if slope > 0 else np.nan


def fit_nonlinear(P, A, D0, K0):
    """Direct fit of A(P) with the exact model; K and eps_b are free."""
    f = lambda P, logK, eps_b: absorbance(P, 10**logK, D0, EPS_F, eps_b)
    try:
        popt, _ = curve_fit(f, P, A, p0=[np.log10(K0) + 0.3, 0.8 * EPS_F], maxfev=5000)
        return 10**popt[0]
    except RuntimeError:
        return np.nan


# ---------------- simulation ----------------
fig, axes = plt.subplots(len(CASES), 3, figsize=(13, 7.5))

for row, (name, c) in enumerate(CASES.items()):
    K, D0 = c["K"], c["D0"]
    # DNA from 0.1/K to 10/K, plus enough to saturate when D0 is large
    P = np.logspace(np.log10(0.1 / K), np.log10(10.0 / K + 3 * D0), N_POINTS)
    A_true = absorbance(P, K, D0)

    K_dr, K_nl = [], []
    for i in range(N_MC):
        A = A_true + rng.normal(0, NOISE_A, P.size)
        K_dr.append(fit_double_reciprocal(P, A, D0))
        K_nl.append(fit_nonlinear(P, A, D0, K))
        if i == 0:
            A_example = A
    K_dr, K_nl = np.array(K_dr), np.array(K_nl)

    # (1) titration curve
    ax = axes[row, 0]
    Pf = np.logspace(np.log10(P.min()), np.log10(P.max()), 300)
    ax.semilogx(P * 1e6, A_example, "o", label="simulated data")
    ax.semilogx(Pf * 1e6, absorbance(Pf, K, D0), "-", label="exact model")
    ax.semilogx(Pf * 1e6, L_CM * (EPS_F * D0 - (EPS_F - EPS_B) * bound_approx(Pf, K, D0)),
                "--", label=r"approx. $[DNA]_f\simeq P$")
    ax.set_xlabel(r"total DNA $P$ [$\mu$M]")
    ax.set_ylabel("absorbance")
    ax.set_title(f"case {name}")
    ax.legend(fontsize=8)

    # (2) double-reciprocal plot of the example data
    ax = axes[row, 1]
    eps = A_example / (L_CM * D0)
    ax.plot(1e-6 / P, (EPS_B - EPS_F) / (eps - EPS_F), "o")
    xx = np.linspace(0, 1e-6 / P.min(), 50)
    ax.plot(xx, 1 + xx * 1e6 / K, "-", label="true: slope 1/K")
    ax.set_xlabel(r"$1/P$ [$\mu$M$^{-1}$]")
    ax.set_ylabel(r"$(\varepsilon_b-\varepsilon_f)/(\varepsilon-\varepsilon_f)$")
    ax.set_title("double-reciprocal plot")
    ax.legend(fontsize=8)

    # (3) Monte Carlo distributions of log10 K
    ax = axes[row, 2]
    bins = np.linspace(np.log10(K) - 1.5, np.log10(K) + 1.5, 61)
    for k, lab in [(K_dr, "double reciprocal"), (K_nl, "non-linear, exact")]:
        k = k[np.isfinite(k) & (k > 0)]
        ax.hist(np.log10(k), bins=bins, alpha=0.6,
                label=f"{lab}: median {np.median(k):.2g}")
    ax.axvline(np.log10(K), color="k", ls="--", label=f"true K = {K:.0e}")
    ax.set_xlabel(r"$\log_{10} K$ estimated")
    ax.set_ylabel("counts")
    ax.set_title(f"{N_MC} simulated experiments")
    ax.legend(fontsize=8)

    print(f"Case {name}:  true K = {K:.2e} M^-1")
    for k, lab in [(K_dr, "double reciprocal"), (K_nl, "non-linear exact")]:
        k = k[np.isfinite(k) & (k > 0)]
        q16, q50, q84 = np.percentile(k, [16, 50, 84])
        print(f"   {lab:18s}: median {q50:.2e}, 68% range [{q16:.2e}, {q84:.2e}], "
              f"failed fits {N_MC - k.size}")

fig.tight_layout()
fig.savefig("dna_binding_titration.png", dpi=150)
plt.show()
