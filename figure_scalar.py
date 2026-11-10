"""Figure of the scalar function F of the three-point proof (figures/scalar.pdf).

Floating-point illustration, not part of the proof. F(t) = F(t, t^2) is evaluated by the
one-dimensional angular integral of Step 6, and the bound of Step 4 is drawn on [0.35, 1.25].
The bands are opaque (no transparency) and differ in lightness or hatching, so they stay
distinct in grayscale print.
Sized for one column of an IEEE conference paper (252 pt), so fonts print at their nominal size.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.special import erfc

FS = 8
plt.rcParams.update({
    "font.family": ["Times New Roman", "Nimbus Roman", "serif"],
    "font.size": FS,
    "mathtext.fontset": "cm",
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "hatch.linewidth": 0.4,
})
BLUE = "#0F4D92"
BAND_VALIDATED, BAND_ANALYTIC, HATCH = "#E9C7C6", "#E8F5E8", "0.6"   # light red, light green, grey

R_TRI = 3 * np.sqrt(3) / (2 * np.sqrt(2 * np.pi))  # r_ast
MU = np.sqrt(np.pi / 2)                              # E R = E 1/R in the plane
LO, HI, TAIL = 0.35, 1.25, 3.0                       # interval ends of the proof


def integrand(phi, t, tau):
    k, ell = 2 * t * np.cos(phi) - R_TRI, tau - R_TRI ** 2
    if ell >= 0:
        return k * MU * erfc(ell / (np.sqrt(2) * k)) if k > 0 else 0.0
    if k >= 0:
        return k * MU - ell
    return k * MU - ell - k * MU * erfc(ell / (np.sqrt(2) * k))


def F(t):
    return quad(integrand, 0, np.pi, args=(t, t * t), limit=200)[0] / np.pi


def step4_bound(t):
    eta = 3 * np.sqrt(3) / np.pi - 1
    beta = np.pi / (6 * eta)
    chi = beta * MU * (1 + (t + R_TRI) ** 2) - 2 * beta * (t + R_TRI) - 2 * np.pi / 3 * t
    return F(R_TRI) + (t - R_TRI) ** 2 / (2 * np.pi * t) * chi


def main():
    out = Path(__file__).resolve().parent / "figures" / "scalar.pdf"
    out.parent.mkdir(exist_ok=True)
    t = np.linspace(1e-3, 3.5, 700)
    f = np.array([F(x) for x in t])
    tm = np.linspace(LO, HI, 200)
    fmax = F(R_TRI)

    width = 252 / 72.27
    fig, ax = plt.subplots(figsize=(width, 2.05))
    ax.patch.set_edgecolor("white")      # an edge colour of "none" would write an alpha state
    ax.axvspan(LO, HI, color=BAND_ANALYTIC, lw=0, label="Step 4 (analytic)")
    ax.axvspan(TAIL, 3.5, facecolor="white", edgecolor=HATCH, hatch="////", lw=0,
               label="Step 5 (analytic)")
    ax.axvspan(0, LO, color=BAND_VALIDATED, lw=0, label="Step 6 (validated)")
    ax.axvspan(HI, TAIL, color=BAND_VALIDATED, lw=0)
    ax.axhline(fmax, color="0.35", lw=0.6, ls="--")
    ax.plot(tm, [step4_bound(x) for x in tm], color=BLUE, lw=0.9, ls=":", label="bound of Step 4")
    ax.plot(t, f, color=BLUE, lw=1.2, label="$F(t)$")
    ax.plot([R_TRI], [fmax], "o", color="black", ms=3)
    label = r"$F(r_{\hspace{-0.3}\ast\hspace{-0.3}})$"
    ax.annotate(label, (R_TRI, fmax), textcoords="offset points", xytext=(4, 4))
    ax.set_xlim(0, 3.5)
    ax.set_ylim(0, 0.33)
    ax.set_xlabel("$t$ (norm of a codeword)", labelpad=1)
    ax.set_ylabel("$F(t)$", labelpad=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, handlelength=1.6,
              columnspacing=0.9, labelspacing=0.25, borderaxespad=0)
    fig.tight_layout(pad=0.2)
    fig.savefig(out)
    print(out, "F(r)=%.5f F(0)=%.5f F(3)=%.5f" % (fmax, F(1e-9), F(3.0)))


if __name__ == "__main__":
    main()
