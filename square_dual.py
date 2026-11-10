"""The dual bound for four points in the plane (last section of the paper).

For X ~ N(0, I_2) and a codebook of K points, the dual bound reads
    E min_i |X - c_i|^2  >=  E lambda(|X|) - sum_i W(|c_i|),    W(t) = E (lambda(|X|) - |X - t e_1|^2)_+ .
Let rho be the circumradius of the regular K-gon whose vertices are the centroids of the K
sectors of angle 2 pi / K. Equality at this K-gon forces
    lambda(r) = r^2 - 2 rho cos(pi / K) r + rho^2 ,
the squared distance from a point of norm r on the boundary between two cells to the two
nearest vertices. The bound for all codebooks of K points is then E lambda - K max_t W(t).
For K = 3 the maximum is at rho and the bound equals the squared error 2 - 27 / (8 pi) of the
triangle. For K = 4 the maximum is not at rho, and the bound is below the squared error
2 - 4 / pi of the square.

The floating-point part evaluates these numbers. The validated part (python-flint, Arb ball
arithmetic) proves for K = 4 that W(1.3195) > W(rho) = 2/pi - 1/2, and hence that the bound for
all codebooks is below 2 - 4/pi. It bounds W(t) from below by a right-endpoint sum: the
integrand E (k R - ell)_+ increases with k = 2 t cos(phi) - sqrt(2) rho, which decreases in phi.

Usage: python square_dual.py
"""
import numpy as np
from flint import arb, ctx
from scipy import integrate, optimize, special

MU = np.sqrt(np.pi / 2)      # E R for the norm R of a planar standard Gaussian


def radial(k, ell):
    """E (k R - ell)_+ ."""
    if k > 0:
        return k * MU * special.erfc(ell / (k * np.sqrt(2))) if ell >= 0 else k * MU - ell
    if ell >= 0:
        return 0.0
    if k == 0:
        return -ell
    s = ell / k
    return -k * (s - MU + MU * special.erfc(s / np.sqrt(2)))


def W(t, rho, K):
    c = np.cos(np.pi / K)
    f = lambda phi: radial(2 * t * np.cos(phi) - 2 * rho * c, t * t - rho * rho)
    z = rho * c / t if t > 0 else 2.0
    points = [np.arccos(z)] if abs(z) < 1 else None
    return integrate.quad(f, 0, np.pi, points=points, limit=400, epsabs=1e-13, epsrel=1e-13)[0] / np.pi


def main():
    for K in (3, 4):
        rho = K * np.sin(np.pi / K) * MU / np.pi
        mean_lambda = 2 - 2 * rho * np.cos(np.pi / K) * MU + rho * rho
        grid = np.linspace(0.0, 4.0, 4001)
        t0 = grid[int(np.argmax([W(t, rho, K) for t in grid]))]
        best = optimize.minimize_scalar(lambda t: -W(t, rho, K), bounds=(max(t0 - 0.05, 0.0), t0 + 0.05),
                                        method="bounded", options={"xatol": 1e-10})
        print(f"K = {K}: rho = {rho:.6f}, squared error of the K-gon = {2 - rho * rho:.6f}")
        print(f"  W(rho) = {W(rho, rho, K):.8f}, max W = {-best.fun:.8f} at t = {best.x:.4f}")
        print(f"  dual bound = {mean_lambda + K * best.fun:.6f}")


def validated_square(N=40000):
    """Validated lower bound for W(t), K = 4, and the resulting upper bound on the dual bound."""
    ctx.prec = 100
    t = arb(13195) / 10000
    pi, mu = arb.pi(), (arb.pi() / 2).sqrt()
    rho = 2 / pi.sqrt()
    a, ell = arb(2).sqrt() * rho, t * t - rho * rho          # ell > 0 since t > rho
    if not ell > 0:
        raise RuntimeError("ell > 0 not certified")
    total = arb(0)
    for j in range(1, N + 1):
        k = 2 * t * (pi * j / N).cos() - a
        if k > 0:
            total += k * mu * (ell / (arb(2).sqrt() * k)).erfc()
        # k <= 0 or undecided: the term is >= 0, so dropping it keeps a lower bound
    w_low = (total / N).lower()
    w_rho = 2 / pi - arb(1) / 2
    bound = 4 / pi - 4 * w_low                             # E lambda = 4 / pi
    if not (w_low > w_rho and bound < 2 - 4 / pi):
        raise RuntimeError("inequality not certified")
    print(f"validated, K = 4: W({t.mid().str(5, radius=False)}) >= {w_low.str(8, radius=False)} "
          f"> W(rho) = {w_rho.str(8, radius=False)}; dual bound <= {bound.upper().str(8, radius=False)} "
          f"< 2 - 4/pi = {(2 - 4 / pi).str(8, radius=False)}")


if __name__ == "__main__":
    main()
    validated_square()
