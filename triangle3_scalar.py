"""Scalar inequality of the three-point proof (Lemma 2 of the paper), in Arb ball arithmetic.

Notation as in the paper, with r_tri for the circumradius r_triangle = 3 sqrt 3 / (2 sqrt(2 pi))
and ell for the script letter l. With X ~ N(0, I_2) and R = |X|,
    F(t, tau) = E (2 t X_1 - r_tri R + r_tri^2 - tau)_+ ,      F(t) = F(t, t^2).
Lemma 2 states F(t) <= F(r_tri) for all t >= 0. Steps 2-4 of its proof cover [7/20, 5/4], and
Step 5 covers [3, oo). This program is Step 6: it
  * encloses the constants of Steps 3-5 and checks the numerical inequalities used there, and
  * proves F(t) < F(r_tri) on [0, 7/20] and on [5/4, 3].
F(t, tau) is nondecreasing in t >= 0 and nonincreasing in tau, so F(t) <= F(t2, t1^2) for
t1 <= t <= t2. In polar coordinates
    F(t, tau) = (1 / pi) int_0^pi I(phi) dphi,   I(phi) = E_R (R k - ell)_+ ,
    k = 2 t cos(phi) - r_tri,   ell = tau - r_tri^2.
I is nonincreasing in phi, so the left Riemann sum with N terms is an upper bound. With
mu = E R = sqrt(pi / 2) and m(s) = E (R - s)_+, which is mu erfc(s / sqrt 2) for s >= 0 and
mu - s for s < 0,
    I = k m(ell / k) for k > 0,      I = k mu - ell - k m(ell / k) for k < 0.
F_upper writes out these formulas for each sign of k and ell.

Usage: python triangle3_scalar.py --out results/certified_triangle3_scalar.json
"""
import argparse
import datetime
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import flint
from flint import arb, ctx

PREC = 80
LO, HI, T = (7, 20), (5, 4), 3            # analytic proof on [LO, HI] and on [T, oo)
STEP_DEN, N_RIGHT, N_LEFT = 1000, 3000, 4000


def environment():
    """Provenance of the result file (not used by the proof)."""
    return dict(
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        platform=platform.platform(),
        python=sys.version.split()[0],
        python_flint=flint.__version__,
        flint=getattr(flint, "__FLINT_VERSION__", "unknown"),
        program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def enc(x):
    return [math.nextafter(float(x.lower()), -math.inf), math.nextafter(float(x.upper()), math.inf)]


def constants():
    pi = arb.pi()
    r_tri = 3 * arb(3).sqrt() / (2 * (2 * pi).sqrt())
    mu = (pi / 2).sqrt()
    F_rtri = 9 / (4 * pi) - arb(3).sqrt() / 4
    eta = 3 * arb(3).sqrt() / pi - 1
    beta = pi / (6 * eta)
    z_star = arb(1) / 2 + eta
    return pi, r_tri, mu, F_rtri, eta, beta, z_star


def hand_constants():
    """Closed-form constants and sign conditions quoted in the proof of Lemma 2."""
    pi, r_tri, mu, F_rtri, eta, beta, z_star = constants()
    chi = [beta * mu, 2 * beta * mu * r_tri - 2 * beta - 2 * pi / 3,
           beta * mu * (1 + r_tri * r_tri) - 2 * beta * r_tri]
    val = lambda t: (chi[0] * t + chi[1]) * t + chi[2]
    lo, hi = arb(LO[0]) / LO[1], arb(HI[0]) / HI[1]
    theta1 = (1 / (2 * beta)).asin()
    r0 = (arb(T) ** 2 - r_tri * r_tri) / (2 * T - r_tri)
    g_r0 = (-(r0 * r0) / 2).exp() / (2 * pi).sqrt()
    tail = g_r0 * (2 * T - r_tri) ** 3 / (arb(T) ** 2 - r_tri * r_tri) ** 2
    checks = {
        # identities used in Step 4: guards against wrong formulas here, not proofs of them
        "identities": bool((r_tri * mu - 3 * arb(3).sqrt() / 4).contains(0)
                           and (mu * (1 + eta) - 2 * r_tri).contains(0)
                           and (F_rtri - r_tri * mu * eta / 3).contains(0)),
        "majorant_z_le_minus1": bool(beta * (z_star + 1) ** 2 - pi > 0 and 2 * pi / 3 - 3 * beta < 0),
        "eps_0_positive": bool(pi / 3 - beta > 0),
        "eps_pi_positive": bool(3 * beta - 2 * pi / 3 > 0),
        "theta1_below_pi_over_3": bool(theta1 < pi / 3),
        "f_0_positive": bool(beta * (z_star - 1) ** 2 > 0),
        "chi_convex_negative_at_ends": bool(chi[0] > 0 and val(lo) < 0 and val(hi) < 0),
        "r_triangle_inside": bool(lo < r_tri and r_tri < hi),
        "tail_below_F_a": bool(tail < F_rtri),
    }
    return {
        "r_triangle": enc(r_tri), "mu": enc(mu), "F_a": enc(F_rtri),
        "eta": enc(eta), "beta": enc(beta), "z_star": enc(z_star), "theta_1": enc(theta1),
        "chi_coefficients": [enc(c) for c in chi], "chi_at_lo": enc(val(lo)), "chi_at_hi": enc(val(hi)),
        "tail_bound_at_T": enc(tail), "checks": checks, "ok": all(checks.values()),
    }


def F_upper(t, tau, N):
    """Upper bound of F(t, tau): left Riemann sum of the nonincreasing function I.
    Also returns the number of terms whose enclosure of k contains zero."""
    pi, r_tri, mu, *_ = constants()
    rt2 = arb(2).sqrt()
    ell = arb(tau) - r_tri * r_tri
    h = pi / N
    tot, zero = arb(0), 0
    for j in range(N):
        k = 2 * t * (h * j).cos() - r_tri
        if ell >= 0:
            if k > 0:
                tot += k * mu * (ell / (k * rt2)).erfc()
            elif not (k <= 0):                         # ball contains 0: I is nondecreasing in k
                zero += 1
                ku = arb(k.upper())
                if ku > 0:
                    tot += ku * mu * (ell / (ku * rt2)).erfc()
                else:
                    raise ValueError("enclosure of k is not finite")
        elif ell < 0:
            if k > 0:
                tot += k * mu - ell
            elif k < 0:
                tot += -ell + k * mu - k * mu * (ell / (k * rt2)).erfc()
            else:                                      # ball contains 0: I <= -ell + |k| mu
                zero += 1
                tot += -ell + arb(abs(k).upper()) * mu
        else:
            raise ValueError("offset of indefinite sign")
    return tot / N, zero


def numeric():
    pi, r_tri, mu, F_rtri, *_ = constants()
    lo, hi = arb(LO[0]) / LO[1], arb(HI[0]) / HI[1]
    left, zero = F_upper(lo, arb(0), N_LEFT)
    terms = N_LEFT
    res = {"left": {"interval": ["0", f"{LO[0]}/{LO[1]}"], "panels": N_LEFT, "upper": enc(left)[1],
                    "ok": bool(left < F_rtri)}}
    num, end = HI[0] * STEP_DEN // HI[1], T * STEP_DEN
    n, least, ok = 0, None, True
    while num < end and ok:
        t1, t2 = arb(num) / STEP_DEN, arb(num + 1) / STEP_DEN
        upper, z = F_upper(t2, t1 * t1, N_RIGHT)
        margin = F_rtri - upper
        zero += z
        terms += N_RIGHT
        ok = bool(margin > 0)
        m = math.nextafter(float(margin.lower()), -math.inf)
        if least is None or m < least[1]:
            least = (num / STEP_DEN, m)
        num += 1
        n += 1
    res["right"] = {"interval": [f"{HI[0]}/{HI[1]}", str(T)], "step": f"1/{STEP_DEN}", "panels": N_RIGHT,
                    "intervals": n, "least_margin_at": least[0], "least_margin_lower": least[1], "ok": ok}
    res["k_enclosures"] = {"total": terms, "containing_zero": zero}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ctx.prec = PREC
    t0 = time.time()
    res = {"hand_proof_intervals": {"central": [f"{LO[0]}/{LO[1]}", f"{HI[0]}/{HI[1]}"], "tail_from": T},
           "constants": hand_constants()}
    res.update(numeric())
    res["seconds"] = time.time() - t0
    res["arb_precision_bits"] = PREC
    res["environment"] = environment()
    res["all_checks_pass"] = bool(res["constants"]["ok"] and res["left"]["ok"] and res["right"]["ok"])
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("left", "right", "k_enclosures", "seconds")}))
    print(json.dumps(res["constants"]["checks"]))
    print("ALL OK" if res["all_checks_pass"] else "FAILED")
    if not res["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
