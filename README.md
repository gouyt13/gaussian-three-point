# gaussian-three-point

Validated computation for the proof that the equilateral triangle centered at the origin, with
circumradius r = 3√3 / (2√(2π)) ≈ 1.0364824, is, up to orthogonal transformations, the unique
optimal three-point quantizer of the standard Gaussian N(0, I_p) for every p ≥ 2.

Paper: Y. Gou and C. Long, *The Optimal Three-Point Quantizer of the Standard Gaussian*.

## What the computer proves

The proof reduces the planar case to one inequality for a function of one variable. With
X ~ N(0, I_2) and r as above,

    F(t, τ) = E( 2 t X_1 − r ‖X‖ + r² − τ )_+ ,    F(t) = F(t, t²),

Lemma 2 of the paper states F(t) ≤ F(r) = 9/(4π) − √3/4 for all t ≥ 0, with equality only at
t = r. The paper proves it analytically on [0.35, 1.25] (Steps 2–4) and on [3, ∞) (Step 5).
This program does two things.

1. **Constants of the analytic part (Steps 3–5).** It encloses the closed-form constants that the
   proof quotes (η, β, z\*, θ₁, the coefficients of χ, the tail bound at t = 3) and checks every
   sign condition the proof uses. These constants can also be checked by hand. It also evaluates
   the three algebraic identities that Step 4 uses and checks that the enclosures are consistent
   with them. This guards against a wrong formula in the program; it does not prove the identities,
   which are elementary.
2. **The intervals [0, 0.35] and [1.25, 3] (Step 6).** F(t, τ) is nondecreasing in t ≥ 0 and
   nonincreasing in τ, so F(t) ≤ F(t₂, t₁²) for t₁ ≤ t ≤ t₂. The program bounds F(t₂, t₁²)
   from above by a left Riemann sum of a monotone one-dimensional integrand (closed form with
   erfc) and checks that the bound is below F(r):
   - one bound on [0, 0.35] (4000 terms);
   - 1750 intervals of length 10⁻³ on [1.25, 3] (3000 terms each). The least margin exceeds
     0.0032 and occurs on the first interval, [1.25, 1.251].

All arithmetic is the ball arithmetic of [Arb](https://arblib.org/) (part of FLINT), through
python-flint, at 80 bits. Every operation and every function value (π, square roots, cos, asin,
exp, erfc) is enclosed with rigorous error bounds. The result rests on the correctness of Arb
and of this program (under 200 lines).

The integrand has one formula for each sign of k = 2t cos φ − r. When an enclosure of k
contains zero, the program uses a bound that holds for every k in the enclosure. In the stored
run this never happens: none of the 5,254,000 enclosures of k contains zero. The program counts
these cases and stores the count in the output field `k_enclosures`.

## Run

    micromamba create -n gaussian-three-point -f environment.yml
    micromamba activate gaussian-three-point
    python triangle3_scalar.py --out results/certified_triangle3_scalar.json

With conda, use `conda env create -f environment.yml`. For the certificate alone,
`pip install python-flint==0.9.0` is enough; this wheel contains FLINT 3.6.0.

The run takes about 12–14 seconds on one core. It prints `ALL OK` when every check passes, and
exits with a nonzero status otherwise. The stored output is
`results/certified_triangle3_scalar.json`; `results/run.log` is the console output of that run.

The command above overwrites the stored output. To check a rerun, compare the two files, for
example with `git diff results/`. Only the fields `seconds` and `environment` describe the run
itself. In our reruns with the versions of `environment.yml`, every other field was identical
to the stored one.

## Map from the paper to the output

| Paper (Lemma 2 and its proof) | Output field |
|---|---|
| Step 3: η, β, z\*, θ₁ | `constants.eta`, `beta`, `z_star`, `theta_1` |
| Step 4: χ(t) ≈ 1.00344 t² − 1.61556 t + 0.42175, χ(0.35) < −0.0207, χ(1.25) < −0.0298 | `constants.chi_coefficients`, `chi_at_lo`, `chi_at_hi` |
| Steps 3–5: sign conditions; consistency with the identities of Step 4 | `constants.checks` |
| Step 5: tail bound at t = 3 below 0.2171, F(r) > 0.28318 | `constants.tail_bound_at_T`, `F_a` |
| Step 6: F(0.35, 0) < 0.2586 | `left` |
| Step 6: 1750 intervals on [1.25, 3], least margin > 0.0032 on [1.25, 1.251] | `right` |
| Step 6: no enclosure of k contains zero | `k_enclosures` |
| Overall | `all_checks_pass` |

Enclosures are stored as pairs of doubles rounded outward.

The field `environment.program_sha256` is the SHA-256 of the `triangle3_scalar.py` that
produced the output. Compare it with `sha256sum triangle3_scalar.py`.

## Figure

`python figure_scalar.py` draws Fig. 2 of the paper and overwrites `figures/scalar.pdf`; in our
reruns the new file differed from the stored one only in its creation date. It evaluates F in
floating point for illustration only and is not part of the proof. It needs numpy, scipy and
matplotlib, in the versions of `environment.yml`. The stored figure uses the font Times New
Roman; without it matplotlib falls back to another serif font.

## Four points in the plane

The last section of the paper states the limits of the dual bound. For the square of
circumradius ρ = 2/√π, equality in the dual bound forces λ(r) = r² − √2 ρ r + ρ².
`python square_dual.py` evaluates the resulting bound in floating point: it is about 0.7254,
below the squared error 2 − 4/π ≈ 0.7268 of the square. As a check, the same computation for
three points returns the tight bound 2 − 27/(8π). It then proves the inequality in Arb ball
arithmetic (100 bits, a few seconds): a right-endpoint sum gives W(1.3195) ≥ 0.13693833 >
W(ρ) = 2/π − 1/2, so the bound is at most 0.72548622 < 2 − 4/π. This script is not part of the
proof of the three-point theorem.

## License

MIT; see `LICENSE`.
