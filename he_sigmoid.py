"""
Polynomial approximation of the sigmoid, so the SERVER can finish the whole
prediction under encryption and hand back an encrypted PROBABILITY instead of
an encrypted raw score.

Why this is the hard part
-------------------------
CKKS gives you addition and multiplication on ciphertext, and nothing else.
A sigmoid is neither, so it has to be replaced by a polynomial. Polynomials
are only well-behaved on a bounded interval: fit one on [-R, R] and it will
diverge violently outside it, because a polynomial cannot saturate the way
sigmoid does.

That turns a modelling knob into a cryptographic constraint. The unregularised
logistic regression in train_model.py produces logits spanning about
[-52, +15]. Fitting sigmoid over an interval that wide is hopeless at any
practical degree (measured: even degree 9 over [-56, 56] has 0.28 max error,
which is meaningless as a probability). The fix is not a better polynomial --
it is a model whose logits stay inside the interval, which is what the
"HE-friendly" regularised model in train_model.py exists for.

Run `python he_sigmoid.py` to reproduce the analysis and write
sigmoid_approx.png.
"""
import numpy as np
from numpy.polynomial import chebyshev as _cheb
from numpy.polynomial import Polynomial as _Poly

DEFAULT_DEGREE = 7


def fit_sigmoid_poly(degree=DEFAULT_DEGREE, radius=6.0, n_points=4000):
    """
    Least-squares Chebyshev fit of sigmoid on [-radius, radius], returned as
    power-basis coefficients in ASCENDING order -- the order TenSEAL's
    CKKSVector.polyval() expects.

    Chebyshev basis rather than a raw power-basis fit because the latter is
    badly conditioned at degree 7 and the coefficients come out noticeably
    worse for the same degree.
    """
    x = np.linspace(-radius, radius, n_points)
    y = 1.0 / (1.0 + np.exp(-x))
    cheb = _cheb.Chebyshev.fit(x, y, degree, domain=[-radius, radius])
    return cheb.convert(kind=_Poly).coef.tolist()


def poly_eval(coeffs, z):
    """Evaluate the ascending-order coefficients in plaintext (for checking)."""
    return np.polyval(np.asarray(coeffs)[::-1], z)


def max_error_in_range(coeffs, radius, n_points=4000):
    x = np.linspace(-radius, radius, n_points)
    return float(np.max(np.abs(poly_eval(coeffs, x) - 1.0 / (1.0 + np.exp(-x)))))


def choose_radius(train_logits, margin=1.3):
    """
    Pick the approximation interval from TRAINING logits only, with a margin
    for unseen data. Using test logits here would be leakage -- the deployed
    server has to commit to an interval before it ever sees a test patient.
    """
    return float(np.ceil(np.abs(train_logits).max() * margin))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("=" * 78)
    print("Why the sigmoid cannot simply be 'moved onto the server'")
    print("=" * 78)
    print(f"{'degree':>7}{'radius R':>10}{'max err on [-R,R]':>20}"
          f"{'value at z=-52':>17}")
    for deg in (3, 5, 7, 9):
        for R in (6, 8, 16, 56):
            c = fit_sigmoid_poly(deg, R)
            print(f"{deg:>7}{R:>10}{max_error_in_range(c, R):>20.4f}"
                  f"{poly_eval(c, -52.0):>17.3g}")
    print("\nA probability of -1e+06 is not a rounding problem, it is the")
    print("polynomial diverging outside its interval. Bounding the logits is")
    print("the only fix that keeps the degree (and so the depth) affordable.\n")

    # ---- the chart ----
    R = 6.0
    coeffs = fit_sigmoid_poly(DEFAULT_DEGREE, R)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    x_in = np.linspace(-R, R, 600)
    axes[0].plot(x_in, 1 / (1 + np.exp(-x_in)), lw=2.4, color="#111827",
                 label="true sigmoid")
    axes[0].plot(x_in, poly_eval(coeffs, x_in), "--", lw=2, color="#dc2626",
                 label=f"degree-{DEFAULT_DEGREE} fit")
    axes[0].set_title(f"Inside the fitted interval [-{R:.0f}, {R:.0f}]\n"
                      f"max error {max_error_in_range(coeffs, R):.4f}")
    axes[0].set_xlabel("logit z"); axes[0].set_ylabel("probability")
    axes[0].legend(); axes[0].grid(alpha=0.25)

    x_out = np.linspace(-14, 14, 800)
    axes[1].plot(x_out, 1 / (1 + np.exp(-x_out)), lw=2.4, color="#111827",
                 label="true sigmoid")
    axes[1].plot(x_out, poly_eval(coeffs, x_out), "--", lw=2, color="#dc2626",
                 label=f"degree-{DEFAULT_DEGREE} fit")
    axes[1].axvspan(-R, R, color="#16a34a", alpha=0.12, label="fitted interval")
    axes[1].set_ylim(-1.5, 2.5)
    axes[1].set_title("Outside it, the approximation diverges\n"
                      "(this is why the model must be range-constrained)")
    axes[1].set_xlabel("logit z"); axes[1].legend(); axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("sigmoid_approx.png", dpi=150)
    print("Saved sigmoid_approx.png")
