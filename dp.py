"""
Differential privacy for the aggregate.

Secure aggregation hides each hospital's individual update, but not the SUM --
and the sum is what the coordinator legitimately receives. fl_leakage_demo.py
measures that gap: inverting the aggregate of five single-record updates still
ranked three of the five contributors in the top 15 of 114 patients. Nothing
in the protocol prevents that, because it is not a protocol failure. It is
information genuinely present in the average.

Differential privacy is the standard fix, and the only one that bounds what
the aggregate itself can reveal.

How it works here
-----------------
1. CLIP. Each hospital's update (the change it makes to the global model) is
   scaled down so its L2 norm is at most C. That bounds how much one hospital
   can move the result, which is what makes the noise calibration meaningful.
   Without clipping there is no sensitivity bound and no privacy guarantee.

2. NOISE, added by the hospitals, not the server. Each of the m hospitals adds
   Gaussian noise with variance sigma^2 / m, so the sum carries variance
   sigma^2 -- exactly what the mechanism requires -- while no hospital ever
   sends an un-noised update and the server is never trusted to add noise
   honestly. This is "distributed DP", and it composes with secure aggregation:
   the server sees one noisy sum and nothing else.

3. ACCOUNT. sigma = z * C, and after T rounds the (epsilon, delta) guarantee
   follows from Renyi DP composition (below).

What the guarantee means
------------------------
Hospital-level, add/remove adjacency: the output distribution is nearly
unchanged whether or not any ONE hospital took part at all -- and therefore
whether or not any of its patients did. That is a stronger unit than
record-level DP, and the right one here, because a hospital is the party
whose data must not be singled out.

Honest limits
-------------
* The accountant below is the standard Gaussian-mechanism RDP bound with full
  participation every round. There is no subsampling amplification, because
  every hospital participates in every round. Real deployments sample clients
  and get a much better epsilon for the same noise; this does not.
* It is a closed-form bound, not a vetted library (Opacus, Google's
  dp_accounting). The formula is standard, but for anything that matters, check
  it against one of those.
* Dropouts weaken the realised guarantee. If only k of m hospitals submit, the
  sum carries k/m of the intended noise variance. `effective_z` reports that
  honestly rather than quietly claiming the target.
* Noise is added in floating point before the fixed-point encoding used by
  secure aggregation. Rigorous distributed DP uses discrete mechanisms (the
  discrete Gaussian or the Skellam mechanism) that are exact in modular
  arithmetic; this is the practical approximation, and it is the main gap
  between this implementation and a publishable one.
"""
import math

import numpy as np

DEFAULT_CLIP = 1.0
DEFAULT_DELTA = 1e-5


def clip_update(delta, clip=DEFAULT_CLIP):
    """Scale an update so its L2 norm is at most `clip`. Returns (clipped, norm)."""
    delta = np.asarray(delta, dtype=float)
    norm = float(np.linalg.norm(delta))
    if norm > clip:
        delta = delta * (clip / norm)
    return delta, norm


def noise_share(dim, noise_multiplier, clip, n_hospitals, rng=None):
    """
    One hospital's share of the round's noise.

    Each hospital adds N(0, sigma^2 / m) per coordinate so the SUM carries
    N(0, sigma^2) with sigma = z * C. Variances add, so the shares must be
    scaled by 1/m in variance -- i.e. 1/sqrt(m) in standard deviation.
    """
    if noise_multiplier <= 0:
        return np.zeros(dim)
    rng = rng or np.random.default_rng()
    sigma = noise_multiplier * clip
    return rng.normal(0.0, sigma / math.sqrt(n_hospitals), size=dim)


def effective_z(noise_multiplier, submitted, expected):
    """
    The noise multiplier actually realised when only `submitted` of `expected`
    hospitals contributed their noise share. Privacy claims must use this, not
    the target.
    """
    if expected <= 0 or submitted <= 0:
        return 0.0
    return noise_multiplier * math.sqrt(submitted / expected)


# ---------------------------------------------------------------------------
# Accounting
#
# The Gaussian mechanism with noise multiplier z satisfies (alpha, alpha/(2 z^2))
# -RDP. Over T rounds with full participation, RDP composes by addition:
#
#     eps_RDP(alpha) = T * alpha / (2 z^2)
#
# Converting RDP to (eps, delta) (Mironov, 2017):
#
#     eps = eps_RDP(alpha) + log(1/delta) / (alpha - 1)
#
# Writing a = T / (2 z^2) and b = log(1/delta), the optimal alpha is
# 1 + sqrt(b/a), which gives the closed form used below:
#
#     eps = a + 2 sqrt(a b)
# ---------------------------------------------------------------------------

def epsilon(noise_multiplier, rounds, delta=DEFAULT_DELTA):
    """The (epsilon, delta) guarantee after `rounds` rounds. Lower is stronger."""
    if noise_multiplier <= 0:
        return float("inf")
    a = rounds / (2.0 * noise_multiplier ** 2)
    b = math.log(1.0 / delta)
    return a + 2.0 * math.sqrt(a * b)


def noise_multiplier_for(target_epsilon, rounds, delta=DEFAULT_DELTA):
    """Inverse of `epsilon`: the z needed to hit a target epsilon."""
    if target_epsilon <= 0:
        raise ValueError("epsilon must be positive")
    b = math.log(1.0 / delta)
    # Solving a + 2 sqrt(a b) = eps for a, with u = sqrt(a):
    #   u^2 + 2 u sqrt(b) - eps = 0  ->  u = sqrt(b + eps) - sqrt(b)
    u = math.sqrt(b + target_epsilon) - math.sqrt(b)
    a = u * u
    return math.sqrt(rounds / (2.0 * a))


def describe(noise_multiplier, rounds, clip=DEFAULT_CLIP, delta=DEFAULT_DELTA):
    if noise_multiplier <= 0:
        return "differential privacy OFF (no clipping bound enforced on the aggregate)"
    return (f"z={noise_multiplier:.3g}, clip C={clip:g}, {rounds} rounds "
            f"-> ({epsilon(noise_multiplier, rounds, delta):.2f}, {delta:g})"
            f"-DP at the hospital level")
