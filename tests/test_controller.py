"""
Tests for the adaptive controller's decision logic: the cost model, the
constraint filter, the rent-or-buy investment rule, and the feedback
estimator. These run on a small synthetic profile, so they need no server,
no keys and no profile.json -- they pin the logic, not this machine's timings.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

import controller as C

MB = 1_000_000


def cfg(cid, layout="per_feature", model="linear", output="score", acc=0.98, agree=1.0,
        err=1e-3, public=1 * MB, ct=100_000, res=100_000, srv=0.02, n=8192):
    return {"id": cid, "model": model, "layout": layout, "output": output, "feasible": True,
            "accuracy": acc, "agreement": agree, "max_error": err, "security_bits": 128,
            "params": {"poly_modulus_degree": n}, "public_bytes": public, "ct_bytes": ct,
            "res_bytes": res, "keygen_s": 0.1, "ingest_s": 0.05, "enc_s_per_ct": 0.002,
            "dec_s_per_res": 0.001, "srv_s": srv}


LINK = {"rtt": 0.03, "up": 5 * MB, "down": 12 * MB}      # bytes per second
WARM = {"keys": True, "session": True, "cached": True}


@pytest.fixture
def profile():
    return {
        # big one-time context, tiny per-request upload
        "pp": cfg("pp", layout="per_patient", public=30 * MB, ct=80_000, res=80_000, srv=0.005),
        # tiny context, fixed 30-ciphertext upload
        "pf": cfg("pf", public=0.4 * MB, ct=80_000, res=80_000, srv=0.02),
        "sloppy": cfg("sloppy", public=0.1 * MB, ct=10_000, err=0.9),
        "inaccurate": cfg("inaccurate", public=0.1 * MB, ct=10_000, acc=0.80),
        "prob": cfg("prob", model="proba", output="probability", public=3 * MB, ct=400_000, acc=0.956),
        "broken": {"id": "broken", "feasible": False, "reason": "scale out of bounds"},
    }


def est(link=LINK, learn=True):
    return C.FeedbackEstimator(dict(link), learn=learn)


# ------------------------------------------------------------------ cost model
def test_cold_start_pays_the_context_upload(profile):
    opt = C.Optimizer(profile)
    cold = opt.predict("pp", 1, est(), {})
    warm = opt.predict("pp", 1, est(), {"pp": WARM})
    assert cold["upload_bytes"] - warm["upload_bytes"] == 30 * MB
    assert cold["latency_s"] - warm["latency_s"] == pytest.approx(30 * MB / LINK["up"] + 0.1 + 0.05 + 3 * 0.03)


def test_per_patient_scales_with_patients_per_feature_does_not(profile):
    opt = C.Optimizer(profile)
    e = est()
    pp1, pp100 = (opt.predict("pp", n, e, {"pp": WARM})["upload_bytes"] for n in (1, 100))
    pf1, pf100 = (opt.predict("pf", n, e, {"pf": WARM})["upload_bytes"] for n in (1, 100))
    assert pp100 > 50 * pp1
    assert pf1 == pf100                  # 30 ciphertexts either way: size is set by parameters


def test_per_patient_splits_into_micro_batches(profile):
    pred = C.Optimizer(profile).predict("pp", 65, est(), {"pp": WARM})
    assert pred["requests"] == 3


# ------------------------------------------------------------------ constraints
def test_constraints_reject_with_reasons(profile):
    rows = {r["id"]: r for r in C.Optimizer(profile).rank(1, est(), {})}
    assert any("numerical error" in w for w in rows["sloppy"]["rejected"])
    assert any("accuracy" in w for w in rows["inaccurate"]["rejected"])
    assert "broken" not in rows          # infeasible configurations never reach ranking
    assert not rows["pf"]["rejected"]


def test_probability_constraint_selects_only_probability_models(profile):
    best, rows = C.Optimizer(profile, {"output": "probability", "min_accuracy": 0.95}).choose(1, est(), {})
    assert best["id"] == "prob"
    assert all(r["rejected"] for r in rows if r["id"] != "prob")


def test_unsatisfiable_constraints_return_none(profile):
    best, _ = C.Optimizer(profile, {"min_accuracy": 0.999}).choose(1, est(), {})
    assert best is None


def test_deadline_steers_away_from_a_predicted_miss(profile):
    slow = est({"rtt": 0.04, "up": 0.25 * MB, "down": 0.5 * MB})
    best, rows = C.Optimizer(profile).choose(1, slow, {}, deadline_s=30)
    by_id = {r["id"]: r for r in rows}
    assert by_id["pp"]["pred"]["latency_s"] > 30          # 30 MB at 2 Mbit
    assert best["id"] == "pf"


# ------------------------------------------------------------------ rent or buy
def test_no_investment_without_regret(profile):
    opt = C.Optimizer(profile)
    best, _ = opt.choose(1, est(), {}, regret={})
    assert best["id"] == "pf" and not best.get("invested")


def test_repeated_small_requests_eventually_buy_the_big_context(profile):
    """pf costs 2.4 MB per request; pp costs 80 KB once its 30 MB keys are up.
    Enough small requests must make the controller invest."""
    opt = C.Optimizer(profile)
    e, state, regret, picks = est(), {}, {}, []
    for _ in range(40):
        best, _ = opt.choose(1, e, state, regret=regret)
        picks.append(best["id"])
        state[best["id"]] = dict(WARM)
    assert picks[0] == "pf"
    assert "pp" in picks
    first_pp = picks.index("pp")
    assert all(p == "pp" for p in picks[first_pp:])


def test_never_invests_in_something_not_cheaper_when_warm(profile):
    opt = C.Optimizer(profile)
    e, state, regret = est(), {"pf": dict(WARM)}, {}
    for _ in range(50):
        best, _ = opt.choose(114, e, state, regret=regret)     # large batches: pf is the right answer
        assert best["id"] == "pf"


# ------------------------------------------------------------------ estimator
def test_ewma_moves_uplink_estimate_towards_observation():
    e = est()
    e.observe_upload(10 * MB, seconds=10 * MB / (1 * MB) + LINK["rtt"])   # link is really 1 MB/s
    assert 1 * MB < e.up < LINK["up"]
    for _ in range(10):
        e.observe_upload(10 * MB, seconds=10.03)
    assert e.up == pytest.approx(1 * MB, rel=0.02)


def test_static_estimator_does_not_learn():
    e = est(learn=False)
    e.observe_upload(10 * MB, 100.0)
    drift = e.observe_request("pf", 30, 3 * MB, 1000, 50.0, 0.1, 0.1, 0.05, 0.05)
    assert e.up == LINK["up"] and drift is False


def slow_request(e, factor=5):
    """One request that takes `factor` times longer than predicted."""
    predicted = LINK["rtt"] + 3 * MB / LINK["up"]
    return e.observe_request("pf", 30, 3 * MB, 1000, http_s=predicted * factor + 0.1,
                             compute_s=0.1, predicted_compute_s=0.1, crypto_s=0.05,
                             predicted_crypto_s=0.05)


def test_drift_needs_to_persist_before_re_measuring():
    """A single slow request is noise (a lossy link retransmits); a run of them
    is a changed link."""
    e = est()
    e.since_probe = e.COOLDOWN
    assert not slow_request(e)                 # one outlier: not enough
    assert slow_request(e)                     # two in a row: drift


def test_alternating_deviations_are_noise_not_drift():
    """Slow, then fast, then slow is an unstable link, not a changed one: each
    change of direction restarts the count."""
    e = est()
    e.since_probe = e.COOLDOWN
    assert not slow_request(e, factor=5)       # slower than predicted
    assert not slow_request(e, factor=1)       # now faster than the updated estimate
    assert not slow_request(e, factor=5)       # slower again: still only one in a row


def test_no_second_probe_within_the_cooldown():
    """A link that keeps degrading: the first report must still wait out the
    cooldown, so a burst of bad requests cannot trigger probe after probe."""
    e = est()
    e.since_probe = 0
    reported = None
    for i in range(8):
        if slow_request(e, factor=4 ** (i + 1)):      # degrading faster than the estimator adapts
            reported = e.since_probe
            break
    assert reported is not None, "drift never reported"
    assert reported >= e.COOLDOWN


def test_no_drift_from_tiny_noisy_requests():
    e = est()
    assert not e.observe_request("pp", 1, 2000, 2000, http_s=0.15, compute_s=0.01,
                                 predicted_compute_s=0.01, crypto_s=0.01, predicted_crypto_s=0.01)


def test_server_slowdown_is_learned():
    e = est()
    for _ in range(6):
        e.observe_request("pf", 30, 3 * MB, 1000, http_s=0.6 + 1.0, compute_s=1.0,
                          predicted_compute_s=0.25, crypto_s=0.05, predicted_crypto_s=0.05)
    assert e.k_srv == pytest.approx(4.0, rel=0.05)


def test_failures_raise_failure_probability_and_steer_choice(profile):
    e = est()
    base = e.p_fail("pf")
    assert base == pytest.approx(0.02)
    e.observe_failure("pf", 3 * MB, deadline_s=30)
    assert e.p_fail("pf") > 5 * base
    e.observe_failure("pf", 3 * MB, deadline_s=30)
    rows = {r["id"]: r for r in C.Optimizer(profile).rank(1, e, {}, deadline_s=30)}
    assert rows["pf"]["cost"] > rows["pf"]["pred"]["latency_s"]    # expected-cost penalty applied


def test_failure_caps_uplink_estimate():
    e = est()
    e.observe_failure("pp", 30 * MB, deadline_s=30)
    assert e.up <= 1 * MB


# ------------------------------------------------------------------ offline choice
def test_manual_baseline_is_a_single_allowed_configuration(profile):
    cid, total = C.decide_offline(profile, [1, 5, 114, 1], LINK)
    assert cid in ("pp", "pf") and total > 0
