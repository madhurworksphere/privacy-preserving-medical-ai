"""
Regression tests for the homomorphic pipeline.

These deliberately do NOT need the Flask server: they exercise the actual
cryptographic operations the server performs, so a failure points at the maths
rather than at the plumbing. Run with:  python -m pytest -q

Tolerances are asserted rather than printed. CKKS is approximate, so "equal"
always means "equal to within a stated bound" -- and pinning that bound is the
only way a regression in the parameter choices would ever be noticed.
"""
import json
import os
import sys

import numpy as np
import pytest
import tenseal as ts

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import he_params
import he_sigmoid

ART = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
needs_artifacts = pytest.mark.skipif(
    not os.path.exists(os.path.join(ART, "model_weights.npy")),
    reason="run train_model.py and train_nn.py first",
)


def art(name):
    return np.load(os.path.join(ART, name))


@pytest.fixture(scope="module")
def shallow_ctx():
    return he_params.make_context(he_params.SHALLOW)


@pytest.fixture(scope="module")
def deep_ctx():
    return he_params.make_context(he_params.DEEP)


@pytest.fixture(scope="module")
def scaled_X():
    X = art("X_test_raw.npy")
    return (X - art("scaler_mean.npy")) / art("scaler_scale.npy")


# --------------------------------------------------------------------------
# Parameter sanity
# --------------------------------------------------------------------------

def test_shallow_chain_within_128bit_security_cap():
    # 8192 caps the total coefficient modulus at 218 bits for 128-bit security.
    assert sum(he_params.SHALLOW["coeff_mod_bit_sizes"]) <= 218


def test_deep_chain_within_128bit_security_cap():
    assert he_params.DEEP["poly_modulus_degree"] == 16384
    assert sum(he_params.DEEP["coeff_mod_bit_sizes"]) <= 438


def test_deep_chain_exceeds_smaller_ring_cap():
    # The reason DEEP needs the bigger ring at all -- guards against someone
    # "optimising" the ring size back down and silently losing security.
    assert sum(he_params.DEEP["coeff_mod_bit_sizes"]) > 218


# --------------------------------------------------------------------------
# Correctness of the encrypted computations
# --------------------------------------------------------------------------

@needs_artifacts
def test_linear_inference_matches_plaintext(shallow_ctx, scaled_X):
    w, b = art("model_weights.npy"), float(art("model_bias.npy")[0])
    X = scaled_X[:32]
    feats = [ts.ckks_vector(shallow_ctx, X[:, j].tolist()) for j in range(X.shape[1])]
    enc = feats[0] * float(w[0])
    for j in range(1, len(w)):
        enc += feats[j] * float(w[j])
    enc += b
    got = np.array(enc.decrypt()[:len(X)])
    assert np.max(np.abs(got - (X @ w + b))) < 1e-4


@needs_artifacts
def test_neural_net_matches_plaintext(deep_ctx, scaled_X):
    W1, b1 = art("nn_W1.npy"), art("nn_b1.npy")
    W2, b2 = art("nn_W2.npy"), float(art("nn_b2.npy")[0])
    X = scaled_X[:32]
    feats = [ts.ckks_vector(deep_ctx, X[:, j].tolist()) for j in range(X.shape[1])]

    out = None
    for k in range(W1.shape[1]):
        h = feats[0] * float(W1[0, k])
        for j in range(1, W1.shape[0]):
            h += feats[j] * float(W1[j, k])
        h += float(b1[k])
        a = h * h
        term = a * float(W2[k])
        out = term if out is None else out + term
    out += b2

    got = np.array(out.decrypt()[:len(X)])
    hp = X @ W1 + b1
    want = (hp * hp) @ W2 + b2
    # Relative, because these logits reach into the tens.
    assert np.max(np.abs(got - want) / np.abs(want)) < 1e-3


@needs_artifacts
def test_encrypted_polynomial_sigmoid_matches_plaintext(deep_ctx, scaled_X):
    cfg = json.load(open(os.path.join(ART, "he_sigmoid_config.json")))
    w, b = art("he_model_weights.npy"), float(art("he_model_bias.npy")[0])
    X = scaled_X[:32]
    feats = [ts.ckks_vector(deep_ctx, X[:, j].tolist()) for j in range(X.shape[1])]
    z = feats[0] * float(w[0])
    for j in range(1, len(w)):
        z += feats[j] * float(w[j])
    z += b
    got = np.array(z.polyval(cfg["coeffs"]).decrypt()[:len(X)])
    want = he_sigmoid.poly_eval(cfg["coeffs"], X @ w + b)
    assert np.max(np.abs(got - want)) < 1e-2


# --------------------------------------------------------------------------
# The approximation, independent of any encryption
# --------------------------------------------------------------------------

def test_poly_sigmoid_accurate_inside_its_interval():
    c = he_sigmoid.fit_sigmoid_poly(7, 6.0)
    assert he_sigmoid.max_error_in_range(c, 6.0) < 0.02


def test_poly_sigmoid_diverges_outside_its_interval():
    # The failure mode the design has to respect. If this ever stops being
    # true, the range-constrained model is no longer necessary -- and that
    # would be a finding, not a passing test.
    c = he_sigmoid.fit_sigmoid_poly(7, 6.0)
    assert abs(he_sigmoid.poly_eval(c, -52.0)) > 100


@needs_artifacts
def test_unseen_logits_may_exceed_the_fitted_interval(scaled_X):
    """
    The interval is fitted from TRAINING logits, so held-out patients can and
    do fall outside it -- here the largest test logit is ~6.20 against a
    radius of 6.0. This is not a bug to be tuned away; widening the radius
    using test data would be leakage. It is the actual deployment risk, so it
    is pinned as a test: the excursion must stay small.
    """
    cfg = json.load(open(os.path.join(ART, "he_sigmoid_config.json")))
    z = scaled_X @ art("he_model_weights.npy") + float(art("he_model_bias.npy")[0])
    assert np.abs(z).max() <= cfg["radius"] * 1.25


@needs_artifacts
def test_probability_error_acceptable_despite_excursions(scaled_X):
    """
    What actually matters: even including the out-of-interval patients, the
    polynomial still yields a usable probability and never flips a label.
    """
    cfg = json.load(open(os.path.join(ART, "he_sigmoid_config.json")))
    z = scaled_X @ art("he_model_weights.npy") + float(art("he_model_bias.npy")[0])
    approx = he_sigmoid.poly_eval(cfg["coeffs"], z)
    true = 1.0 / (1.0 + np.exp(-z))
    assert np.max(np.abs(approx - true)) < 0.05
    assert ((approx >= 0.5) == (true >= 0.5)).all()


@needs_artifacts
def test_unregularised_logits_would_break_the_polynomial(scaled_X):
    # Documents WHY there are two models, as an executable assertion.
    z = scaled_X @ art("model_weights.npy") + float(art("model_bias.npy")[0])
    cfg = json.load(open(os.path.join(ART, "he_sigmoid_config.json")))
    assert np.abs(z).max() > cfg["radius"] * 3


# --------------------------------------------------------------------------
# Security properties
# --------------------------------------------------------------------------

def test_public_context_cannot_decrypt(shallow_ctx):
    ct = ts.ckks_vector(shallow_ctx, [3.14])
    pub = ts.context_from(shallow_ctx.serialize(save_secret_key=False))
    with pytest.raises(Exception):
        ts.ckks_vector_from(pub, ct.serialize()).decrypt()


def test_serialized_public_context_holds_no_secret_key(shallow_ctx):
    pub = ts.context_from(shallow_ctx.serialize(save_secret_key=False))
    assert not pub.is_private()


def test_encryption_is_randomised(shallow_ctx):
    a = ts.ckks_vector(shallow_ctx, [17.5]).serialize()
    b = ts.ckks_vector(shallow_ctx, [17.5]).serialize()
    assert a != b


def test_foreign_key_recovers_noise_not_data():
    """Cross-tenant isolation: the wrong secret key decrypts to garbage."""
    secret = 17.5
    victim = he_params.make_context(he_params.SHALLOW)
    attacker = he_params.make_context(he_params.SHALLOW)
    ct = ts.ckks_vector(victim, [secret]).serialize()
    recovered = ts.ckks_vector_from(attacker, ct).decrypt()[0]
    assert abs(recovered - secret) > 1.0


def test_plaintext_value_absent_from_ciphertext_bytes(shallow_ctx):
    secret = 17.5
    raw = ts.ckks_vector(shallow_ctx, [secret]).serialize()
    with np.errstate(invalid="ignore"):
        for i in range(0, len(raw) - 8, 1):
            v = np.frombuffer(raw[i:i + 8], dtype=np.float64)[0]
            assert np.isnan(v) or abs(v - secret) > 1e-6
