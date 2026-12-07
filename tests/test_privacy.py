"""
Tests for the three privacy additions: differential privacy, split key
custody, and the multi-seed evaluation.

    python -m pytest tests -q
"""
import os
import sys

import numpy as np
import pytest
import tenseal as ts

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dp
import fl_common
import fl_seeds
import he_keyshare
import he_params
import nn_model
import secagg


# ======================================================================
# Differential privacy: the mechanism
# ======================================================================

def test_clipping_bounds_every_update():
    for scale in (0.01, 1.0, 100.0):
        v = np.full(50, scale)
        clipped, norm = dp.clip_update(v, clip=1.0)
        assert np.linalg.norm(clipped) <= 1.0 + 1e-9
        assert norm == pytest.approx(np.linalg.norm(v))


def test_small_updates_pass_through_unchanged():
    v = np.array([0.01, -0.02, 0.005])
    clipped, _ = dp.clip_update(v, clip=1.0)
    assert np.allclose(clipped, v)


def test_noise_shares_compose_to_the_intended_sigma():
    """
    The point of distributed noise: m hospitals each add sigma/sqrt(m), so the
    SUM carries sigma. If this were wrong the privacy claim would be wrong --
    too little noise means the stated epsilon is not the real one.
    """
    rng = np.random.default_rng(0)
    m, z, clip, dim = 5, 2.0, 1.0, 400
    sums = [sum(dp.noise_share(dim, z, clip, m, rng) for _ in range(m)) for _ in range(60)]
    assert np.std(sums) == pytest.approx(z * clip, rel=0.08)


def test_no_noise_when_disabled():
    assert not np.any(dp.noise_share(100, 0.0, 1.0, 5))


def test_dropouts_are_reported_as_weaker_privacy():
    """Fewer hospitals means less noise in the sum, so the realised guarantee
    is weaker than the target. It must not be reported as if it were met."""
    assert dp.effective_z(2.0, 5, 5) == pytest.approx(2.0)
    assert dp.effective_z(2.0, 3, 5) < 2.0
    assert dp.effective_z(2.0, 0, 5) == 0.0


# ======================================================================
# Differential privacy: the accountant
# ======================================================================

def test_epsilon_round_trips_through_the_noise_multiplier():
    for target in (0.5, 1.0, 3.0, 10.0, 50.0):
        z = dp.noise_multiplier_for(target, rounds=20)
        assert dp.epsilon(z, rounds=20) == pytest.approx(target, rel=1e-9)


def test_more_noise_is_more_private_and_more_rounds_is_less():
    assert dp.epsilon(4.0, 20) < dp.epsilon(1.0, 20)
    assert dp.epsilon(1.0, 100) > dp.epsilon(1.0, 10)


def test_no_noise_means_no_guarantee():
    assert dp.epsilon(0.0, 10) == float("inf")
    assert "OFF" in dp.describe(0.0, 10)


def test_epsilon_matches_the_closed_form():
    """Guards the algebra in the accountant against a silent edit."""
    import math
    z, T, delta = 1.7, 13, 1e-6
    a = T / (2 * z ** 2)
    b = math.log(1 / delta)
    assert dp.epsilon(z, T, delta) == pytest.approx(a + 2 * math.sqrt(a * b))


# ======================================================================
# Differential privacy: end to end on the learning arithmetic
# ======================================================================

def test_clipped_training_still_learns():
    """Clipping alone must not break learning -- if it does, any DP result is
    measuring the clip, not the privacy."""
    Xtr, ytr, Xte, yte = fl_common.load_split()
    parts = fl_common.partition(ytr, 5)
    g = nn_model.flatten(fl_common.initial_model())
    for _ in range(8):
        deltas = []
        for idx in parts:
            p = nn_model.unflatten(g)
            nn_model.train(p, Xtr[idx], ytr[idx], 50)
            d, _ = dp.clip_update(nn_model.flatten(p) - g, 1.0)
            deltas.append(d)
        g = g + sum(deltas) / len(deltas)
    assert nn_model.accuracy(nn_model.unflatten(g), Xte, yte) > 0.9


def test_noise_actually_degrades_the_model():
    """The other direction: if noise changed nothing, it would not be
    protecting anything either."""
    rng = np.random.default_rng(0)
    Xtr, ytr, Xte, yte = fl_common.load_split()
    parts = fl_common.partition(ytr, 5)
    accs = []
    for z in (0.0, 5.0):
        g = nn_model.flatten(fl_common.initial_model())
        for _ in range(8):
            total = np.zeros(len(g))
            for idx in parts:
                p = nn_model.unflatten(g)
                nn_model.train(p, Xtr[idx], ytr[idx], 50)
                d, _ = dp.clip_update(nn_model.flatten(p) - g, 1.0)
                total += d + dp.noise_share(len(d), z, 1.0, len(parts), rng)
            g = g + total / len(parts)
        accs.append(nn_model.accuracy(nn_model.unflatten(g), Xte, yte))
    assert accs[0] > accs[1]


# ======================================================================
# Split key custody
# ======================================================================

@pytest.fixture(scope="module")
def consortium_key():
    ctx = he_params.make_context(he_params.SHALLOW)
    return ctx, ctx.serialize(save_secret_key=True)


def test_quorum_rebuilds_the_key_and_fewer_does_not(consortium_key):
    _, secret = consortium_key
    blob, shares = he_keyshare.split(secret, 5, 3)
    assert he_keyshare.reconstruct(blob, {k: shares[k] for k in (2, 3, 5)}, 3) == secret
    with pytest.raises(he_keyshare.QuorumError, match="2 shares offered"):
        he_keyshare.reconstruct(blob, {k: shares[k] for k in (1, 4)}, 3)


def test_any_quorum_works(consortium_key):
    _, secret = consortium_key
    blob, shares = he_keyshare.split(secret, 5, 3)
    for subset in ((1, 2, 3), (1, 3, 5), (3, 4, 5)):
        assert he_keyshare.reconstruct(blob, {k: shares[k] for k in subset}, 3) == secret


def test_a_forged_share_fails_loudly(consortium_key):
    """AES-GCM authenticates the blob, so a wrong share cannot silently yield
    a corrupt key that then produces garbage plaintext."""
    _, secret = consortium_key
    blob, shares = he_keyshare.split(secret, 5, 3)
    bad = {1: shares[1], 2: shares[2], 3: format(int(shares[3], 16) ^ 1, "x")}
    with pytest.raises(he_keyshare.QuorumError, match="wrong or corrupted"):
        he_keyshare.reconstruct(blob, bad, 3)


def test_tampered_blob_is_detected(consortium_key):
    _, secret = consortium_key
    blob, shares = he_keyshare.split(secret, 5, 3)
    tampered = bytearray(blob)
    tampered[100] ^= 0x01
    with pytest.raises(he_keyshare.QuorumError):
        he_keyshare.reconstruct(bytes(tampered), {k: shares[k] for k in (1, 2, 3)}, 3)


def test_ceremony_decrypts_a_real_aggregate(consortium_key):
    ctx, secret = consortium_key
    blob, shares = he_keyshare.split(secret, 5, 3)
    values = [np.array([1.0, 2.0, 3.0]), np.array([0.5, -1.0, 2.0])]
    agg = ts.ckks_vector(ctx, values[0].tolist()) + ts.ckks_vector(ctx, values[1].tolist())
    with he_keyshare.DecryptionCeremony(blob, 3) as c:
        for h in (1, 2, 3):
            c.offer(h, shares[h])
        got = np.array(c.decrypt(agg.serialize(), n=3))
    assert np.max(np.abs(got - sum(values))) < 1e-6


def test_ceremony_refuses_before_quorum(consortium_key):
    _, secret = consortium_key
    blob, shares = he_keyshare.split(secret, 5, 3)
    with he_keyshare.DecryptionCeremony(blob, 3) as c:
        c.offer(1, shares[1])
        assert not c.ready
        with pytest.raises(he_keyshare.QuorumError):
            c.context()


def test_ceremony_drops_the_key_on_close(consortium_key):
    _, secret = consortium_key
    blob, shares = he_keyshare.split(secret, 5, 3)
    c = he_keyshare.DecryptionCeremony(blob, 3)
    for h in (1, 2, 3):
        c.offer(h, shares[h])
    c.context()
    c.close()
    assert c._context is None and not c._shares


def test_split_rejects_impossible_thresholds(consortium_key):
    _, secret = consortium_key
    for n, t in ((5, 1), (5, 6), (3, 0)):
        with pytest.raises(ValueError):
            he_keyshare.split(secret, n, t)


# ======================================================================
# Multi-seed evaluation
# ======================================================================

def test_different_seeds_give_different_splits():
    _, ytr, _, _ = fl_common.load_split()
    a = [len(p) for p in fl_common.partition(ytr, 5, seed=0)]
    b = [len(p) for p in fl_common.partition(ytr, 5, seed=1)]
    assert a != b


def test_federated_beats_the_weakest_hospital_on_a_fresh_seed():
    """The project's central claim, checked on a split nothing was tuned on."""
    Xtr, ytr, Xte, yte = fl_common.load_split()
    parts = fl_common.partition(ytr, 5, seed=99)
    fed = fl_seeds.federated(Xtr, ytr, Xte, yte, parts, rounds=10)
    solo = [s for s in (fl_seeds.alone(Xtr, ytr, Xte, yte, i) for i in parts) if s]
    assert fed > min(solo)
