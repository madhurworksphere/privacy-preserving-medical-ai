"""
Tests for the attack-and-evidence tools: the wiretap, model poisoning, and
membership inference.

    python -m pytest tests -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dp
import fl_common
import membership_inference as mia
import nn_model
import poisoning_demo as poison
import wiretap


# ======================================================================
# The wiretap: it has to find data that IS there, and not hallucinate
# data that is not
# ======================================================================

def test_finds_values_that_are_really_in_the_capture():
    values = [19.55, 133.6, 1207.0]
    capture = b"POST /predict\r\n\r\n" + str({"features": values}).encode()
    assert len(wiretap.search(capture, values)) == len(values)


def test_finds_raw_float_bytes_too():
    """An attacker does not need text: binary protocols carry raw floats."""
    values = [19.55, 133.6]
    capture = b"\x00" * 50 + b"".join(np.float64(v).tobytes() for v in values)
    assert len(wiretap.search(capture, values)) == len(values)


def test_short_patterns_are_excluded():
    """
    "0.1" is three bytes and turns up by chance in any large random capture.
    Including such needles made the first version of the tool report 21 of 30
    patient values 'visible' in ciphertext that contained none.
    """
    for needle in wiretap.needles_for(0.1):
        assert len(needle) >= wiretap.MIN_NEEDLE


def test_no_false_positives_on_random_bytes():
    """The whole claim rests on this: random data must not match."""
    rng = np.random.default_rng(0)
    capture = rng.integers(0, 256, size=2_000_000, dtype=np.uint8).tobytes()
    values = [float(v) for v in rng.normal(20, 5, 30)]
    assert wiretap.search(capture, values) == []


def test_entropy_separates_text_from_ciphertext():
    text = (b'{"features": [19.55, 28.77, 133.6, 1207.0]}' * 200)
    random_bytes = np.random.default_rng(1).integers(
        0, 256, size=40_000, dtype=np.uint8).tobytes()
    assert wiretap.entropy(text) < 5.5
    assert wiretap.entropy(random_bytes) > 7.9


def test_hexdump_shows_ascii_and_hex():
    out = wiretap.hexdump(b"AB\x00\xff", length=16)
    assert "41 42 00 ff" in out and "AB.." in out


# ======================================================================
# Poisoning: a malicious hospital, and the clipping defence
# ======================================================================

@pytest.fixture(scope="module")
def small_setup():
    Xtr, ytr, Xte, yte = fl_common.load_split()
    return fl_common.partition(ytr, 5), (Xtr, ytr, Xte, yte)


def test_label_flip_attack_actually_damages_an_undefended_model(small_setup):
    """If the attack did nothing, the defence would prove nothing."""
    parts, data = small_setup
    rng = np.random.default_rng(0)
    clean = poison.run(None, False, parts, data, rng, rounds=6)
    attacked = poison.run("label_flip", False, parts, data, rng, rounds=6)
    assert attacked < clean - 0.1


def test_clipping_limits_the_damage(small_setup):
    parts, data = small_setup
    rng = np.random.default_rng(0)
    attacked = poison.run("label_flip", False, parts, data, rng, rounds=6)
    defended = poison.run("label_flip", True, parts, data, rng, rounds=6)
    assert defended > attacked + 0.1


def test_pushing_harder_buys_nothing_once_clipped(small_setup):
    """
    The property that matters: with clipping, the attacker's effort stops
    mattering. Without it, more boost means more damage.
    """
    parts, data = small_setup
    rng = np.random.default_rng(0)
    weak = poison.run("label_flip", True, parts, data, rng, rounds=6, boost=1)
    strong = poison.run("label_flip", True, parts, data, rng, rounds=6, boost=1000)
    assert abs(weak - strong) < 0.05


def test_clipping_barely_costs_anything_when_everyone_is_honest(small_setup):
    parts, data = small_setup
    rng = np.random.default_rng(0)
    clean = poison.run(None, False, parts, data, rng, rounds=6)
    clipped = poison.run(None, True, parts, data, rng, rounds=6)
    assert clipped > clean - 0.05


# ======================================================================
# Membership inference: the AUC has to be right before its verdict means
# anything
# ======================================================================

def test_auc_is_one_when_members_are_perfectly_separable():
    assert mia.auc(np.array([0.9, 0.8, 0.7]), np.array([0.3, 0.2, 0.1])) == 1.0


def test_auc_is_half_when_scores_are_identical():
    """All ties must give exactly chance, not 1.0 -- this is the classic bug."""
    assert mia.auc(np.full(20, 0.5), np.full(20, 0.5)) == pytest.approx(0.5)


def test_auc_is_zero_when_the_signal_is_inverted():
    assert mia.auc(np.array([0.1, 0.2]), np.array([0.8, 0.9])) == 0.0


def test_auc_matches_a_brute_force_count():
    rng = np.random.default_rng(3)
    a, b = rng.normal(1, 1, 60), rng.normal(0, 1, 40)
    wins = sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))
    assert mia.auc(a, b) == pytest.approx(wins)


def test_confidence_is_higher_for_correctly_classified_records():
    params = nn_model.init_params(np.random.default_rng(0))
    X = np.random.default_rng(1).normal(size=(40, 30))
    logits = nn_model.forward(params, X).ravel()
    y = (logits >= 0).astype(int)                 # labels the model already agrees with
    conf = mia.confidence(params, X, y)
    assert np.all(conf >= 0.5)
