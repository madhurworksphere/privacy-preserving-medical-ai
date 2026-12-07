"""
Tests for federated learning: secure aggregation, the coordinator's round
logic, the data split, and TLS.

The coordinator's protocol logic is exercised by calling FLServer.post() from
threads -- the real blocking, deadline and dropout behaviour, without sockets.
Authentication checks go through the Flask test client, since they fail
before any blocking happens.

    python -m pytest tests -q
"""
import base64
import json
import os
import sys
import threading

import numpy as np
import pytest
import tenseal as ts

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fl_common
import fl_leakage_demo
import fl_server
import he_params
import nn_model
import secagg
import tls_util

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ======================================================================
# Secure aggregation primitives
# ======================================================================

def test_fixed_point_roundtrip_including_negatives():
    v = np.array([0.0, 1.5, -2.25, 1234.5678, -0.000001])
    assert np.max(np.abs(secagg.decode(secagg.encode(v)) - v)) < 1e-9


def test_fixed_point_rejects_overflow():
    with pytest.raises(secagg.ProtocolError):
        secagg.encode([2.0 ** 40])


def test_shamir_any_t_shares_reconstruct():
    secret = int.from_bytes(os.urandom(32), "big")
    shares = secagg.shamir_split(secret, 5, 3, [1, 2, 3, 4, 5])
    for subset in ([1, 2, 3], [2, 4, 5], [1, 3, 5]):
        assert secagg.shamir_reconstruct({x: shares[x] for x in subset}) == secret


def test_shamir_fewer_than_t_shares_do_not():
    secret = int.from_bytes(os.urandom(32), "big")
    shares = secagg.shamir_split(secret, 5, 3, [1, 2, 3, 4, 5])
    assert secagg.shamir_reconstruct({1: shares[1], 2: shares[2]}) != secret


def _consortium(n=5, t=3, rid=7):
    ids = [secagg.new_identity() for _ in range(n)]
    registry = {i + 1: ids[i].public_key() for i in range(n)}
    clients = {c: secagg.Client(c, ids[c - 1], registry, rid, t) for c in registry}
    adverts = [c.advertise() for c in clients.values()]
    msgs = [m for c in clients.values() for m in c.share(adverts)]
    for cid, c in clients.items():
        c.receive_shares([m for m in msgs if m["to"] == cid])
    return clients, {a["cid"]: a for a in adverts}, ids, registry


@pytest.mark.parametrize("dropped", [[], [2], [1, 5]])
def test_secure_aggregation_recovers_exact_sum_with_dropouts(dropped):
    clients, adverts, _, _ = _consortium()
    rng = np.random.default_rng(0)
    xs = {c: rng.normal(0, 5, 130) for c in clients}
    everyone = list(clients)
    masked = {c: clients[c].masked_input(xs[c], everyone) for c in everyone if c not in dropped}
    survivors = list(masked)
    responses = [clients[c].unmask(survivors, dropped) for c in survivors]
    total = secagg.aggregate(masked, adverts, responses, 7, 3, 130)
    assert np.max(np.abs(total - sum(xs[c] for c in survivors))) < 1e-8


def test_masked_upload_reveals_nothing_directly():
    clients, _, _, _ = _consortium()
    x = np.linspace(-1, 1, 130)
    y = clients[1].masked_input(x, list(clients))
    assert not np.any(y == secagg.encode(x))
    bits = np.unpackbits(y.view(np.uint8))
    assert abs(bits.mean() - 0.5) < 0.03


def test_refuses_to_reveal_both_shares_for_one_hospital():
    """The rule that stops a server unmasking an individual update: after
    revealing a hospital's self-mask share, never reveal its pairwise share."""
    clients, _, _, _ = _consortium()
    c = clients[1]
    c.unmask([1, 2, 3, 4, 5], [])                   # reveals b-shares for 2
    with pytest.raises(secagg.ProtocolError, match="both shares"):
        c.unmask([1, 3, 4, 5], [2])                 # now asks for 2's s-share


def test_below_threshold_refuses_to_unmask():
    clients, _, _, _ = _consortium()
    with pytest.raises(secagg.ProtocolError, match="too few survivors"):
        clients[1].unmask([1, 2], [3, 4, 5])


def test_server_cannot_substitute_a_hospitals_key():
    """A server that swaps in its own mask key (to later unmask a hospital)
    cannot forge the hospital's identity signature on the advert."""
    ids = [secagg.new_identity() for _ in range(5)]
    registry = {i + 1: ids[i].public_key() for i in range(5)}
    clients = {c: secagg.Client(c, ids[c - 1], registry, 1, 3) for c in registry}
    adverts = [c.advertise() for c in clients.values()]
    evil = secagg.Client(2, secagg.new_identity(), registry, 1, 3).advertise()
    adverts[1] = evil                               # server's key, server's signature
    with pytest.raises(secagg.ProtocolError, match="does not verify"):
        clients[1].share(adverts)


def test_tampered_share_fails_authentication():
    ids = [secagg.new_identity() for _ in range(5)]
    registry = {i + 1: ids[i].public_key() for i in range(5)}
    clients = {c: secagg.Client(c, ids[c - 1], registry, 1, 3) for c in registry}
    adverts = [c.advertise() for c in clients.values()]
    msgs = [m for c in clients.values() for m in c.share(adverts)]
    to_one = [dict(m) for m in msgs if m["to"] == 1]
    ct = bytearray(bytes.fromhex(to_one[0]["ct"]))
    ct[5] ^= 0x01
    to_one[0]["ct"] = ct.hex()
    with pytest.raises(secagg.ProtocolError, match="authentication"):
        clients[1].receive_shares(to_one)


# ======================================================================
# Why it is needed
# ======================================================================

def test_plaintext_update_leaks_the_exact_record():
    rng = np.random.default_rng(3)
    model = nn_model.init_params(rng)
    x = rng.normal(0, 1, 30)
    after = fl_leakage_demo.sgd_update(model, x, 1)
    assert np.max(np.abs(fl_leakage_demo.invert(model, after) - x)) < 1e-9


# ======================================================================
# Data split and model helpers
# ======================================================================

def test_partition_uses_every_record_exactly_once():
    y = np.array([0, 1] * 200)
    parts = fl_common.partition(y, 5)
    merged = np.sort(np.concatenate(parts))
    assert np.array_equal(merged, np.arange(len(y)))


def test_partition_is_non_iid_and_deterministic():
    _, ytr, _, _ = fl_common.load_split()
    a, b = fl_common.partition(ytr, 5), fl_common.partition(ytr, 5)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    mixes = [ytr[p].mean() for p in a if len(p) > 0]
    assert max(mixes) - min(mixes) > 0.5            # hospitals genuinely differ


def test_unflatten_returns_copies_not_views():
    """
    train() mutates parameters in place. If unflatten returned views into the
    flat vector, a federated client's `trained - global` would be exactly zero
    -- training would appear to run while the model never moved, silently. That
    bug reached a whole benchmark run before this test existed.
    """
    flat = nn_model.flatten(nn_model.init_params(np.random.default_rng(0)))
    before = flat.copy()
    params = nn_model.unflatten(flat)
    nn_model.train(params, np.random.default_rng(1).normal(size=(20, 30)),
                   np.array([0, 1] * 10), steps=3)
    assert np.array_equal(flat, before), "unflatten leaked a view; training mutated the source"
    assert np.max(np.abs(nn_model.flatten(params) - flat)) > 0, "training changed nothing"


def test_flatten_roundtrip():
    p = nn_model.init_params(np.random.default_rng(1))
    q = nn_model.unflatten(nn_model.flatten(p))
    assert all(np.array_equal(a, b) for a, b in zip(p, q))
    with pytest.raises(ValueError):
        nn_model.unflatten(np.zeros(nn_model.n_params() + 1))


# ======================================================================
# Coordinator round logic (threads calling FLServer.post directly)
# ======================================================================

def _server(mode, n=3, t=2, timeout=2.0, registry=None):
    ids = [secagg.new_identity() for _ in range(n)]
    pubs = {i + 1: ids[i].public_key() for i in range(n)}
    return fl_server.FLServer(mode, registry or {}, pubs, t, timeout), ids


def _post_all(server, r, phase, payloads):
    out = {}
    def go(cid, payload):
        out[cid] = server.post(r, phase, cid, payload)
    threads = [threading.Thread(target=go, args=(c, p)) for c, p in payloads.items()]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return out


def _update(n, value):
    return np.concatenate([n * np.full(nn_model.n_params(), value), [float(n)]])


def test_plain_round_computes_weighted_average():
    server, _ = _server("plain")
    out = _post_all(server, 0, "plain", {1: _update(10, 1.0), 2: _update(30, 3.0), 3: _update(60, 0.0)})
    assert all(code == 200 for code, _ in out.values())
    expected = (10 * 1.0 + 30 * 3.0) / 100
    assert np.allclose(out[1][1]["model"], expected)
    assert server.round.index == 1


def test_phase_closes_at_deadline_and_late_hospital_is_dropped():
    server, _ = _server("plain", timeout=0.5)
    out = _post_all(server, 0, "plain", {1: _update(10, 1.0), 2: _update(10, 2.0)})
    assert out[1][0] == 200 and out[1][1]["included"] == [1, 2]
    assert server.history[0]["not_included"] == [3]
    assert server.history[0]["absent_by_phase"] == {"plain": [3]}
    code, body = server.post(0, "plain", 3, _update(10, 9.0))      # arrives after close
    assert code == 409 and body["current_round"] == 1


def test_round_aborts_below_threshold_and_wakes_everyone():
    server, _ = _server("plain", n=3, t=3, timeout=0.5)
    out = _post_all(server, 0, "plain", {1: _update(10, 1.0), 2: _update(10, 1.0)})
    assert all(code == 503 for code, _ in out.values())
    assert server.history[0]["aborted"]


def test_malformed_update_aborts_instead_of_hanging():
    server, _ = _server("plain", n=2, t=2, timeout=5)
    bad = np.zeros(7)                                # wrong shape
    out = _post_all(server, 0, "plain", {1: _update(10, 1.0), 2: bad})
    assert all(code == 503 for code, _ in out.values())


def test_duplicate_submission_rejected():
    server, _ = _server("plain", n=3, t=1, timeout=0.3)
    results = {}
    th = threading.Thread(target=lambda: results.update(first=server.post(0, "plain", 1, _update(5, 1.0))))
    th.start()
    import time
    time.sleep(0.05)
    assert server.post(0, "plain", 1, _update(5, 1.0))[0] == 409
    th.join()


def test_he_round_server_never_holds_a_model():
    ctx = he_params.make_context(he_params.SHALLOW)
    registry = {"he_public_context": base64.b64encode(ctx.serialize(save_secret_key=False)).decode()}
    server, _ = _server("he", registry=registry)
    ups = {1: _update(10, 1.0), 2: _update(30, 3.0), 3: _update(60, 0.5)}
    payloads = {c: ts.ckks_vector(ctx, v.tolist()).serialize() for c, v in ups.items()}
    out = _post_all(server, 0, "he_submit", payloads)
    total = np.array(ts.ckks_vector_from(ctx, out[1][1]["aggregate"]).decrypt())
    expected = (10 * 1.0 + 30 * 3.0 + 60 * 0.5) / 100
    assert np.allclose(total[:-1] / total[-1], expected, atol=1e-5)
    assert np.allclose(server.model, nn_model.flatten(fl_common.initial_model()))  # untouched


def test_he_server_refuses_the_secret_key():
    ctx = he_params.make_context(he_params.SHALLOW)
    registry = {"he_public_context": base64.b64encode(ctx.serialize(save_secret_key=True)).decode()}
    with pytest.raises(ValueError, match="secret key"):
        _server("he", registry=registry)


# ======================================================================
# Request authentication (Flask test client; fails before blocking)
# ======================================================================

@pytest.fixture()
def plain_app():
    server, ids = _server("plain")
    return fl_server.create_app(server).test_client(), ids


def _signed(client, ids, cid, path, doc, signer=None):
    body = json.dumps(doc).encode()
    sig = fl_common.sign_request(signer or ids[cid - 1], "POST", path, body)
    return client.post(path, data=body, headers={"X-FL-Client": str(cid), "X-FL-Sig": sig})


def test_unsigned_request_rejected(plain_app):
    client, _ = plain_app
    assert client.post("/fl/0/plain", data=b"{}", headers={"X-FL-Client": "1"}).status_code == 401


def test_request_signed_by_another_hospital_rejected(plain_app):
    client, ids = plain_app
    r = _signed(client, ids, 1, "/fl/0/plain", {"update": [0.0]}, signer=ids[1])
    assert r.status_code == 401


def test_signature_does_not_transfer_to_another_round(plain_app):
    client, ids = plain_app
    body = json.dumps({"update": [0.0]}).encode()
    sig = fl_common.sign_request(ids[0], "POST", "/fl/0/plain", body)
    r = client.post("/fl/5/plain", data=body, headers={"X-FL-Client": "1", "X-FL-Sig": sig})
    assert r.status_code == 401


def test_body_cannot_claim_another_hospitals_identity():
    server, ids = _server("secagg")
    client = fl_server.create_app(server).test_client()
    advert = secagg.Client(2, ids[1], server.pubs, 0, 2).advertise()   # claims cid 2
    r = _signed(client, ids, 1, "/fl/0/advertise", advert)              # signed by 1
    assert r.status_code == 403


# ======================================================================
# TLS
# ======================================================================

def test_tls_certificate_chain_verifies_strictly(tmp_path):
    import ipaddress
    from cryptography import x509
    from cryptography.x509.verification import PolicyBuilder, Store
    ca_path, cert_path, _ = tls_util.ensure_certs(str(tmp_path))
    ca = x509.load_pem_x509_certificate(open(ca_path, "rb").read())
    leaf = x509.load_pem_x509_certificate(open(cert_path, "rb").read())
    verifier = PolicyBuilder().store(Store([ca])).build_server_verifier(
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")))
    chain = verifier.verify(leaf, [])
    assert chain[-1] == ca


def test_tls_server_refuses_anything_below_1_3(tmp_path):
    import ssl
    _, cert, key = tls_util.ensure_certs(str(tmp_path))
    assert tls_util.server_context(cert, key).minimum_version == ssl.TLSVersion.TLSv1_3
