"""
Tests for the network layer: wire format, v2 protocol security, context
caching, and the layout cost model.

The v2 tests drive a fresh Flask app in-process through its test client, so
they need no running server and no free port, and each test module starts
from an empty cache and session table.

    python -m pytest tests -q
"""
import os
import struct
import sys

import numpy as np
import pytest
import tenseal as ts
from flask import Flask

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import adaptive_client as ac
import he_client_v2
import ed25519_safe
import he_params
import server_v2
import wire

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FT = {"Content-Type": server_v2.FRAME_TYPE}


# ======================================================================
# Wire format -- this parser faces untrusted input, so malformed frames
# must be rejected cleanly rather than crash or over-allocate.
# ======================================================================

def test_roundtrip():
    blobs = [b"", b"a", os.urandom(1000)]
    h, out = wire.unpack(wire.pack({"x": 1, "s": "y"}, blobs))
    assert h == {"x": 1, "s": "y"} and out == blobs


def test_raw_frame_beats_base64_json_by_a_quarter():
    blobs = [os.urandom(331_000) for _ in range(30)]
    raw, b64 = len(wire.pack({}, blobs)), wire.base64_json_size(blobs)
    assert raw / b64 == pytest.approx(0.75, abs=0.01)


@pytest.mark.parametrize("mutate, reason", [
    (lambda f: b"XXXX" + f[4:], "bad magic"),
    (lambda f: f[:-1], "truncated"),
    (lambda f: f + b"\x00", "trailing"),
    (lambda f: f[:10], "truncated"),
])
def test_rejects_malformed(mutate, reason):
    frame = wire.pack({"a": 1}, [b"hello", b"world"])
    with pytest.raises(wire.FrameError, match=reason):
        wire.unpack(mutate(frame))


def test_rejects_length_claim_larger_than_body():
    # A 20-byte body claiming a 4 GB blob must fail on the bounds check,
    # never reach an allocation of the claimed size.
    hdr = b"{}"
    frame = (wire.MAGIC + struct.pack(">H", len(hdr)) + hdr
             + struct.pack(">H", 1) + struct.pack(">I", 0xFFFFFFFF) + b"tiny")
    with pytest.raises(wire.FrameError, match="blob too large"):
        wire.unpack(frame)


def test_rejects_too_many_blobs():
    hdr = b"{}"
    frame = wire.MAGIC + struct.pack(">H", len(hdr)) + hdr + struct.pack(">H", 65535)
    with pytest.raises(wire.FrameError, match="too many blobs"):
        wire.unpack(frame)


def test_rejects_non_object_header():
    hdr = b"[1,2,3]"
    frame = wire.MAGIC + struct.pack(">H", len(hdr)) + hdr + struct.pack(">H", 0)
    with pytest.raises(wire.FrameError, match="object"):
        wire.unpack(frame)


def test_digest_covers_blob_content_and_order():
    h = {"seq": 1}
    base = wire.signing_digest(h, [b"a", b"b"])
    assert wire.signing_digest(h, [b"b", b"a"]) != base      # reordered
    assert wire.signing_digest(h, [b"a", b"c"]) != base      # altered
    assert wire.signing_digest(h, [b"a"]) != base            # truncated
    assert wire.signing_digest({"seq": 2}, [b"a", b"b"]) != base
    # The signature field itself must not feed the digest it signs.
    assert wire.signing_digest({"seq": 1, "sig": "zz"}, [b"a", b"b"]) == base


# ======================================================================
# v2 protocol
# ======================================================================

@pytest.fixture(scope="module")
def model():
    w = np.load(os.path.join(ROOT, "model_weights.npy"))
    b = float(np.load(os.path.join(ROOT, "model_bias.npy"))[0])
    X = (np.load(os.path.join(ROOT, "X_test_raw.npy"))
         - np.load(os.path.join(ROOT, "scaler_mean.npy"))) / np.load(os.path.join(ROOT, "scaler_scale.npy"))
    return w, b, X


@pytest.fixture()
def client(model):
    w, b, _ = model
    app = Flask(__name__)
    app.register_blueprint(server_v2.make_blueprint(w.tolist(), b, None, None))
    return app.test_client()


class _TestClientHTTP:
    """Adapts Flask's test client to the requests.Session calls V2Client makes."""

    class _Resp:
        def __init__(self, r):
            self.status_code, self.content = r.status_code, r.data
            # Success bodies are binary ciphertext frames, so decode leniently;
            # this is only ever read for error messages.
            self.text = r.data.decode("utf-8", errors="replace")

        def json(self):
            import json
            return json.loads(self.content)

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}: {self.text}")

    def __init__(self, tc):
        self.tc = tc

    def _strip(self, url):
        """'http://t/v2/ping' -> '/v2/ping' (the test client wants only the path)."""
        return "/" + url.split("://", 1)[-1].split("/", 1)[1]

    def head(self, url, **kw):
        return self._Resp(self.tc.head(self._strip(url)))

    def get(self, url, **kw):
        return self._Resp(self.tc.get(self._strip(url), query_string=kw.get("params")))

    def put(self, url, data=None, headers=None, **kw):
        return self._Resp(self.tc.put(self._strip(url), data=data, headers=headers))

    def post(self, url, data=None, json=None, headers=None, **kw):
        return self._Resp(self.tc.post(self._strip(url), data=data, json=json, headers=headers))


def connected(client, layout="per_feature"):
    return he_client_v2.V2Client("http://t", layout, session=_TestClientHTTP(client)).connect()


def test_end_to_end_both_layouts_correct(client, model):
    w, b, X = model
    want = X[:6] @ w + b
    for layout, payload in (("per_patient", X[:6]), ("per_feature", X[:6].T)):
        c = connected(client, layout)
        out, _ = c.infer("linear", c.encrypt(payload))
        got = np.array(c.decrypt(out, None if layout == "per_patient" else 6))
        assert np.max(np.abs(got - want)) < 1e-4, layout


def test_replayed_request_rejected(client, model):
    _, _, X = model
    c = connected(client)
    body = c.signed_frame(c.encrypt(X[:3].T))
    assert client.post("/v2/infer/linear", data=body, headers=FT).status_code == 200
    assert client.post("/v2/infer/linear", data=body, headers=FT).status_code == 409


def test_tampered_ciphertext_rejected(client, model):
    _, _, X = model
    c = connected(client)
    header, blobs = wire.unpack(c.signed_frame(c.encrypt(X[:3].T)))
    blobs[0], blobs[1] = blobs[1], blobs[0]
    assert client.post("/v2/infer/linear", data=wire.pack(header, blobs),
                       headers=FT).status_code == 401


def test_cannot_use_another_tenants_session(client, model):
    """The v1 flaw multi_tenant_demo.py found, now closed."""
    _, _, X = model
    victim, attacker = connected(client), connected(client)
    header, blobs = wire.unpack(attacker.signed_frame(attacker.encrypt(X[:3].T)))
    header["session"] = victim.sid
    assert client.post("/v2/infer/linear", data=wire.pack(header, blobs),
                       headers=FT).status_code == 401


def _upload_context(client):
    ctx = he_params.make_context(he_params.SHALLOW)
    pub = ctx.serialize(save_secret_key=False)
    h = wire.content_hash(pub)
    assert client.put(f"/v2/contexts/{h}", data=pub).status_code == 201
    return h


def test_session_needs_proof_of_signing_key(client):
    """A real key, but a signature that does not match it."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    h = _upload_context(client)
    key = Ed25519PrivateKey.generate()
    vk = key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    wrong_sig = Ed25519PrivateKey.generate().sign(server_v2.SESSION_TAG + h.encode()).hex()
    r = client.post("/v2/sessions", json={"context_hash": h, "verify_key": vk, "sig": wrong_sig})
    assert r.status_code == 401


def test_small_order_verify_key_rejected(client):
    """
    An all-zero Ed25519 key is a small-order point: signatures against it
    verify for ~24% of messages, so a session registered with one could be
    forged by retrying. It must be refused at registration.

    This test used to BE the bad-key test above, and failed about a quarter of
    the time -- which is how the weakness was found.
    """
    h = _upload_context(client)
    r = client.post("/v2/sessions", json={"context_hash": h,
                                          "verify_key": "00" * 32, "sig": "00" * 64})
    assert r.status_code == 401


def test_small_order_keys_never_load():
    for raw in ed25519_safe.SMALL_ORDER:
        with pytest.raises(ed25519_safe.UnsafeKey, match="small-order"):
            ed25519_safe.load_public_key(raw)
    # a genuine key still loads
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    good = Ed25519PrivateKey.generate().public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    assert ed25519_safe.load_public_key(good) is not None


def test_context_upload_verifies_its_address(client):
    pub = he_params.make_context(he_params.SHALLOW).serialize(save_secret_key=False)
    assert client.put("/v2/contexts/" + "0" * 64, data=pub).status_code == 400


def test_server_refuses_a_context_carrying_a_secret_key(client):
    priv = he_params.make_context(he_params.SHALLOW).serialize(save_secret_key=True)
    r = client.put("/v2/contexts/" + wire.content_hash(priv), data=priv)
    assert r.status_code == 400 and b"secret key" in r.data


def test_cached_context_is_not_uploaded_again(client):
    first = connected(client)
    second = he_client_v2.V2Client("http://t", "per_feature", session=_TestClientHTTP(client))
    second.context, second.public_bytes, second.hash = first.context, first.public_bytes, first.hash
    second.connect()
    assert first.uploaded_context and not second.uploaded_context


def test_per_patient_layout_requires_rotation_keys(client, model):
    _, _, X = model
    c = connected(client, "per_feature")          # context has no Galois keys
    header = {"session": c.sid, "seq": 99, "layout": "per_patient"}
    blobs = c.encrypt(X[:2])
    header["sig"] = c._sign_key.sign(wire.signing_digest(header, blobs)).hex()
    r = client.post("/v2/infer/linear", data=wire.pack(header, blobs), headers=FT)
    assert r.status_code == 400 and b"Galois" in r.data


def test_full_context_cache_evicts_instead_of_locking_everyone_out(client, monkeypatch):
    """
    The cap bounds memory; eviction keeps the server usable. Refusing uploads
    once full would turn a full cache into a permanent lockout -- which is
    itself a denial of service, and did break a benchmark run.
    """
    monkeypatch.setattr(server_v2, "MAX_CONTEXTS", 1)
    first = he_params.make_context(he_params.SHALLOW).serialize(save_secret_key=False)
    second = he_params.make_context(he_params.SHALLOW).serialize(save_secret_key=False)
    h1, h2 = wire.content_hash(first), wire.content_hash(second)
    assert client.put(f"/v2/contexts/{h1}", data=first).status_code == 201
    assert client.put(f"/v2/contexts/{h2}", data=second).status_code == 201
    assert client.head(f"/v2/contexts/{h2}").status_code == 200      # newest kept
    assert client.head(f"/v2/contexts/{h1}").status_code == 404      # oldest evicted


def test_session_whose_context_was_evicted_is_told_to_re_upload(client, model, monkeypatch):
    _, _, X = model
    c = connected(client)
    monkeypatch.setattr(server_v2, "MAX_CONTEXTS", 1)
    other = he_params.make_context(he_params.SHALLOW).serialize(save_secret_key=False)
    client.put(f"/v2/contexts/{wire.content_hash(other)}", data=other)   # evicts c's
    r = client.post("/v2/infer/linear", data=c.signed_frame(c.encrypt(X[:2].T)), headers=FT)
    assert r.status_code == 409 and b"re-upload" in r.data


def test_malformed_probe_size_is_a_client_error(client):
    assert client.get("/v2/probe?bytes=lots").status_code == 400


# ======================================================================
# Content addressing across restarts
# ======================================================================

def test_tenseal_serialisation_is_not_canonical():
    """
    The library behaviour the key-persistence design has to work around. If a
    future TenSEAL makes serialisation canonical this fails -- which would be
    good news, and a reason to simplify he_client_v2.
    """
    ctx = he_params.make_context(he_params.SHALLOW)
    before = ctx.serialize(save_secret_key=False)
    after = ts.context_from(ctx.serialize(save_secret_key=True)).serialize(save_secret_key=False)
    assert wire.content_hash(before) != wire.content_hash(after)


def test_persisted_keys_keep_a_stable_content_address(tmp_path, monkeypatch):
    monkeypatch.setattr(he_client_v2, "KEY_DIR", str(tmp_path))
    a = he_client_v2.V2Client("http://t", "per_feature", key_name="k")
    a.load_or_create_keys()
    b = he_client_v2.V2Client("http://t", "per_feature", key_name="k")
    assert b.load_or_create_keys() is True
    assert a.hash == b.hash


# ======================================================================
# Cost model
# ======================================================================

CC = {"keygen_a": 0.3, "keygen_b": 0.05, "keyload_a": 0.25, "keyload_b": 0.02,
      "ctx_a": 35_300_000, "ctx_b": 1_860_000, "ct": 332_000, "res": 235_000, "enc": 0.004}
SC = {"c_a": 0.015, "c_b": 0.09, "ingest": 0.2}


def net(rtt_ms, up_mbps, down_mbps):
    return {"rtt": rtt_ms / 1000, "up": up_mbps * 1e6 / 8, "down": down_mbps * 1e6 / 8}


def best(n, network, warm):
    p = ac.predict(n, network, CC, SC, warm, warm, warm, warm)
    return min(p, key=p.get)


def test_per_feature_upload_cost_does_not_depend_on_patient_count():
    slow = net(80, 8, 30)
    p1 = ac.predict(1, slow, CC, SC, True, True, True, True)["per_feature"]
    p40 = ac.predict(40, slow, CC, SC, True, True, True, True)["per_feature"]
    assert p1 == pytest.approx(p40)


def test_warm_slow_link_few_patients_prefers_per_patient():
    assert best(5, net(80, 8, 30), warm=True) == "per_patient"


def test_warm_slow_link_many_patients_prefers_per_feature():
    assert best(100, net(80, 8, 30), warm=True) == "per_feature"


def test_cold_cache_flips_the_small_batch_decision():
    """Same link, same 5 patients: the 35 MB rotation keys decide it."""
    slow = net(80, 8, 30)
    assert best(5, slow, warm=True) == "per_patient"
    assert best(5, slow, warm=False) == "per_feature"


def test_crossover_moves_with_bandwidth():
    def crossover(network):
        return next(k for k in range(1, 4097) if best(k, network, warm=True) == "per_feature")
    assert crossover(net(80, 8, 30)) != crossover(net(4, 200, 200))
