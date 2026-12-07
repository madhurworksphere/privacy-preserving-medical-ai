"""
v2 API: a network-aware transport for encrypted inference.

v1 (server.py) proved the cryptography works on localhost. v2 addresses what
breaks once real networks are involved, where every byte and round trip costs
time, and where anyone on the network can send requests.

  1. BINARY TRANSPORT      raw ciphertext frames (wire.py), not base64-JSON.
                           Saves 25% of every byte sent.
  2. CONTENT-ADDRESSED     a public HE context is stored under the SHA-256 of
     CONTEXT CACHE         its bytes. A client asks "do you already have
                           <hash>?" before uploading, so a 35 MB key bundle is
                           sent once ever, not once per session or reconnect.
                           The server re-hashes what it receives, so a client
                           cannot poison another client's cache entry.
  3. SIGNED SESSIONS       closes the gap multi_tenant_demo.py found in v1,
                           where client_id was a guessable label, not
                           authentication. Each session is bound to an
                           Ed25519 key; every request is signed and carries a
                           strictly increasing sequence number, so requests
                           can be neither forged nor replayed.
  4. TWO PACKING LAYOUTS   per-patient (one ciphertext per patient) and
                           per-feature (one ciphertext per feature, SIMD).
                           Which one is faster depends on the NETWORK, not
                           just the compute -- see adaptive_client.py.

A design that was considered and rejected
-----------------------------------------
The tempting way to authenticate is to make the client prove it holds the HE
secret key: the server encrypts a random challenge, and the client decrypts
it and sends it back. This is unsafe for CKKS. Returning decryptions of
server-chosen ciphertexts hands the server a decryption oracle, and Li and
Micciancio (EUROCRYPT 2021) showed CKKS decryption results leak enough to
recover the secret key. So sessions are authenticated with a separate
signature key, and the HE secret key is never used for anything except
decrypting the client's own results.
"""
import collections
import re
import secrets
import threading
import time

import tenseal as ts
from cryptography.exceptions import InvalidSignature
from flask import Blueprint, Response, jsonify, request

import ed25519_safe
import wire

MAX_CONTEXT_BYTES = 64 * 1024 * 1024
MAX_PROBE_DOWN = 8 * 1024 * 1024
# Uploading a context needs no session (a session needs a context first), so
# the cache is the one thing an unauthenticated client can grow. Without a cap,
# anyone could upload 35 MB bundles until the server runs out of memory. The
# cap is enforced by evicting the least recently used entry rather than by
# refusing new ones -- refusing turns a full cache into a permanent lockout for
# everybody, which is a denial of service by another route.
MAX_CONTEXTS = 32
EWMA_ALPHA = 0.3
CONFIG_LABEL = re.compile(r"[a-z0-9][a-z0-9.-]{0,39}")
MAX_CONFIG_BUCKETS = 64
SESSION_TAG = b"HEW1-session|"
FRAME_TYPE = "application/octet-stream"


def make_blueprint(weights, bias, proba, nn):
    bp = Blueprint("v2", __name__, url_prefix="/v2")
    lock = threading.Lock()
    contexts = collections.OrderedDict()   # sha256 -> {"ctx", "size", "galois"}, LRU order
    cost_ewma = {}  # "kind/layout" -> ms per ciphertext (per_patient) or per request
    sessions = {}   # session id -> {"hash": str, "key": Ed25519PublicKey, "seq": int}

    # ------------------------------------------------------------ probes
    @bp.route("/ping", methods=["GET"])
    def ping():
        """
        Tiny response, so the client can measure round-trip time. It returns
        200 with an empty body rather than 204: a 204 carries no
        Content-Length, and waitress closes the connection after one, which
        would make the RTT probe measure a fresh handshake every time.
        """
        return Response(b"", status=200, mimetype="text/plain")

    @bp.route("/probe", methods=["POST"])
    def probe():
        """Swallows an upload so the client can time its own throughput."""
        n = len(request.get_data(cache=False))
        return jsonify({"bytes": n})

    @bp.route("/probe", methods=["GET"])
    def probe_down():
        """Serves random bytes so the client can time its download throughput.
        Random, not zeros: anything compressible along the path would make a
        link look faster than it is for ciphertext."""
        try:
            n = int(request.args.get("bytes", 1 << 20))
        except ValueError:
            return jsonify({"error": "bytes must be an integer"}), 400
        n = min(max(n, 1), MAX_PROBE_DOWN)
        return Response(secrets.token_bytes(n), mimetype=FRAME_TYPE)

    @bp.route("/costs", methods=["GET"])
    def costs():
        """
        The server's own measured compute costs, as running averages of real
        requests. A client cannot time the server's CPU from outside -- network
        time and compute time arrive tangled together -- so the server reports
        its half. Empty until the server has served requests of that kind.
        """
        with lock:
            return jsonify({k: round(v, 3) for k, v in cost_ewma.items()})

    # ------------------------------------------------ content-addressed cache
    @bp.route("/contexts/<h>", methods=["HEAD"])
    def context_exists(h):
        with lock:
            if h not in contexts:
                return Response(status=404)
            contexts.move_to_end(h)          # a cache check counts as use
            return Response(status=200)

    @bp.route("/contexts/<h>", methods=["PUT"])
    def context_put(h):
        if request.content_length and request.content_length > MAX_CONTEXT_BYTES:
            return jsonify({"error": "context too large"}), 413
        data = request.get_data(cache=False)

        # The address must be EARNED: re-hash, never trust the URL. Otherwise
        # a client could upload garbage under someone else's hash.
        if wire.content_hash(data) != h:
            return jsonify({"error": "content hash mismatch"}), 400

        t0 = time.perf_counter()
        try:
            ctx = ts.context_from(data)
        except Exception as e:
            return jsonify({"error": f"not a valid context: {type(e).__name__}"}), 400
        ingest_ms = (time.perf_counter() - t0) * 1000

        # Refuse -- loudly -- a context that carries its secret key. Accepting
        # it would silently turn the server into something that CAN decrypt.
        if ctx.is_private():
            return jsonify({"error": "refusing a context that contains a secret key"}), 400

        with lock:
            contexts[h] = {"ctx": ctx, "size": len(data), "galois": ctx.has_galois_keys()}
            contexts.move_to_end(h)
            while len(contexts) > MAX_CONTEXTS:
                evicted, _ = contexts.popitem(last=False)
                print(f"[v2] evicted cached context {evicted[:12]}... (cache full)", flush=True)
            # Parsing a context is real server time the client pays on a cache
            # miss, and it is not proportional to size, so it is reported apart.
            prev = cost_ewma.get("context_ingest")
            cost_ewma["context_ingest"] = (ingest_ms if prev is None
                                           else EWMA_ALPHA * ingest_ms + (1 - EWMA_ALPHA) * prev)
        print(f"[v2] cached context {h[:12]}... ({len(data)/1e6:.2f} MB, "
              f"galois keys: {ctx.has_galois_keys()})", flush=True)
        return jsonify({"stored": h}), 201

    # ------------------------------------------------------------ sessions
    @bp.route("/sessions", methods=["POST"])
    def open_session():
        body = request.get_json(silent=True) or {}
        h, key_hex, sig_hex = body.get("context_hash"), body.get("verify_key"), body.get("sig")
        if not (isinstance(h, str) and isinstance(key_hex, str) and isinstance(sig_hex, str)):
            return jsonify({"error": "context_hash, verify_key and sig are required"}), 400
        with lock:
            if h not in contexts:
                return jsonify({"error": "unknown context; upload it first"}), 404
        try:
            # Small-order keys are refused here: a signature against one
            # verifies for ~24% of messages, so accepting one would let the
            # registrant forge its own session's requests by retrying.
            key = ed25519_safe.load_public_key_hex(key_hex)
            # Proves the caller holds the private half of the key it is
            # registering, bound to this exact context.
            key.verify(bytes.fromhex(sig_hex), SESSION_TAG + h.encode())
        except (ValueError, InvalidSignature, ed25519_safe.UnsafeKey):
            return jsonify({"error": "bad verify_key or signature"}), 401

        sid = secrets.token_urlsafe(18)
        with lock:
            sessions[sid] = {"hash": h, "key": key, "seq": 0}
        return jsonify({"session": sid}), 201

    # ------------------------------------------------------------ inference
    @bp.route("/infer/<kind>", methods=["POST"])
    def infer(kind):
        try:
            header, blobs = wire.unpack(request.get_data(cache=False))
        except wire.FrameError as e:
            return jsonify({"error": f"bad frame: {e}"}), 400

        sid, seq, sig = header.get("session"), header.get("seq"), header.get("sig")
        with lock:
            sess = sessions.get(sid)
        if sess is None:
            return jsonify({"error": "unknown session"}), 401
        if not isinstance(seq, int) or not isinstance(sig, str):
            return jsonify({"error": "seq and sig are required"}), 400

        try:
            sess["key"].verify(bytes.fromhex(sig), wire.signing_digest(header, blobs))
        except (ValueError, InvalidSignature):
            return jsonify({"error": "signature check failed"}), 401

        # Checked after the signature, so an attacker cannot burn a victim's
        # sequence numbers with unsigned junk.
        with lock:
            if seq <= sess["seq"]:
                return jsonify({"error": "replayed or out-of-order request"}), 409
            entry = contexts.get(sess["hash"])
            if entry is None:
                # Evicted while this session was idle: the client still holds
                # the keys, so it only needs to upload the context again.
                return jsonify({"error": "context evicted; re-upload it"}), 409
            contexts.move_to_end(sess["hash"])
            sess["seq"] = seq

        layout = header.get("layout")
        ctx = entry["ctx"]
        t0 = time.perf_counter()
        try:
            enc = [ts.ckks_vector_from(ctx, b) for b in blobs]
            results = _compute(kind, layout, enc, entry, weights, bias, proba, nn)
        except _RequestError as e:
            return jsonify({"error": str(e)}), e.status
        compute_ms = (time.perf_counter() - t0) * 1000

        # Normalise so costs are comparable across request sizes: per_patient
        # work scales with the number of ciphertexts, per_feature work does not.
        unit = compute_ms / len(blobs) if layout == "per_patient" else compute_ms
        keys = [f"{kind}/{layout}"]
        cfg = header.get("config")
        # A signed, client-chosen label. It only names a cost bucket, so it is
        # length- and charset-limited to keep /v2/costs from growing unbounded.
        if isinstance(cfg, str) and CONFIG_LABEL.fullmatch(cfg):
            keys.append(f"config/{cfg}")
        with lock:
            for key in keys:
                if key.startswith("config/") and key not in cost_ewma and \
                        sum(k.startswith("config/") for k in cost_ewma) >= MAX_CONFIG_BUCKETS:
                    continue
                prev = cost_ewma.get(key)
                cost_ewma[key] = unit if prev is None else EWMA_ALPHA * unit + (1 - EWMA_ALPHA) * prev

        out = [r.serialize() for r in results]
        print(f"[v2] {kind}/{layout}: {len(blobs)} ciphertexts in, {len(out)} out, "
              f"{compute_ms:.0f} ms compute, never decrypted", flush=True)
        return Response(wire.pack({"compute_ms": round(compute_ms, 2)}, out),
                        mimetype=FRAME_TYPE)

    @bp.route("/stats", methods=["GET"])
    def stats():
        with lock:
            return jsonify({
                "cached_contexts": len(contexts),
                "cached_bytes": sum(c["size"] for c in contexts.values()),
                "sessions": len(sessions),
            })

    return bp


class _RequestError(Exception):
    def __init__(self, msg, status=400):
        super().__init__(msg)
        self.status = status


def _weighted_sum(enc, w, b):
    acc = enc[0] * float(w[0])
    for j in range(1, len(w)):
        acc += enc[j] * float(w[j])
    return acc + float(b)


def _compute(kind, layout, enc, entry, weights, bias, proba, nn):
    n_features = len(weights)

    if layout == "per_patient":
        if kind != "linear":
            raise _RequestError("per_patient layout supports only the linear model")
        # Summing WITHIN a ciphertext needs rotations, hence Galois keys.
        if not entry["galois"]:
            raise _RequestError("per_patient layout needs a context with Galois keys")
        return [e.dot(weights) + bias for e in enc]

    if layout != "per_feature":
        raise _RequestError("layout must be per_patient or per_feature")
    if len(enc) != n_features:
        raise _RequestError(f"per_feature layout needs exactly {n_features} ciphertexts")

    if kind == "linear":
        return [_weighted_sum(enc, weights, bias)]

    if kind == "proba":
        if proba is None:
            raise _RequestError("probability model not trained", 503)
        z = _weighted_sum(enc, proba["weights"], proba["bias"])
        return [z.polyval(proba["config"]["coeffs"])]

    if kind == "nn":
        if nn is None:
            raise _RequestError("neural net not trained", 503)
        W1, b1, W2, b2 = nn["W1"], nn["b1"], nn["W2"], nn["b2"]
        out = None
        for k in range(W1.shape[1]):
            h = _weighted_sum(enc, W1[:, k], b1[k])
            term = (h * h) * float(W2[k])
            out = term if out is None else out + term
        return [out + b2]

    raise _RequestError(f"unknown model kind '{kind}'", 404)
