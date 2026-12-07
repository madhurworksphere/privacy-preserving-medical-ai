"""
Client library for the v2 API.

Handles everything a real client has to get right once a network is involved:
generating or reloading keys, checking the server's content-addressed cache
before uploading a context, signing every request, and timing each phase
separately -- so "it took 12 seconds" can be broken down into key generation,
upload, compute and download, which is what the adaptive client needs.

On persisted keys: to benefit from the server's context cache across runs, a
client must reuse the same keys, which means keeping its secret key on disk.
That is normal (SSH and TLS clients do the same), but the key files in
client_keys/ are exactly as sensitive as they sound. They are gitignored and
must never be committed or copied to the server.
"""
import os
import time

import requests
import tenseal as ts
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import he_params
import server_v2
import wire

KEY_DIR = "client_keys"


def key_paths(key_name):
    """(secret context path, public bytes path), or (None, None) for in-memory keys."""
    if not key_name:
        return None, None
    base = os.path.join(KEY_DIR, key_name)
    return base + ".secret.ctx", base + ".public.ctx"


class PhaseTimer:
    def __init__(self):
        self.phases = {}

    def add(self, name, seconds):
        self.phases[name] = self.phases.get(name, 0.0) + seconds

    def total(self):
        return sum(self.phases.values())


class V2Client:
    def __init__(self, base_url, layout, params=None, key_name=None, session=None):
        if layout not in ("per_patient", "per_feature"):
            raise ValueError("layout must be per_patient or per_feature")
        self.base = base_url.rstrip("/")
        self.layout = layout
        self.params = params or he_params.SHALLOW
        # per_patient sums within a ciphertext, which needs rotation keys.
        self.galois = layout == "per_patient"
        self.key_name = key_name
        self.http = session or requests.Session()
        self.timer = PhaseTimer()
        self.seq = 0
        self.context = None
        self.public_bytes = None
        self.hash = None
        self.sid = None
        self.uploaded_context = False
        self._sign_key = Ed25519PrivateKey.generate()

    # ------------------------------------------------------------ keys
    def load_or_create_keys(self):
        """
        Persists the PUBLIC bytes alongside the secret context, and reuses them
        verbatim. This is not tidiness, it is required: TenSEAL serialisation
        is not canonical. The same keys, reloaded and re-serialised, produce
        different bytes (measured: 1,859,074 vs 1,859,645), hence a different
        SHA-256, so re-serialising on every run would make the content-addressed
        cache miss forever. The address must be computed over stored bytes.
        """
        t0 = time.perf_counter()
        secret_path, public_path = key_paths(self.key_name)
        if secret_path and os.path.exists(secret_path) and os.path.exists(public_path):
            with open(secret_path, "rb") as f:
                self.context = ts.context_from(f.read())
            with open(public_path, "rb") as f:
                self.public_bytes = f.read()
            reused = True
        else:
            self.context = he_params.make_context(self.params, galois=self.galois)
            self.public_bytes = self.context.serialize(save_secret_key=False)
            if secret_path:
                os.makedirs(KEY_DIR, exist_ok=True)
                with open(secret_path, "wb") as f:
                    f.write(self.context.serialize(save_secret_key=True))
                with open(public_path, "wb") as f:
                    f.write(self.public_bytes)
            reused = False
        self.hash = wire.content_hash(self.public_bytes)
        self.timer.add("keys", time.perf_counter() - t0)
        return reused

    # ------------------------------------------------------------ connect
    def connect(self):
        """Upload the public context only if the server does not already have it."""
        if self.context is None:
            self.load_or_create_keys()

        t0 = time.perf_counter()
        head = self.http.head(f"{self.base}/v2/contexts/{self.hash}")
        self.timer.add("cache_check", time.perf_counter() - t0)

        if head.status_code == 404:
            t0 = time.perf_counter()
            r = self.http.put(f"{self.base}/v2/contexts/{self.hash}", data=self.public_bytes,
                              headers={"Content-Type": server_v2.FRAME_TYPE})
            r.raise_for_status()
            self.timer.add("context_upload", time.perf_counter() - t0)
            self.uploaded_context = True
        elif head.status_code != 200:
            head.raise_for_status()

        t0 = time.perf_counter()
        vk = self._sign_key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        sig = self._sign_key.sign(server_v2.SESSION_TAG + self.hash.encode())
        r = self.http.post(f"{self.base}/v2/sessions", json={
            "context_hash": self.hash, "verify_key": vk.hex(), "sig": sig.hex()})
        r.raise_for_status()
        self.sid = r.json()["session"]
        self.timer.add("session", time.perf_counter() - t0)
        return self

    # ------------------------------------------------------------ inference
    def encrypt(self, rows_or_columns):
        t0 = time.perf_counter()
        blobs = [ts.ckks_vector(self.context, list(map(float, v))).serialize()
                 for v in rows_or_columns]
        self.timer.add("encrypt", time.perf_counter() - t0)
        return blobs

    def signed_frame(self, blobs, extra=None):
        self.seq += 1
        header = {"session": self.sid, "seq": self.seq, "layout": self.layout}
        if getattr(self, "config_id", None):
            header["config"] = self.config_id       # lets the server report costs per configuration
        if extra:
            header.update(extra)
        header["sig"] = self._sign_key.sign(wire.signing_digest(header, blobs)).hex()
        return wire.pack(header, blobs)

    def infer(self, kind, blobs):
        """Returns (result blobs, server compute ms). Timing splits network from compute."""
        body = self.signed_frame(blobs)
        t0 = time.perf_counter()
        r = self.http.post(f"{self.base}/v2/infer/{kind}", data=body,
                           headers={"Content-Type": server_v2.FRAME_TYPE})
        elapsed = time.perf_counter() - t0
        if r.status_code != 200:
            raise RuntimeError(f"infer failed {r.status_code}: {r.text[:200]}")
        header, out = wire.unpack(r.content)
        compute_s = header.get("compute_ms", 0.0) / 1000.0
        self.timer.add("compute", compute_s)
        # Everything the server didn't spend computing was spent on the wire.
        self.timer.add("network", max(elapsed - compute_s, 0.0))
        self.last_request_bytes = len(body)
        self.last_response_bytes = len(r.content)
        self.last_http_s = elapsed
        return out, compute_s

    def decrypt(self, blobs, n=None):
        t0 = time.perf_counter()
        vals = []
        for b in blobs:
            v = ts.ckks_vector_from(self.context, b).decrypt()
            vals.extend(v if n is None else v[:n])
        self.timer.add("decrypt", time.perf_counter() - t0)
        return vals
