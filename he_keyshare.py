"""
Splitting custody of the consortium's CKKS secret key.

The problem this addresses
--------------------------
In homomorphic aggregation mode, every hospital holds the same CKKS secret
key. The server never gets it, which is the point -- but the assumption is
strong: ONE compromised hospital (or one stolen laptop) exposes a key that can
decrypt every ciphertext the consortium ever produced, including other
hospitals' individual updates captured from the wire.

What this does
--------------
Nobody stores the key. It is encrypted under a random data key, and that data
key is split with Shamir's scheme so any `threshold` hospitals can rebuild it
and fewer cannot. Reading anything now requires a quorum to cooperate, which
is a decision several people have to take together rather than a file one
person can copy.

    split()        -> a public encrypted blob + one share per hospital
    reconstruct()  -> the secret context, from `threshold` shares

Why the key material is not Shamir-shared directly: the serialised secret
context is megabytes, and Shamir over a 521-bit prime would need tens of
thousands of polynomial evaluations per share. The standard construction is
used instead -- share a 32-byte data key, encrypt the payload with it under
AES-256-GCM. The blob is authenticated, so a tampered blob fails loudly rather
than producing a corrupt key.

HONEST LIMIT: this is split CUSTODY, not threshold decryption
-------------------------------------------------------------
At the moment of use, the shares are combined and the full secret key exists
in one process's memory. An attacker who compromises that machine *during a
decryption* gets the key, exactly as before.

True threshold HE never reconstructs the key: each party computes a partial
decryption with its own key share, and the partials are combined into the
plaintext, so the secret key never exists anywhere. CKKS supports this
(multiparty/threshold FHE), but TenSEAL does not expose partial decryption --
its API offers only `decrypt()` with a full secret key. Implementing it
properly means moving to OpenFHE or Lattigo.

So the guarantee here is: no single hospital can decrypt alone, and a stolen
laptop is not enough. It is NOT: the key never exists. The difference matters
and is the reason this file says so twice.
"""
import secrets

import tenseal as ts
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

import secagg

AAD = b"consortium-he-key-v1"


class QuorumError(Exception):
    """Raised when fewer than `threshold` valid shares are offered."""


def split(secret_context_bytes, n_hospitals, threshold):
    """
    Returns (blob, shares) where `blob` is safe to publish and `shares` maps
    hospital id -> share. Any `threshold` shares rebuild the key; fewer give
    nothing.
    """
    if not 2 <= threshold <= n_hospitals:
        raise ValueError("threshold must be between 2 and the number of hospitals")
    data_key = secrets.token_bytes(32)
    nonce = secrets.token_bytes(12)
    blob = nonce + AESGCM(data_key).encrypt(nonce, secret_context_bytes, AAD)
    ids = list(range(1, n_hospitals + 1))
    shares = secagg.shamir_split(int.from_bytes(data_key, "big"), n_hospitals, threshold, ids)
    return blob, {i: format(s, "x") for i, s in shares.items()}


def reconstruct(blob, offered_shares, threshold):
    """
    Rebuild the secret context from a quorum. `offered_shares` maps hospital id
    -> share hex. Raises QuorumError below the threshold, and on wrong shares
    the AES-GCM tag fails rather than returning a broken key.
    """
    if len(offered_shares) < threshold:
        raise QuorumError(f"{len(offered_shares)} shares offered, {threshold} required")
    subset = {int(k): int(v, 16) for k, v in list(offered_shares.items())[:threshold]}
    data_key = secagg.shamir_reconstruct(subset).to_bytes(32, "big")
    nonce, ciphertext = blob[:12], blob[12:]
    try:
        return AESGCM(data_key).decrypt(nonce, ciphertext, AAD)
    except Exception:
        raise QuorumError("shares did not rebuild the key (wrong or corrupted)") from None


class DecryptionCeremony:
    """
    Collects shares, decrypts, and drops the key material afterwards.

    Use it as a context manager so the reconstructed context does not outlive
    the operation that needed it:

        with DecryptionCeremony(blob, threshold) as c:
            c.offer(1, share1); c.offer(4, share4); c.offer(5, share5)
            values = c.decrypt(aggregate_ciphertext)
    """

    def __init__(self, blob, threshold):
        self.blob = blob
        self.threshold = threshold
        self._shares = {}
        self._context = None

    def offer(self, hospital_id, share_hex):
        self._shares[hospital_id] = share_hex
        return len(self._shares)

    @property
    def ready(self):
        return len(self._shares) >= self.threshold

    def context(self):
        if self._context is None:
            if not self.ready:
                raise QuorumError(
                    f"{len(self._shares)} of {self.threshold} hospitals have joined")
            self._context = ts.context_from(reconstruct(self.blob, self._shares, self.threshold))
        return self._context

    def decrypt(self, ciphertext_bytes, n=None):
        vec = ts.ckks_vector_from(self.context(), ciphertext_bytes).decrypt()
        return vec if n is None else vec[:n]

    def close(self):
        # Best effort: drop references so the key is collectable. Python gives
        # no way to scrub the bytes an object held, which is another reason
        # real threshold decryption (no reconstruction at all) is better.
        self._context = None
        self._shares.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
