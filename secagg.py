"""
Secure aggregation: the server learns the SUM of the hospitals' model updates
and nothing about any individual update. Follows the double-masking protocol
of Bonawitz et al., "Practical Secure Aggregation for Privacy-Preserving
Machine Learning" (CCS 2017), with the building blocks from `cryptography`.

Why federated learning needs this at all
----------------------------------------
Keeping data at the hospital is not enough. A model update is a function of
the data, and for simple models it can give the data straight back:
fl_leakage_demo.py reconstructs a patient record exactly from one plaintext
update. So the server must never see an individual update.

The idea in one line
--------------------
Every pair of hospitals (u, v) agrees on a random mask. u ADDS it, v SUBTRACTS
it. Each upload looks like random noise, but the masks cancel in the sum.

    y_u = x_u + PRG(b_u) + sum_{v > u} PRG(s_uv) - sum_{v < u} PRG(s_uv)   (mod 2^64)

What makes it practical is surviving DROPOUTS -- a hospital on a bad link that
vanishes mid-round leaves its pairwise masks uncancelled. So every hospital
Shamir-shares its mask secret with the others in advance, and survivors can
reveal the shares of a dropped hospital so the server can strip its masks.

Why TWO masks (the self-mask b_u)
---------------------------------
Without b_u, a server could claim a hospital had dropped, collect shares of
its pairwise secret, and later receive its (actually just late) upload --
and unmask it. With b_u, the server must also learn b_u to read y_u, and an
honest hospital NEVER reveals both kinds of share for the same peer. That
rule is enforced in Client.unmask().

Protocol phases per round
-------------------------
  0. advertise   each hospital publishes two X25519 public keys (c_pk for
                 encrypting shares, s_pk for masks), SIGNED with its long-term
                 Ed25519 identity key so the server cannot substitute keys.
  1. share       each hospital Shamir-splits its s_sk and b_u, encrypts one
                 share for each peer with AES-GCM, and hands them to the
                 server to route. The server sees only ciphertext.
  2. submit      each hospital uploads its masked update y_u.
  3. unmask      survivors reveal b-shares for survivors and s-shares for
                 dropped hospitals. The server reconstructs and subtracts.

Scope and honest limits
-----------------------
  * Implements the semi-honest-server protocol plus signed key advertisement.
    Bonawitz's actively-secure version adds a CONSISTENCY CHECK round, so a
    malicious server cannot show different hospitals different dropout lists.
    That round is not implemented; this defends against a server that
    follows the protocol but tries to learn from what it sees, and against
    key substitution -- not against a server that lies about who dropped.
  * Identity public keys are assumed distributed out of band (a consortium
    registry). Establishing them is a PKI problem this does not solve.
  * The server learns the aggregate. That is the design: the aggregate is
    the model.
"""
import json
import secrets

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

# 2^521 - 1 is a Mersenne prime comfortably larger than any 256-bit secret.
PRIME = (1 << 521) - 1

# Fixed-point encoding. Masks only cancel EXACTLY in integer arithmetic; with
# floats, x + m - m != x in general. So updates are scaled to integers and all
# masking happens mod 2^64, where uint64 wraparound does the modulo for free.
FRAC_BITS = 32


class ProtocolError(Exception):
    pass


# ============================================================ fixed point
def encode(vec):
    scaled = np.round(np.asarray(vec, dtype=np.float64) * (1 << FRAC_BITS))
    if np.any(np.abs(scaled) >= 2 ** 62):
        raise ProtocolError("value too large for fixed-point encoding")
    return scaled.astype(np.int64).astype(np.uint64)


def decode(vec):
    return np.asarray(vec, dtype=np.uint64).astype(np.int64).astype(np.float64) / (1 << FRAC_BITS)


# ============================================================ Shamir
def shamir_split(secret, n, t, xs):
    """Split integer `secret` into len(xs) shares; any t reconstruct it."""
    if not 0 <= secret < PRIME:
        raise ValueError("secret out of range")
    if not 1 <= t <= n or len(xs) != n or len(set(xs)) != n or 0 in xs:
        raise ValueError("invalid share parameters")
    coeffs = [secret] + [secrets.randbelow(PRIME) for _ in range(t - 1)]
    shares = {}
    for x in xs:
        acc = 0
        for c in reversed(coeffs):          # Horner's rule
            acc = (acc * x + c) % PRIME
        shares[x] = acc
    return shares


def shamir_reconstruct(shares):
    """Lagrange interpolation at zero, from a dict {x: y}."""
    items = list(shares.items())
    secret = 0
    for i, (xi, yi) in enumerate(items):
        num, den = 1, 1
        for j, (xj, _) in enumerate(items):
            if i != j:
                num = (num * -xj) % PRIME
                den = (den * (xi - xj)) % PRIME
        secret = (secret + yi * num * pow(den, -1, PRIME)) % PRIME
    return secret


# ============================================================ primitives
def _raw_pub(key):
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _hkdf(material, info):
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(material)


def prg(seed, dim):
    """Deterministic uint64 mask vector from a 32-byte seed (AES-256-CTR).
    Each seed is derived per round and per pair, so a fixed nonce never
    encrypts under the same key twice."""
    enc = Cipher(algorithms.AES(seed), modes.CTR(b"\x00" * 16)).encryptor()
    return np.frombuffer(enc.update(b"\x00" * (8 * dim)), dtype=np.uint64).copy()


def pair_seed(s_sk_raw, peer_s_pk_raw, round_id, a, b):
    """Symmetric: both ends of the pair derive the same seed."""
    shared = X25519PrivateKey.from_private_bytes(s_sk_raw).exchange(
        X25519PublicKey.from_public_bytes(peer_s_pk_raw))
    lo, hi = sorted((a, b))
    return _hkdf(shared, f"secagg-pair|{round_id}|{lo}|{hi}".encode())


def _advert_message(round_id, cid, c_pk, s_pk):
    return b"secagg-advert|" + f"{round_id}|{cid}|".encode() + c_pk + s_pk


def _int_to_hex(i):
    return format(i, "x")


# ============================================================ client
class Client:
    """One hospital's side of one round."""

    def __init__(self, cid, identity_sk, registry, round_id, threshold):
        self.cid = cid
        self.identity_sk = identity_sk          # long-term Ed25519 key
        self.registry = registry                # cid -> Ed25519 public key (out of band)
        self.round = round_id
        self.t = threshold
        self._c_sk = X25519PrivateKey.generate()
        self._s_sk = X25519PrivateKey.generate()
        self._b = secrets.token_bytes(32)
        self.peers = {}                         # cid -> {"c_pk":..., "s_pk":...}
        self.received = {}                      # sender cid -> {"s": int, "b": int}
        self.revealed_s, self.revealed_b = set(), set()

    # -- phase 0
    def advertise(self):
        c_pk, s_pk = _raw_pub(self._c_sk.public_key()), _raw_pub(self._s_sk.public_key())
        sig = self.identity_sk.sign(_advert_message(self.round, self.cid, c_pk, s_pk))
        return {"cid": self.cid, "c_pk": c_pk.hex(), "s_pk": s_pk.hex(), "sig": sig.hex()}

    # -- phase 1
    def share(self, adverts):
        """Verify every peer's advert, then produce one encrypted share per peer."""
        for adv in adverts:
            cid = adv["cid"]
            if cid not in self.registry:
                raise ProtocolError(f"unknown participant {cid}")
            c_pk, s_pk = bytes.fromhex(adv["c_pk"]), bytes.fromhex(adv["s_pk"])
            try:
                self.registry[cid].verify(bytes.fromhex(adv["sig"]),
                                          _advert_message(self.round, cid, c_pk, s_pk))
            except (InvalidSignature, ValueError):
                # The server relays keys; a bad signature means it (or someone
                # on the path) tried to substitute its own key for a peer's.
                raise ProtocolError(f"advert signature for {cid} does not verify") from None
            self.peers[cid] = {"c_pk": c_pk, "s_pk": s_pk}
        if self.cid not in self.peers:
            raise ProtocolError("own advert missing from the participant list")
        if len(self.peers) < self.t:
            raise ProtocolError("fewer participants than the threshold")

        xs = sorted(self.peers)
        s_shares = shamir_split(int.from_bytes(self._s_sk.private_bytes_raw(), "big"),
                                len(xs), self.t, xs)
        b_shares = shamir_split(int.from_bytes(self._b, "big"), len(xs), self.t, xs)

        # A hospital's own shares never leave it; only peers' go to the server.
        self.received[self.cid] = {"s": s_shares[self.cid], "b": b_shares[self.cid]}
        out = []
        for v in xs:
            if v == self.cid:
                continue
            plaintext = json.dumps({"s": _int_to_hex(s_shares[v]),
                                    "b": _int_to_hex(b_shares[v])}).encode()
            key = self._channel_key(v)
            nonce = secrets.token_bytes(12)
            aad = f"{self.round}|{self.cid}->{v}".encode()
            ct = AESGCM(key).encrypt(nonce, plaintext, aad)
            out.append({"from": self.cid, "to": v, "nonce": nonce.hex(), "ct": ct.hex()})
        return out

    def _channel_key(self, v):
        shared = self._c_sk.exchange(X25519PublicKey.from_public_bytes(self.peers[v]["c_pk"]))
        lo, hi = sorted((self.cid, v))
        return _hkdf(shared, f"secagg-channel|{self.round}|{lo}|{hi}".encode())

    def receive_shares(self, messages):
        for m in messages:
            if m["to"] != self.cid or m["from"] not in self.peers or m["from"] == self.cid:
                raise ProtocolError("misrouted share")
            aad = f"{self.round}|{m['from']}->{self.cid}".encode()
            try:
                pt = AESGCM(self._channel_key(m["from"])).decrypt(
                    bytes.fromhex(m["nonce"]), bytes.fromhex(m["ct"]), aad)
            except Exception:
                raise ProtocolError(f"share from {m['from']} failed authentication") from None
            d = json.loads(pt)
            self.received[m["from"]] = {"s": int(d["s"], 16), "b": int(d["b"], 16)}

    # -- phase 2
    def masked_input(self, vec, participants):
        """
        participants: the hospitals that completed the share phase (Bonawitz's
        U1). A peer that advertised keys but vanished before sharing never
        distributed recoverable secrets, so it must not be masked against.
        """
        participants = set(participants)
        if self.cid not in participants:
            raise ProtocolError("not listed as a participant")
        x = encode(vec)
        dim = len(x)
        s_raw = self._s_sk.private_bytes_raw()
        y = x + prg(self._b, dim)
        for v, keys in self.peers.items():
            if v == self.cid or v not in participants:
                continue
            m = prg(pair_seed(s_raw, keys["s_pk"], self.round, self.cid, v), dim)
            y = y + m if self.cid < v else y - m          # uint64: wraps mod 2^64
        return y

    # -- phase 3
    def unmask(self, survivors, dropped):
        survivors, dropped = set(survivors), set(dropped)
        if survivors & dropped:
            raise ProtocolError("a participant cannot be both a survivor and dropped")
        if not (survivors | dropped) <= set(self.peers):
            raise ProtocolError("unknown participant in unmask request")
        if len(survivors) < self.t:
            raise ProtocolError("too few survivors to unmask safely")

        # The security-critical rule: never reveal BOTH shares for one peer,
        # across the whole round, whatever the server asks for.
        if (survivors & self.revealed_s) or (dropped & self.revealed_b):
            raise ProtocolError("refusing: would reveal both shares for one participant")
        self.revealed_b |= survivors
        self.revealed_s |= dropped

        out = {"cid": self.cid, "b": {}, "s": {}}
        for u in survivors:
            if u in self.received:          # a share that never arrived is skipped
                out["b"][u] = _int_to_hex(self.received[u]["b"])
        for u in dropped:
            if u in self.received:
                out["s"][u] = _int_to_hex(self.received[u]["s"])
        return out


# ============================================================ server
def aggregate(masked, adverts, unmask_responses, round_id, threshold, dim):
    """
    masked            {cid: uint64 vector} from survivors
    adverts           {cid: advert dict} for everyone who completed the share
                      phase (U1) -- the same set passed to masked_input()
    unmask_responses  list of Client.unmask() outputs
    Returns the decoded float sum of the survivors' true inputs.
    """
    survivors = set(masked)
    dropped = set(adverts) - survivors
    if len(unmask_responses) < threshold:
        raise ProtocolError("not enough unmask responses")

    total = np.zeros(dim, dtype=np.uint64)
    for y in masked.values():
        total = total + y

    # Strip each survivor's self-mask.
    for u in survivors:
        shares = {r["cid"]: int(r["b"][u], 16) for r in unmask_responses if u in r["b"]}
        if len(shares) < threshold:
            raise ProtocolError(f"not enough b-shares for {u}")
        b_u = shamir_reconstruct(dict(list(shares.items())[:threshold])).to_bytes(32, "big")
        total = total - prg(b_u, dim)

    # Strip the uncancelled pairwise masks a dropped hospital left behind.
    for u in dropped:
        shares = {r["cid"]: int(r["s"][u], 16) for r in unmask_responses if u in r["s"]}
        if len(shares) < threshold:
            raise ProtocolError(f"not enough s-shares for dropped {u}")
        s_raw = shamir_reconstruct(dict(list(shares.items())[:threshold])).to_bytes(32, "big")
        for v in survivors:
            m = prg(pair_seed(s_raw, bytes.fromhex(adverts[v]["s_pk"]), round_id, u, v), dim)
            # v applied -m if u < v, +m if u > v; undo it.
            total = total + m if u < v else total - m

    return decode(total)


def new_identity():
    return Ed25519PrivateKey.generate()


def identity_public(sk):
    return sk.public_key()
