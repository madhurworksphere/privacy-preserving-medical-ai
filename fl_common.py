"""
Pieces shared by the federated-learning server, hospitals, and benchmark:
how the training data is split across hospitals, the request-signing scheme,
and the consortium's key registry.
"""
import base64
import hashlib
import json
import os

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import ed25519_safe
import nn_model

MODEL_SEED = 0            # every party derives the same initial model from this
SPLIT_SEED = 7
DIRICHLET_ALPHA = 0.5     # lower = hospitals' patient mixes differ more
REGISTRY_PATH = "fl_registry.json"
KEYS_DIR = "fl_keys"


# ====================================================================== data
def load_split():
    """Same train/test split and scaling as train_model.py and train_nn.py."""
    data = load_breast_cancer()
    X_tr, X_te, y_tr, y_te = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target)
    scaler = StandardScaler()
    return scaler.fit_transform(X_tr), y_tr, scaler.transform(X_te), y_te


def partition(y, n_hospitals, alpha=DIRICHLET_ALPHA, seed=SPLIT_SEED):
    """
    Non-IID split: each class is divided across hospitals in Dirichlet(alpha)
    proportions, so hospitals end up with very different sizes and very
    different benign/malignant mixes -- as real hospitals do. An even, shuffled
    split would flatter federated learning; this does not.
    """
    rng = np.random.default_rng(seed)
    idx = [[] for _ in range(n_hospitals)]
    for c in np.unique(y):
        ids = rng.permutation(np.where(y == c)[0])
        cuts = (np.cumsum(rng.dirichlet([alpha] * n_hospitals)) * len(ids)).astype(int)[:-1]
        for k, part in enumerate(np.split(ids, cuts)):
            idx[k] += part.tolist()
    return [np.array(sorted(i), dtype=int) for i in idx]


def initial_model():
    return nn_model.init_params(np.random.default_rng(MODEL_SEED))


# ====================================================================== signing
def request_digest(method, path, body):
    """What a hospital signs: the method, the exact path (which carries the
    round and phase, so a signature cannot be replayed into another round or
    phase), and a hash of the body."""
    return hashlib.sha256(
        method.upper().encode() + b"\n" + path.encode() + b"\n" + hashlib.sha256(body).digest()
    ).digest()


def sign_request(identity_sk, method, path, body):
    return identity_sk.sign(request_digest(method, path, body)).hex()


def verify_request(identity_pk, method, path, body, sig_hex):
    try:
        identity_pk.verify(bytes.fromhex(sig_hex), request_digest(method, path, body))
        return True
    except (InvalidSignature, ValueError):
        return False


# ====================================================================== registry
def create_consortium(n_hospitals, with_he=True):
    """
    One-time setup, done out of band in a real consortium. Writes:
      fl_keys/hospital_<k>.identity   Ed25519 private key (stays at hospital k)
      fl_keys/consortium.he.secret    CKKS secret context (hospitals only)
      fl_registry.json                public keys + public HE context (everyone,
                                      including the server)
    """
    os.makedirs(KEYS_DIR, exist_ok=True)
    hospitals = {}
    for k in range(1, n_hospitals + 1):
        sk = Ed25519PrivateKey.generate()
        with open(os.path.join(KEYS_DIR, f"hospital_{k}.identity"), "wb") as f:
            f.write(sk.private_bytes_raw())
        hospitals[str(k)] = sk.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()

    registry = {"hospitals": hospitals}
    if with_he:
        import he_keyshare
        import he_params
        ctx = he_params.make_context(he_params.SHALLOW)
        secret = ctx.serialize(save_secret_key=True)
        with open(os.path.join(KEYS_DIR, "consortium.he.secret"), "wb") as f:
            f.write(secret)
        registry["he_public_context"] = base64.b64encode(
            ctx.serialize(save_secret_key=False)).decode()

        # Split custody as well: the key encrypted under a data key that no one
        # holds, plus one Shamir share each. he_keyshare_demo.py uses these.
        # consortium.he.secret above is the single-custodian fallback the
        # networked he mode still uses -- see he_keyshare.py for why the two
        # are not the same guarantee.
        quorum = max(2, n_hospitals // 2 + 1)
        blob, shares = he_keyshare.split(secret, n_hospitals, quorum)
        with open(os.path.join(KEYS_DIR, "consortium.he.blob"), "wb") as f:
            f.write(blob)
        for k, share in shares.items():
            with open(os.path.join(KEYS_DIR, f"hospital_{k}.he_share"), "w") as f:
                f.write(share)
        registry["he_quorum"] = quorum
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f)
    return registry


def load_registry(path=REGISTRY_PATH):
    with open(path) as f:
        reg = json.load(f)
    # load_public_key_hex, not from_public_bytes: a registry entry that is a
    # small-order point would make that hospital's signatures forgeable.
    pubs = {int(k): ed25519_safe.load_public_key_hex(v)
            for k, v in reg["hospitals"].items()}
    return reg, pubs


def load_identity(k):
    with open(os.path.join(KEYS_DIR, f"hospital_{k}.identity"), "rb") as f:
        return Ed25519PrivateKey.from_private_bytes(f.read())
