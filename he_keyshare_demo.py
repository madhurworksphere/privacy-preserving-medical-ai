"""
Nobody holds the consortium key: a quorum has to rebuild it.

Run after fl_benchmark.py (or anything that calls create_consortium), or on its
own -- it will create a consortium if none exists.

    python he_keyshare_demo.py
"""
import os

import numpy as np
import tenseal as ts

import fl_common
import he_keyshare
import he_params

THRESHOLD = 3
N = 5


def main():
    if not os.path.exists(os.path.join(fl_common.KEYS_DIR, "consortium.he.secret")):
        fl_common.create_consortium(N)
    with open(os.path.join(fl_common.KEYS_DIR, "consortium.he.secret"), "rb") as f:
        secret_context = f.read()

    print("=" * 78)
    print(f"Splitting the consortium CKKS key across {N} hospitals, quorum of {THRESHOLD}")
    print("=" * 78)
    blob, shares = he_keyshare.split(secret_context, N, THRESHOLD)
    print(f"  encrypted key blob: {len(blob)/1e6:.2f} MB, safe to publish")
    print(f"  each hospital's share: {len(shares[1])//2} bytes")
    print("  the coordinator holds the blob and no share at all")

    # Something worth decrypting: an aggregate of five encrypted updates.
    ctx = ts.context_from(secret_context)
    public = ts.context_from(he_params.make_context(he_params.SHALLOW)
                             .serialize(save_secret_key=False))
    updates = [np.round(np.random.default_rng(k).normal(0, 1, 8), 3) for k in range(N)]
    encrypted = [ts.ckks_vector(ctx, u.tolist()) for u in updates]
    aggregate = encrypted[0]
    for e in encrypted[1:]:
        aggregate += e
    aggregate_bytes = aggregate.serialize()
    expected = sum(updates)

    print("\n" + "-" * 78)
    print("TEST 1: two hospitals try to decrypt the aggregate")
    with he_keyshare.DecryptionCeremony(blob, THRESHOLD) as c:
        c.offer(1, shares[1])
        c.offer(2, shares[2])
        try:
            c.decrypt(aggregate_bytes)
            print("  -> DECRYPTED, which would defeat the whole point")
        except he_keyshare.QuorumError as e:
            print(f"  -> refused: {e}")

    print("\nTEST 2: a third hospital joins")
    with he_keyshare.DecryptionCeremony(blob, THRESHOLD) as c:
        for h in (1, 2, 4):
            joined = c.offer(h, shares[h])
            print(f"  hospital {h} joins ({joined} of {THRESHOLD})")
        got = np.array(c.decrypt(aggregate_bytes, n=len(expected)))
        print(f"  -> decrypted, max error vs the true sum: {np.max(np.abs(got - expected)):.2e}")
    print("  ceremony closed; the rebuilt key is dropped")

    print("\nTEST 3: a different quorum, and one with a forged share")
    with he_keyshare.DecryptionCeremony(blob, THRESHOLD) as c:
        for h in (3, 4, 5):
            c.offer(h, shares[h])
        got = np.array(c.decrypt(aggregate_bytes, n=len(expected)))
        print(f"  any {THRESHOLD} work: max error {np.max(np.abs(got - expected)):.2e}")
    with he_keyshare.DecryptionCeremony(blob, THRESHOLD) as c:
        c.offer(1, shares[1])
        c.offer(2, shares[2])
        c.offer(3, format(int(shares[3], 16) ^ 1, "x"))     # one bit flipped
        try:
            c.decrypt(aggregate_bytes)
            print("  -> a forged share was accepted, which would be a problem")
        except he_keyshare.QuorumError as e:
            print(f"  forged share -> {e}")

    print("\n" + "-" * 78)
    print("What this changes, and what it does not")
    print("-" * 78)
    print("Before: every hospital stored the key. One stolen laptop decrypts every")
    print("        ciphertext the consortium ever sent, including other hospitals'")
    print("        individual updates captured from the wire.")
    print(f"After:  no one stores it. {THRESHOLD} of {N} hospitals must agree, and the")
    print("        coordinator is not one of them.")
    print()
    print("Still true: during a ceremony the whole key exists in one process's memory.")
    print("True threshold decryption never rebuilds it -- each party decrypts partially")
    print("with its own share. TenSEAL exposes no partial decryption, so that needs")
    print("OpenFHE or Lattigo. This is split custody, not threshold FHE.")
    print("=" * 78)


if __name__ == "__main__":
    main()
