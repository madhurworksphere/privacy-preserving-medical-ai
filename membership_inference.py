"""
Does the FINISHED model remember its patients?

Everything else here protects data in transit and in the aggregate. This asks
about the artefact that leaves the consortium: the trained model itself.

The attack is membership inference (Shokri et al., 2017). An attacker who can
query the model asks a simple question about a record: was this patient in the
training set? Models are usually more confident on data they were trained on,
so a confidence threshold separates members from non-members better than
chance. If it does, the model is leaking who was in the study -- which for a
cancer dataset can itself be the sensitive fact.

Measured as AUC: 0.5 is chance (no leak), 1.0 is perfect identification.
Reported as "advantage" (2 x AUC - 1) too, where 0 means no leak.

Compared across four models:

    centralised          all data pooled, the privacy-violating baseline
    federated            data never pooled, no DP
    federated + DP       noise on the aggregate
    federated + DP tight a stricter privacy budget

    python membership_inference.py
"""
import numpy as np

import dp
import fl_common
import nn_model

ROUNDS = 20
LOCAL_STEPS = 50
CLIP = 1.0
DELTA = 1e-5


def confidence(params, X, y):
    """
    How confident the model is in the TRUE label of each record. Members of the
    training set usually score higher; that gap is what the attack exploits.
    """
    logits = nn_model.forward(params, X).ravel()
    p_benign = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    return np.where(y == 1, p_benign, 1.0 - p_benign)


def auc(members, non_members):
    """
    Probability that a random member scores above a random non-member
    (Mann-Whitney U, which is exactly the ROC AUC).
    """
    scores = np.concatenate([members, non_members])
    labels = np.concatenate([np.ones(len(members)), np.zeros(len(non_members))])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties, so identical scores cannot inflate the result
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inverse, ranks)
    ranks = (sums / counts)[inverse]
    n1, n0 = len(members), len(non_members)
    return (ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def train_federated(parts, Xtr, ytr, z=0.0, rounds=ROUNDS, rng=None):
    rng = rng or np.random.default_rng(0)
    m = sum(1 for p in parts if len(p))
    g = nn_model.flatten(fl_common.initial_model())
    for _ in range(rounds):
        total = np.zeros(len(g))
        for idx in parts:
            if len(idx) == 0:
                continue
            p = nn_model.unflatten(g)
            nn_model.train(p, Xtr[idx], ytr[idx], LOCAL_STEPS)
            d, _ = dp.clip_update(nn_model.flatten(p) - g, CLIP)
            total += d + dp.noise_share(len(d), z, CLIP, m, rng)
        g = g + total / m
    return nn_model.unflatten(g)


def main():
    Xtr, ytr, Xte, yte = fl_common.load_split()
    parts = fl_common.partition(ytr, 5)
    rng = np.random.default_rng(0)

    models = {}
    models["centralised"] = nn_model.train(fl_common.initial_model(), Xtr, ytr, 1000)
    models["federated"] = train_federated(parts, Xtr, ytr, z=0.0, rng=rng)
    for eps in (10.0, 1.0):
        z = dp.noise_multiplier_for(eps, ROUNDS, DELTA)
        models[f"federated + DP (eps={eps:g})"] = train_federated(parts, Xtr, ytr, z=z, rng=rng)

    print("=" * 78)
    print("Membership inference: can an attacker tell who was in the training set?")
    print("=" * 78)
    print(f"Training records (members): {len(Xtr)}   held-out (non-members): {len(Xte)}")
    print()
    print(f"{'model':<26}{'test acc':>10}{'attack AUC':>13}{'advantage':>12}{'verdict':>14}")
    print("-" * 78)

    for name, params in models.items():
        members = confidence(params, Xtr, ytr)
        non_members = confidence(params, Xte, yte)
        a = auc(members, non_members)
        advantage = 2 * a - 1
        acc = nn_model.accuracy(params, Xte, yte)
        verdict = "leaks" if a > 0.6 else ("slight" if a > 0.55 else "no signal")
        print(f"{name:<26}{acc * 100:>9.1f}%{a:>13.3f}{advantage:>+12.3f}{verdict:>14}")

    print("-" * 78)
    print("0.500 AUC is chance -- the attacker learns nothing about membership.")
    print()
    print("Reading this honestly:")
    print("  * This dataset is small and the model is tiny (129 parameters), so there")
    print("    is little capacity to memorise individuals in the first place. A large")
    print("    model on a large dataset is where membership inference usually bites.")
    print("  * A confidence threshold is the simplest attack. Stronger ones exist")
    print("    (shadow models, likelihood-ratio tests such as LiRA), and they find")
    print("    signal where this one does not. A low number here means 'this attack")
    print("    failed', not 'the model is private'.")
    print("  * Differential privacy is the defence with an actual guarantee, and it")
    print("    is the only line above whose privacy does not depend on the attack")
    print("    being weak.")
    print("=" * 78)


if __name__ == "__main__":
    main()
