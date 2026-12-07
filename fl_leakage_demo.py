"""
Why federated learning still needs cryptography: model updates leak data.

"The data never leaves the hospital" sounds like privacy. It is not, on its
own. A hospital sends the server a model UPDATE, and an update is computed
from patient records. This script plays a curious server and recovers a
patient's exact record from one plaintext update -- then shows that the same
attack, run against secure aggregation, recovers nothing usable.

The attack, for this network
----------------------------
For one record x, the first layer's gradients are

    dL/dW1[j, k] = x_j * delta_k  +  wd * W1[j, k]
    dL/db1[k]    =       delta_k

The server knows W1 (it sent the model) and the weight decay wd, so

    x_j = (dL/dW1[j, k] - wd * W1[j, k]) / dL/db1[k]       for any k

and with plain SGD the gradient is just (W_before - W_after) / lr.

Scope, stated plainly
---------------------
This is the cleanest case: one record, one SGD step. Real FedAvg averages many
records over many Adam steps, which blurs this closed form -- but published
attacks recover training data from realistic updates anyway (Zhu et al.,
"Deep Leakage from Gradients", NeurIPS 2019; Geiping et al., "Inverting
Gradients", NeurIPS 2020). The point here is not that every update is this
transparent. It is that "we only share updates" is not a privacy guarantee.
"""
import numpy as np

import nn_model
import secagg

WD = 0.1
LR = 0.05
FEATURES = [
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
]


def sgd_update(params, x, y):
    grads = nn_model.gradients(params, x.reshape(1, -1), np.array([y]), WD)
    return [p - LR * g for p, g in zip(params, grads)]


def invert(before, after):
    """Recover the record from (model sent, model returned)."""
    g_W1 = (before[0] - after[0]) / LR
    g_b1 = (before[1] - after[1]) / LR
    k = int(np.argmax(np.abs(g_b1)))           # best-conditioned hidden unit
    return (g_W1[:, k] - WD * before[0][:, k]) / g_b1[k]


def reidentify(recovered_raw, X_raw, scale, victim):
    """
    Rank of the true patient among all patients, by standardised distance to
    what the attacker recovered. Rank 1 means the attacker's best guess IS the
    victim. Random guessing lands around the middle.

    Relative error on the features is the wrong metric: random values, once
    rescaled, land near the population average and look like a plausible
    patient. The question that matters is whether they single out THIS one.
    """
    d = np.linalg.norm((X_raw - recovered_raw) / scale, axis=1)
    return int(np.sum(d < d[victim])) + 1, float(d[victim])


def main():
    X_raw = np.load("X_test_raw.npy")
    y = np.load("y_test.npy")
    mean, scale = np.load("scaler_mean.npy"), np.load("scaler_scale.npy")
    X = (X_raw - mean) / scale

    rng = np.random.default_rng(3)
    global_model = nn_model.init_params(rng)

    victim = 17
    print("=" * 78)
    print("ATTACK 1: a curious server receives ONE hospital's plaintext update")
    print("=" * 78)
    returned = sgd_update(global_model, X[victim], y[victim])
    recovered_raw = invert(global_model, returned) * scale + mean

    print(f"{'feature':<18}{'real patient':>16}{'recovered by server':>22}")
    for j, name in enumerate(FEATURES):
        print(f"{name:<18}{X_raw[victim, j]:>16.4f}{recovered_raw[j]:>22.4f}")
    err = np.max(np.abs(recovered_raw - X_raw[victim]) / np.abs(X_raw[victim]).clip(1e-9))
    rank, dist = reidentify(recovered_raw, X_raw, scale, victim)
    print(f"... all 30 features recovered, max relative error {err:.1e}")
    print(f"Re-identification: the victim ranks #{rank} of {len(X_raw)} patients "
          f"(distance {dist:.1e}).")
    print("The server now holds this patient's full biopsy measurements. It never")
    print("saw the data -- only the update. That was enough.")

    print()
    print("=" * 78)
    print("ATTACK 2: the same server, but updates go through secure aggregation")
    print("=" * 78)
    n, t, rid = 5, 3, "demo"
    ids = [secagg.new_identity() for _ in range(n)]
    registry = {i + 1: ids[i].public_key() for i in range(n)}
    clients = {c: secagg.Client(c, ids[c - 1], registry, rid, t) for c in registry}
    adverts = [c.advertise() for c in clients.values()]
    msgs = [m for c in clients.values() for m in c.share(adverts)]
    for cid, c in clients.items():
        c.receive_shares([m for m in msgs if m["to"] == cid])

    patients = [victim, 40, 61, 88, 102]
    updates = {}
    for cid, idx in zip(clients, patients):
        after = sgd_update(global_model, X[idx], y[idx])
        updates[cid] = nn_model.flatten(after)
    ids_all = list(clients)
    masked = {cid: clients[cid].masked_input(updates[cid], ids_all) for cid in ids_all}

    # What the server holds for the victim's hospital: a masked vector.
    from_masked = invert(global_model, nn_model.unflatten(secagg.decode(masked[1]))) * scale + mean
    rank, _ = reidentify(from_masked, X_raw, scale, victim)
    print(f"Inverting the victim's MASKED upload: the victim ranks #{rank} of {len(X_raw)}.")

    # One run could be lucky either way, so repeat with fresh masks each time.
    ranks = []
    for trial in range(200):
        cl = {c: secagg.Client(c, ids[c - 1], registry, f"trial{trial}", t) for c in registry}
        adv_t = [c.advertise() for c in cl.values()]
        msg_t = [m for c in cl.values() for m in c.share(adv_t)]
        for cid, c in cl.items():
            c.receive_shares([m for m in msg_t if m["to"] == cid])
        y_victim = cl[1].masked_input(updates[1], ids_all)
        guess = invert(global_model, nn_model.unflatten(secagg.decode(y_victim))) * scale + mean
        ranks.append(reidentify(guess, X_raw, scale, victim)[0])
    ranks = np.array(ranks)
    print(f"Over 200 fresh maskings: victim's median rank #{int(np.median(ranks))}, "
          f"ranked #1 in {np.mean(ranks == 1) * 100:.1f}% of trials.")
    print(f"Pure chance would be median ~#{(len(X_raw) + 1) // 2}, "
          f"#1 in {100 / len(X_raw):.1f}% of trials.")

    responses = [c.unmask(ids_all, []) for c in clients.values()]
    adv = {a["cid"]: a for a in adverts}
    total = secagg.aggregate(masked, adv, responses, rid, t, len(updates[1]))

    # The server legitimately gets the SUM. Does inverting it expose anyone?
    blend = invert(global_model, nn_model.unflatten(total / n)) * scale + mean
    agg_ranks = [reidentify(blend, X_raw, scale, idx)[0] for idx in patients]
    print(f"Inverting the AGGREGATE (what the server is allowed to see): the five")
    print(f"contributors rank {agg_ranks} of {len(X_raw)}.")
    print()
    print("Honest caveat: if any contributor ranks near the top above, that is real")
    print("leakage from the SUM, which is expected -- five single-record updates")
    print("are a tiny crowd. Secure aggregation hides each hospital's contribution;")
    print("it does not make the aggregate itself private. Differential privacy is the")
    print("standard fix for that, and is not implemented here.")
    print("=" * 78)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
