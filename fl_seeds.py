"""
How much of the headline accuracy is luck?

Every federated number reported elsewhere comes from ONE data split (seed 7).
With 455 training records shared between five hospitals, a different split can
easily change the picture -- especially since the split is deliberately uneven,
so one draw might hand a hospital 7 patients and another 70.

This repeats the whole comparison across several splits and reports mean and
spread. It runs in-process, with no network and no cryptography: the
aggregation arithmetic is identical (secure aggregation reproduces the plain
sum to 7e-11, which is measured in fl_benchmark.py), so the transport cannot
change accuracy. Only the data split varies, which is the point.

    python fl_seeds.py            # 8 splits
    python fl_seeds.py --seeds 20 --rounds 20
"""
import argparse
import json

import numpy as np

import fl_common
import nn_model

ROUNDS = 20
LOCAL_STEPS = 50
CENTRAL_STEPS = 1000


def federated(Xtr, ytr, Xte, yte, parts, rounds=ROUNDS):
    """Plain FedAvg, weighted by patient count -- the arithmetic fl_server performs."""
    g = nn_model.flatten(fl_common.initial_model())
    for _ in range(rounds):
        updates, weights = [], []
        for idx in parts:
            if len(idx) == 0:
                continue
            p = nn_model.unflatten(g)
            nn_model.train(p, Xtr[idx], ytr[idx], LOCAL_STEPS)
            updates.append(nn_model.flatten(p))
            weights.append(len(idx))
        w = np.array(weights, dtype=float)
        g = sum(u * n for u, n in zip(updates, w)) / w.sum()
    return nn_model.accuracy(nn_model.unflatten(g), Xte, yte)


def alone(Xtr, ytr, Xte, yte, idx):
    if len(idx) == 0:
        return None
    p = fl_common.initial_model()
    nn_model.train(p, Xtr[idx], ytr[idx], CENTRAL_STEPS)
    return nn_model.accuracy(p, Xte, yte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--hospitals", type=int, default=5)
    a = ap.parse_args()

    Xtr, ytr, Xte, yte = fl_common.load_split()
    central = nn_model.accuracy(
        nn_model.train(fl_common.initial_model(), Xtr, ytr, CENTRAL_STEPS), Xte, yte)

    rows = []
    print(f"{a.seeds} data splits, {a.hospitals} hospitals, {a.rounds} rounds each")
    print(f"{'seed':>5}{'smallest':>10}{'worst alone':>13}{'best alone':>12}{'federated':>11}")
    for seed in range(a.seeds):
        parts = fl_common.partition(ytr, a.hospitals, seed=seed)
        solo = [s for s in (alone(Xtr, ytr, Xte, yte, i) for i in parts) if s is not None]
        fed = federated(Xtr, ytr, Xte, yte, parts, a.rounds)
        sizes = [len(i) for i in parts]
        rows.append({"seed": seed, "sizes": sizes, "alone": solo, "federated": fed})
        print(f"{seed:>5}{min(sizes):>10}{min(solo) * 100:>12.1f}%{max(solo) * 100:>11.1f}%"
              f"{fed * 100:>10.1f}%")

    fed = np.array([r["federated"] for r in rows]) * 100
    worst = np.array([min(r["alone"]) for r in rows]) * 100
    best = np.array([max(r["alone"]) for r in rows]) * 100
    gain = fed - worst

    print("-" * 51)
    print(f"{'mean':>5}{'':>10}{worst.mean():>12.1f}%{best.mean():>11.1f}%{fed.mean():>10.1f}%")
    print(f"{'std':>5}{'':>10}{worst.std():>12.1f} {best.std():>11.1f} {fed.std():>10.1f}")
    print()
    print(f"Federated accuracy:        {fed.mean():.2f}% +/- {fed.std():.2f} "
          f"(range {fed.min():.1f}-{fed.max():.1f})")
    print(f"Centralised (data pooled): {central * 100:.2f}%  -- one number; the split "
          f"does not apply")
    print(f"Worst hospital alone:      {worst.mean():.2f}% +/- {worst.std():.2f} "
          f"(range {worst.min():.1f}-{worst.max():.1f})")
    print(f"Gain for the worst hospital: {gain.mean():+.1f} points on average, "
          f"worst case {gain.min():+.1f}, best case {gain.max():+.1f}")
    print()
    if fed.std() > 2:
        print("NOTE: federated accuracy varies by more than 2 points across splits, so any"
              "\nsingle-split figure (including the 97.37% quoted elsewhere) should be read"
              "\nas one draw, not a precise capability.")
    else:
        print("Federated accuracy is stable across splits; the single-split figure quoted"
              "\nelsewhere is representative.")
    print(f"Federated beat the worst hospital in {int((gain > 0).sum())}/{len(gain)} splits.")

    with open("fl_seeds_results.json", "w") as f:
        json.dump({"central": central, "rows": rows,
                   "federated_mean": float(fed.mean()), "federated_std": float(fed.std())},
                  f, indent=2, default=float)
    print("Saved fl_seeds_results.json")


if __name__ == "__main__":
    main()
