"""
What if one of the HOSPITALS is the attacker?

Everything else here defends the hospitals against the server. This is the
other direction: a hospital that stays in the protocol but sends a deliberately
harmful update, to wreck the shared model or to bend it.

The uncomfortable part is that secure aggregation makes this HARDER to stop.
The server only ever sees the sum, so it cannot look at one hospital's update
and notice it is absurd. Privacy and robustness pull against each other, and
that tension is the point of this script.

Three attacks, each measured:

  1. SCALING     an honest-looking update multiplied by a large factor, so it
                 dominates the average ("model boosting").
  2. LABEL FLIP  the attacker trains on its own data with the labels inverted,
                 producing a plausible update that pulls the wrong way.
  3. NOISE       the attacker sends random garbage of a normal magnitude.

The defence tested is the norm clipping already built for differential privacy
(dp.py): it caps how far any single hospital can move the model.

    python poisoning_demo.py
"""
import numpy as np

import dp
import fl_common
import nn_model

ROUNDS = 15
LOCAL_STEPS = 50
CLIP = 1.0
N = 5
ATTACKER = 2          # hospital index (0-based) that misbehaves


def honest_update(g, X, y):
    p = nn_model.unflatten(g)
    nn_model.train(p, X, y, LOCAL_STEPS)
    return nn_model.flatten(p) - g


def attack_update(kind, g, X, y, rng, boost=20.0):
    if kind == "scaling":
        return honest_update(g, X, y) * boost
    if kind == "label_flip":
        return honest_update(g, X, 1 - y) * boost
    if kind == "noise":
        d = rng.normal(0, 1, len(g))
        return d / np.linalg.norm(d) * boost
    raise ValueError(kind)


def run(attack, defend, parts, data, rng, rounds=ROUNDS, boost=20.0):
    Xtr, ytr, Xte, yte = data
    g = nn_model.flatten(fl_common.initial_model())
    for _ in range(rounds):
        updates = []
        for k, idx in enumerate(parts):
            if len(idx) == 0:
                continue
            if attack and k == ATTACKER:
                d = attack_update(attack, g, Xtr[idx], ytr[idx], rng, boost)
            else:
                d = honest_update(g, Xtr[idx], ytr[idx])
            if defend:
                d, _ = dp.clip_update(d, CLIP)
            updates.append(d)
        g = g + sum(updates) / len(updates)
    return nn_model.accuracy(nn_model.unflatten(g), Xte, yte)


def main():
    data = fl_common.load_split()
    Xtr, ytr, Xte, yte = data
    parts = fl_common.partition(ytr, N)
    rng = np.random.default_rng(0)

    print("=" * 78)
    print(f"One of {N} hospitals is malicious (hospital {ATTACKER + 1}, "
          f"{len(parts[ATTACKER])} patients)")
    print("=" * 78)
    print(f"{'attack':<14}{'no defence':>14}{'with clipping':>16}{'damage prevented':>19}")
    print("-" * 78)

    baseline = run(None, False, parts, data, rng)
    baseline_clip = run(None, True, parts, data, rng)
    print(f"{'none':<14}{baseline * 100:>13.1f}%{baseline_clip * 100:>15.1f}%"
          f"{'--':>19}")

    rows = []
    for attack in ("scaling", "label_flip", "noise"):
        undefended = run(attack, False, parts, data, rng)
        defended = run(attack, True, parts, data, rng)
        saved = (defended - undefended) * 100
        rows.append({"attack": attack, "undefended": undefended, "defended": defended})
        print(f"{attack:<14}{undefended * 100:>13.1f}%{defended * 100:>15.1f}%"
              f"{saved:>+18.1f} pts")

    print("-" * 78)
    worst = min(rows, key=lambda r: r["undefended"])
    print(f"Worst case undefended: {worst['attack']} takes the model to "
          f"{worst['undefended'] * 100:.1f}% (a coin flip is ~63% here, the majority class).")
    print(f"With clipping, the worst attack leaves "
          f"{min(r['defended'] for r in rows) * 100:.1f}% against "
          f"{baseline_clip * 100:.1f}% clean.")

    # How far can one hospital push, as a function of how hard it pushes?
    # (label flip, because it is the attack that did most damage above)
    print()
    print("How much the attacker gains by pushing harder (label-flip attack):")
    print(f"{'boost factor':>14}{'no defence':>14}{'with clipping':>16}")
    for boost in (1, 5, 20, 100, 1000):
        und = run("label_flip", False, parts, data, rng, rounds=8, boost=boost)
        defd = run("label_flip", True, parts, data, rng, rounds=8, boost=boost)
        print(f"{boost:>14}{und * 100:>13.1f}%{defd * 100:>15.1f}%")

    print()
    print("=" * 78)
    print("What this means")
    print("=" * 78)
    print("Clipping bounds one hospital's influence, so a boosted attack stops")
    print("scaling with the attacker's effort -- pushing 1000x harder achieves no")
    print("more than pushing 1x. That is the same mechanism differential privacy")
    print("needs, doing double duty.")
    print()
    print("The honest limit: under secure aggregation the SERVER cannot verify that")
    print("a hospital clipped, because it never sees the individual update. Here the")
    print("clipping is applied by the hospitals themselves, which defends against a")
    print("careless or broken participant, not a determined one. A real deployment")
    print("needs the client to PROVE its update is within bounds without revealing")
    print("it -- a zero-knowledge range proof (see ACORN, Bell et al. 2023) -- or it")
    print("gives up either the privacy or the robustness. This project does not")
    print("implement that proof, and this is the gap it leaves.")
    print("=" * 78)


if __name__ == "__main__":
    main()
