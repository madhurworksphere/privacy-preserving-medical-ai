"""
What differential privacy costs, and what it buys.

fl_leakage_demo.py measured the gap secure aggregation does not close: the
coordinator legitimately receives the SUM of the updates, and the sum still
carries information about the contributors. This measures both sides of the
fix:

  BUYS   the re-identification attack on the aggregate, re-run with DP noise.
  COSTS  test accuracy at several privacy budgets, trained over the real
         networked pipeline (secure aggregation, TLS, emulated links).

Two baselines matter, because DP changes two things at once:

  weighted   the original protocol: updates weighted by patient count
  delta, no DP   clipped updates, uniform weight, no noise -- isolates what
                 CLIPPING alone costs, before any noise is added

Writes fl_dp_results.png and fl_dp_results.json. Takes ~2 minutes.
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dp
import fl_benchmark as fb
import fl_common
import fl_leakage_demo as leak
import nn_model
import secagg

ROUNDS = 20
CLIP = 1.0
TARGET_EPSILONS = [30.0, 10.0, 3.0, 1.0]
DELTA = 1e-5


def reidentification_ranks(z, trials, rng):
    """
    Re-run the aggregate inversion attack from fl_leakage_demo.py, with DP
    noise added to the aggregate. Returns each contributor's rank among all
    patients: rank 1 means the attacker's best guess IS that patient.
    """
    X_raw = np.load("X_test_raw.npy")
    mean, scale = np.load("scaler_mean.npy"), np.load("scaler_scale.npy")
    X = (X_raw - mean) / scale
    y = np.load("y_test.npy")
    victims = [17, 40, 61, 88, 102]
    m = len(victims)

    ranks = []
    for _ in range(trials):
        model = nn_model.init_params(np.random.default_rng(3))
        total = np.zeros(nn_model.n_params())
        for idx in victims:
            after = leak.sgd_update(model, X[idx], y[idx])
            delta = nn_model.flatten(after) - nn_model.flatten(model)
            delta, _ = dp.clip_update(delta, CLIP)
            total += delta + dp.noise_share(len(delta), z, CLIP, m, rng)
        averaged = nn_model.unflatten(nn_model.flatten(model) + total / m)
        guess = leak.invert(model, averaged) * scale + mean
        ranks += [leak.reidentify(guess, X_raw, scale, v)[0] for v in victims]
    return np.array(ranks)


def simulate(z, rounds, rng, hospitals=None, seed=fl_common.SPLIT_SEED, alpha=None):
    """One in-process DP-FedAvg run. Returns final test accuracy."""
    Xtr, ytr, Xte, yte = fl_common.load_split()
    kw = {"seed": seed}
    if alpha is not None:
        kw["alpha"] = alpha
    parts = fl_common.partition(ytr, hospitals or 5, **kw)
    m = sum(1 for i in parts if len(i))
    g = nn_model.flatten(fl_common.initial_model())
    for _ in range(rounds):
        total = np.zeros(len(g))
        for idx in parts:
            if len(idx) == 0:
                continue
            prm = nn_model.unflatten(g)
            nn_model.train(prm, Xtr[idx], ytr[idx], 50)
            d, _ = dp.clip_update(nn_model.flatten(prm) - g, CLIP)
            total += d + dp.noise_share(len(d), z, CLIP, m, rng)
        g = g + total / m
    return nn_model.accuracy(nn_model.unflatten(g), Xte, yte)


def tradeoff_curve(epsilons, repeats=3):
    """
    The privacy/accuracy trade-off, repeated. A single run per epsilon is
    dominated by the noise draw -- the first version of this chart showed
    eps=30 scoring WORSE than eps=10, which is variance, not a trend.
    """
    rng = np.random.default_rng(7)
    out = []
    for eps in epsilons:
        z = dp.noise_multiplier_for(eps, ROUNDS, DELTA)
        runs = [simulate(z, ROUNDS, rng) for _ in range(repeats)]
        out.append({"epsilon": eps, "z": z, "mean": float(np.mean(runs)),
                    "low": float(np.min(runs)), "high": float(np.max(runs)), "runs": runs})
        print(f"  eps={eps:>5g}: {np.mean(runs) * 100:5.1f}% "
              f"(range {np.min(runs) * 100:.1f}-{np.max(runs) * 100:.1f}, {repeats} runs)")
    baseline = [simulate(0.0, ROUNDS, rng) for _ in range(2)]
    print(f"  no noise: {np.mean(baseline) * 100:5.1f}%")
    return out, float(np.mean(baseline))


def crowd_size_experiment(target_eps, rounds=ROUNDS, sizes=(5, 20, 50, 100)):
    """
    Why DP hurts so much here: the noise is calibrated to ONE hospital's
    influence (sensitivity C), so the total noise is the same whether five
    hospitals or five hundred contribute -- but it is divided by the number of
    participants. Signal-to-noise therefore improves linearly with the size of
    the federation, and five is a very small federation.

    Simulated in-process (no network): the variable here is the number of
    participants, not the transport.
    """
    Xtr, ytr, Xte, yte = fl_common.load_split()
    out = []
    for m in sizes:
        parts = fl_common.partition(ytr, m, alpha=1.0, seed=11)
        z = dp.noise_multiplier_for(target_eps, rounds, DELTA)
        rng = np.random.default_rng(0)
        g = nn_model.flatten(fl_common.initial_model())
        for _ in range(rounds):
            total = np.zeros(len(g))
            for idx in parts:
                if len(idx) == 0:
                    continue
                p = nn_model.unflatten(g)
                nn_model.train(p, Xtr[idx], ytr[idx], 50)
                d, _ = dp.clip_update(nn_model.flatten(p) - g, CLIP)
                total += d + dp.noise_share(len(d), z, CLIP, m, rng)
            g = g + total / max(sum(1 for i in parts if len(i)), 1)
        acc = nn_model.accuracy(nn_model.unflatten(g), Xte, yte)
        out.append({"hospitals": m, "accuracy": acc})
        print(f"  {m:>4} hospitals (eps={target_eps:g}): {acc * 100:5.2f}%")
    return out


def main():
    started = time.time()
    data = fl_common.load_split()
    Xtr, ytr, Xte, yte = data
    parts = fl_common.partition(ytr, fb.N_HOSPITALS)
    fl_common.create_consortium(fb.N_HOSPITALS)
    _, pubs = fl_common.load_registry()
    with open(f"{fl_common.KEYS_DIR}/consortium.he.secret", "rb") as f:
        he_secret = f.read()

    configs = [("weighted", None, None), ("delta, no DP", 0.0, None)]
    for eps in TARGET_EPSILONS:
        configs.append((f"DP, eps={eps:g}", dp.noise_multiplier_for(eps, ROUNDS, DELTA), eps))

    print(f"Privacy budgets, {ROUNDS} rounds, delta={DELTA:g}, clip C={CLIP:g}:")
    for label, z, eps in configs:
        if z:
            print(f"  {label:<14} noise multiplier z={z:.3f}  "
                  f"(check: epsilon={dp.epsilon(z, ROUNDS, DELTA):.2f})")

    print("\nTraining over the real pipeline (secure aggregation, TLS, mixed links):")
    results = []
    for label, z, eps in configs:
        dp_config = None if z is None else {"clip": CLIP, "z": z, "hospitals": fb.N_HOSPITALS}
        res = fb.train("secagg", fb.HETERO_LINKS, ROUNDS, parts, data, pubs, he_secret,
                       tag=f"dp_{label.replace(', ', '_').replace('=', '')}",
                       dp_config=dp_config)
        curve = fb.accuracy_curve(res, Xte, yte, ROUNDS)
        final = curve[-1]
        results.append({"label": label, "z": z, "epsilon": eps, "curve": curve,
                        "final_accuracy": final})
        print(f"  {label:<14} final accuracy {final * 100:5.2f}%"
              + (f"   (epsilon {eps:g})" if eps else ""))

    print("\nDoes the noise actually stop the attack on the aggregate?")
    rng = np.random.default_rng(0)
    attack = []
    for label, z, eps in configs:
        if z is None:
            continue
        ranks = reidentification_ranks(z, 40, rng)
        top15 = float(np.mean(ranks <= 15) * 100)
        attack.append({"label": label, "z": z, "epsilon": eps,
                       "median_rank": float(np.median(ranks)), "top15_pct": top15})
        print(f"  {label:<14} contributors' median rank {np.median(ranks):5.1f} of 114, "
              f"in the top 15: {top15:5.1f}% of the time")
    print(f"  {'(chance)':<14} median rank  57.0 of 114, in the top 15:  13.2% of the time")

    print("\nThe trade-off, repeated (in-process, 3 runs per budget):")
    curve, no_noise_acc = tradeoff_curve(TARGET_EPSILONS)

    print("\nWhy five hospitals is a hard case (in-process simulation, eps=10):")
    crowd = crowd_size_experiment(10.0)

    with open("fl_dp_results.json", "w") as f:
        json.dump({"rounds": ROUNDS, "clip": CLIP, "delta": DELTA,
                   "training": results, "attack": attack, "crowd": crowd,
                   "tradeoff": curve, "no_noise_accuracy": no_noise_acc},
                  f, indent=2, default=float)

    # ------------------------------------------------------------- chart
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    rounds_axis = np.arange(1, ROUNDS + 1)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(results)))
    for (r, c) in zip(results, colors):
        axes[0].plot(rounds_axis, np.array(r["curve"]) * 100, lw=2, color=c, label=r["label"])
    axes[0].set_xlabel("training round")
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].set_title("What privacy costs during training")
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[0].grid(alpha=0.25)

    eps_vals = [c["epsilon"] for c in curve]
    means = np.array([c["mean"] for c in curve]) * 100
    lows = np.array([c["low"] for c in curve]) * 100
    highs = np.array([c["high"] for c in curve]) * 100
    axes[1].errorbar(eps_vals, means, yerr=[means - lows, highs - means], fmt="o-",
                     color="#2563eb", lw=2, capsize=4)
    axes[1].axhline(no_noise_acc * 100, ls="--", color="#111827", lw=1,
                    label=f"no noise ({no_noise_acc * 100:.1f}%)")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("privacy budget epsilon (lower = more private)")
    axes[1].set_ylabel("final test accuracy (%)")
    axes[1].set_title("The privacy/accuracy trade-off\n(3 runs per budget; bars are the range)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    labels = [a["label"] for a in attack]
    top15 = [a["top15_pct"] for a in attack]
    bars = axes[2].bar(range(len(attack)), top15, color="#7c3aed")
    axes[2].axhline(13.2, ls="--", color="#111827", lw=1, label="chance (13.2%)")
    for i, v in enumerate(top15):
        axes[2].text(i, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)
    axes[2].set_xticks(range(len(attack)), labels, fontsize=7.5, rotation=20, ha="right")
    axes[2].set_ylabel("contributors ranked in the top 15 of 114 (%)")
    axes[2].set_title("Attacking the aggregate\n(at chance, the attack has learned nothing)")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].set_axisbelow(True)

    sizes = [c["hospitals"] for c in crowd]
    crowd_acc = [c["accuracy"] * 100 for c in crowd]
    axes[3].plot(sizes, crowd_acc, "o-", color="#16a34a", lw=2)
    for x, y in zip(sizes, crowd_acc):
        axes[3].annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 7),
                         ha="center", fontsize=8)
    axes[3].set_xscale("log")
    axes[3].set_xlabel("hospitals in the federation (log scale)")
    axes[3].set_ylabel("test accuracy at eps=10 (%)")
    axes[3].set_title("DP needs a crowd\n(same privacy budget, more participants)")
    axes[3].grid(alpha=0.25)

    fig.suptitle("Differential privacy on the aggregate: what it costs and what it buys",
                 fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("fl_dp_results.png", dpi=150)
    print(f"\nTotal wall time {(time.time() - started) / 60:.1f} min")
    print("Saved fl_dp_results.png, fl_dp_results.json")


if __name__ == "__main__":
    main()
