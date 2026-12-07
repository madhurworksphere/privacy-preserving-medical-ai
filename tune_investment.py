"""
How the controller's rent-or-buy threshold was chosen, reproducibly.

The question: when should the controller pay a large one-time key upload for
a configuration that makes later requests cheaper? Optimizer.choose uploads
once the time already lost by not having that configuration reaches
INVEST_THRESHOLD x the upload's cost.

Procedure (model-based, using profile.json and the cost model; no network):
  1. 20 random workloads of 10 requests (sizes drawn from 1..114), x 5 links.
  2. For each, the hindsight baseline: the best SINGLE configuration for that
     exact workload and link (controller.decide_offline) -- knowledge no real
     client has.
  3. Run the controller's own decision code for each threshold and report its
     total predicted time relative to that baseline (< 1 means better).
  4. Pick the threshold with the best mean on the TUNING workloads (seed 0);
     within 0.01 of the best, prefer the largest (least eager to upload).
  5. Report it once on 20 HELD-OUT workloads (another seed).
The benchmark workload in controller_benchmark.py is used in neither step.

    python tune_investment.py
"""
import numpy as np

import controller as C
from netem_proxy import PROFILES

LINKS = ["wifi", "broadband", "mobile", "constrained", "satellite"]
THRESHOLDS = [None, 1.0, 0.5, 0.25, 0.1, 0.02]      # None = greedy, never invests on regret
SIZES = [1, 1, 1, 2, 3, 5, 10, 20, 50, 114]
WARM = {"keys": True, "session": True, "cached": True}


def link(name):
    rtt, up, down = PROFILES[name]
    return {"rtt": rtt / 1000, "up": up * 1e6 / 8, "down": down * 1e6 / 8}


def run(opt, workload, lk, threshold):
    est = C.FeedbackEstimator(lk, learn=False)
    state, regret, total = {}, ({} if threshold is not None else None), 0.0
    if threshold is not None:
        opt.INVEST_THRESHOLD = threshold
    for n in workload:
        best, _ = opt.choose(int(n), est, state, regret=regret)
        total += opt.predict(best["id"], int(n), est, state)["latency_s"]
        state[best["id"]] = dict(WARM)
    return total


def evaluate(profile, seed):
    rng = np.random.default_rng(seed)
    workloads = [list(rng.choice(SIZES, size=10)) for _ in range(20)]
    out = {}
    for th in THRESHOLDS:
        ratios = []
        for w in workloads:
            for name in LINKS:
                lk = link(name)
                ratios.append(run(C.Optimizer(profile), w, lk, th) / C.decide_offline(profile, w, lk)[1])
        out[th] = (float(np.mean(ratios)), float(np.max(ratios)))
    return out


def main():
    profile = C.load_profile()
    tuning = evaluate(profile, seed=0)
    print("TUNING workloads (seed 0): total time relative to best fixed configuration in hindsight")
    for th, (mean, worst) in tuning.items():
        print(f"  {'greedy' if th is None else f'threshold {th}':<16} mean {mean:.3f}   worst {worst:.3f}")
    # Rule: the best mean; among thresholds within 0.01 of it, the LARGEST
    # (most conservative -- it uploads least eagerly).
    candidates = [th for th in THRESHOLDS if th is not None]
    best_mean = min(tuning[th][0] for th in candidates)
    chosen = max(th for th in candidates if tuning[th][0] <= best_mean + 0.01)
    held = evaluate(profile, seed=12345)
    print(f"\nChosen on tuning set: {chosen} (controller uses {C.Optimizer.INVEST_THRESHOLD})")
    print("HELD-OUT workloads (seed 12345):")
    for th in (None, 1.0, chosen):
        mean, worst = held[th]
        print(f"  {'greedy' if th is None else f'threshold {th}':<16} mean {mean:.3f}   worst {worst:.3f}")


if __name__ == "__main__":
    main()
