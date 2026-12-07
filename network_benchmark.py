"""
Validates the network-aware layout selection against measurement, and asks
the question that decides whether it is worth having at all: what would a
FIXED layout choice have cost?

For every combination of
    network profile   fiber / broadband / mobile   (emulated, netem_proxy.py)
    patients          1 / 10 / 40
    server cache      cold (nothing cached) / warm (contexts already cached)
it
    1. has the adaptive model PREDICT both layouts, before running anything,
    2. actually RUNS both layouts end to end and times them,
    3. records which layout the model chose vs which one was really faster.

Policies compared, by total time across the whole grid:
    always per_feature   the "batched is 10x faster" localhost conclusion
    always per_patient
    adaptive             whatever the model picked
    oracle               the faster of the two, known only after the fact

Writes network_results.json and network_results.png. Needs server.py running.
Takes several minutes: cold per_patient on the mobile profile alone uploads a
35 MB context at 8 Mbit/s.
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests

import adaptive_client as ac
from he_client_v2 import V2Client
from netem_proxy import PROFILES as _ALL_PROFILES, NetemProxy

# The published 18-scenario result uses these three links; netem_proxy has more.
PROFILES = {k: _ALL_PROFILES[k] for k in ("fiber", "broadband", "mobile")}

PATIENT_COUNTS = [1, 10, 40]
LAYOUTS = ["per_patient", "per_feature"]
WARM_KEYS = {"per_patient": "bench-per_patient", "per_feature": "bench-per_feature"}


def warm_server_cache(http):
    """Upload both persistent contexts directly (no shaping) so 'warm' is warm."""
    for layout, key in WARM_KEYS.items():
        c = V2Client(ac.SERVER, layout, key_name=key, session=http)
        c.load_or_create_keys()
        c.connect()


def prime_server_costs(http, X):
    """One request of each kind, direct, so /v2/costs has real numbers."""
    for layout in LAYOUTS:
        ac.run_layout(ac.SERVER, layout, X[:4], WARM_KEYS[layout], http)


def main():
    X = (np.load("X_test_raw.npy") - np.load("scaler_mean.npy")) / np.load("scaler_scale.npy")
    w, b = np.load("model_weights.npy"), float(np.load("model_bias.npy")[0])

    direct = requests.Session()
    warm_server_cache(direct)
    prime_server_costs(direct, X)
    cc = ac.measure_client_costs()

    # Warm-up through a shaped link, discarded. The first runs in a fresh
    # process are slower -- 35 MB key files not yet in the OS cache, library
    # init -- so without this the first profile measured comes out
    # pessimistic, and its predictions inherit the error.
    warm_proxy = NetemProxy(listen_port=5209, rtt_ms=4, up_mbps=200, down_mbps=200).start()
    warm_http = requests.Session()
    for layout in LAYOUTS:
        ac.run_layout(warm_proxy.url, layout, X[:4], WARM_KEYS[layout], warm_http)
    ac.measure_network(warm_http, warm_proxy.url)
    warm_proxy.stop()

    rows = []
    port = 5210
    started = time.time()
    for profile, (rtt_ms, up, down) in PROFILES.items():
        proxy = NetemProxy(listen_port=port, rtt_ms=rtt_ms, up_mbps=up, down_mbps=down).start()
        port += 1
        http = requests.Session()
        net = ac.measure_network(http, proxy.url)
        print(f"\n[{profile}] measured RTT {net['rtt']*1000:.1f} ms, "
              f"up {net['up']*8/1e6:.1f} Mbit/s, down {net['down']*8/1e6:.1f} Mbit/s", flush=True)

        for cache in ("warm", "cold"):
            for n in PATIENT_COUNTS:
                # Re-measure per scenario: a real client decides from what the
                # link looks like NOW, and conditions drift over a 5-minute run.
                net = ac.measure_network(http, proxy.url)
                sc = ac.server_costs(http, proxy.url,
                                     fallback={"c_a": 0.015, "c_b": 0.09, "ingest": 0.2})
                warm = cache == "warm"
                pred = ac.predict(n, net, cc, sc, cached_a=warm, cached_b=warm,
                                  keys_a_exist=warm, keys_b_exist=warm)
                chosen = min(pred, key=pred.get)

                actual, errs = {}, {}
                for layout in LAYOUTS:
                    key = WARM_KEYS[layout] if warm else None
                    t0 = time.perf_counter()
                    scores, _ = ac.run_layout(proxy.url, layout, X[:n], key, http)
                    actual[layout] = time.perf_counter() - t0
                    errs[layout] = float(np.max(np.abs(scores - (X[:n] @ w + b))))

                oracle = min(actual, key=actual.get)
                row = dict(profile=profile, cache=cache, n=n, predicted=pred, actual=actual,
                           chosen=chosen, oracle=oracle, max_err=max(errs.values()),
                           net=net)
                rows.append(row)
                print(f"  {cache:<4} n={n:<3} "
                      f"per_patient {actual['per_patient']:6.2f}s (pred {pred['per_patient']:6.2f})  "
                      f"per_feature {actual['per_feature']:6.2f}s (pred {pred['per_feature']:6.2f})  "
                      f"-> chose {chosen:<11} {'OK' if chosen == oracle else 'MISS'}", flush=True)
        proxy.stop()

    with open("network_results.json", "w") as f:
        json.dump(rows, f, indent=2)

    # ------------------------------------------------------------ summary
    def total(policy):
        if policy in LAYOUTS:
            return sum(r["actual"][policy] for r in rows)
        pick = "chosen" if policy == "adaptive" else "oracle"
        return sum(r["actual"][r[pick]] for r in rows)

    totals = {p: total(p) for p in ["per_feature", "per_patient", "adaptive", "oracle"]}
    correct = sum(r["chosen"] == r["oracle"] for r in rows)

    # Model error is reported for every run, but only interpreted on shaped
    # links, where the layout decision actually changes the outcome.
    ape = [abs(r["predicted"][l] - r["actual"][l]) / r["actual"][l]
           for r in rows for l in LAYOUTS if r["profile"] != "fiber"]
    ape_all = [abs(r["predicted"][l] - r["actual"][l]) / r["actual"][l]
               for r in rows for l in LAYOUTS]

    print("\n" + "=" * 78)
    print(f"Scenarios: {len(rows)}   |   wall time {(time.time()-started)/60:.1f} min")
    print(f"Adaptive picked the truly faster layout in {correct}/{len(rows)} scenarios")
    for r in rows:
        if r["chosen"] != r["oracle"]:
            a = r["actual"]
            print(f"  miss: {r['profile']} {r['cache']} n={r['n']}: chose {r['chosen']} "
                  f"({a[r['chosen']]:.2f}s) vs {r['oracle']} ({a[r['oracle']]:.2f}s), "
                  f"cost {a[r['chosen']] - a[r['oracle']]:.2f}s")
    print(f"Model error, median: {np.median(ape)*100:.1f}% (broadband + mobile), "
          f"{np.median(ape_all)*100:.1f}% (all, incl. fiber)")
    print("-" * 78)
    print("Total time across every scenario:")
    for p, t in totals.items():
        print(f"  {p:<13} {t:7.1f} s   ({t / totals['oracle']:.2f}x oracle)")
    print(f"Max |HE - plaintext| across all runs: {max(r['max_err'] for r in rows):.2e}")
    print("=" * 78)

    # ------------------------------------------------------------ chart
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel 1: model vs measurement on the mobile profile, full sweep of n
    mob = [r for r in rows if r["profile"] == "mobile"]
    net = mob[0]["net"]
    sc = ac.server_costs(requests.Session(), ac.SERVER,
                         fallback={"c_a": 0.015, "c_b": 0.09, "ingest": 0.2})
    ns = np.arange(1, 81)
    colors = {"per_patient": "#2563eb", "per_feature": "#16a34a"}
    for cache, style in (("warm", "-"), ("cold", "--")):
        w_ = cache == "warm"
        for layout in LAYOUTS:
            curve = [ac.predict(int(k), net, cc, sc, w_, w_, w_, w_)[layout] for k in ns]
            axes[0].plot(ns, curve, style, color=colors[layout], lw=1.8,
                         label=f"{layout}, {cache} (model)")
        for r in (r for r in mob if r["cache"] == cache):
            for layout in LAYOUTS:
                axes[0].scatter(r["n"], r["actual"][layout], color=colors[layout],
                                marker="o" if w_ else "^", s=42, zorder=5,
                                edgecolor="white", linewidth=0.8)
    axes[0].set_xlabel("patients in the request")
    axes[0].set_ylabel("end-to-end seconds")
    axes[0].set_title("Mobile link: model (lines) vs measured (points)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    axes[0].grid(alpha=0.25)

    # Panel 2: where the crossover sits, per network and cache state
    labels, xs = [], []
    for profile in PROFILES:
        pr = next(r for r in rows if r["profile"] == profile)
        for cache in ("warm", "cold"):
            w_ = cache == "warm"
            cross = next((int(k) for k in range(1, 4097)
                          if ac.predict(k, pr["net"], cc, sc, w_, w_, w_, w_)["per_feature"]
                          < ac.predict(k, pr["net"], cc, sc, w_, w_, w_, w_)["per_patient"]),
                         None)
            labels.append(f"{profile}\n{cache}")
            xs.append(cross or 0)
    bars = axes[1].bar(labels, xs, color=["#2563eb", "#93c5fd"] * len(PROFILES))
    for bar, v in zip(bars, xs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v}",
                     ha="center", va="bottom", fontsize=9)
    axes[1].set_ylabel("batch size where per_feature starts winning")
    axes[1].set_title("The crossover moves with the network\n(below the bar: per_patient is faster)")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)

    # Panel 3: what each policy costs in total
    names = ["always\nper_feature", "always\nper_patient", "adaptive", "oracle"]
    vals = [totals["per_feature"], totals["per_patient"], totals["adaptive"], totals["oracle"]]
    bars = axes[2].bar(names, vals, color=["#9ca3af", "#9ca3af", "#7c3aed", "#111827"])
    for bar, v in zip(bars, vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f"{v:.0f}s\n{v / totals['oracle']:.2f}x", ha="center", va="bottom", fontsize=8.5)
    axes[2].set_ylabel(f"total seconds, all {len(rows)} scenarios")
    axes[2].set_title("Cost of a fixed layout choice")
    axes[2].set_ylim(0, max(vals) * 1.22)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].set_axisbelow(True)

    fig.suptitle("Network-aware ciphertext layout selection", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("network_results.png", dpi=150)
    print("Saved network_results.png and network_results.json")


if __name__ == "__main__":
    main()
