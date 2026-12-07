"""
Calibrate and validate the federated planner (fl_planner.py) with real runs.

  Calibration   Every mode, 3 / 5 / 8 hospitals, on UNSHAPED localhost links.
                A hook records, for each phase, the exact bytes each hospital
                put on and took off the wire (counted by its own link proxy,
                so TLS records and HTTP headers are included), and the median
                round time -- which on an unshaped link is everything except
                the network. Writes fl_calibration.json.

  Validation    Different runs, on shaped links the calibration never saw:
                mobile, satellite and constrained, for 3 / 5 / 8 hospitals and
                all modes, plus the heterogeneous five-hospital mix. For each
                it compares the planner's predicted round time with the
                measured one, and checks whether the planner picks the truly
                faster privacy-preserving mode (secagg or he).

Round time is the slowest hospital's time from starting local training to
holding the new model (fl_benchmark.round_latencies), median over rounds 2..R
(round 1 also opens the TLS connections).

    python fl_planner_benchmark.py            # ~15-25 minutes
    python fl_planner_benchmark.py --quick
"""
import argparse
import json
import os
import statistics
import threading
import time

import numpy as np

import fl_benchmark
import fl_common
import tls_util
from fl_client import Hospital
from fl_planner import MODES, PHASES, FLPlanner
from netem_proxy import PROFILES, NetemProxy

ROUNDS = 3


class MeteredHospital(Hospital):
    """Records wire bytes per phase using its own proxy's counters."""
    proxy = None
    sink = None

    def _post(self, path, body, content_type):
        up0, down0 = self.proxy.bytes_up[0], self.proxy.bytes_down[0]
        resp = super()._post(path, body, content_type)
        phase = path.rsplit("/", 1)[-1]
        # the proxy forwards asynchronously; let the counters settle
        time.sleep(0.02)
        self.sink.setdefault(phase, []).append(
            (self.proxy.bytes_up[0] - up0, self.proxy.bytes_down[0] - down0))
        return resp


def run(mode, links, parts, data, pubs, he_secret, rounds=ROUNDS, meter=False):
    Xtr, ytr, _, _ = data
    proc, port, log = fl_benchmark.start_server(mode, 60, f"planner_{mode}_{len(links)}")
    ca = tls_util.ensure_certs()[0]
    proxies, hospitals, sinks = [], [], []
    try:
        for k, (rtt, up, down) in enumerate(links, start=1):
            proxy = NetemProxy(listen_port=fl_benchmark.next_port(), target_port=port,
                               rtt_ms=rtt, up_mbps=up, down_mbps=down).start()
            proxies.append(proxy)
            idx = parts[k - 1]
            cls = MeteredHospital if meter else Hospital
            h = cls(k, fl_common.load_identity(k), pubs, Xtr[idx], ytr[idx],
                    f"https://127.0.0.1:{proxy.listen_port}", ca, mode,
                    min(fl_benchmark.THRESHOLD, len(links)), he_secret=he_secret)
            if meter:
                h.proxy, h.sink = proxy, {}
                sinks.append(h.sink)
            hospitals.append(h)
        threads = [threading.Thread(target=h.run, args=(rounds,)) for h in hospitals]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        for p in proxies:
            p.stop()
        proc.terminate()
        proc.wait(timeout=15)
        log.close()
    res = {"logs": [h.log for h in hospitals]}
    lat = [t for t in fl_benchmark.round_latencies(res, rounds)[1:] if t is not None]
    out = {"round_s": statistics.median(lat) if lat else None}
    if meter:
        out["bytes"] = {ph: {"up": float(np.median([u for s in sinks for u, _ in s.get(ph, [])])),
                             "down": float(np.median([d for s in sinks for _, d in s.get(ph, [])]))}
                        for ph in PHASES[mode]}
    return out


def setup(n):
    data = fl_common.load_split()
    parts = fl_common.partition(data[1], n)
    fl_common.create_consortium(n)
    _, pubs = fl_common.load_registry()
    with open(os.path.join(fl_common.KEYS_DIR, "consortium.he.secret"), "rb") as f:
        he_secret = f.read()
    tls_util.ensure_certs()
    return data, parts, pubs, he_secret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    sizes = [3, 8] if a.quick else [3, 5, 8]
    links_v = ["mobile", "constrained"] if a.quick else ["mobile", "satellite", "constrained"]
    started = time.time()

    # ------------------------------------------------------------ calibration
    cal = {"bytes": {m: {} for m in MODES}, "c0_s": {m: {} for m in MODES}}
    print("Calibration on unshaped links")
    for n in sizes:
        data, parts, pubs, he_secret = setup(n)
        for mode in MODES:
            r = run(mode, [(0, None, None)] * n, parts, data, pubs, he_secret, meter=True)
            cal["bytes"][mode][str(n)] = r["bytes"]
            cal["c0_s"][mode][str(n)] = r["round_s"]
            per = {ph: f"{v['up']/1e3:.1f}/{v['down']/1e3:.1f} KB" for ph, v in r["bytes"].items()}
            print(f"  n={n} {mode:<7} base round {r['round_s']:.3f} s   up/down per phase {per}", flush=True)
    with open("fl_calibration.json", "w") as f:
        json.dump(cal, f, indent=2)

    planner = FLPlanner(cal)

    # ------------------------------------------------------------ validation
    print("\nValidation on shaped links (never used in calibration)")
    rows = []
    cases = [(name, n, [PROFILES[name]] * n) for name in links_v for n in sizes]
    cases.append(("heterogeneous", 5, [(rtt, up, down) for _, rtt, up, down in fl_benchmark.HETERO_LINKS]))
    for name, n, links in cases:
        data, parts, pubs, he_secret = setup(n)
        for mode in MODES:
            pred = planner.predict_round(mode, links)["round_s"]
            meas = run(mode, links, parts, data, pubs, he_secret)["round_s"]
            rows.append({"links": name, "hospitals": n, "mode": mode, "predicted_s": pred,
                         "measured_s": meas, "error": abs(pred - meas) / meas})
            print(f"  {name:<13} n={n} {mode:<7} predicted {pred:6.2f} s  measured {meas:6.2f} s  "
                  f"error {abs(pred - meas) / meas * 100:5.1f}%", flush=True)

    choices = []
    for name, n, _ in cases:
        sub = {r["mode"]: r for r in rows if r["links"] == name and r["hospitals"] == n}
        private = ["secagg", "he"]
        picked = min(private, key=lambda m: sub[m]["predicted_s"])
        truth = min(private, key=lambda m: sub[m]["measured_s"])
        fixed = {m: sub[m]["measured_s"] / sub[truth]["measured_s"] for m in private}
        choices.append({"links": name, "hospitals": n, "picked": picked, "truth": truth,
                        "correct": picked == truth,
                        "picked_vs_best": sub[picked]["measured_s"] / sub[truth]["measured_s"],
                        "always_secagg_vs_best": fixed["secagg"], "always_he_vs_best": fixed["he"]})

    errors = [r["error"] for r in rows]
    summary = {"median_error": statistics.median(errors), "max_error": max(errors),
               "choices_correct": sum(c["correct"] for c in choices), "choices_total": len(choices),
               "planner_vs_best_mean": float(np.mean([c["picked_vs_best"] for c in choices])),
               "always_secagg_vs_best_mean": float(np.mean([c["always_secagg_vs_best"] for c in choices])),
               "always_he_vs_best_mean": float(np.mean([c["always_he_vs_best"] for c in choices]))}
    with open("fl_planner_results.json", "w") as f:
        json.dump({"rounds": ROUNDS, "validation": rows, "choices": choices, "summary": summary,
                   "wall_minutes": (time.time() - started) / 60}, f, indent=2)
    print(f"\nMedian prediction error {summary['median_error']*100:.1f}% (max {summary['max_error']*100:.1f}%)")
    print(f"Faster privacy-preserving mode chosen correctly: {summary['choices_correct']}/{summary['choices_total']}")
    print(f"Time relative to the best mode: planner {summary['planner_vs_best_mean']:.2f}x, "
          f"always secagg {summary['always_secagg_vs_best_mean']:.2f}x, always he {summary['always_he_vs_best_mean']:.2f}x")
    print(f"Wrote fl_calibration.json and fl_planner_results.json ({(time.time() - started)/60:.1f} min)")


if __name__ == "__main__":
    main()
