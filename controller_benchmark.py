"""
Experiment: does the adaptive controller beat fixed configurations, and does
feedback add anything beyond adaptation?

Four strategies, each run as a full session against the real server through
an emulated network link:

    fixed      the configuration this project used before the controller
               (per-patient linear, N=8192, scale 2^40) -- always
    manual     the single configuration an expert would fix in advance: the
               best one for the whole workload on a nominal broadband link,
               chosen offline from the profile -- always
    adaptive   optimizer on every request, link measured once at the start,
               no feedback, no fallback
    feedback   optimizer + online estimate correction + drift re-probe +
               failure-aware fallback

Network conditions: wifi, broadband, mobile, satellite (high latency),
constrained (low bandwidth), drift (broadband that degrades to constrained
halfway through), contention (broadband with every CPU core loaded from the
fourth request on), and two runs under a stricter precision constraint
(numerical error at most 1e-4), and two with REAL packet loss (1% and 5%),
shaped by Linux tc netem inside a container -- see docker_netem.py.

The workload is a fixed sequence of ten requests of mixed size. It was NOT
used when tuning the controller (that used separate random workloads).

Per request it records: end-to-end latency, bytes up and down (counted by the
link emulator, so probes and key uploads are included), encryption,
decryption and server compute time, client CPU time, the configuration used,
accuracy against the recorded diagnoses, success or timeout, and the security
level and output type of the configuration.

    python controller_benchmark.py              # 3 repetitions (long: run in background)
    python controller_benchmark.py --quick      # 1 repetition, 3 scenarios
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import requests
try:
    import psutil
except ImportError:          # optional: only used to record machine-wide CPU load
    psutil = None

import controller as C
import he_configs
import docker_netem
from netem_proxy import PROFILES, NetemProxy

SERVER_PORT = 5001
WORKLOAD = [1, 5, 1, 20, 114, 3, 1, 50, 10, 1]
DEADLINE_S = 30.0
STRATEGIES = ["fixed", "manual", "adaptive", "feedback"]

SCENARIOS = {
    "wifi":        {"link": "wifi"},
    "broadband":   {"link": "broadband"},
    "mobile":      {"link": "mobile"},
    "satellite":   {"link": "satellite"},
    "constrained": {"link": "constrained"},
    "drift":       {"link": "broadband", "events": {5: ("link", "constrained")}},
    "contention":  {"link": "broadband", "events": {3: ("cpu", "on")}},
    # A stricter user constraint: numerical error at most 1e-4. Only the
    # scale-2^40 configurations qualify, so the choice narrows to layout and
    # key caching -- the decision the original adaptive client made.
    "precise-mobile":      {"link": "mobile", "constraints": {"max_error": 1e-4}},
    "precise-constrained": {"link": "constrained", "constraints": {"max_error": 1e-4}},
    # Real packet loss, which a TCP proxy cannot produce: a container shapes
    # the link with Linux tc netem (docker_netem.py). The Python proxy stays in
    # the path, but only to count bytes.
    "loss-1pct": {"link": "wifi", "docker": {"delay_ms": 15, "loss_pct": 1.0, "rate_mbit": 40}},
    "loss-5pct": {"link": "wifi", "docker": {"delay_ms": 15, "loss_pct": 5.0, "rate_mbit": 40}},
}


def link_dict(profile):
    rtt, up, down = PROFILES[profile]
    return {"rtt": rtt / 1000, "up": up * 1e6 / 8, "down": down * 1e6 / 8}


def start_server():
    log = open("controller_server.log", "w")
    proc = subprocess.Popen([sys.executable, "-u", "server.py"], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            requests.get(f"http://127.0.0.1:{SERVER_PORT}/v2/ping", timeout=2)
            return proc, log
        except requests.RequestException:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("server did not start; see controller_server.log")


class CpuHog:
    def __init__(self):
        self.procs = []

    def on(self):
        if not self.procs:
            self.procs = [subprocess.Popen([sys.executable, "-c", "while True: pass"])
                          for _ in range(os.cpu_count() or 4)]

    def off(self):
        for p in self.procs:
            p.kill()
        for p in self.procs:
            p.wait()
        self.procs = []


def decisions(model, out):
    return (np.asarray(out) >= (0.5 if model == "proba" else 0)).astype(int)


def run_session(scenario, strategy, rep, port, profile, X, y, manual_cfg):
    sc = SCENARIOS[scenario]
    rtt, up, down = PROFILES[sc["link"]]
    netem = None
    if sc.get("docker"):
        # The container shapes the link (including real loss); the Python proxy
        # sits in front unshaped, purely to count bytes on the wire.
        netem = docker_netem.DockerNetem(port + 200, target_port=SERVER_PORT, **sc["docker"]).start()
        proxy = NetemProxy(listen_port=port, target_port=port + 200).start()
    else:
        proxy = NetemProxy(listen_port=port, target_port=SERVER_PORT, rtt_ms=rtt,
                           up_mbps=up, down_mbps=down).start()
    hog = CpuHog()
    fixed = sc.get("fixed", he_configs.FIXED_BASELINE) if strategy == "fixed" else manual_cfg
    ctl = C.AdaptiveController(proxy.url, profile, strategy, constraints=sc.get("constraints"),
                               fixed_config=fixed, deadline_s=DEADLINE_S)
    records = []
    cursor = 0
    try:
        for i, n in enumerate(WORKLOAD):
            ev = sc.get("events", {}).get(i)
            if ev and ev[0] == "link":
                proxy.set_link(*PROFILES[ev[1]])
            elif ev and ev[0] == "cpu":
                hog.on()
            idx = [(cursor + k) % len(X) for k in range(n)]
            cursor += n
            up0, down0 = proxy.bytes_up[0], proxy.bytes_down[0]
            cpu0 = time.process_time()
            if psutil:
                psutil.cpu_percent(None)
            out, rec = ctl.infer(X[idx])
            rec.update(scenario=scenario, strategy=strategy, rep=rep, request=i,
                       bytes_up=proxy.bytes_up[0] - up0, bytes_down=proxy.bytes_down[0] - down0,
                       client_cpu_s=time.process_time() - cpu0,
                       machine_cpu_percent=psutil.cpu_percent(None) if psutil else None)
            if rec.get("ok") and out is not None:
                cfg = he_configs.CONFIGS[rec["config"]]
                rec["accuracy"] = float((decisions(cfg["model"], out) == y[idx]).mean())
                rec["security_bits"] = cfg["security_bits"]
                rec["output"] = cfg["output"]
            last = rec["attempts"][-1] if rec["attempts"] else {}
            rec["compute_s"] = last.get("compute_s")
            rec["crypto_s"] = last.get("crypto_s")
            rec["fallbacks"] = max(len(rec["attempts"]) - 1, 0)
            records.append(rec)
            print(f"    [{scenario}/{strategy}/r{rep}] req {i} n={n:<3} "
                  f"{'ok ' if rec.get('ok') else 'FAIL'} {rec['latency_s']:6.2f}s "
                  f"{rec['bytes_up']/1e6:6.2f} MB up  {rec.get('config') or '-'}"
                  + (f"  (pred {rec['predicted_s']:.2f}s)" if rec.get("predicted_s") else "")
                  + (f"  fallbacks {rec['fallbacks']}" if rec["fallbacks"] else ""), flush=True)
    finally:
        hog.off()
        proxy.stop()
        if netem is not None:
            netem.stop()
    return records


def summarize(records):
    rows = {}
    for r in records:
        key = (r["scenario"], r["strategy"])
        rows.setdefault(key, []).append(r)
    out = []
    for (sc, st), rs in rows.items():
        reps = sorted({r["rep"] for r in rs})
        per_rep_total = [sum(r["latency_s"] for r in rs if r["rep"] == k) for k in reps]
        ok = [r for r in rs if r.get("ok")]
        out.append({
            "scenario": sc, "strategy": st, "reps": len(reps),
            "session_latency_s_median": statistics.median(per_rep_total),
            "session_latency_s_min": min(per_rep_total), "session_latency_s_max": max(per_rep_total),
            "bytes_up_mb_per_session": sum(r["bytes_up"] for r in rs) / len(reps) / 1e6,
            "bytes_down_mb_per_session": sum(r["bytes_down"] for r in rs) / len(reps) / 1e6,
            "success_rate": len(ok) / len(rs),
            "timeout_rate": sum(1 for r in rs if not r.get("ok")) / len(rs),
            "successful_requests_per_session": len(ok) / len(reps),
            "accuracy": (sum(r["accuracy"] * r["n"] for r in ok) / sum(r["n"] for r in ok)) if ok else None,
            "crypto_s_per_session": sum(r["crypto_s"] or 0 for r in rs) / len(reps),
            "server_compute_s_per_session": sum(r["compute_s"] or 0 for r in rs) / len(reps),
            "client_cpu_s_per_session": sum(r["client_cpu_s"] for r in rs) / len(reps),
            "fallbacks": sum(r["fallbacks"] for r in rs),
            "configs": sorted({r["config"] for r in ok}),
            "median_prediction_error": (statistics.median(
                abs(r["latency_s"] - r["predicted_s"]) / r["latency_s"]
                for r in ok if r.get("predicted_s")) if any(r.get("predicted_s") for r in ok) else None),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--merge", action="store_true",
                    help="keep records for other scenarios already in controller_results.json")
    a = ap.parse_args()
    reps = 1 if a.quick else a.reps
    scenarios = a.scenarios or (["broadband", "constrained", "drift"] if a.quick else list(SCENARIOS))
    if any(SCENARIOS[sc].get("docker") for sc in scenarios):
        if not docker_netem.docker_ok():
            raise SystemExit("Docker is not running, and a packet-loss scenario needs it. "
                             "Start Docker Desktop, or choose --scenarios without loss-*.")
        docker_netem.ensure_image()

    profile = C.load_profile()
    X = (np.load("X_test_raw.npy") - np.load("scaler_mean.npy")) / np.load("scaler_scale.npy")
    y = np.load("y_test.npy")

    manual = {}
    for sc in scenarios:
        cons = SCENARIOS[sc].get("constraints")
        manual[sc] = C.decide_offline(profile, WORKLOAD, link_dict("broadband"), cons)[0]
    print("Manual (offline, broadband) choice per scenario:", manual)

    records = []
    if a.merge:
        try:
            old = json.load(open("controller_results.json"))
            records = [r for r in old["records"] if r["scenario"] not in scenarios]
            manual = dict(old.get("manual", {}), **manual)
            print(f"Merging: kept {len(records)} records from scenarios "
                  f"{sorted({r['scenario'] for r in records})}")
        except (OSError, ValueError):
            pass
    proc, log = start_server()
    port = 5600
    started = time.time()
    try:
        rng = random.Random(7)
        for rep in range(reps):
            for sc in scenarios:
                order = STRATEGIES[:]
                rng.shuffle(order)          # no strategy always runs first on a cold server
                for st in order:
                    port += 1
                    print(f"  scenario {sc}, strategy {st}, repetition {rep + 1}/{reps}", flush=True)
                    records += run_session(sc, st, rep, port, profile, X, y, manual[sc])
                    with open("controller_results.json", "w") as f:
                        json.dump({"workload": WORKLOAD, "deadline_s": DEADLINE_S, "manual": manual,
                                   "records": records, "summary": summarize(records)}, f, indent=1,
                                  default=float)
    finally:
        proc.terminate()
        proc.wait(timeout=15)
        log.close()

    summary = summarize(records)
    with open("controller_results.json", "w") as f:
        json.dump({"workload": WORKLOAD, "deadline_s": DEADLINE_S, "manual": manual,
                   "records": records, "summary": summary,
                   "wall_minutes": (time.time() - started) / 60}, f, indent=1, default=float)

    print(f"\n{'scenario':<17}{'strategy':<10}{'session s':>10}{'MB up':>8}{'success':>9}{'acc':>8}{'pred err':>9}")
    for s in summary:
        print(f"{s['scenario']:<17}{s['strategy']:<10}{s['session_latency_s_median']:>10.1f}"
              f"{s['bytes_up_mb_per_session']:>8.1f}{s['success_rate']*100:>8.0f}%"
              f"{(s['accuracy'] or 0)*100:>7.2f}%"
              + (f"{s['median_prediction_error']*100:>8.1f}%" if s['median_prediction_error'] is not None else f"{'-':>9}"))
    print(f"\nWrote controller_results.json ({(time.time() - started)/60:.1f} min)")


if __name__ == "__main__":
    main()
