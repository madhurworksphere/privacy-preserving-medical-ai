"""
Does margin-triggered precision escalation make a cheap configuration safe?

The problem it addresses
------------------------
A low-precision CKKS configuration is much cheaper on the wire, but its noise
can be larger than a patient's distance from the decision boundary -- and then
the diagnosis it returns is not reliable. Measured on this dataset, the 2^20
scale has a 99th-percentile error near 1.0 while 22% of patients sit within
three times that of the boundary, and it disagrees with the plaintext model on
several of them.

The hospital cannot check an answer against the truth at prediction time. It
CAN ask whether the encryption noise could have changed that particular
answer: a score far from the boundary is safe whatever the noise; one closer
than the noise is not. Escalation re-runs only those few patients on a
high-precision configuration.

The patients used here are ones the PROFILE NEVER SAW (the training split,
held out from profiling), because that is the honest test: a configuration's
agreement with plaintext was measured on the profiled patients, and says
nothing about a new patient whose score happens to sit near the boundary.

Three arms, same patients, same link, real server:

    precise      only configurations whose noise cannot move a decision
                 (numerical error <= 1e-4)
    cheap        low precision allowed, no escalation
    cheap+esc    low precision allowed, results inside the noise margin re-run

Reported per arm: decisions matching the plaintext model, accuracy against the
recorded diagnoses, bytes uploaded, wall time, and how many patients were
escalated.

    python escalation_benchmark.py                  # ~3 minutes
    python escalation_benchmark.py --profile mobile
"""
import argparse
import json
import subprocess
import sys
import time

import numpy as np
import requests

import controller as C
from netem_proxy import PROFILES, NetemProxy

SERVER_PORT = 5001
BATCHES = [40, 40, 34]          # the 114 test patients, in three requests
# One patient per request is the on-demand case a hospital actually faces, and
# the case where the cheap per-patient layout wins on cost -- so it is also
# where an unreliable answer would reach a clinician.


def start_server():
    log = open("escalation_server.log", "w")
    proc = subprocess.Popen([sys.executable, "-u", "server.py"], stdout=log,
                            stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            requests.get(f"http://127.0.0.1:{SERVER_PORT}/v2/ping", timeout=2)
            return proc, log
        except requests.RequestException:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("server did not start; see escalation_server.log")


def run_arm(name, config_id, escalate, profile, X, y, plain_decision, port, link):
    """One arm: every request on `config_id`, escalation on or off.

    The configuration is pinned rather than chosen, so the only difference
    between the arms is the escalation rule itself."""
    rtt, up, down = PROFILES[link]
    proxy = NetemProxy(listen_port=port, target_port=SERVER_PORT, rtt_ms=rtt,
                       up_mbps=up, down_mbps=down).start()
    ctl = C.AdaptiveController(proxy.url, profile, "fixed", constraints={"max_error": 1e-4},
                               fixed_config=config_id, deadline_s=60.0, escalate=escalate)
    out = np.zeros(len(X))
    used, escalated, flagged, changed = set(), 0, 0, 0
    t0 = time.perf_counter()
    try:
        start = 0
        for n in BATCHES:
            idx = list(range(start, start + n))
            start += n
            values, rec = ctl.infer(X[idx])
            if values is None:
                raise RuntimeError(rec.get("error", "request failed"))
            out[idx] = values
            used.add(rec["config"])
            flagged += rec.get("flagged", 0)
            escalated += rec.get("escalated", 0)
            changed += rec.get("decisions_changed", 0)
            if rec.get("escalation_config"):
                used.add(rec["escalation_config"])
        wall = time.perf_counter() - t0
        decision = (out >= 0).astype(int)
        row = {
            "arm": name, "configs": sorted(used), "seconds": wall,
            "upload_mb": proxy.bytes_up[0] / 1e6,
            "agreement": float((decision == plain_decision).mean()),
            "wrong_decisions": int((decision != plain_decision).sum()),
            "accuracy": float((decision == y).mean()),
            "flagged": flagged, "escalated": escalated, "decisions_changed": changed,
        }
    finally:
        proxy.stop()
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="mobile", choices=sorted(PROFILES))
    ap.add_argument("--batch", type=int, default=10,
                    help="patients per request")
    ap.add_argument("--patients", type=int, default=150,
                    help="how many unseen patients to diagnose")
    ap.add_argument("--profiled-patients", action="store_true",
                    help="use the 114 profiled test patients instead of unseen ones")
    a = ap.parse_args()

    profile = C.load_profile()
    if a.profiled_patients:
        X = (np.load("X_test_raw.npy") - np.load("scaler_mean.npy")) / np.load("scaler_scale.npy")
        y = np.load("y_test.npy")
    else:
        import fl_common
        Xtr, ytr, _, _ = fl_common.load_split()        # same split and scaling as training
        rng = np.random.default_rng(3)
        pick = rng.choice(len(Xtr), size=min(a.patients, len(Xtr)), replace=False)
        X, y = Xtr[pick], ytr[pick]
    global BATCHES
    n_total = len(X)
    BATCHES = [a.batch] * (n_total // a.batch)
    if sum(BATCHES) < n_total:
        BATCHES.append(n_total - sum(BATCHES))
    plain = X @ np.load("model_weights.npy") + float(np.load("model_bias.npy")[0])
    plain_decision = (plain >= 0).astype(int)

    # CHEAP is a configuration that passed the checks a careless user would
    # rely on -- it agreed with the plaintext model on 100% of the profiled
    # patients -- but whose 99th-percentile noise (0.45) is larger than the
    # margin of some patients it has never seen.
    cheap_cfg = "linear-n4096-s20-pf"
    precise_cfg = "linear-n8192-s40-pf"
    arms = [("precise", precise_cfg, False), ("cheap", cheap_cfg, False),
            ("cheap+esc", cheap_cfg, True)]

    proc, log = start_server()
    rows, port = [], 5800
    try:
        for name, cfg, esc in arms:
            port += 1
            rows.append(run_arm(name, cfg, esc, profile, X, y, plain_decision, port, a.profile))
            r = rows[-1]
            print(f"  {name:<10} {r['seconds']:6.2f} s  {r['upload_mb']:6.2f} MB  "
                  f"agreement {r['agreement']*100:6.2f}%  accuracy {r['accuracy']*100:6.2f}%  "
                  f"wrong {r['wrong_decisions']:>2}  flagged {r['flagged']:>3}  "
                  f"escalated {r['escalated']:>3}  flipped back {r['decisions_changed']:>2}  "
                  f"{','.join(c.replace('linear-', '') for c in r['configs'])}", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=15)
        log.close()

    margins = np.abs(plain)
    with open("escalation_results.json", "w") as f:
        json.dump({"link": a.profile, "batch": a.batch, "patients": len(X),
                   "patients_seen_in_profiling": bool(a.profiled_patients),
                   "margin_under_1": int((margins < 1).sum()),
                   "margin_under_3": int((margins < 3).sum()),
                   "arms": rows}, f, indent=2)
    print("\nWrote escalation_results.json")


if __name__ == "__main__":
    main()
