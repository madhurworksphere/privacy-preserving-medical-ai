"""
Network-aware selection of the ciphertext packing layout.

The finding that motivates this
-------------------------------
Earlier benchmarks, all on localhost, concluded that the batched per-feature
layout is ~10x faster per patient. That is true on localhost with a full batch.
On a real network it can be badly wrong, because of a fact about ciphertext
size that is easy to miss:

    per_feature  always sends 30 ciphertexts   = 9.94 MB  (for 1 patient or 114)
    per_patient  sends one ciphertext per patient = 0.33 MB each
                 but needs rotation keys: a 35.3 MB context instead of 1.86 MB

A CKKS ciphertext's size is fixed by the encryption parameters, not by how many
slots are filled. So for a handful of patients, the "fast" layout uploads ~30x
more data. Which layout wins depends on the number of patients, upload and
download bandwidth, round-trip time, the server's compute speed, and whether
the server already holds this client's 35 MB context. No single layout is right
everywhere, so the client measures and decides.

The model (seconds)
-------------------
    T_patient = keys_A + miss_A * (ctx_A/up + ingest) + RTT_cache_check + RTT_session
              + n * enc + ceil(n / m) * RTT + n * ct/up + n * c_A + n * res/down

    T_feature = keys_B + miss_B * (ctx_B/up + ingest) + RTT_cache_check + RTT_session
              + 30 * enc + RTT + 30 * ct/up + c_B + res/down

where keys_X is key generation, or loading saved keys from disk when they
exist; miss_X is 1 if the server lacks that context; ingest is the server's
measured time to parse a context; m is the per-request
micro-batch cap, and c_A / c_B come from the server's own measured costs
(/v2/costs), because a client cannot separate server CPU time from network
time by watching the clock.

    python adaptive_client.py --n 5 --profile mobile
    python adaptive_client.py --n 60 --profile fiber --cold
"""
import argparse
import math
import os
import statistics
import time

import numpy as np
import requests
import tenseal as ts

import he_params
import wire
from he_client_v2 import V2Client, key_paths
from netem_proxy import PROFILES, NetemProxy

SERVER = "http://127.0.0.1:5001"
N_FEATURES = 30
MICRO_BATCH = 32          # ciphertexts per request in per_patient layout
FRAME_OVERHEAD = 256      # header + length prefixes, bytes per request


# ---------------------------------------------------------------- measuring
def measure_network(http, base, probe_bytes=1 << 20):
    http.get(f"{base}/v2/ping")                      # warm the TCP connection
    rtts = []
    for _ in range(7):
        t0 = time.perf_counter()
        http.get(f"{base}/v2/ping")
        rtts.append(time.perf_counter() - t0)
    rtt = statistics.median(rtts)

    payload = os.urandom(probe_bytes)                # random: ciphertext-like
    t0 = time.perf_counter()
    http.post(f"{base}/v2/probe", data=payload)
    up = probe_bytes / max(time.perf_counter() - t0 - rtt, 1e-4)

    t0 = time.perf_counter()
    r = http.get(f"{base}/v2/probe", params={"bytes": probe_bytes})
    down = len(r.content) / max(time.perf_counter() - t0 - rtt, 1e-4)
    return {"rtt": rtt, "up": up, "down": down}      # seconds, bytes/second


def measure_client_costs(params=he_params.SHALLOW):
    """Local, one-off: sizes and client-side crypto timings. Nothing is sent."""
    t0 = time.perf_counter()
    ctx_b = he_params.make_context(params, galois=False)
    keygen_b = time.perf_counter() - t0
    t0 = time.perf_counter()
    ctx_a = he_params.make_context(params, galois=True)
    keygen_a = time.perf_counter() - t0

    # Reusing saved keys is not free: the secret context has to be parsed back
    # from disk, and for the rotation-key bundle that is a measurable cost.
    secret_a = ctx_a.serialize(save_secret_key=True)
    t0 = time.perf_counter()
    ts.context_from(secret_a)
    keyload_a = time.perf_counter() - t0
    secret_b = ctx_b.serialize(save_secret_key=True)
    t0 = time.perf_counter()
    ts.context_from(secret_b)
    keyload_b = time.perf_counter() - t0

    t0 = time.perf_counter()
    ct = ts.ckks_vector(ctx_b, [0.5] * N_FEATURES)
    ct_bytes = ct.serialize()
    enc = time.perf_counter() - t0
    res = (ct * 1.0).serialize()      # a result has consumed one level: smaller

    return {
        "keygen_a": keygen_a, "keygen_b": keygen_b,
        "keyload_a": keyload_a, "keyload_b": keyload_b,
        "ctx_a": len(ctx_a.serialize(save_secret_key=False)),
        "ctx_b": len(ctx_b.serialize(save_secret_key=False)),
        "ct": len(ct_bytes), "res": len(res), "enc": enc,
    }


def server_costs(http, base, fallback):
    try:
        c = http.get(f"{base}/v2/costs").json()
    except (requests.RequestException, ValueError):
        c = {}
    return {
        "c_a": c.get("linear/per_patient", fallback["c_a"] * 1000) / 1000,
        "c_b": c.get("linear/per_feature", fallback["c_b"] * 1000) / 1000,
        "ingest": c.get("context_ingest", fallback["ingest"] * 1000) / 1000,
        "measured": "linear/per_patient" in c and "linear/per_feature" in c,
    }


# ---------------------------------------------------------------- the model
def predict(n, net, cc, sc, cached_a, cached_b, keys_a_exist, keys_b_exist):
    rtt, up, down = net["rtt"], net["up"], net["down"]
    fixed_rtts = 2 * rtt                              # cache check + session

    requests_a = math.ceil(n / MICRO_BATCH)
    t_a = ((cc["keyload_a"] if keys_a_exist else cc["keygen_a"])
           + (0 if cached_a else cc["ctx_a"] / up + sc["ingest"])
           + fixed_rtts
           + n * cc["enc"]
           + requests_a * rtt
           + (n * cc["ct"] + requests_a * FRAME_OVERHEAD) / up
           + n * sc["c_a"]
           + n * cc["res"] / down)

    t_b = ((cc["keyload_b"] if keys_b_exist else cc["keygen_b"])
           + (0 if cached_b else cc["ctx_b"] / up + sc["ingest"])
           + fixed_rtts
           + N_FEATURES * cc["enc"]
           + rtt
           + (N_FEATURES * cc["ct"] + FRAME_OVERHEAD) / up
           + sc["c_b"]
           + cc["res"] / down)
    return {"per_patient": t_a, "per_feature": t_b}


# ---------------------------------------------------------------- running
def run_layout(base, layout, X, key_name, http):
    c = V2Client(base, layout, key_name=key_name, session=http)
    c.load_or_create_keys()
    c.connect()
    n = len(X)
    if layout == "per_patient":
        out = []
        for i in range(0, n, MICRO_BATCH):
            blobs, _ = c.infer("linear", c.encrypt(X[i:i + MICRO_BATCH]))
            out.extend(c.decrypt(blobs))
    else:
        blobs, _ = c.infer("linear", c.encrypt(X.T))
        out = c.decrypt(blobs, n)
    return np.array(out), c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="patients to score")
    ap.add_argument("--profile", choices=sorted(PROFILES), help="emulate a network")
    ap.add_argument("--cold", action="store_true",
                    help="use fresh keys, so nothing is cached on the server")
    ap.add_argument("--force", choices=["per_patient", "per_feature"])
    a = ap.parse_args()

    proxy = None
    base = SERVER
    if a.profile:
        rtt, up, down = PROFILES[a.profile]
        proxy = NetemProxy(listen_port=5002, rtt_ms=rtt, up_mbps=up, down_mbps=down).start()
        base = proxy.url

    X = (np.load("X_test_raw.npy") - np.load("scaler_mean.npy")) / np.load("scaler_scale.npy")
    w, b = np.load("model_weights.npy"), float(np.load("model_bias.npy")[0])
    X = X[:a.n]

    http = requests.Session()
    # --cold uses throwaway in-memory keys: nothing is written to client_keys/,
    # so a cold run never leaves an orphaned secret key on disk.
    key_a, key_b = (None, None) if a.cold else ("adaptive-per_patient", "adaptive-per_feature")

    print("Measuring the network...")
    net = measure_network(http, base)
    cc = measure_client_costs()
    sc = server_costs(http, base, fallback={"c_a": 0.015, "c_b": 0.09, "ingest": 0.2})

    def cached(key_name):
        secret_path, public_path = key_paths(key_name)
        if not (secret_path and os.path.exists(secret_path) and os.path.exists(public_path)):
            return False, False
        # Hash the stored bytes -- re-serialising would change the hash.
        with open(public_path, "rb") as f:
            pub = f.read()
        return True, http.head(f"{base}/v2/contexts/{wire.content_hash(pub)}").status_code == 200

    keys_a, cached_a = cached(key_a)
    keys_b, cached_b = cached(key_b)
    pred = predict(a.n, net, cc, sc, cached_a, cached_b, keys_a, keys_b)
    choice = a.force or min(pred, key=pred.get)

    print("=" * 76)
    print(f"Network: RTT {net['rtt']*1000:.1f} ms | up {net['up']*8/1e6:.1f} Mbit/s | "
          f"down {net['down']*8/1e6:.1f} Mbit/s"
          + (f"   (emulated '{a.profile}')" if a.profile else "   (direct)"))
    print(f"Server compute: {sc['c_a']*1000:.1f} ms/patient (per_patient), "
          f"{sc['c_b']*1000:.0f} ms/request (per_feature)"
          f"{'' if sc['measured'] else '   [defaults: server has no history yet]'}")
    print(f"Server cache: per_patient context {'HIT' if cached_a else 'miss'} "
          f"({cc['ctx_a']/1e6:.1f} MB) | per_feature context "
          f"{'HIT' if cached_b else 'miss'} ({cc['ctx_b']/1e6:.2f} MB)")
    print("-" * 76)
    print(f"Predicted time for {a.n} patient(s):")
    for k, v in pred.items():
        mark = "  <- chosen" if k == choice else ""
        print(f"  {k:<12} {v:>8.2f} s{mark}")
    if a.force:
        print(f"  (layout forced by --force)")
    print("-" * 76)

    t0 = time.perf_counter()
    scores, client = run_layout(base, choice, X, key_a if choice == "per_patient" else key_b, http)
    actual = time.perf_counter() - t0

    err = np.max(np.abs(scores - (X @ w + b)))
    print(f"Actual {choice}: {actual:.2f} s  (predicted {pred[choice]:.2f} s, "
          f"{(actual - pred[choice]) / actual * 100:+.0f}% model error)")
    print("  phases: " + ", ".join(f"{k} {v:.2f}s" for k, v in client.timer.phases.items()))
    print(f"  correctness: max |HE - plaintext| = {err:.2e}")
    print("=" * 76)
    if proxy:
        proxy.stop()


if __name__ == "__main__":
    main()
