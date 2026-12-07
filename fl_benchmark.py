"""
End-to-end benchmark of federated training across hospitals: machine learning,
cryptography and networking measured together.

Five hospitals, each with its own non-IID slice of the training data, train
the square-activation network over TLS 1.3. Each hospital reaches the
coordinator through its OWN emulated network link (netem_proxy.py), so a
hospital on a mobile connection really does pay mobile latency and bandwidth.

  Part A  Heterogeneous links, 20 rounds, all three aggregation modes.
          Does privacy cost accuracy? What does each mode cost on the wire?
  Part B  Every hospital on the same link, swept across four link types.
          Which crypto protocol is faster depends on the network -- secagg
          pays in ROUND TRIPS (four phases), he pays in BYTES (ciphertext).
  Part C  Secure aggregation with hospitals crashing mid-round, at three
          different phases. Does training survive?
  Part D  The federated model, served under homomorphic encryption. Trained
          without pooling data, then used without revealing queries.

Writes fl_results.json, fl_results.png and fl_nn_*.npy.
Takes a few minutes. Starts and stops its own servers.
"""
import json
import os
import subprocess
import sys
import threading
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import tenseal as ts

import fl_common
import he_params
import nn_model
import server_v2
import tls_util
from fl_client import Hospital
from netem_proxy import NetemProxy

N_HOSPITALS = 5
THRESHOLD = 3
MODES = ["plain", "secagg", "he"]

# (label, RTT ms, up Mbit/s, down Mbit/s)
HETERO_LINKS = [("fiber", 4, 200, 200), ("fiber", 4, 200, 200),
                ("broadband", 30, 40, 100), ("broadband", 30, 40, 100),
                ("mobile", 80, 8, 30)]
UNIFORM_LINKS = {
    "fiber":       (4, 200, 200),
    "mobile":      (80, 8, 30),
    "satellite":   (600, 20, 50),    # high latency, decent bandwidth
    "constrained": (40, 1, 2),       # low latency, very little bandwidth
}

_port = [5400]


def next_port():
    _port[0] += 1
    return _port[0]


def start_server(mode, timeout, tag, updates="weighted"):
    port = next_port()
    log = open(f"fl_server_{tag}.log", "w")
    # stdout goes to a FILE, never an unread pipe: a full pipe buffer blocks
    # the server on its next print and hangs every hospital waiting on it.
    proc = subprocess.Popen([sys.executable, "-u", "fl_server.py", "--mode", mode,
                             "--port", str(port), "--threshold", str(THRESHOLD),
                             "--timeout", str(timeout), "--updates", updates],
                            stdout=log, stderr=subprocess.STDOUT)
    ca = tls_util.ensure_certs()[0]
    for _ in range(120):
        try:
            requests.get(f"https://127.0.0.1:{port}/fl/status", verify=ca, timeout=2)
            return proc, port, log
        except requests.RequestException:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError(f"{mode} server did not start; see fl_server_{tag}.log")


def train(mode, links, rounds, parts, data, pubs, he_secret, timeout=30,
          crash_plans=None, tag=None, dp_config=None):
    Xtr, ytr, _, _ = data
    # Differential privacy requires delta updates: the server adds the mean
    # clipped change instead of replacing the model with a weighted average.
    proc, port, log = start_server(mode, timeout, tag or mode,
                                   updates="delta" if dp_config else "weighted")
    ca = tls_util.ensure_certs()[0]
    proxies, hospitals = [], []
    try:
        for k, (_, rtt, up, down) in enumerate(links, start=1):
            proxy = NetemProxy(listen_port=next_port(), target_port=port,
                               rtt_ms=rtt, up_mbps=up, down_mbps=down).start()
            proxies.append(proxy)
            idx = parts[k - 1]
            hospitals.append(Hospital(
                k, fl_common.load_identity(k), pubs, Xtr[idx], ytr[idx],
                f"https://127.0.0.1:{proxy.listen_port}", ca, mode, THRESHOLD,
                he_secret=he_secret, crash_plan=(crash_plans or {}).get(k),
                dp_config=dp_config))

        t0 = time.perf_counter()
        threads = [threading.Thread(target=h.run, args=(rounds,)) for h in hospitals]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0

        history = requests.get(f"https://127.0.0.1:{port}/fl/status", verify=ca,
                               timeout=30).json()["history"]
    finally:
        for p in proxies:
            p.stop()
        proc.terminate()
        proc.wait(timeout=15)
        log.close()

    return {
        "mode": mode, "wall_s": wall, "history": history,
        "bytes_up": [p.bytes_up[0] for p in proxies],
        "bytes_down": [p.bytes_down[0] for p in proxies],
        "logs": [h.log for h in hospitals],
    }


def round_latencies(result, rounds):
    """
    Real per-round latency, observed by the hospitals: for each round, the
    SLOWEST completing hospital's time from starting local training to holding
    the new model. That includes every upload and download.

    The server's own span cannot be used for this. It starts when the first
    message has fully ARRIVED, so it silently excludes upload time -- which
    flatters single-phase protocols with large uploads. (An earlier version of
    this benchmark made exactly that mistake.)
    """
    out = []
    for r in range(rounds):
        times = [e["seconds"] for log in result["logs"] for e in log
                 if e["round"] == r and e["status"] == "ok"]
        out.append(max(times) if times else None)
    return out


def accuracy_curve(result, X, y, rounds):
    """Accuracy of the global model after each round, from any hospital that
    completed that round (all completers hold the same model)."""
    curve = []
    for r in range(rounds):
        model = next((e["model"] for log in result["logs"] for e in log
                      if e["round"] == r and e["status"] == "ok"), None)
        curve.append(nn_model.accuracy(nn_model.unflatten(model), X, y) if model is not None else None)
    return curve


def final_model(result):
    for log in result["logs"]:
        oks = [e for e in log if e["status"] == "ok"]
        if oks:
            return oks[-1]["model"]
    raise RuntimeError("no hospital completed a round")


def serve_encrypted(model_flat, X, y):
    """Part D: run the federated model on encrypted test data via the same
    code path server_v2.py uses for /v2/infer/nn."""
    W1, b1, W2, b2 = nn_model.unflatten(model_flat)
    nn = {"W1": W1, "b1": b1, "W2": W2.ravel(), "b2": float(b2[0])}
    ctx = he_params.make_context(he_params.DEEP)
    pub = ts.context_from(ctx.serialize(save_secret_key=False))
    t0 = time.perf_counter()
    enc = [ts.ckks_vector_from(pub, ts.ckks_vector(ctx, X[:, j].tolist()).serialize())
           for j in range(X.shape[1])]
    out = server_v2._compute("nn", "per_feature", enc, {"galois": False}, [0.0] * 30, 0.0, None, nn)
    he_logits = np.array(ts.ckks_vector_from(ctx, out[0].serialize()).decrypt()[:len(X)])
    elapsed = time.perf_counter() - t0
    plain_logits = nn_model.forward([W1, b1, W2, b2], X).ravel()
    return {
        "he_accuracy": float(((he_logits >= 0).astype(int) == y).mean()),
        "plain_accuracy": float(((plain_logits >= 0).astype(int) == y).mean()),
        "agreement": float(((he_logits >= 0) == (plain_logits >= 0)).mean()),
        "max_rel_err": float(np.max(np.abs(he_logits - plain_logits) / np.abs(plain_logits))),
        "seconds": elapsed,
    }


def main():
    started = time.time()
    data = fl_common.load_split()
    Xtr, ytr, Xte, yte = data
    parts = fl_common.partition(ytr, N_HOSPITALS)
    fl_common.create_consortium(N_HOSPITALS)
    _, pubs = fl_common.load_registry()
    with open(os.path.join(fl_common.KEYS_DIR, "consortium.he.secret"), "rb") as f:
        he_secret = f.read()
    tls_util.ensure_certs()

    print("Hospitals (non-IID split):")
    alone = []
    for k, idx in enumerate(parts, start=1):
        benign = ytr[idx].mean() * 100 if len(idx) else 0
        p = nn_model.train(fl_common.initial_model(), Xtr[idx], ytr[idx], 1000)
        alone.append(nn_model.accuracy(p, Xte, yte))
        print(f"  hospital {k} [{HETERO_LINKS[k-1][0]:<9}] {len(idx):>3} patients, "
              f"{benign:>3.0f}% benign, trained ALONE: {alone[-1]*100:.1f}% test accuracy")
    central = nn_model.accuracy(nn_model.train(fl_common.initial_model(), Xtr, ytr, 1000), Xte, yte)
    print(f"  all data pooled centrally (the privacy-violating baseline): {central*100:.2f}%")

    # ------------------------------------------------------------ Part A
    ROUNDS = 20
    print(f"\nPart A: heterogeneous links, {ROUNDS} rounds")
    part_a = {}
    for mode in MODES:
        res = train(mode, HETERO_LINKS, ROUNDS, parts, data, pubs, he_secret, tag=f"A_{mode}")
        res["curve"] = accuracy_curve(res, Xte, yte, ROUNDS)
        part_a[mode] = res
        up_kb = np.array(res["bytes_up"]) / ROUNDS / 1e3
        dn_kb = np.array(res["bytes_down"]) / ROUNDS / 1e3
        durations = [t for t in round_latencies(res, ROUNDS) if t is not None]
        res["round_latency_s"] = durations
        print(f"  {mode:<7} final accuracy {res['curve'][-1]*100:.2f}% | "
              f"per hospital per round: up {up_kb.mean():7.1f} KB, down {dn_kb.mean():7.1f} KB | "
              f"median round {np.median(durations):.2f}s | wall {res['wall_s']:.1f}s")

    ref = final_model(part_a["plain"])
    agreement = {m: float(np.max(np.abs(final_model(part_a[m]) - ref))) for m in ("secagg", "he")}
    print(f"  final model vs plain after {ROUNDS} rounds, max |param difference|: "
          f"secagg {agreement['secagg']:.1e}, he {agreement['he']:.1e}")

    # ------------------------------------------------------------ Part B
    B_ROUNDS = 3
    print(f"\nPart B: every hospital on the same link, {B_ROUNDS} rounds each")
    part_b = {}
    for label, (rtt, up, down) in UNIFORM_LINKS.items():
        links = [(label, rtt, up, down)] * N_HOSPITALS
        part_b[label] = {}
        for mode in MODES:
            res = train(mode, links, B_ROUNDS, parts, data, pubs, he_secret,
                        timeout=60, tag=f"B_{label}_{mode}")
            durations = [t for t in round_latencies(res, B_ROUNDS) if t is not None]
            part_b[label][mode] = {"median_round_s": float(np.median(durations)),
                                   "up_kb": float(np.mean(res["bytes_up"]) / B_ROUNDS / 1e3)}
        row = "  ".join(f"{m} {part_b[label][m]['median_round_s']:5.2f}s" for m in MODES)
        print(f"  {label:<12} RTT {rtt:>3} ms, up {up:>3} Mbit/s:  {row}")

    # ------------------------------------------------------------ Part C
    print(f"\nPart C: secure aggregation with hospitals crashing mid-round")
    crashes = {5: {4: "submit"}, 2: {9: "share"}, 4: {14: "unmask"}}
    res_c = train("secagg", HETERO_LINKS, ROUNDS, parts, data, pubs, he_secret,
                  timeout=4, crash_plans=crashes, tag="C_secagg")
    res_c["curve"] = accuracy_curve(res_c, Xte, yte, ROUNDS)
    c_lat = round_latencies(res_c, ROUNDS)
    for h in res_c["history"]:
        if h["absent_by_phase"] or h["aborted"]:
            print(f"  round {h['round']:>2}: absent {h['absent_by_phase']} -> "
                  f"{len(h['included'])} updates aggregated, masks recovered for "
                  f"{h['masks_recovered_for'] or 'nobody'}, aborted={h['aborted']}, "
                  f"round took {c_lat[h['round']]:.2f}s")
    completed = sum(1 for h in res_c["history"] if not h["aborted"])
    print(f"  {completed}/{ROUNDS} rounds completed; final accuracy {res_c['curve'][-1]*100:.2f}% "
          f"(no crashes: {part_a['secagg']['curve'][-1]*100:.2f}%)")

    # ------------------------------------------------------------ Part D
    fl_model = final_model(part_a["secagg"])
    W1, b1, W2, b2 = nn_model.unflatten(fl_model)
    np.save("fl_nn_W1.npy", W1); np.save("fl_nn_b1.npy", b1)
    np.save("fl_nn_W2.npy", W2.ravel()); np.save("fl_nn_b2.npy", b2)
    served = serve_encrypted(fl_model, Xte, yte)
    print(f"\nPart D: the federated (secagg) model, served under homomorphic encryption")
    print(f"  encrypted inference accuracy {served['he_accuracy']*100:.2f}% "
          f"(plaintext {served['plain_accuracy']*100:.2f}%), agreement {served['agreement']*100:.1f}%, "
          f"max relative logit error {served['max_rel_err']:.1e}, "
          f"{len(Xte)} patients in {served['seconds']:.1f}s")
    print(f"\nTotal wall time {(time.time() - started) / 60:.1f} min")

    # ------------------------------------------------------------ save
    def strip(res):
        return {k: v for k, v in res.items() if k != "logs"}
    with open("fl_results.json", "w") as f:
        json.dump({"hospitals": [{"patients": int(len(p)), "benign_pct": float(ytr[p].mean() * 100),
                                  "link": HETERO_LINKS[i][0], "alone_accuracy": alone[i]}
                                 for i, p in enumerate(parts)],
                   "central_accuracy": central, "part_a": {m: strip(r) for m, r in part_a.items()},
                   "model_agreement_vs_plain": agreement, "part_b": part_b,
                   "part_c": strip(res_c), "part_d": served}, f, indent=2, default=float)

    # ------------------------------------------------------------ chart
    colors = {"plain": "#9ca3af", "secagg": "#2563eb", "he": "#7c3aed"}
    labels = {"plain": "plain (insecure)", "secagg": "secure aggregation", "he": "homomorphic"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))

    rounds_axis = np.arange(1, ROUNDS + 1)
    for mode, style in (("plain", "-"), ("secagg", "--"), ("he", ":")):
        axes[0].plot(rounds_axis, np.array(part_a[mode]["curve"]) * 100, style,
                     color=colors[mode], lw=2.2, label=labels[mode])
    axes[0].plot(rounds_axis, np.array(res_c["curve"]) * 100, "-.", color="#dc2626", lw=1.4,
                 label="secure agg. + 3 crashes")
    axes[0].axhline(central * 100, color="#111827", lw=1, ls=(0, (4, 3)),
                    label=f"all data pooled ({central*100:.1f}%)")
    axes[0].axhline(min(alone) * 100, color="#d97706", lw=1, ls=(0, (1, 2)),
                    label=f"weakest hospital alone ({min(alone)*100:.1f}%)")
    axes[0].set_xlabel("training round")
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].set_title("Privacy costs no accuracy")
    axes[0].set_ylim(55, 100)
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[0].grid(alpha=0.25)

    per_round_up = [np.mean(part_a[m]["bytes_up"]) / ROUNDS / 1e3 for m in MODES]
    per_round_dn = [np.mean(part_a[m]["bytes_down"]) / ROUNDS / 1e3 for m in MODES]
    xs = np.arange(len(MODES))
    axes[1].bar(xs - 0.2, per_round_up, 0.4, color=[colors[m] for m in MODES], label="upload")
    axes[1].bar(xs + 0.2, per_round_dn, 0.4, color=[colors[m] for m in MODES], alpha=0.45,
                label="download")
    for x, u, d in zip(xs, per_round_up, per_round_dn):
        axes[1].text(x - 0.2, u, f"{u:.0f}", ha="center", va="bottom", fontsize=8)
        axes[1].text(x + 0.2, d, f"{d:.0f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_xticks(xs, [labels[m] for m in MODES], fontsize=8.5)
    axes[1].set_ylabel("KB per hospital per round (log scale)")
    axes[1].set_title("What each protocol costs on the wire")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)

    link_names = list(UNIFORM_LINKS)
    xs = np.arange(len(link_names))
    width = 0.27
    for i, mode in enumerate(MODES):
        vals = [part_b[l][mode]["median_round_s"] for l in link_names]
        bars = axes[2].bar(xs + (i - 1) * width, vals, width, color=colors[mode], label=labels[mode])
        for b, v in zip(bars, vals):
            axes[2].text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center",
                         va="bottom", fontsize=7)
    axes[2].set_xticks(xs, [f"{l}\n{UNIFORM_LINKS[l][0]} ms, {UNIFORM_LINKS[l][1]} Mbit"
                            for l in link_names], fontsize=8)
    axes[2].set_ylabel("median seconds per round")
    axes[2].set_title("The faster protocol depends on the link\n"
                      "(secagg pays round trips, homomorphic pays bytes)")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].set_axisbelow(True)

    fig.suptitle("Federated learning across 5 hospitals: accuracy, privacy and network cost",
                 fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("fl_results.png", dpi=150)
    print("Saved fl_results.png, fl_results.json, fl_nn_*.npy")


if __name__ == "__main__":
    main()
