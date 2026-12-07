"""
Benchmarks the three batched inference paths against a live server and writes
advanced_results.png.

  linear      /predict_batch  logistic regression, encrypted logit   (shallow)
  poly-sigmoid /predict_proba  + sigmoid evaluated under encryption   (deep)
  neural net  /predict_nn     30->4->1, square activation            (deep)

The point of putting them side by side is the cost curve. All three are
"private inference"; they differ by roughly an order of magnitude in latency,
and the difference is bought with multiplicative depth.

Requires server.py to be running.
"""
import base64
import json
import time
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import tenseal as ts

import he_params
import he_sigmoid

SERVER_URL = "http://127.0.0.1:5001"


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


X_raw = np.load("X_test_raw.npy")
y_test = np.load("y_test.npy")
X = (X_raw - np.load("scaler_mean.npy")) / np.load("scaler_scale.npy")
N = len(X)


def run(endpoint, params):
    """Register a fresh context, encrypt the batch, call the endpoint, decrypt."""
    ctx = he_params.make_context(params, galois=False)
    cid = str(uuid.uuid4())
    pub = ctx.serialize(save_secret_key=False)
    requests.post(f"{SERVER_URL}/register", json={
        "client_id": cid, "context": base64.b64encode(pub).decode("utf-8")})
    priv = ts.context_from(ctx.serialize(save_secret_key=True))

    t0 = time.time()
    feats = [ts.ckks_vector(ctx, X[:, j].tolist()) for j in range(X.shape[1])]
    payload = [base64.b64encode(f.serialize()).decode("utf-8") for f in feats]
    t_enc = time.time() - t0

    t0 = time.time()
    r = requests.post(f"{SERVER_URL}/{endpoint}", json={
        "client_id": cid, "feature_vectors": payload})
    t_srv = time.time() - t0
    r.raise_for_status()

    t0 = time.time()
    out = np.array(ts.ckks_vector_from(
        priv, base64.b64decode(r.json()["result"])).decrypt()[:N])
    t_dec = time.time() - t0
    return out, dict(encrypt=t_enc, server=t_srv, decrypt=t_dec,
                     total=t_enc + t_srv + t_dec, context_mb=len(pub) / 1e6)


results = {}

# ---- linear ----
w, b = np.load("model_weights.npy"), float(np.load("model_bias.npy")[0])
out, t = run("predict_batch", he_params.SHALLOW)
results["linear"] = dict(
    timing=t, acc=((sigmoid(out) >= 0.5).astype(int) == y_test).mean(),
    err=np.max(np.abs(out - (X @ w + b))), depth=1,
    label="Linear\n(logit)")

# ---- polynomial sigmoid ----
cfg = json.load(open("he_sigmoid_config.json"))
hw, hb = np.load("he_model_weights.npy"), float(np.load("he_model_bias.npy")[0])
out, t = run("predict_proba", he_params.DEEP)
ref = he_sigmoid.poly_eval(cfg["coeffs"], X @ hw + hb)
results["proba"] = dict(
    timing=t, acc=((out >= 0.5).astype(int) == y_test).mean(),
    err=np.max(np.abs(out - ref)), depth=5,
    label="Poly sigmoid\n(probability)")

# ---- neural net ----
W1, b1 = np.load("nn_W1.npy"), np.load("nn_b1.npy")
W2, b2 = np.load("nn_W2.npy"), float(np.load("nn_b2.npy")[0])
out, t = run("predict_nn", he_params.DEEP)
h = X @ W1 + b1
ref = (h * h) @ W2 + b2
results["nn"] = dict(
    timing=t, acc=((out >= 0).astype(int) == y_test).mean(),
    err=np.max(np.abs(out - ref) / np.abs(ref)), depth=3,
    label="Neural net\n(square act.)")

print("=" * 84)
print(f"{'path':<16}{'depth':>6}{'ctx MB':>9}{'encrypt':>10}{'server':>10}"
      f"{'ms/patient':>12}{'accuracy':>10}")
print("-" * 84)
for k, r in results.items():
    t = r["timing"]
    print(f"{k:<16}{r['depth']:>6}{t['context_mb']:>9.2f}"
          f"{t['encrypt']*1000:>9.0f}ms{t['server']*1000:>9.0f}ms"
          f"{t['total']*1000/N:>12.1f}{r['acc']*100:>9.2f}%")
print("=" * 84)
for k, r in results.items():
    print(f"{k}: max error vs the same computation in plaintext = {r['err']:.2e}")
print("=" * 84)

# ---------------------------- chart ----------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
plt.rcParams.update({"font.size": 10})
keys = ["linear", "proba", "nn"]
labels = [results[k]["label"] for k in keys]
colors = ["#16a34a", "#2563eb", "#7c3aed"]

ms = [results[k]["timing"]["total"] * 1000 / N for k in keys]
bars = axes[0].bar(labels, ms, color=colors)
axes[0].set_ylabel("ms per patient (amortized)")
axes[0].set_title("Latency: what depth costs")
for bar, v in zip(bars, ms):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{v:.1f}", ha="center", va="bottom")

depths = [results[k]["depth"] for k in keys]
bars = axes[1].bar(labels, depths, color=colors)
axes[1].set_ylabel("multiplicative levels consumed")
axes[1].set_title("Depth budget\n(drives ring size, which drives latency)")
for bar, v in zip(bars, depths):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 str(v), ha="center", va="bottom")

accs = [results[k]["acc"] * 100 for k in keys]
bars = axes[2].bar(labels, accs, color=colors)
axes[2].set_ylim(90, 100)
axes[2].set_ylabel("test accuracy (%)")
axes[2].set_title("Accuracy under encryption")
for bar, v in zip(bars, accs):
    axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{v:.2f}%", ha="center", va="bottom")

for ax in axes:
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

fig.suptitle("Private inference: three paths, same privacy guarantee, "
             "different cost", fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("advanced_results.png", dpi=150)
print("Saved advanced_results.png")
