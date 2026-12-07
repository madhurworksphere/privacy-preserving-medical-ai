"""
Full benchmark across the whole held-out test set (114 patients): runs BOTH
inference modes against a live server, checks correctness, and produces a
results chart.

  - Per-patient mode (like client.py): one ciphertext per patient, needs
    Galois keys.
  - Batched mode (like client_batch.py): one ciphertext per FEATURE across
    all patients, no Galois keys needed.

Requires server.py to already be running on port 5001.
"""
import base64
import time
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import tenseal as ts

SERVER_URL = "http://127.0.0.1:5001"


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


X_test_raw = np.load("X_test_raw.npy")
scaler_mean = np.load("scaler_mean.npy")
scaler_scale = np.load("scaler_scale.npy")
weights = np.load("model_weights.npy")
bias = float(np.load("model_bias.npy")[0])

X_scaled = (X_test_raw - scaler_mean) / scaler_scale
N = len(X_scaled)
plain_probs = sigmoid(X_scaled @ weights + bias)

print(f"Benchmarking against all {N} held-out patients...")

# ============= PER-PATIENT MODE (subset, for a latency distribution) =============
PER_PATIENT_SUBSET = 20

ctx_seq = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                      coeff_mod_bit_sizes=[60, 40, 40, 60])
ctx_seq.generate_galois_keys()
ctx_seq.global_scale = 2**40
seq_client_id = str(uuid.uuid4())
requests.post(f"{SERVER_URL}/register", json={
    "client_id": seq_client_id,
    "context": base64.b64encode(ctx_seq.serialize(save_secret_key=False)).decode("utf-8"),
})
seq_full_ctx = ts.context_from(ctx_seq.serialize(save_secret_key=True))

seq_latencies = []
for i in range(PER_PATIENT_SUBSET):
    enc_x = ts.ckks_vector(ctx_seq, X_scaled[i].tolist())
    t0 = time.time()
    resp = requests.post(f"{SERVER_URL}/predict", json={
        "client_id": seq_client_id,
        "vector": base64.b64encode(enc_x.serialize()).decode("utf-8"),
    })
    seq_latencies.append(time.time() - t0)
    ts.ckks_vector_from(seq_full_ctx, base64.b64decode(resp.json()["result"])).decrypt()

print(f"Per-patient mode: {PER_PATIENT_SUBSET} requests, "
      f"avg {np.mean(seq_latencies)*1000:.1f} ms/patient "
      f"(std {np.std(seq_latencies)*1000:.1f} ms)")

# ============= BATCHED MODE (full test set, for correctness + scale) =============
ctx_batch = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                        coeff_mod_bit_sizes=[60, 40, 40, 60])
ctx_batch.global_scale = 2**40
batch_client_id = str(uuid.uuid4())
requests.post(f"{SERVER_URL}/register", json={
    "client_id": batch_client_id,
    "context": base64.b64encode(ctx_batch.serialize(save_secret_key=False)).decode("utf-8"),
})
batch_full_ctx = ts.context_from(ctx_batch.serialize(save_secret_key=True))

t0 = time.time()
enc_features = [ts.ckks_vector(ctx_batch, X_scaled[:, j].tolist()) for j in range(X_scaled.shape[1])]
feature_payload = [base64.b64encode(f.serialize()).decode("utf-8") for f in enc_features]
resp = requests.post(f"{SERVER_URL}/predict_batch", json={
    "client_id": batch_client_id,
    "feature_vectors": feature_payload,
})
result_bytes = base64.b64decode(resp.json()["result"])
he_scores = np.array(ts.ckks_vector_from(batch_full_ctx, result_bytes).decrypt()[:N])
batch_total_time = time.time() - t0

he_probs = sigmoid(he_scores)
he_labels = (he_probs >= 0.5).astype(int)
plain_labels = (plain_probs >= 0.5).astype(int)
agreement = (he_labels == plain_labels).mean()
max_diff = np.max(np.abs(plain_probs - he_probs))

print(f"Batched mode: all {N} patients in one request, "
      f"{batch_total_time*1000:.1f} ms total, "
      f"{batch_total_time*1000/N:.2f} ms/patient amortized")
print(f"Classification agreement: {agreement*100:.1f}% "
      f"({(he_labels == plain_labels).sum()}/{N})")
print(f"Max |plaintext_prob - HE_prob| across all {N} patients: {max_diff:.2e}")

# ============= CHART =============
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(plain_probs, he_probs, alpha=0.6, s=25, color="#2563eb")
axes[0].plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="y = x (perfect match)")
axes[0].set_xlabel("Plaintext prediction")
axes[0].set_ylabel("Homomorphic (encrypted) prediction")
axes[0].set_title(f"Correctness across all {N} patients\n"
                   f"(agreement: {agreement*100:.1f}%, max diff: {max_diff:.1e})")
axes[0].legend()
axes[0].set_xlim(-0.05, 1.05)
axes[0].set_ylim(-0.05, 1.05)

modes = ["Per-patient\n(needs Galois keys)", "Batched\n(no Galois keys)"]
times = [np.mean(seq_latencies) * 1000, batch_total_time * 1000 / N]
bars = axes[1].bar(modes, times, color=["#f97316", "#16a34a"])
axes[1].set_ylabel("ms per patient (amortized)")
axes[1].set_title("Latency per patient")
for bar, t in zip(bars, times):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{t:.1f} ms",
                 ha="center", va="bottom")

plt.tight_layout()
plt.savefig("benchmark_results.png", dpi=150)
print("Saved benchmark_results.png")
