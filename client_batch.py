"""
Batched version of client.py.

client.py encrypts one patient (30 features) per ciphertext and sends one
request per patient. This transposes the problem instead: each ciphertext
holds ONE feature's value across ALL patients in the batch, using CKKS's
native SIMD packing. The whole batch is scored in a SINGLE request.

Side benefit found while building this: because summing across the batch is
just ciphertext + ciphertext (no within-vector reduction, so no rotations
needed), this mode doesn't need Galois keys at all -- the public context
drops from ~35 MB (client.py) to under 2 MB.
"""
import base64
import time
import uuid

import numpy as np
import requests
import tenseal as ts

SERVER_URL = "http://127.0.0.1:5001"
CLIENT_ID = str(uuid.uuid4())


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---- Context WITHOUT Galois keys -- this mode needs no rotations ----
context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[60, 40, 40, 60],
)
context.global_scale = 2**40

full_context_bytes = context.serialize(save_secret_key=True)
public_context_bytes = context.serialize(save_secret_key=False)

X_test_raw = np.load("X_test_raw.npy")
y_test = np.load("y_test.npy")
scaler_mean = np.load("scaler_mean.npy")
scaler_scale = np.load("scaler_scale.npy")
weights = np.load("model_weights.npy")   # only for our own LOCAL sanity-check
bias = float(np.load("model_bias.npy")[0])

N = len(X_test_raw)  # score the WHOLE test set in one request
X_scaled = (X_test_raw - scaler_mean) / scaler_scale  # shape (N, 30)

t0 = time.time()
requests.post(f"{SERVER_URL}/register", json={
    "client_id": CLIENT_ID,
    "context": base64.b64encode(public_context_bytes).decode("utf-8"),
})
t_register = time.time() - t0

# ---- Transpose + encrypt: one ciphertext PER FEATURE, each holding that
# feature's value for every one of the N patients (SIMD packing) ----
t0 = time.time()
enc_features = [
    ts.ckks_vector(context, X_scaled[:, j].tolist())
    for j in range(X_scaled.shape[1])
]
t_encrypt = time.time() - t0

feature_payload = [base64.b64encode(f.serialize()).decode("utf-8") for f in enc_features]
payload_bytes = sum(len(f.serialize()) for f in enc_features)

t0 = time.time()
resp = requests.post(f"{SERVER_URL}/predict_batch", json={
    "client_id": CLIENT_ID,
    "feature_vectors": feature_payload,
})
t_predict = time.time() - t0

result_bytes = base64.b64decode(resp.json()["result"])
client_ctx = ts.context_from(full_context_bytes)
enc_scores = ts.ckks_vector_from(client_ctx, result_bytes)

t0 = time.time()
he_scores = np.array(enc_scores.decrypt()[:N])
t_decrypt = time.time() - t0

he_probs = sigmoid(he_scores)
plain_scores = X_scaled @ weights + bias
plain_probs = sigmoid(plain_scores)

he_labels = (he_probs >= 0.5).astype(int)
plain_labels = (plain_probs >= 0.5).astype(int)
agreement = (he_labels == plain_labels).mean()
total_time_ms = (t_encrypt + t_predict + t_decrypt) * 1000

print("=" * 78)
print(f"Scored all {N} test patients in a SINGLE request.")
print(f"Classification agreement between plaintext and HE: {agreement*100:.1f}%  "
      f"({(he_labels == plain_labels).sum()}/{N} patients)")
print(f"Max |plaintext_prob - HE_prob| across the whole batch: "
      f"{np.max(np.abs(plain_probs - he_probs)):.2e}")
print("-" * 78)
print(f"Public context size (no Galois keys needed for this mode): "
      f"{len(public_context_bytes)/1e6:.2f} MB")
print(f"Total ciphertext sent (30 feature-vectors, all {N} patients): "
      f"{payload_bytes/1e3:.1f} KB")
print(f"Encrypt: {t_encrypt*1000:.1f} ms | Predict round-trip: {t_predict*1000:.1f} ms | "
      f"Decrypt: {t_decrypt*1000:.1f} ms | Total: {total_time_ms:.1f} ms")
print(f"Amortized per-patient time: {total_time_ms/N:.2f} ms/patient")
print("=" * 78)
