"""
The "patient" side of the demo. This is the ONLY process that ever holds
the secret key, and the only process that ever sees plaintext features or
a plaintext prediction.

Runs the encrypted-inference flow across several sample patients so the
correctness check is more than one lucky data point, and reports latency
across the batch.

Flow per patient:
 1. Scale raw features locally using the PUBLISHED (non-sensitive) scaler
    stats -- like normalizing input to match an API spec.
 2. Encrypt the scaled features.
 3. Send only the encrypted vector to /predict (the public HE context was
    registered once, up front -- the secret key never leaves this process).
 4. Decrypt the result that comes back and apply sigmoid locally.
 5. Compare against a fully plaintext computation done locally.
"""
import base64
import time
import uuid

import numpy as np
import requests
import tenseal as ts

SERVER_URL = "http://127.0.0.1:5001"
CLIENT_ID = str(uuid.uuid4())
N_SAMPLES = 8


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---- Encryption context. Generated and kept entirely client-side. ----
context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[60, 40, 40, 60],
)
context.generate_galois_keys()
context.global_scale = 2**40

full_context_bytes = context.serialize(save_secret_key=True)      # kept locally
public_context_bytes = context.serialize(save_secret_key=False)   # sent to server

# ---- Load sample "patients" (raw features) and public scaler stats ----
X_test_raw = np.load("X_test_raw.npy")
y_test = np.load("y_test.npy")
scaler_mean = np.load("scaler_mean.npy")
scaler_scale = np.load("scaler_scale.npy")
weights = np.load("model_weights.npy")   # only for our own LOCAL sanity-check
bias = float(np.load("model_bias.npy")[0])

# ---- Register the public context ONCE ----
t0 = time.time()
requests.post(f"{SERVER_URL}/register", json={
    "client_id": CLIENT_ID,
    "context": base64.b64encode(public_context_bytes).decode("utf-8"),
})
t_register = time.time() - t0

client_ctx = ts.context_from(full_context_bytes)  # has the secret key

rows = []
predict_times = []
last_vector_size = 0

for idx in range(N_SAMPLES):
    raw_patient = X_test_raw[idx]
    true_label = "benign" if y_test[idx] == 1 else "malignant"
    scaled_patient = (raw_patient - scaler_mean) / scaler_scale

    enc_vector = ts.ckks_vector(context, scaled_patient.tolist())
    vec_bytes = enc_vector.serialize()
    last_vector_size = len(vec_bytes)

    t0 = time.time()
    resp = requests.post(f"{SERVER_URL}/predict", json={
        "client_id": CLIENT_ID,
        "vector": base64.b64encode(vec_bytes).decode("utf-8"),
    })
    predict_times.append(time.time() - t0)

    result_bytes = base64.b64decode(resp.json()["result"])
    enc_result = ts.ckks_vector_from(client_ctx, result_bytes)
    decrypted_score = enc_result.decrypt()[0]
    he_probability = sigmoid(decrypted_score)

    plaintext_score = float(np.dot(scaled_patient, weights) + bias)
    plaintext_probability = sigmoid(plaintext_score)

    rows.append((idx, true_label, plaintext_probability, he_probability))

print("=" * 78)
print(f"{'idx':<5}{'true label':<12}{'plaintext p':<14}{'HE p (via server)':<20}{'abs diff':<10}")
for idx, label, p_plain, p_he in rows:
    print(f"{idx:<5}{label:<12}{p_plain:<14.6f}{p_he:<20.6f}{abs(p_plain - p_he):<10.2e}")
print("-" * 78)
avg_predict_ms = 1000 * sum(predict_times) / len(predict_times)
print(f"Public context (sent once at registration): {len(public_context_bytes)/1e6:.1f} MB")
print(f"Encrypted vector (sent per request):        {last_vector_size/1e3:.1f} KB")
print(f"One-time registration:                      {t_register*1000:.1f} ms")
print(f"Avg predict round-trip over {N_SAMPLES} requests:     {avg_predict_ms:.1f} ms")
print("=" * 78)
print("The server computed every one of these predictions without ever")
print("seeing a raw feature, a decrypted score, or the secret key.")
