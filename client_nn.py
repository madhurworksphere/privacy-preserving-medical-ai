"""
Runs the square-activation neural network (train_nn.py) entirely on ciphertext.

This is the step up from linear inference: the hidden layer squares a
ciphertext by itself, which is a ciphertext x ciphertext multiply rather than
the ciphertext x plaintext multiplies the logistic-regression path uses. That
single operation is what forces the deeper modulus chain, and it is the reason
"just use a neural net" is not free under homomorphic encryption.
"""
import base64
import time
import uuid

import numpy as np
import requests
import tenseal as ts

import he_params

SERVER_URL = "http://127.0.0.1:5001"
CLIENT_ID = str(uuid.uuid4())


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


W1 = np.load("nn_W1.npy"); b1 = np.load("nn_b1.npy")
W2 = np.load("nn_W2.npy"); b2 = float(np.load("nn_b2.npy")[0])

X_test_raw = np.load("X_test_raw.npy")
y_test = np.load("y_test.npy")
X_scaled = (X_test_raw - np.load("scaler_mean.npy")) / np.load("scaler_scale.npy")
N = len(X_scaled)

context = he_params.make_context(he_params.DEEP, galois=False)
public_bytes = context.serialize(save_secret_key=False)
client_ctx = ts.context_from(context.serialize(save_secret_key=True))

requests.post(f"{SERVER_URL}/register", json={
    "client_id": CLIENT_ID,
    "context": base64.b64encode(public_bytes).decode("utf-8"),
})

t0 = time.time()
enc_features = [ts.ckks_vector(context, X_scaled[:, j].tolist())
                for j in range(X_scaled.shape[1])]
payload = [base64.b64encode(f.serialize()).decode("utf-8") for f in enc_features]
t_encrypt = time.time() - t0

t0 = time.time()
resp = requests.post(f"{SERVER_URL}/predict_nn", json={
    "client_id": CLIENT_ID, "feature_vectors": payload,
})
t_predict = time.time() - t0
resp.raise_for_status()

he_logits = np.array(ts.ckks_vector_from(
    client_ctx, base64.b64decode(resp.json()["result"])).decrypt()[:N])

# Same arithmetic in plaintext, for comparison
h = X_scaled @ W1 + b1
plain_logits = (h * h) @ W2 + b2

he_labels = (he_logits >= 0).astype(int)
plain_labels = (plain_logits >= 0).astype(int)

print("=" * 78)
print(f"Neural network (30 -> {W1.shape[1]} -> 1, square activation) evaluated "
      f"on ciphertext")
print(f"for all {N} patients, in a single request.")
print("-" * 78)
print(f"Classification agreement with the plaintext net: "
      f"{(he_labels == plain_labels).mean()*100:.1f}% "
      f"({(he_labels == plain_labels).sum()}/{N})")
print(f"Max |plaintext logit - HE logit|: {np.max(np.abs(plain_logits - he_logits)):.2e}"
      f"   (on logits spanning [{plain_logits.min():.1f}, {plain_logits.max():.1f}])")
print(f"Max relative error: "
      f"{np.max(np.abs(plain_logits - he_logits) / np.abs(plain_logits)):.2e}")
print(f"Accuracy vs ground truth -- encrypted: "
      f"{(he_labels == y_test).mean()*100:.2f}%  |  plaintext: "
      f"{(plain_labels == y_test).mean()*100:.2f}%")
print("-" * 78)
print(f"Depth used: 3 levels (linear, square, linear) out of the "
      f"{len(he_params.DEEP['coeff_mod_bit_sizes'])}-prime chain")
print(f"Public context: {len(public_bytes)/1e6:.2f} MB  |  "
      f"encrypt {t_encrypt*1000:.0f} ms  |  server round-trip "
      f"{t_predict*1000:.0f} ms  ({t_predict*1000/N:.1f} ms/patient)")
print("=" * 78)
