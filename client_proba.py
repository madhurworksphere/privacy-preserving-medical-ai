"""
End-to-end encrypted PROBABILITY: the server applies the sigmoid too.

In client.py / client_batch.py the server returns an encrypted logit and the
client applies the sigmoid after decrypting. That is a perfectly reasonable
design -- by then the number belongs to the client anyway -- but it does mean
the server is not computing the whole model.

This does. The server evaluates a degree-7 polynomial sigmoid directly on the
ciphertext, so what it hands back is already a probability. Nothing changes
about the privacy story; what changes is the depth budget and the accuracy,
and both costs are reported below rather than glossed over.
"""
import base64
import json
import time
import uuid

import numpy as np
import requests
import tenseal as ts

import he_params
import he_sigmoid

SERVER_URL = "http://127.0.0.1:5001"
CLIENT_ID = str(uuid.uuid4())

cfg = json.load(open("he_sigmoid_config.json"))
weights = np.load("he_model_weights.npy")
bias = float(np.load("he_model_bias.npy")[0])

X_test_raw = np.load("X_test_raw.npy")
y_test = np.load("y_test.npy")
scaler_mean = np.load("scaler_mean.npy")
scaler_scale = np.load("scaler_scale.npy")
X_scaled = (X_test_raw - scaler_mean) / scaler_scale
N = len(X_scaled)

print(f"Context: {he_params.describe(he_params.DEEP)}")
print("(deeper than the linear path needs -- a degree-7 polynomial costs "
      "4 extra levels)\n")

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
resp = requests.post(f"{SERVER_URL}/predict_proba", json={
    "client_id": CLIENT_ID, "feature_vectors": payload,
})
t_predict = time.time() - t0
resp.raise_for_status()

he_probs = np.array(ts.ckks_vector_from(
    client_ctx, base64.b64decode(resp.json()["result"])).decrypt()[:N])

# Two separate reference points, because they answer different questions.
logits = X_scaled @ weights + bias
true_probs = 1.0 / (1.0 + np.exp(-logits))                    # the real sigmoid
poly_probs = he_sigmoid.poly_eval(cfg["coeffs"], logits)      # the polynomial, in plaintext

he_labels = (he_probs >= 0.5).astype(int)
true_labels = (true_probs >= 0.5).astype(int)

print("=" * 78)
print(f"Scored all {N} patients; the SERVER applied the sigmoid, under encryption.")
print("-" * 78)
print("Two different error sources, worth keeping apart:")
print(f"  HE noise      -- |encrypted poly - plaintext poly|  : "
      f"{np.max(np.abs(he_probs - poly_probs)):.2e}")
print(f"  Approximation -- |plaintext poly - true sigmoid|    : "
      f"{np.max(np.abs(poly_probs - true_probs)):.4f}")
_he_err = np.max(np.abs(he_probs - poly_probs))
_approx_err = np.max(np.abs(poly_probs - true_probs))
print(f"  The second is larger by a factor of {_approx_err/_he_err:.0f}x. The"
      " cryptography is")
print("  not what costs you accuracy here -- replacing the sigmoid with a")
print("  polynomial is. That is the real budget to argue about.")
print("-" * 78)
print(f"Classification agreement with the true sigmoid: "
      f"{(he_labels == true_labels).mean()*100:.1f}% "
      f"({(he_labels == true_labels).sum()}/{N})")
print(f"Accuracy against ground-truth labels:           "
      f"{(he_labels == y_test).mean()*100:.2f}%")
print(f"Polynomial: degree {cfg['degree']} fitted on "
      f"[-{cfg['radius']:.0f}, {cfg['radius']:.0f}]  |  "
      f"max |logit| seen here: {np.abs(logits).max():.2f}")
print("-" * 78)
print(f"Public context: {len(public_bytes)/1e6:.2f} MB  |  "
      f"encrypt {t_encrypt*1000:.0f} ms  |  "
      f"server round-trip {t_predict*1000:.0f} ms  "
      f"({t_predict*1000/N:.1f} ms/patient)")
print("=" * 78)
