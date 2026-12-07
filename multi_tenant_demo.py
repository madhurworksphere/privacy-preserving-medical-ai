"""
Two hospitals, two independent key pairs, one shared server.

The single-client demo shows the server cannot read one client's data. This
asks the sharper question: with several tenants on the same server, can one
tenant read another's? That is the question an actual hospital procurement
review asks, and it has a different answer from "is the ciphertext secure",
because the threat model now includes the other customers.

Requires server.py to be running.
"""
import base64
import uuid

import numpy as np
import requests
import tenseal as ts

import he_params

SERVER_URL = "http://127.0.0.1:5001"

X_test_raw = np.load("X_test_raw.npy")
scaler_mean = np.load("scaler_mean.npy")
scaler_scale = np.load("scaler_scale.npy")
weights = np.load("model_weights.npy")
bias = float(np.load("model_bias.npy")[0])
X_scaled = (X_test_raw - scaler_mean) / scaler_scale


class Hospital:
    """A tenant. Generates its own keys; never shares the secret one."""

    def __init__(self, name, patient_rows):
        self.name = name
        self.client_id = str(uuid.uuid4())
        self.rows = patient_rows
        self.data = X_scaled[patient_rows]
        self.context = he_params.make_context(he_params.SHALLOW, galois=False)
        self.private = ts.context_from(self.context.serialize(save_secret_key=True))
        pub = self.context.serialize(save_secret_key=False)
        requests.post(f"{SERVER_URL}/register", json={
            "client_id": self.client_id,
            "context": base64.b64encode(pub).decode("utf-8"),
        })

    def request_scores(self):
        feats = [ts.ckks_vector(self.context, self.data[:, j].tolist())
                 for j in range(self.data.shape[1])]
        payload = [base64.b64encode(f.serialize()).decode("utf-8") for f in feats]
        r = requests.post(f"{SERVER_URL}/predict_batch", json={
            "client_id": self.client_id, "feature_vectors": payload,
        })
        r.raise_for_status()
        self.result_bytes = base64.b64decode(r.json()["result"])
        return self.result_bytes

    def decrypt_own(self):
        v = ts.ckks_vector_from(self.private, self.result_bytes)
        return np.array(v.decrypt()[:len(self.rows)])

    def expected(self):
        return self.data @ weights + bias


print("=" * 78)
print("MULTI-TENANT ISOLATION: two hospitals, separate keys, one server")
print("=" * 78)

mercy = Hospital("Mercy General", [0, 1, 2, 3])
stjude = Hospital("St. Jude", [10, 11, 12, 13])

for h in (mercy, stjude):
    h.request_scores()
    got, want = h.decrypt_own(), h.expected()
    print(f"\n[{h.name}] registered as {h.client_id[:8]}...")
    print(f"  own scores decrypt correctly: max error "
          f"{np.max(np.abs(got - want)):.2e}")
    print(f"  scores: {np.array2string(got, precision=3)}")

print("\n" + "-" * 78)
print("TEST 1: can St. Jude decrypt Mercy's result with its own secret key?")
stolen = ts.ckks_vector_from(stjude.private, mercy.result_bytes)
try:
    recovered = np.array(stolen.decrypt()[:4])
    truth = mercy.expected()
    print(f"  decrypt() returned without error: {np.array2string(recovered, precision=2)}")
    print(f"  Mercy's actual scores:            {np.array2string(truth, precision=2)}")
    print(f"  -> max error {np.max(np.abs(recovered - truth)):.3e} -- this is noise,")
    print("     not Mercy's data. Same CKKS parameters means the wrong key still")
    print("     produces SOMETHING; it just carries no information. Worth knowing:")
    print("     a failed decrypt here is silent, not an exception.")
except Exception as e:
    print(f"  decrypt() raised {type(e).__name__}: {e}")

print("\n" + "-" * 78)
print("TEST 2: can St. Jude submit ciphertext under Mercy's client_id?")
feats = [ts.ckks_vector(stjude.context, stjude.data[:, j].tolist())
         for j in range(stjude.data.shape[1])]
payload = [base64.b64encode(f.serialize()).decode("utf-8") for f in feats]
r = requests.post(f"{SERVER_URL}/predict_batch", json={
    "client_id": mercy.client_id, "feature_vectors": payload,
})
print(f"  server responded {r.status_code}")
if r.status_code == 200:
    blob = base64.b64decode(r.json()["result"])
    print("  -> the server ANSWERED. client_id here is a cache key, not")
    print("     authentication -- it is a demo, and this is the honest gap:")
    print("     production would bind the context to an authenticated session.")
    try:
        v = np.array(ts.ckks_vector_from(stjude.private, blob).decrypt()[:4])
        exp = stjude.data @ weights + bias
        print(f"     St. Jude could still only read its OWN numbers back: "
              f"max err {np.max(np.abs(v - exp)):.2e}")
    except Exception as e:
        print(f"     but the result is unreadable: {type(e).__name__}")

print("\n" + "-" * 78)
print("TEST 3: is Mercy's public context enough to decrypt Mercy's own result?")
pub_only = ts.context_from(mercy.context.serialize(save_secret_key=False))
try:
    ts.ckks_vector_from(pub_only, mercy.result_bytes).decrypt()
    print("  -> SUCCEEDED, which would be a serious problem")
except Exception as e:
    print(f"  -> failed as it should: {type(e).__name__}")

print("\n" + "=" * 78)
print("Isolation holds on the cryptography: each tenant's secret key is the only")
print("thing that reads its own results, and neither the server nor the other")
print("tenant has it. Isolation does NOT hold on the API surface -- client_id is")
print("unauthenticated. Naming that gap is the point of running the test.")
print("=" * 78)
