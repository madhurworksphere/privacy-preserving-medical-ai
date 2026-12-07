"""
The "cloud" side of the demo.

Loads a pre-trained model (model_weights.npy / model_bias.npy, produced by
train_model.py) and exposes two endpoints:

  POST /register   -- a client sends its PUBLIC HE context once (no secret
                       key inside it). We cache it by client_id so we don't
                       have to resend the ~35 MB rotation-key payload on
                       every single prediction.

  POST /predict     -- a client sends an encrypted feature vector. We compute
                       (weights . encrypted_vector) + bias ENTIRELY on the
                       ciphertext using TenSEAL, and return the encrypted
                       result.

At no point does this process see a plaintext feature, a plaintext
prediction, or a secret key. Print statements below make that explicit so
it's obvious when you run it live.
"""
import base64
import json
import os
from string import Template

import numpy as np
import tenseal as ts
from flask import Flask, jsonify, request

app = Flask(__name__)

weights = np.load("model_weights.npy").tolist()
bias = float(np.load("model_bias.npy")[0])


def _optional(loader, *paths):
    """Advanced paths stay disabled rather than crashing the server if their
    artifacts were never generated (train_nn.py / train_model.py not run)."""
    if not all(os.path.exists(p) for p in paths):
        return None
    return loader(*paths)


# --- artifacts for the encrypted-PROBABILITY path (degree-7 poly sigmoid) ---
_proba = _optional(
    lambda w, b, c: {
        "weights": np.load(w).tolist(),
        "bias": float(np.load(b)[0]),
        "config": json.load(open(c)),
    },
    "he_model_weights.npy", "he_model_bias.npy", "he_sigmoid_config.json")

# --- artifacts for the encrypted NEURAL NET path (square activation) ---
_nn = _optional(
    lambda w1, b1, w2, b2: {
        "W1": np.load(w1), "b1": np.load(b1),
        "W2": np.load(w2), "b2": float(np.load(b2)[0]),
    },
    "nn_W1.npy", "nn_b1.npy", "nn_W2.npy", "nn_b2.npy")

# client_id -> deserialized public TenSEAL context
_contexts = {}


@app.route("/register", methods=["POST"])
def register():
    payload = request.get_json()
    client_id = payload["client_id"]
    context_bytes = base64.b64decode(payload["context"])

    context = ts.context_from(context_bytes)
    _contexts[client_id] = context

    print(f"[server] registered client '{client_id}' "
          f"({len(context_bytes)/1e6:.1f} MB public context, no secret key inside)", flush=True)
    return jsonify({"status": "registered"})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json()
    client_id = payload["client_id"]
    context = _contexts.get(client_id)
    if context is None:
        return jsonify({"error": "unknown client_id, call /register first"}), 400

    enc_vector_bytes = base64.b64decode(payload["vector"])
    enc_x = ts.ckks_vector_from(context, enc_vector_bytes)

    print(f"[server] received {len(enc_vector_bytes)} bytes of ciphertext from "
          f"'{client_id}' -- computing on it without ever decrypting it", flush=True)

    # The actual "inference": a homomorphic dot product with our (plaintext,
    # proprietary) model weights, plus bias. Every operation below runs on
    # ciphertext; enc_result is still encrypted.
    enc_result = enc_x.dot(weights) + bias

    result_bytes = enc_result.serialize()
    print(f"[server] returning {len(result_bytes)} bytes of ciphertext. "
          f"This process never saw the patient's data or the prediction.", flush=True)

    return jsonify({"result": base64.b64encode(result_bytes).decode("utf-8")})


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
    Batched version of /predict. The client packs many patients into ONE
    ciphertext PER FEATURE (CKKS's native SIMD slots hold one value per
    patient), instead of one ciphertext per patient. We score the whole
    batch with 30 plain-scalar multiplies and 29 ciphertext additions --
    no rotations needed, so this path works even without Galois keys.
    """
    payload = request.get_json()
    client_id = payload["client_id"]
    context = _contexts.get(client_id)
    if context is None:
        return jsonify({"error": "unknown client_id, call /register first"}), 400

    enc_features = [
        ts.ckks_vector_from(context, base64.b64decode(b))
        for b in payload["feature_vectors"]
    ]

    print(f"[server] received a BATCH of {len(enc_features)} feature-ciphertexts "
          f"from '{client_id}' -- scoring every patient in one homomorphic pass, "
          f"never decrypting any of it", flush=True)

    enc_scores = enc_features[0] * weights[0]
    for j in range(1, len(weights)):
        enc_scores += enc_features[j] * weights[j]
    enc_scores += bias

    result_bytes = enc_scores.serialize()
    print(f"[server] returning ONE ciphertext holding every patient's score.", flush=True)
    return jsonify({"result": base64.b64encode(result_bytes).decode("utf-8")})


@app.route("/predict_proba", methods=["POST"])
def predict_proba():
    """
    Encrypted probability, not just an encrypted score.

    /predict and /predict_batch stop at the logit and let the client apply the
    sigmoid after decrypting. This endpoint finishes the job under encryption
    by evaluating a degree-7 polynomial approximation of the sigmoid on the
    ciphertext, so what comes back is already a probability.

    The catch, and it is a real one: a polynomial only tracks the sigmoid
    inside the interval it was fitted on, so this path uses the separately
    trained, range-constrained model (see train_model.py / he_sigmoid.py).
    Running it against the unregularised weights would return values like
    -1e+06 where a probability belongs.

    Depth: 1 level for the dot product + 4 more for the degree-7 evaluation,
    which is why this needs the DEEP context from he_params.py.
    """
    if _proba is None:
        return jsonify({"error": "run train_model.py first"}), 503

    payload = request.get_json()
    context = _contexts.get(payload["client_id"])
    if context is None:
        return jsonify({"error": "unknown client_id, call /register first"}), 400

    enc_features = [
        ts.ckks_vector_from(context, base64.b64decode(b))
        for b in payload["feature_vectors"]
    ]

    w, b = _proba["weights"], _proba["bias"]
    enc_z = enc_features[0] * w[0]
    for j in range(1, len(w)):
        enc_z += enc_features[j] * w[j]
    enc_z += b

    print(f"[server] computing sigmoid ITSELF on ciphertext "
          f"(degree-{_proba['config']['degree']} polynomial, "
          f"fitted on +/-{_proba['config']['radius']:.0f})", flush=True)

    enc_prob = enc_z.polyval(_proba["config"]["coeffs"])

    print("[server] returning an encrypted PROBABILITY -- the sigmoid never "
          "touched plaintext", flush=True)
    return jsonify({"result": base64.b64encode(enc_prob.serialize()).decode("utf-8")})


@app.route("/predict_nn", methods=["POST"])
def predict_nn():
    """
    A whole neural network evaluated on ciphertext: 30 -> 4 -> 1 with a square
    activation (the only non-linearity CKKS computes natively).

    The square is the interesting line below: enc_h * enc_h is a
    ciphertext-by-ciphertext multiplication, unlike every other multiply in
    this project, which are ciphertext-by-plaintext. That is what costs the
    extra depth, and what makes this qualitatively harder than the linear
    model rather than just bigger.
    """
    if _nn is None:
        return jsonify({"error": "run train_nn.py first"}), 503

    payload = request.get_json()
    context = _contexts.get(payload["client_id"])
    if context is None:
        return jsonify({"error": "unknown client_id, call /register first"}), 400

    enc_features = [
        ts.ckks_vector_from(context, base64.b64decode(b))
        for b in payload["feature_vectors"]
    ]

    W1, b1, W2, b2 = _nn["W1"], _nn["b1"], _nn["W2"], _nn["b2"]
    n_features, hidden = W1.shape
    print(f"[server] evaluating a {n_features}->{hidden}->1 network on "
          f"ciphertext, square activation, still never decrypting", flush=True)

    enc_out = None
    for k in range(hidden):
        enc_h = enc_features[0] * float(W1[0, k])
        for j in range(1, n_features):
            enc_h += enc_features[j] * float(W1[j, k])
        enc_h += float(b1[k])

        enc_a = enc_h * enc_h          # ciphertext x ciphertext: the expensive one

        term = enc_a * float(W2[k])
        enc_out = term if enc_out is None else enc_out + term
    enc_out += b2

    print("[server] returning encrypted network output", flush=True)
    return jsonify({"result": base64.b64encode(enc_out.serialize()).decode("utf-8")})


INDEX_HTML = """<!doctype html>
<title>Homomorphic Inference Server</title>
<style>
  :root { color-scheme: light dark; }
  body { font: 15px/1.6 system-ui, -apple-system, Segoe UI, sans-serif;
         max-width: 760px; margin: 40px auto; padding: 0 20px; }
  h1 { font-size: 22px; margin-bottom: 4px; }
  .sub { color: #6b7280; margin-top: 0; }
  table { border-collapse: collapse; width: 100%; margin: 18px 0; }
  th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid #d1d5db;
           vertical-align: top; }
  th { font-weight: 600; }
  code { background: rgba(127,127,127,.16); padding: 1px 5px; border-radius: 4px;
         font-size: 13px; }
  .on  { color: #16a34a; font-weight: 600; }
  .off { color: #dc2626; font-weight: 600; }
  .note { background: rgba(127,127,127,.10); border-left: 3px solid #6b7280;
          padding: 10px 14px; margin: 22px 0; border-radius: 0 4px 4px 0; }
</style>
<h1>Homomorphic Inference Server</h1>
<p class="sub">Scores encrypted patient data without ever decrypting it.
This process holds no secret key.</p>

<div class="note">
  <strong>This is an API, not a website.</strong> Every prediction endpoint is
  POST-only and takes CKKS ciphertext, so there is nothing useful to click
  here. Drive it with the client scripts &mdash; e.g.
  <code>python client_nn.py</code> &mdash; and watch this server's terminal
  narrate what it is doing.
</div>

<h3>Endpoints</h3>
<table>
  <tr><th>Route</th><th>Method</th><th>Status</th><th>What it does</th></tr>
  <tr><td><code>/register</code></td><td>POST</td><td class="on">enabled</td>
      <td>Caches a client's <em>public</em> HE context. No secret key inside.</td></tr>
  <tr><td><code>/predict</code></td><td>POST</td><td class="on">enabled</td>
      <td>Scores one patient. Returns an encrypted logit.</td></tr>
  <tr><td><code>/predict_batch</code></td><td>POST</td><td class="on">enabled</td>
      <td>Scores a whole batch in one homomorphic pass (SIMD packing).</td></tr>
  <tr><td><code>/predict_proba</code></td><td>POST</td><td class="$proba_cls">$proba</td>
      <td>Applies a degree-7 polynomial sigmoid <em>on ciphertext</em>.
          Returns an encrypted probability.</td></tr>
  <tr><td><code>/predict_nn</code></td><td>POST</td><td class="$nn_cls">$nn</td>
      <td>Evaluates a 30&rarr;4&rarr;1 square-activation network on ciphertext.</td></tr>
  <tr><td><code>/v2/contexts/&lt;sha256&gt;</code></td><td>HEAD / PUT</td><td class="on">enabled</td>
      <td>Content-addressed key cache. A 35&nbsp;MB key bundle is uploaded once, ever.</td></tr>
  <tr><td><code>/v2/sessions</code></td><td>POST</td><td class="on">enabled</td>
      <td>Opens a session bound to an Ed25519 signing key.</td></tr>
  <tr><td><code>/v2/infer/&lt;kind&gt;</code></td><td>POST</td><td class="on">enabled</td>
      <td>Binary, signed, replay-protected inference. <code>kind</code> is
          <code>linear</code>, <code>proba</code> or <code>nn</code>.</td></tr>
  <tr><td><code>/health</code></td><td>GET</td><td class="on">enabled</td>
      <td>Machine-readable status. <a href="/health">View</a></td></tr>
</table>

<h3>Right now</h3>
<p>Model loaded: <strong>$n_weights weights</strong>, bias $bias
&nbsp;&middot;&nbsp; registered clients: <strong>$n_clients</strong></p>

<p class="sub">If an endpoint above reads <em>disabled</em>, its model artifacts
are missing &mdash; run <code>python train_model.py</code> and
<code>python train_nn.py</code>, then restart this server.</p>
"""


@app.route("/", methods=["GET"])
def index():
    """
    A browser landing page. Without this, visiting the server in a browser
    just returns a bare 404, which looks broken even though the API is fine.
    """
    return Template(INDEX_HTML).substitute(
        proba="enabled" if _proba else "disabled",
        proba_cls="on" if _proba else "off",
        nn="enabled" if _nn else "disabled",
        nn_cls="on" if _nn else "off",
        n_weights=len(weights),
        bias=f"{bias:.4f}",
        n_clients=len(_contexts),
    )


@app.route("/favicon.ico")
def favicon():
    return "", 204


@app.route("/health", methods=["GET"])
def health():
    """Which paths this server can actually serve, given the artifacts present."""
    return jsonify({
        "linear": True,
        "encrypted_probability": _proba is not None,
        "neural_net": _nn is not None,
        "registered_clients": len(_contexts),
    })


# v2: network-aware transport (binary frames, context cache, signed sessions).
# Registered alongside v1 so the original endpoints keep working unchanged.
from server_v2 import make_blueprint  # noqa: E402

app.register_blueprint(make_blueprint(weights, bias, _proba, _nn))


if __name__ == "__main__":
    print(f"Loaded model: {len(weights)} weights, bias={bias:.4f}")
    print(f"  /v2/* (binary, signed, cached): enabled")
    print(f"  /predict, /predict_batch      : enabled")
    print(f"  /predict_proba (poly sigmoid) : "
          f"{'enabled' if _proba else 'DISABLED (run train_model.py)'}")
    print(f"  /predict_nn (square-act net)  : "
          f"{'enabled' if _nn else 'DISABLED (run train_nn.py)'}")
    # cheroot, not app.run(): Flask's dev server closes the connection after
    # every response, so each request pays a fresh TCP (and TLS) handshake on a
    # real link -- which distorts every network measurement. See wsgi_serve.py.
    import wsgi_serve
    wsgi_serve.serve(app, "127.0.0.1", 5001)
