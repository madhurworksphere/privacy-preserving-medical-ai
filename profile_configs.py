"""
Step 1 of the adaptive controller: MEASURE every candidate configuration.

For each entry in he_configs.CONFIGS this builds real CKKS keys, encrypts the
114 held-out patients, runs the server's own compute path (server_v2._compute,
the code /v2/infer runs) on the ciphertexts, decrypts, and records:

    feasible        did it run at all (a chain too short for the model fails)
    accuracy        encrypted predictions vs the recorded diagnoses
    agreement       encrypted vs plaintext decisions, patient by patient
    max_error       largest |decrypted - plaintext| output
    sizes           public context, one ciphertext, one result (bytes)
    client costs    key generation, key loading, encryption and decryption
    server costs    context parsing, compute (per ciphertext or per request)
    cpu seconds     process CPU time for client and server work

Nothing here is estimated: every number in profile.json comes from running
the configuration. Timings are medians over REPEATS runs. The network is not
involved -- network costs depend on the link, and are predicted from these
sizes by the controller at run time.

    python profile_configs.py            # all configurations (~5-10 min)
    python profile_configs.py --quick    # one repeat
"""
import argparse
import json
import platform
import statistics
import sys
import time

import numpy as np
import tenseal as ts

import he_configs
import he_params
import server_v2

REPEATS = 3


def load_models():
    """The three models exactly as server.py loads them, plus the test set."""
    X = (np.load("X_test_raw.npy") - np.load("scaler_mean.npy")) / np.load("scaler_scale.npy")
    y = np.load("y_test.npy")
    weights, bias = np.load("model_weights.npy"), float(np.load("model_bias.npy")[0])
    proba = {"weights": np.load("he_model_weights.npy").tolist(),
             "bias": float(np.load("he_model_bias.npy")[0]),
             "config": json.load(open("he_sigmoid_config.json"))}
    nn = {"W1": np.load("nn_W1.npy"), "b1": np.load("nn_b1.npy"),
          "W2": np.load("nn_W2.npy"), "b2": float(np.load("nn_b2.npy")[0])}
    return X, y, weights, bias, proba, nn


def plaintext_output(model, X, weights, bias, proba, nn):
    """What each model returns without encryption, and its decision (1 = benign)."""
    if model == "linear":
        out = X @ weights + bias
        return out, (out >= 0).astype(int)
    if model == "proba":
        z = X @ np.array(proba["weights"]) + proba["bias"]
        out = np.polynomial.polynomial.polyval(z, proba["config"]["coeffs"])
        return out, (out >= 0.5).astype(int)
    h = X @ nn["W1"] + nn["b1"]
    out = (h * h) @ nn["W2"] + nn["b2"]
    return out, (out >= 0).astype(int)


def timed(fn):
    c0, t0 = time.process_time(), time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0, time.process_time() - c0


def profile_one(cfg, X, y, weights, bias, proba, nn, repeats):
    model, layout, params = cfg["model"], cfg["layout"], cfg["params"]
    galois = layout == "per_patient"
    n = len(X)
    rec = {"id": cfg["id"], "model": model, "layout": layout, "output": cfg["output"],
           "params": params, "modulus_bits": cfg["modulus_bits"],
           "security_bits": cfg["security_bits"]}

    try:
        ctx, keygen_s, _ = timed(lambda: he_params.make_context(params, galois=galois))
    except Exception as e:                       # SEAL rejects the parameters
        rec.update(feasible=False, reason=f"context: {type(e).__name__}: {e}"[:200])
        return rec

    public = ctx.serialize(save_secret_key=False)
    secret = ctx.serialize(save_secret_key=True)
    _, keyload_s, _ = timed(lambda: ts.context_from(secret))
    server_ctx, ingest_s, _ = timed(lambda: ts.context_from(public))

    rows = X if layout == "per_patient" else X.T          # 114 ciphertexts, or 30
    reference, ref_decision = plaintext_output(model, X, weights, bias, proba, nn)

    runs = []
    try:
        for _ in range(repeats):
            blobs, enc_s, enc_cpu = timed(
                lambda: [ts.ckks_vector(ctx, list(map(float, r))).serialize() for r in rows])

            def serve():
                enc = [ts.ckks_vector_from(server_ctx, b) for b in blobs]
                res = server_v2._compute(model, layout, enc, {"galois": galois},
                                         weights, bias, proba, nn)
                return [r.serialize() for r in res]
            results, srv_s, srv_cpu = timed(serve)

            def decrypt():
                vals = []
                for b in results:
                    v = ts.ckks_vector_from(ctx, b).decrypt()
                    vals.extend(v if layout == "per_patient" else v[:n])
                return np.array(vals)
            out, dec_s, dec_cpu = timed(decrypt)
            runs.append({"enc_s": enc_s, "enc_cpu": enc_cpu, "srv_s": srv_s, "srv_cpu": srv_cpu,
                         "dec_s": dec_s, "dec_cpu": dec_cpu, "out": out,
                         "ct_bytes": len(blobs[0]), "res_bytes": len(results[0]),
                         "n_ct": len(blobs), "n_res": len(results)})
    except Exception as e:                       # e.g. "scale out of bounds"
        rec.update(feasible=False, reason=f"compute: {type(e).__name__}: {e}"[:200],
                   keygen_s=keygen_s, public_bytes=len(public))
        return rec

    med = lambda k: statistics.median(r[k] for r in runs)
    out = runs[-1]["out"]
    decision = (out >= (0.5 if model == "proba" else 0)).astype(int)
    # The error DISTRIBUTION, not just its maximum. A decision flips when the
    # noise is larger than the distance from the decision boundary, so the
    # spread of the noise and the spread of the margins together say how safe a
    # configuration is -- and the run-time escalation rule needs a per-result
    # noise scale it can compare a margin against.
    errors = np.abs(out - reference)
    boundary = 0.5 if model == "proba" else 0.0
    margins = np.abs(reference - boundary)
    err_p99 = float(np.percentile(errors, 99))
    # Patients whose true margin is inside three times that noise: the ones
    # whose diagnosis this configuration could plausibly get wrong.
    unstable = float(np.mean(margins < 3 * err_p99))
    first = runs[0]
    # Per-ciphertext costs for per_patient (work scales with patients), per
    # request for per_feature (the 30 ciphertexts hold every patient at once).
    per = first["n_ct"] if layout == "per_patient" else 1
    rec.update(
        feasible=bool(np.all(np.isfinite(out))),
        accuracy=float((decision == y).mean()),
        plaintext_accuracy=float((ref_decision == y).mean()),
        agreement=float((decision == ref_decision).mean()),
        max_error=float(np.max(errors)),
        error_std=float(np.std(errors)), error_p99=err_p99,
        unstable_fraction=unstable,
        margin_p01=float(np.percentile(margins, 1)),
        public_bytes=len(public), ct_bytes=first["ct_bytes"], res_bytes=first["res_bytes"],
        keygen_s=keygen_s, keyload_s=keyload_s, ingest_s=ingest_s,
        enc_s_per_ct=med("enc_s") / first["n_ct"],
        dec_s_per_res=med("dec_s") / first["n_res"],
        srv_s=med("srv_s") / per,                 # per ciphertext (pp) or per request (pf)
        cpu_client_s=statistics.median(r["enc_cpu"] + r["dec_cpu"] for r in runs),
        cpu_server_s=med("srv_cpu"),
        profiled_patients=n, repeats=repeats,
    )
    if not rec["feasible"]:
        rec["reason"] = "non-finite output"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", help="profile only these configuration ids")
    a = ap.parse_args()
    repeats = 1 if a.quick else REPEATS

    X, y, weights, bias, proba, nn = load_models()
    ids = a.only or list(he_configs.CONFIGS)
    results = {}
    print(f"Profiling {len(ids)} configurations on {len(X)} patients, {repeats} repeat(s) each\n")
    hdr = f"{'configuration':<24}{'ok':>4}{'acc':>8}{'agree':>7}{'max err':>10}{'ctx MB':>8}" \
          f"{'ct KB':>8}{'enc ms':>8}{'srv ms':>9}{'dec ms':>8}"
    print(hdr); print("-" * len(hdr))
    for cid in ids:
        r = profile_one(he_configs.CONFIGS[cid], X, y, weights, bias, proba, nn, repeats)
        results[cid] = r
        if r["feasible"]:
            print(f"{cid:<24}{'yes':>4}{r['accuracy']*100:>7.2f}%{r['agreement']*100:>6.0f}%"
                  f"{r['max_error']:>10.1e}{r['public_bytes']/1e6:>8.2f}{r['ct_bytes']/1e3:>8.0f}"
                  f"{r['enc_s_per_ct']*1e3:>8.1f}{r['srv_s']*1e3:>9.1f}{r['dec_s_per_res']*1e3:>8.1f}",
                  flush=True)
        else:
            print(f"{cid:<24}{'no':>4}   {r['reason'][:70]}", flush=True)

    doc = {"machine": {"platform": platform.platform(), "processor": platform.processor(),
                       "python": sys.version.split()[0]},
           "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "units": {"srv_s": "seconds per ciphertext (per_patient) or per request (per_feature)"},
           "configs": results}
    if a.only:                                    # merge into an existing profile
        try:
            old = json.load(open("profile.json"))
            old["configs"].update(results)
            doc["configs"] = old["configs"]
        except (OSError, ValueError):
            pass
    with open("profile.json", "w") as f:
        json.dump(doc, f, indent=2)
    ok = sum(1 for r in results.values() if r["feasible"])
    print(f"\n{ok} of {len(results)} configurations feasible. Wrote profile.json")


if __name__ == "__main__":
    main()
