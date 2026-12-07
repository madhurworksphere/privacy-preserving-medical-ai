"""
A browser demonstration of the whole project, laid out as one document.

Terminal output is hard to read in front of an audience, so every part runs
from a button and shows its evidence on the page:

  1-2  One record: at the hospital -> on the wire -> at the server -> decrypted.
       A switch sends it without encryption, for comparison.
  3    The whole test set (114 patients) diagnosed in ONE encrypted request:
       accuracy, confusion matrix, agreement with plaintext, bytes, time.
  4    Five hospitals train a model together over TLS 1.3 and emulated WAN
       links, live, in plain / secure-aggregation / homomorphic mode. The page
       shows what hospital 1 computed next to what the coordinator received.
  5    A map of every other result and the script that reproduces it.

This process plays the HOSPITAL: it holds the secret key. The inference server
(server.py) is a separate process and never receives it.

    python server.py        (terminal 1)
    python demo_ui.py       (terminal 2)  ->  http://127.0.0.1:5006
"""
import base64
import json
import math
import os
import threading
import time
from collections import Counter

import numpy as np
import requests
from flask import Flask, Response, jsonify, request

import fl_benchmark
import fl_common
import he_params
import nn_model
import tls_util
import wire
import wsgi_serve
from fl_client import Hospital
from he_client_v2 import V2Client
from netem_proxy import NetemProxy

INFERENCE_SERVER = "http://127.0.0.1:5001"
PORT = 5006
N_PATIENTS = 12

app = Flask(__name__)

FEATURES = ["mean radius", "mean texture", "mean perimeter", "mean area",
            "mean smoothness", "mean compactness"]

_state = {"client": None}


def load():
    X_raw = np.load("X_test_raw.npy")
    return {
        "X_raw": X_raw,
        "y": np.load("y_test.npy"),
        "mean": np.load("scaler_mean.npy"),
        "scale": np.load("scaler_scale.npy"),
        "w": np.load("model_weights.npy"),
        "b": float(np.load("model_bias.npy")[0]),
    }


D = load()


def entropy(data):
    if not data:
        return 0.0
    counts = Counter(data)
    return -sum((c / len(data)) * math.log2(c / len(data)) for c in counts.values())


def hexdump(data, length=192):
    rows = []
    for off in range(0, min(length, len(data)), 16):
        chunk = data[off:off + 16]
        hexes = " ".join(f"{b:02x}" for b in chunk).ljust(47)
        text = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        rows.append(f"{off:06x}  {hexes}  {text}")
    return "\n".join(rows)


def client():
    """One HE session, reused: the 35 MB key upload should happen once."""
    if _state["client"] is None:
        c = V2Client(INFERENCE_SERVER, "per_patient", params=he_params.SHALLOW)
        c.connect()
        _state["client"] = c
    return _state["client"]


@app.route("/api/patients")
def patients():
    out = []
    for i in range(N_PATIENTS):
        out.append({"index": i,
                    "label": "benign" if D["y"][i] == 1 else "malignant",
                    "summary": f"patient {i}: radius {D['X_raw'][i][0]:.2f}, "
                               f"texture {D['X_raw'][i][1]:.2f}"})
    return jsonify(out)


@app.route("/api/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True, silent=True) or {}
    idx = int(body.get("patient", 0)) % len(D["X_raw"])
    encrypt = bool(body.get("encrypt", True))

    raw = D["X_raw"][idx]
    scaled = (raw - D["mean"]) / D["scale"]
    plain_score = float(np.dot(scaled, D["w"]) + D["b"])
    truth = "benign" if D["y"][idx] == 1 else "malignant"

    result = {
        "patient": idx,
        "true_label": truth,
        "features": [{"name": n, "value": float(v)} for n, v in zip(FEATURES, raw)],
        "n_features": len(raw),
        "plain_score": plain_score,
        "plain_probability": 1 / (1 + math.exp(-plain_score)),
    }

    if not encrypt:
        # What an ordinary medical app puts on the wire.
        body_bytes = json.dumps({"patient_id": f"P-{idx:04d}",
                                 "features": raw.tolist()}).encode()
        t0 = time.perf_counter()
        requests.post(f"{INFERENCE_SERVER}/v2/probe", data=body_bytes,
                      headers={"Content-Type": "application/json"}, timeout=30)
        elapsed = (time.perf_counter() - t0) * 1000
        result.update({
            "encrypted": False,
            "wire_bytes": len(body_bytes),
            "wire_preview": hexdump(body_bytes),
            "wire_entropy": entropy(body_bytes),
            "server_sees": body_bytes.decode("utf-8", errors="replace")[:400],
            "values_visible": len(raw),
            "score": plain_score,
            "probability": 1 / (1 + math.exp(-plain_score)),
            "ms": elapsed,
        })
        return jsonify(result)

    c = client()
    t0 = time.perf_counter()
    blobs = c.encrypt([scaled])
    t_encrypt = (time.perf_counter() - t0) * 1000
    frame = c.signed_frame(blobs)

    t0 = time.perf_counter()
    out, compute_s = c.infer("linear", blobs)
    t_round = (time.perf_counter() - t0) * 1000
    score = c.decrypt(out)[0]

    # Would an eavesdropper find the patient's numbers in that frame?
    visible = sum(1 for v in raw
                  if f"{v}".encode() in frame or np.float64(v).tobytes() in frame)

    result.update({
        "encrypted": True,
        "wire_bytes": len(frame),
        "wire_preview": hexdump(frame[frame.find(b"\x00\x01\x00") if frame.find(b"\x00\x01\x00") > 0 else 0:]),
        "wire_entropy": entropy(frame),
        "server_sees": f"{len(blobs[0]):,} bytes of CKKS ciphertext. No key to open it.",
        "values_visible": visible,
        "score": float(score),
        "probability": 1 / (1 + math.exp(-float(score))),
        "ms": t_encrypt + t_round,
        "encrypt_ms": t_encrypt,
        "server_compute_ms": compute_s * 1000,
        "error_vs_plain": abs(float(score) - plain_score),
    })
    return jsonify(result)



# =========================================================================
#  Section 3: the whole test set in one encrypted request
# =========================================================================
def batch_client():
    """Batched layout: one ciphertext per feature, all patients in its slots."""
    if _state.get("batch") is None:
        c = V2Client(INFERENCE_SERVER, "per_feature", params=he_params.SHALLOW)
        c.connect()
        _state["batch"] = c
    return _state["batch"]


@app.route("/api/batch", methods=["POST"])
def batch():
    X_raw, y = D["X_raw"], D["y"]
    n = len(X_raw)
    scaled = (X_raw - D["mean"]) / D["scale"]
    plain = scaled @ D["w"] + D["b"]

    c = batch_client()
    t0 = time.perf_counter()
    blobs = c.encrypt(scaled.T)                       # 30 ciphertexts, n slots each
    t_encrypt = time.perf_counter() - t0
    t0 = time.perf_counter()
    out, compute_s = c.infer("linear", blobs)
    t_round = time.perf_counter() - t0
    t0 = time.perf_counter()
    enc = np.array(c.decrypt(out, n=n))
    t_decrypt = time.perf_counter() - t0

    # label 1 = benign in this dataset; "positive" below means malignant
    pred_benign = enc >= 0
    truth_benign = y == 1
    tp = int(np.sum(~pred_benign & ~truth_benign))
    tn = int(np.sum(pred_benign & truth_benign))
    fp = int(np.sum(~pred_benign & truth_benign))
    fn = int(np.sum(pred_benign & ~truth_benign))

    frame = c.last_request_bytes
    return jsonify({
        "n": n,
        "accuracy_encrypted": float(np.mean(pred_benign == truth_benign)),
        "accuracy_plain": float(np.mean((plain >= 0) == truth_benign)),
        "agreement": float(np.mean(pred_benign == (plain >= 0))),
        "max_error": float(np.max(np.abs(enc - plain))),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "ciphertexts": len(blobs),
        "request_bytes": frame,
        "encrypt_ms": t_encrypt * 1000,
        "round_ms": t_round * 1000,
        "server_compute_ms": compute_s * 1000,
        "decrypt_ms": t_decrypt * 1000,
        "rows": [{"i": i, "truth": "benign" if truth_benign[i] else "malignant",
                  "p": float(1 / (1 + math.exp(-enc[i]))),
                  "pred": "benign" if pred_benign[i] else "malignant",
                  "err": float(abs(enc[i] - plain[i]))} for i in range(n)],
    })


# =========================================================================
#  Section 4: federated training across five hospitals, live
# =========================================================================
FL_HOSPITALS = 5
_fl = {"status": "idle"}
_fl_lock = threading.Lock()
_fl_baseline = {}


def fl_baselines(Xtr, ytr, Xte, yte, parts):
    """Each hospital alone, and everything pooled: computed once, then cached."""
    if not _fl_baseline:
        rows = []
        for k, idx in enumerate(parts, start=1):
            p = nn_model.train(fl_common.initial_model(), Xtr[idx], ytr[idx], 1000)
            rows.append({"id": k, "patients": int(len(idx)),
                         "benign_pct": float(ytr[idx].mean() * 100) if len(idx) else 0.0,
                         "link": fl_benchmark.HETERO_LINKS[k - 1][0],
                         "rtt": fl_benchmark.HETERO_LINKS[k - 1][1],
                         "up": fl_benchmark.HETERO_LINKS[k - 1][2],
                         "alone": nn_model.accuracy(p, Xte, yte)})
        _fl_baseline["hospitals"] = rows
        _fl_baseline["central"] = nn_model.accuracy(
            nn_model.train(fl_common.initial_model(), Xtr, ytr, 1000), Xte, yte)
    return _fl_baseline


class DemoHospital(Hospital):
    """A normal hospital that also keeps a copy of what it computed and of the
    exact request body it sent, so the page can put the two side by side."""
    sink = None

    def run_round(self, r):
        self._round = r
        return super().run_round(r)

    def local_update(self):
        vec = super().local_update()
        self.sink["updates"].setdefault(self._round, {})[self.cid] = vec.copy()
        return vec

    def _post(self, path, body, content_type):
        if path.endswith(("/plain", "/submit", "/he_submit")):
            self.sink["sent"].setdefault(self._round, {})[self.cid] = body
        return super()._post(path, body, content_type)


def describe_sent(mode, vec, body):
    """What the coordinator received from one hospital, made readable."""
    shown = 6
    visible = sum(1 for v in vec[:-1] if repr(float(v)).encode() in body)
    doc = {"mode": mode, "true": [float(v) for v in vec[:shown]], "length": int(len(vec)),
           "bytes": len(body), "entropy": entropy(body), "visible": visible}
    if mode == "plain":
        doc["received"] = [float(v) for v in json.loads(body)["update"][:shown]]
        doc["preview"] = body[:420].decode("utf-8", errors="replace")
    elif mode == "secagg":
        masked = np.frombuffer(base64.b64decode(json.loads(body)["masked"]), dtype=np.uint64)
        doc["received"] = [str(int(v)) for v in masked[:shown]]
        doc["preview"] = hexdump(base64.b64decode(json.loads(body)["masked"]), 112)
    else:
        _, blobs = wire.unpack(body)
        doc["received"] = None
        doc["ciphertext_bytes"] = len(blobs[0])
        doc["preview"] = hexdump(blobs[0][64:], 112)
    return doc


def fl_worker(mode, rounds):
    proc = log = None
    proxies = []
    try:
        Xtr, ytr, Xte, yte = fl_common.load_split()
        parts = fl_common.partition(ytr, FL_HOSPITALS)
        _fl["phase"] = "measuring each hospital alone"
        base = fl_baselines(Xtr, ytr, Xte, yte, parts)
        _fl.update(hospitals=base["hospitals"], central=base["central"])

        _fl["phase"] = "issuing identity keys and starting the TLS 1.3 coordinator"
        fl_common.create_consortium(FL_HOSPITALS)
        _, pubs = fl_common.load_registry()
        with open(os.path.join(fl_common.KEYS_DIR, "consortium.he.secret"), "rb") as f:
            he_secret = f.read()
        ca = tls_util.ensure_certs()[0]
        proc, port, log = fl_benchmark.start_server(mode, 30, f"demo_{mode}")

        sink = {"updates": {}, "sent": {}}
        DemoHospital.sink = sink
        hospitals = []
        for k, (_, rtt, up, down) in enumerate(fl_benchmark.HETERO_LINKS, start=1):
            proxy = NetemProxy(listen_port=fl_benchmark.next_port(), target_port=port,
                               rtt_ms=rtt, up_mbps=up, down_mbps=down).start()
            proxies.append(proxy)
            idx = parts[k - 1]
            hospitals.append(DemoHospital(
                k, fl_common.load_identity(k), pubs, Xtr[idx], ytr[idx],
                f"https://127.0.0.1:{proxy.listen_port}", ca, mode,
                fl_benchmark.THRESHOLD, he_secret=he_secret))

        _fl["phase"] = "training"
        t0 = time.perf_counter()
        threads = [threading.Thread(target=h.run, args=(rounds,), daemon=True)
                   for h in hospitals]
        for t in threads:
            t.start()

        done = 0
        while done < rounds:
            finished = min(len(h.log) for h in hospitals)
            while done < finished:
                entry = next((e for h in hospitals for e in h.log[done:done + 1]
                              if e["status"] == "ok"), None)
                if entry is not None:
                    model = entry["model"]
                    ups = sink["updates"].get(done, {})
                    total = np.sum(list(ups.values()), axis=0)
                    expected = total[:-1] / total[-1]
                    _fl["curve"].append(nn_model.accuracy(nn_model.unflatten(model), Xte, yte))
                    _fl["exactness"].append(float(np.max(np.abs(model - expected))))
                    _fl["seconds"].append(max(e["seconds"] for h in hospitals
                                              for e in h.log[done:done + 1]))
                    if 1 in ups and 1 in sink["sent"].get(done, {}):
                        _fl["sent"] = describe_sent(mode, ups[1], sink["sent"][done][1])
                        _fl["sent"]["round"] = done + 1
                done += 1
                _fl["round"] = done
                _fl["bytes_up"] = [p.bytes_up[0] for p in proxies]
                _fl["bytes_down"] = [p.bytes_down[0] for p in proxies]
            if not any(t.is_alive() for t in threads) and min(len(h.log) for h in hospitals) <= done:
                break
            time.sleep(0.25)
        for t in threads:
            t.join(timeout=60)
        _fl.update(status="done", phase="finished", wall=time.perf_counter() - t0,
                   bytes_up=[p.bytes_up[0] for p in proxies],
                   bytes_down=[p.bytes_down[0] for p in proxies])
    except Exception as e:                                    # shown on the page
        _fl.update(status="error", error=f"{type(e).__name__}: {e}")
    finally:
        for p in proxies:
            p.stop()
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
        if log is not None:
            log.close()


@app.route("/api/fl/start", methods=["POST"])
def fl_start():
    body = request.get_json(force=True, silent=True) or {}
    mode = body.get("mode", "secagg")
    if mode not in ("plain", "secagg", "he"):
        return jsonify({"error": "unknown mode"}), 400
    rounds = max(1, min(int(body.get("rounds", 10)), 30))
    with _fl_lock:
        if _fl.get("status") == "running":
            return jsonify({"error": "a training run is already in progress"}), 409
        _fl.clear()
        _fl.update(status="running", mode=mode, rounds=rounds, round=0, curve=[],
                   exactness=[], seconds=[], sent=None, phase="starting")
    threading.Thread(target=fl_worker, args=(mode, rounds), daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/fl/progress")
def fl_progress():
    return jsonify(_fl)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Privacy-Preserving Medical AI &mdash; Live Demonstration</title>
<style>
/* ------------------------------------------------------------------
   Typography follows a LaTeX article. Computer Modern / Latin Modern is
   used when the machine has it (a TeX installation puts it there);
   otherwise the stack falls back through the serif faces that ship with
   Windows and macOS. No web fonts are fetched, so the page renders the
   same with no network -- which matters for an offline demonstration.
   ------------------------------------------------------------------ */
:root {
  --paper:#fdfdfb; --ink:#1a1a1a; --rule:#1a1a1a; --faint:#e3e1dc;
  --muted:#565656; --accent:#7a1f1f; --good:#1d5e2f; --bad:#8c1c13;
  --serif: "Latin Modern Roman","CMU Serif","Computer Modern Roman",
           "Nimbus Roman No9 L", Georgia, "Times New Roman", Times, serif;
  --mono: "Latin Modern Mono","CMU Typewriter Text","DejaVu Sans Mono",
          Consolas, "Courier New", monospace;
}
* { box-sizing:border-box; }
html { background:#eceae5; }
body { margin:0; padding:34px 16px 60px; font-family:var(--serif); color:var(--ink);
       font-size:11.6pt; line-height:1.52; }
.paper { max-width:880px; margin:0 auto; background:var(--paper); padding:52px 62px 46px;
         box-shadow:0 1px 3px rgba(0,0,0,.16); }

/* title block */
.titleblock { text-align:center; margin-bottom:26px; }
.titleblock h1 { font-size:19.5pt; font-weight:normal; margin:0 0 6px; line-height:1.25; }
.titleblock .authors { font-size:11.5pt; margin:10px 0 2px; }
.titleblock .affil { font-size:10pt; font-style:italic; color:var(--muted); margin:0; }
.titleblock .date { font-size:10pt; margin-top:8px; }
.titleblock p { text-align:center; }   /* beats the justified default below */
.abstract { margin:22px 44px 30px; font-size:10.4pt; line-height:1.5; text-align:justify; }
.abstract .h { text-align:center; font-variant:small-caps; letter-spacing:.06em;
               margin-bottom:6px; font-size:10.5pt; }

h2 { font-size:12.6pt; font-weight:bold; margin:26px 0 8px; }
h3 { font-size:11.4pt; font-weight:bold; margin:18px 0 6px; font-style:italic; }
p { margin:0 0 9px; text-align:justify; }
p + p { text-indent:1.4em; }
.small { font-size:9.8pt; color:var(--muted); }
em.term { font-style:italic; }
hr.rule { border:0; border-top:1px solid var(--rule); margin:16px 0; }

/* control panel, kept deliberately plain */
.controls { border:1px solid var(--faint); background:#f6f4ef; padding:13px 16px;
            margin:18px 0 6px; display:flex; gap:16px; align-items:center;
            flex-wrap:wrap; font-size:10.4pt; }
select { font-family:var(--serif); font-size:10.4pt; padding:4px 7px;
         border:1px solid #b9b5ad; background:#fff; }
button { font-family:var(--serif); font-size:10.6pt; padding:5px 18px; cursor:pointer;
         border:1px solid var(--rule); background:var(--ink); color:var(--paper); }
button:disabled { opacity:.45; cursor:default; }
label.chk { display:flex; align-items:center; gap:6px; }
.status { font-style:italic; color:var(--muted); }

/* tables in booktabs style: horizontal rules only */
table { width:100%; border-collapse:collapse; margin:6px 0 4px; font-size:10.5pt; }
table.tabular th { font-weight:normal; font-style:italic; text-align:left;
                   padding:4px 8px; border-bottom:.5pt solid var(--rule); }
table.tabular td { padding:3px 8px; }
table.tabular thead tr:first-child th { border-top:1pt solid var(--rule); }
table.tabular tbody tr:last-child td { border-bottom:1pt solid var(--rule); }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
caption, .caption { caption-side:bottom; font-size:9.8pt; text-align:left;
                    padding-top:6px; color:var(--ink); }
.caption b { font-weight:bold; }

/* the four stages */
.stages { display:grid; grid-template-columns:1fr 1fr; gap:0; margin:14px 0 4px;
          border:1pt solid var(--rule); }
.stage { padding:14px 16px; border-right:.5pt solid var(--faint);
         border-bottom:.5pt solid var(--faint); min-height:186px;
         /* grid items default to min-width:auto, so one long unbroken line of
            captured JSON would stretch the column and break the layout */
         min-width:0; overflow:hidden; }
.stage:nth-child(2n) { border-right:none; }
.stage:nth-child(n+3) { border-bottom:none; }
.stage h4 { margin:0 0 8px; font-size:10.2pt; font-variant:small-caps;
            letter-spacing:.05em; font-weight:normal; color:var(--muted); }
.stage h4 span { font-style:normal; color:var(--ink); font-variant:normal;
                 font-weight:bold; margin-right:6px; }
pre { font-family:var(--mono); font-size:8.4pt; line-height:1.36; margin:8px 0 0;
      white-space:pre; overflow-x:auto; color:#2b2b2b; max-width:100%; }
.verdict { font-size:10.2pt; font-style:italic; }
.verdict.safe { color:var(--good); }
.verdict.exposed { color:var(--bad); }
.headline { font-size:21pt; margin:4px 0 2px; }
.mathline { font-family:var(--serif); font-style:italic; font-size:11pt; margin:6px 0; }

/* observation box, in the style of a remark environment */
.remark { border-left:2pt solid var(--rule); padding:2px 0 2px 14px; margin:14px 0;
          font-size:10.4pt; }
.remark b { font-style:italic; }

.twocol { display:grid; grid-template-columns:1fr 1.25fr; gap:26px; margin-top:16px; }
.twocol > div { min-width:0; }
.scrollbox { max-height:248px; overflow-y:auto; border-top:1pt solid var(--rule);
             border-bottom:1pt solid var(--rule); }
.scrollbox table.tabular thead th { position:sticky; top:0; background:var(--paper); }
.scrollbox table.tabular thead tr:first-child th { border-top:none; }
.scrollbox table.tabular tbody tr:last-child td { border-bottom:none; }
table.confusion td.num { font-size:15pt; }
tr.miss td { color:var(--bad); }
.code { font-family:var(--mono); font-size:9pt; }
.figure { margin:14px 0 2px; border-top:1pt solid var(--rule); border-bottom:1pt solid var(--rule);
          padding:8px 0; }
.figure svg { width:100%; height:auto; display:block; font-family:var(--serif); }
.stages.two .stage:nth-child(n) { border-bottom:none; min-height:210px; }
.numlist { font-family:var(--mono); font-size:9pt; margin:6px 0; line-height:1.5; }
@media (max-width:820px){ .twocol{grid-template-columns:1fr;} }


footer { margin-top:30px; border-top:.5pt solid var(--faint); padding-top:10px;
         font-size:9.4pt; color:var(--muted); }
sup.fn { font-size:8pt; vertical-align:super; }

@media (max-width:820px){ .paper{padding:30px 22px;} .stages{grid-template-columns:1fr;}
  .stage{border-right:none;} .abstract{margin:18px 0 24px;} }
@media print { html,body{background:#fff;} .paper{box-shadow:none; padding:0;}
  .controls{display:none;} }
</style></head><body>
<div class="paper">

<div class="titleblock">
  <h1>Privacy-Preserving Medical AI over the Network:<br>Encrypted Inference and Federated Training</h1>
  <p class="authors">A Live Demonstration</p>
  <p class="affil">CKKS homomorphic encryption &middot; secure aggregation &middot; TLS&nbsp;1.3 &middot; Wisconsin Breast Cancer dataset</p>
  <p class="date" id="date"></p>
</div>

<div class="abstract">
  <div class="h">Abstract</div>
  <p>This page acts as the <em class="term">hospital</em>: it holds the only secret
  key. A diagnostic model runs on a separate server process which receives
  patient measurements in encrypted form, computes on the ciphertext, and
  returns an encrypted result it cannot itself read. Section&nbsp;1 follows a
  single record byte by byte; Section&nbsp;3 diagnoses the entire held-out test
  set of 114 patients in one encrypted request; Section&nbsp;4 has five
  hospitals with very different patient populations train a shared model
  without any of them disclosing a record, and shows what the coordinating
  server actually receives. Section&nbsp;5 lists every further result and the
  program that reproduces it.</p>
</div>

<hr class="rule">


<div class="controls">
  <label class="chk" for="patient">Patient record:</label>
  <select id="patient"></select>
  <label class="chk"><input type="checkbox" id="encrypt" checked> encrypt before transmission</label>
  <button id="go">Transmit</button>
  <span class="status" id="status"></span>
</div>

<h2>1.&nbsp;&nbsp;A Single Record in Transit</h2>
<p id="intro" class="small">Select a record and press <em>Transmit</em>. The four
stages record what leaves the hospital, what travels over the connection, what
the server is able to observe, and what returns.</p>

<div class="stages">
  <div class="stage"><h4><span>I.</span> At the hospital &mdash; plaintext</h4>
    <div id="p1" class="small"><em>Awaiting transmission.</em></div></div>
  <div class="stage"><h4><span>II.</span> On the wire</h4>
    <div id="p2" class="small"><em>Awaiting transmission.</em></div></div>
  <div class="stage"><h4><span>III.</span> At the server</h4>
    <div id="p3" class="small"><em>Awaiting transmission.</em></div></div>
  <div class="stage"><h4><span>IV.</span> Returned and decrypted</h4>
    <div id="p4" class="small"><em>Awaiting transmission.</em></div></div>
</div>
<div class="caption"><b>Figure 1:</b> The four stages of a single encrypted
prediction. Stage&nbsp;II is the only point at which an eavesdropper on the
network can observe anything; stage&nbsp;III is what the server itself holds.</div>

<h2>2.&nbsp;&nbsp;Measurements</h2>
<table class="tabular" id="metrics">
  <thead><tr><th>Quantity</th><th class="num">Value</th><th>Notes</th></tr></thead>
  <tbody><tr><td colspan="3"><em class="small">No transmission recorded yet.</em></td></tr></tbody>
</table>
<div class="caption"><b>Table 1:</b> Quantities recorded for the transmission
shown in Figure&nbsp;1.</div>

<div class="remark" id="remark">
  <b>Remark.</b> Homomorphic encryption conceals the <em>contents</em> of the
  transmission, not its existence: an observer still learns that a request took
  place, when, and how large it was. The federated training server in this
  project additionally uses TLS&nbsp;1.3, which conceals that metadata as well.
</div>

<h2>3.&nbsp;&nbsp;The Whole Test Set in One Encrypted Request</h2>
<p>Section&nbsp;1 sends one record so that its bytes can be followed. In use,
a hospital scores many patients at once. The CKKS scheme packs up to 4096 numbers
into a single ciphertext, so the batched layout encrypts each of the thirty
measurements as one ciphertext holding that measurement for <em>every</em>
patient. The server evaluates the model on all 114 held-out patients in one
computation and never sees any of them.</p>

<div class="controls">
  <button id="batchgo">Diagnose all 114 patients (encrypted)</button>
  <span class="status" id="batchstatus"></span>
</div>

<table class="tabular" id="batchmetrics">
  <thead><tr><th>Quantity</th><th class="num">Value</th><th>Notes</th></tr></thead>
  <tbody><tr><td colspan="3"><em class="small">Not yet run.</em></td></tr></tbody>
</table>
<div class="caption"><b>Table 2:</b> Encrypted diagnosis of the complete test
set, compared against the same model evaluated on unencrypted data.</div>

<div class="twocol" id="batchdetail" hidden>
  <div>
    <table class="tabular confusion">
      <thead><tr><th></th><th class="num">predicted malignant</th><th class="num">predicted benign</th></tr></thead>
      <tbody>
        <tr><td>recorded malignant</td><td class="num" id="cm_tp"></td><td class="num" id="cm_fn"></td></tr>
        <tr><td>recorded benign</td><td class="num" id="cm_fp"></td><td class="num" id="cm_tn"></td></tr>
      </tbody>
    </table>
    <div class="caption"><b>Table 3:</b> Confusion matrix of the encrypted
    predictions. Diagonal entries are correct; a false negative (top right)
    is a missed cancer.</div>
  </div>
  <div>
    <div class="scrollbox"><table class="tabular" id="batchrows">
      <thead><tr><th>Record</th><th>Recorded</th><th>Predicted</th><th class="num">P(benign)</th><th class="num">CKKS error</th></tr></thead>
      <tbody></tbody></table></div>
    <div class="caption"><b>Table 4:</b> Every patient. Rows in red are the
    model's mistakes, which are identical with and without encryption.</div>
  </div>
</div>

<h2>4.&nbsp;&nbsp;Training Without Sharing Data</h2>
<p>A model must first be trained, and no single hospital has enough patients.
Here five hospitals, each holding a different and deliberately uneven slice of
the training data, train one shared neural network. Each runs in its own
thread, reaches the coordinator over <em>TLS&nbsp;1.3</em>, signs every message
with its own <em>Ed25519</em> key, and connects through its own emulated network
link (fibre, broadband or mobile). Patient records never leave the hospital;
only model updates travel, and how much of an update the coordinator can read
depends on the mode.</p>

<table class="tabular" id="hosptable">
  <thead><tr><th>Hospital</th><th class="num">Patients</th><th class="num">Benign</th><th>Network link</th><th class="num">Accuracy alone</th></tr></thead>
  <tbody><tr><td colspan="5"><em class="small">Filled in when training starts.</em></td></tr></tbody>
</table>
<div class="caption"><b>Table 5:</b> The participating hospitals. &ldquo;Accuracy
alone&rdquo; is what each would reach training only on its own patients.</div>

<div class="controls">
  <label class="chk" for="flmode">Aggregation mode:</label>
  <select id="flmode">
    <option value="secagg">secure aggregation (masked updates)</option>
    <option value="he">homomorphic (encrypted updates)</option>
    <option value="plain">plain (no protection, for comparison)</option>
  </select>
  <label class="chk" for="flrounds">Rounds:</label>
  <select id="flrounds"><option>5</option><option selected>10</option><option>20</option></select>
  <button id="flgo">Start training</button>
  <span class="status" id="flstatus"></span>
</div>

<div class="figure">
  <svg id="flchart" viewBox="0 0 640 250" preserveAspectRatio="xMidYMid meet"></svg>
</div>
<div class="caption"><b>Figure 2:</b> Test accuracy of the shared model after each
round (solid), against training on all data pooled centrally, which privacy
forbids (dashed), and the smallest hospital training alone (dotted).</div>

<h3>What hospital 1 computed, and what the coordinator received</h3>
<div class="stages two" id="flsent">
  <div class="stage"><h4><span>A.</span> Inside hospital 1</h4>
    <div id="fl_a" class="small"><em>Awaiting the first round.</em></div></div>
  <div class="stage"><h4><span>B.</span> Received by the coordinator</h4>
    <div id="fl_b" class="small"><em>Awaiting the first round.</em></div></div>
</div>
<div class="caption"><b>Figure 3:</b> The first numbers of hospital 1's model
update, beside the exact request body the coordinator received for the same
round.</div>

<table class="tabular" id="flmetrics">
  <thead><tr><th>Quantity</th><th class="num">Value</th><th>Notes</th></tr></thead>
  <tbody><tr><td colspan="3"><em class="small">Not yet run.</em></td></tr></tbody>
</table>
<div class="caption"><b>Table 6:</b> Measurements of the training run.</div>

<h2>5.&nbsp;&nbsp;The Remaining Results</h2>
<p>The remaining experiments take minutes, or deliberately attack the system,
and are run from the command line. Each writes its own evidence.</p>
<table class="tabular">
  <thead><tr><th>Question</th><th>Program</th><th>Measured result</th></tr></thead>
  <tbody>
    <tr><td>Is the traffic really unreadable?</td><td class="code">wiretap.py</td><td>30 of 30 values visible in plain HTTP; 0 of 30 encrypted; decoy control 0 of 30</td></tr>
    <tr><td>Can a server holding the ciphertext break it?</td><td class="code">attacker_demo.py</td><td>all four attacks fail; 7.97 of 8 bits per byte</td></tr>
    <tr><td>Can a neural network run on ciphertext?</td><td class="code">client_nn.py</td><td>100% agreement with plaintext</td></tr>
    <tr><td>Can the server return a probability, not a score?</td><td class="code">client_proba.py</td><td>yes, via a degree-7 polynomial; accuracy 98.25% &rarr; 95.61%</td></tr>
    <tr><td>Do two hospitals on one server stay separate?</td><td class="code">multi_tenant_demo.py</td><td>the wrong key decrypts to noise (~10<sup>19</sup>)</td></tr>
    <tr><td>Which layout is faster on a real network?</td><td class="code">adaptive_client.py<br>network_benchmark.py</td><td>chosen correctly in 18 of 18 scenarios; 1.7% median prediction error</td></tr>
    <tr><td>Why must updates be protected at all?</td><td class="code">fl_leakage_demo.py</td><td>one plain update reveals a patient's record exactly</td></tr>
    <tr><td>Does training survive hospitals crashing?</td><td class="code">fl_benchmark.py</td><td>crashes at three different phases; training completes</td></tr>
    <tr><td>Is the accuracy a lucky split?</td><td class="code">fl_seeds.py</td><td>97.26% &plusmn; 0.81 over 8 splits</td></tr>
    <tr><td>Does the final model leak individuals?</td><td class="code">fl_dp_benchmark.py</td><td>differential privacy: attack 60% &rarr; chance; costs accuracy at 5 hospitals</td></tr>
    <tr><td>Can one hospital decrypt alone?</td><td class="code">he_keyshare_demo.py</td><td>two shares refused, three decrypt, a forged share rejected</td></tr>
    <tr><td>What if a hospital is malicious?</td><td class="code">poisoning_demo.py</td><td>label flip 96.5% &rarr; 36.8%; clipping restores 86.0%</td></tr>
    <tr><td>Does the model remember its patients?</td><td class="code">membership_inference.py</td><td>AUC 0.50&ndash;0.53: no measurable signal</td></tr>
    <tr><td>Is all of this tested?</td><td class="code">pytest tests</td><td>113 tests pass</td></tr>
  </tbody>
</table>
<div class="caption"><b>Table 7:</b> Every further result. Run any of them with
<span class="code">run.bat &lt;program&gt;</span>.</div>

<h2>6.&nbsp;&nbsp;Method</h2>
<p>The model is a logistic regression over thirty standardised measurements.
Its output is a weighted sum, which the CKKS scheme can evaluate on ciphertext
because it consists only of additions and multiplications:</p>
<p class="mathline" style="text-align:center">
  score&nbsp;=&nbsp;w<sub>1</sub>x<sub>1</sub>&nbsp;+&nbsp;w<sub>2</sub>x<sub>2</sub>
  &nbsp;+&nbsp;&middot;&middot;&middot;&nbsp;+&nbsp;w<sub>30</sub>x<sub>30</sub>&nbsp;+&nbsp;b
</p>
<p>The hospital scales its measurements using published dataset statistics,
encrypts them, and transmits only ciphertext. The server multiplies and adds
that ciphertext against its model weights and returns the encrypted score. The
sigmoid is applied here, after decryption, on a value that by then belongs to
the hospital.<sup class="fn">1</sup></p>

<footer>
  <sup class="fn">1</sup>&nbsp;The sigmoid can also be evaluated on the server
  under encryption, using a degree-7 polynomial approximation; see
  <span style="font-family:var(--mono);font-size:8.8pt">client_proba.py</span>.
  Doing so costs accuracy, because the model must be constrained so its output
  stays within the interval where the approximation is faithful.
  <br><br>
  Security rests on the hardness of Ring-LWE, established in the CKKS design
  papers. The demonstration on this page is evidence of operational safety, not
  a proof of security.
</footer>
</div>

<script>
const $ = id => document.getElementById(id);
$("date").textContent = new Date().toLocaleDateString(undefined,
  {year:"numeric", month:"long", day:"numeric"});

fetch("/api/patients").then(r => r.json()).then(list => {
  $("patient").innerHTML = list.map(p =>
    `<option value="${p.index}">Record ${p.index} &mdash; radius ${p.summary.split("radius ")[1]}`
    + ` (${p.label})</option>`).join("");
});

const fmt = n => n.toLocaleString();

$("go").onclick = async () => {
  const encrypt = $("encrypt").checked;
  $("go").disabled = true;
  $("status").textContent = encrypt ? "encrypting and transmitting\u2026" : "transmitting in the clear\u2026";
  const r = await fetch("/api/predict", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({patient:+$("patient").value, encrypt})
  });
  const d = await r.json();
  $("go").disabled = false;
  $("status").textContent = "";

  /* I. plaintext at the hospital */
  $("p1").innerHTML = "<table class='tabular'><tbody>" + d.features.map(f =>
      `<tr><td>${f.name}</td><td class="num">${f.value.toFixed(3)}</td></tr>`).join("")
    + `</tbody></table><p class="small" style="margin-top:6px">and
       ${d.n_features - d.features.length} further measurements</p>`;

  /* II. the wire */
  const exposed = d.values_visible > 0;
  $("p2").innerHTML =
    `<p class="verdict ${exposed ? "exposed" : "safe"}">`
    + `${d.values_visible} of ${d.n_features} measurements recoverable</p>`
    + `<p class="small">${fmt(d.wire_bytes)} bytes transmitted; entropy `
    + `${d.wire_entropy.toFixed(2)} of 8.00 bits per byte</p>`
    + `<pre>${d.wire_preview.split("\n").slice(0,7).join("\n")}</pre>`;

  /* III. the server */
  $("p3").innerHTML = d.encrypted
    ? `<p class="verdict safe">Ciphertext only</p><p class="small">${d.server_sees}</p>`
      + `<p class="small">The server evaluates the weighted sum on this ciphertext
         and returns an encrypted result. It holds no key with which to read
         either one.</p>`
    : `<p class="verdict exposed">Full patient record</p><pre>`
      + d.server_sees.slice(0,300) + `</pre>`;

  /* IV. the result */
  const pct = (d.probability * 100).toFixed(2);
  const call = d.probability >= 0.5 ? "benign" : "malignant";
  const agree = call === d.true_label;
  $("p4").innerHTML =
    `<div class="headline">${pct}<span style="font-size:12pt">%</span></div>`
    + `<p class="small" style="margin-top:0">probability of a benign tumour</p>`
    + `<p class="verdict ${agree ? "safe" : "exposed"}">predicted ${call};`
    + ` recorded diagnosis ${d.true_label}</p>`
    + (d.encrypted
        ? `<p class="small">Decrypted here with the secret key, which never left
           this process. Deviation from the identical computation in plaintext:
           ${d.error_vs_plain.toExponential(2)}.</p>`
        : `<p class="small">No decryption was required; nothing was encrypted.</p>`);

  /* Table 1 */
  const rows = [
    ["Transmission mode", d.encrypted ? "CKKS ciphertext" : "plaintext JSON",
     d.encrypted ? "poly. modulus 8192" : "as a conventional application sends"],
    ["Bytes on the wire", fmt(d.wire_bytes), d.encrypted
      ? "one ciphertext, independent of batch size" : "thirty decimal numbers"],
    ["Measurements recoverable", `${d.values_visible} of ${d.n_features}`,
     d.encrypted ? "searched as text and as raw floats" : "readable in the capture"],
    ["Payload entropy", d.wire_entropy.toFixed(3) + " bits/byte",
     d.encrypted ? "8.00 is indistinguishable from noise" : "structured text"],
    ["End-to-end time", d.ms.toFixed(0) + " ms", d.encrypted
      ? `${d.encrypt_ms.toFixed(0)} ms encrypting, ${d.server_compute_ms.toFixed(0)} ms server compute`
      : "no cryptographic work"],
  ];
  if (d.encrypted) rows.push(["Deviation from plaintext result",
      d.error_vs_plain.toExponential(2), "CKKS is approximate by design"]);
  $("metrics").querySelector("tbody").innerHTML = rows.map(([a,b,c]) =>
    `<tr><td>${a}</td><td class="num">${b}</td><td class="small">${c}</td></tr>`).join("");
};

const rowsHtml = rows => rows.map(([a,b,c]) =>
  `<tr><td>${a}</td><td class="num">${b}</td><td class="small">${c}</td></tr>`).join("");
const pctf = (x, d=2) => (x * 100).toFixed(d) + "%";
const mb = b => (b / 1e6).toFixed(2) + " MB";
const kb = b => (b / 1e3).toFixed(1) + " KB";


/* ---------------------------------------------------------- Section 3 */
$("batchgo").onclick = async () => {
  $("batchgo").disabled = true;
  $("batchstatus").textContent = "encrypting 30 ciphertexts and transmitting… (the first run also uploads the public keys)";
  try {
    const r = await fetch("/api/batch", {method:"POST"});
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json();
    const total = d.encrypt_ms + d.round_ms + d.decrypt_ms;
    $("batchmetrics").querySelector("tbody").innerHTML = rowsHtml([
      ["Patients diagnosed", d.n, "the complete held-out test set"],
      ["Accuracy, encrypted", pctf(d.accuracy_encrypted), "computed by a server that saw only ciphertext"],
      ["Accuracy, same model unencrypted", pctf(d.accuracy_plain), "reference"],
      ["Predictions agreeing", pctf(d.agreement, 1), "encrypted versus unencrypted, patient by patient"],
      ["Largest numerical deviation", d.max_error.toExponential(2), "CKKS is approximate; far too small to change a diagnosis"],
      ["Ciphertexts transmitted", d.ciphertexts, "one per measurement, each holding all patients"],
      ["Request size", mb(d.request_bytes), "the same for 1 patient or 114"],
      ["Time", total.toFixed(0) + " ms",
       `${d.encrypt_ms.toFixed(0)} ms encrypting, ${d.server_compute_ms.toFixed(0)} ms server compute, ${d.decrypt_ms.toFixed(0)} ms decrypting`],
      ["Time per patient", (total / d.n).toFixed(1) + " ms", "the fixed cost is shared across the batch"],
    ]);
    const c = d.confusion;
    $("cm_tp").textContent = c.tp; $("cm_fn").textContent = c.fn;
    $("cm_fp").textContent = c.fp; $("cm_tn").textContent = c.tn;
    $("batchrows").querySelector("tbody").innerHTML = d.rows.map(r =>
      `<tr class="${r.truth === r.pred ? "" : "miss"}"><td>${r.i}</td><td>${r.truth}</td>`
      + `<td>${r.pred}</td><td class="num">${(r.p*100).toFixed(1)}%</td>`
      + `<td class="num">${r.err.toExponential(1)}</td></tr>`).join("");
    $("batchdetail").hidden = false;
    $("batchstatus").textContent = "";
  } catch (e) {
    $("batchstatus").textContent = "failed: " + e.message.slice(0, 200);
  }
  $("batchgo").disabled = false;
};

/* ---------------------------------------------------------- Section 4 */
const MODE_NAME = {plain:"plain (no protection)", secagg:"secure aggregation", he:"homomorphic encryption"};

function drawChart(d) {
  const W = 640, H = 250, L = 52, R = 18, T = 14, B = 38;
  const n = d.rounds || 10, lo = 0.3, hi = 1.0;
  const x = i => L + (W - L - R) * (n <= 1 ? 0 : i / (n - 1));
  const y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  let s = "";
  for (let v = 0.3; v <= 1.0001; v += 0.1) {
    s += `<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="#e3e1dc"/>`
       + `<text x="${L-8}" y="${y(v)+4}" font-size="11" text-anchor="end">${Math.round(v*100)}%</text>`;
  }
  for (let i = 0; i < n; i++)
    if (n <= 10 || i % 2 === 0 || i === n - 1)
      s += `<text x="${x(i)}" y="${H-B+16}" font-size="11" text-anchor="middle">${i+1}</text>`;
  s += `<text x="${(L+W-R)/2}" y="${H-4}" font-size="11.5" text-anchor="middle" font-style="italic">training round</text>`;
  s += `<line x1="${L}" x2="${W-R}" y1="${H-B}" y2="${H-B}" stroke="#1a1a1a"/>`
     + `<line x1="${L}" x2="${L}" y1="${T}" y2="${H-B}" stroke="#1a1a1a"/>`;
  if (d.central != null)
    s += `<line x1="${L}" x2="${W-R}" y1="${y(d.central)}" y2="${y(d.central)}" stroke="#1a1a1a" stroke-dasharray="6 4"/>`
       + `<text x="${W-R-4}" y="${y(d.central)-5}" font-size="11" text-anchor="end">all data pooled: ${pctf(d.central,1)}</text>`;
  if (d.hospitals) {
    const worst = Math.min(...d.hospitals.map(h => h.alone));
    s += `<line x1="${L}" x2="${W-R}" y1="${y(worst)}" y2="${y(worst)}" stroke="#8c1c13" stroke-dasharray="2 3"/>`
       + `<text x="${W-R-4}" y="${y(worst)-5}" font-size="11" text-anchor="end" fill="#8c1c13">weakest hospital alone: ${pctf(worst,1)}</text>`;
  }
  const c = d.curve || [];
  if (c.length) {
    s += `<polyline fill="none" stroke="#7a1f1f" stroke-width="2" points="${c.map((v,i) => x(i)+","+y(Math.max(v,lo))).join(" ")}"/>`;
    c.forEach((v,i) => { s += `<circle cx="${x(i)}" cy="${y(Math.max(v,lo))}" r="3" fill="#7a1f1f"/>`; });
    const last = c[c.length-1];
    s += `<text x="${x(c.length-1)}" y="${y(Math.max(last,lo))+18}" font-size="11.5" text-anchor="middle" fill="#7a1f1f">${pctf(last,1)}</text>`;
  }
  $("flchart").innerHTML = s;
}
drawChart({rounds:10});

function renderSent(sent) {
  if (!sent) return;
  const nums = a => a.map(v => typeof v === "number" ? v.toFixed(6) : v).join("<br>");
  $("fl_a").innerHTML =
    `<p class="small">Round ${sent.round}. Hospital 1 trained on its own patients and
     produced an update of ${sent.length} numbers. The first six:</p>`
    + `<div class="numlist">${nums(sent.true)}</div>`
    + `<p class="small">These are derived from its patients' records, and a single
       update can reveal them (<span class="code">fl_leakage_demo.py</span>).</p>`;
  let body;
  if (sent.mode === "plain") {
    body = `<p class="verdict exposed">The update itself: ${sent.visible} of ${sent.length - 1} values readable</p>`
      + `<div class="numlist">${nums(sent.received)}</div>`
      + `<p class="small">Identical to panel A. The coordinator could attack each hospital individually.</p>`;
  } else if (sent.mode === "secagg") {
    body = `<p class="verdict safe">Masked: ${sent.visible} of ${sent.length - 1} values readable</p>`
      + `<div class="numlist">${nums(sent.received)}</div>`
      + `<p class="small">Random 64-bit integers: the update plus pairwise masks agreed
         with the other hospitals by X25519. The masks cancel only when all five
         are added together, so the coordinator learns the sum and nothing else.</p>`;
  } else {
    body = `<p class="verdict safe">Ciphertext: ${sent.visible} of ${sent.length - 1} values readable</p>`
      + `<p class="small">${fmt(sent.ciphertext_bytes)} bytes of CKKS ciphertext,
         entropy ${sent.entropy.toFixed(2)} of 8 bits per byte. The coordinator adds the
         five ciphertexts together without holding the key.</p>`
      + `<pre>${sent.preview.split("\n").slice(0,6).join("\n")}</pre>`;
  }
  $("fl_b").innerHTML = body;
}

function renderFl(d) {
  if (d.hospitals) {
    const worst = Math.min(...d.hospitals.map(h => h.alone));
    $("hosptable").querySelector("tbody").innerHTML = d.hospitals.map(h =>
      `<tr><td>Hospital ${h.id}</td><td class="num">${h.patients}</td>`
      + `<td class="num">${h.benign_pct.toFixed(0)}%</td>`
      + `<td>${h.link} (${h.rtt} ms, ${h.up} Mbit/s up)</td>`
      + `<td class="num" ${h.alone === worst ? 'style="color:var(--bad)"' : ""}>${pctf(h.alone,1)}</td></tr>`).join("");
  }
  drawChart(d);
  renderSent(d.sent);
  if (d.status === "running")
    $("flstatus").textContent = d.phase === "training"
      ? `round ${d.round} of ${d.rounds} complete…` : d.phase + "…";
  else if (d.status === "error") $("flstatus").textContent = "failed: " + d.error;
  else if (d.status === "done") $("flstatus").textContent = `finished in ${d.wall.toFixed(1)} s`;

  if (d.curve && d.curve.length) {
    const up = d.bytes_up || [], rounds = Math.max(d.round, 1);
    const perHosp = up.length ? up.reduce((a,b) => a+b, 0) / up.length / rounds : 0;
    const exact = d.exactness.length ? Math.max(...d.exactness) : 0;
    const worst = d.hospitals ? Math.min(...d.hospitals.map(h => h.alone)) : null;
    const secs = d.seconds.slice().sort((a,b) => a-b);
    const rows = [
      ["Aggregation mode", MODE_NAME[d.mode], d.mode === "plain" ? "the insecure baseline" : "the coordinator cannot read individual updates"],
      ["Rounds completed", `${d.round} of ${d.rounds}`, "five hospitals per round"],
      ["Shared model accuracy", pctf(d.curve[d.curve.length-1]), "on the 114 held-out patients"],
      ["Weakest hospital alone", worst != null ? pctf(worst,1) : "", "what it would have without the federation"],
      ["All data pooled centrally", d.central != null ? pctf(d.central) : "", "the upper bound privacy forbids"],
      ["Model versus plaintext average", exact.toExponential(1),
       d.mode === "secagg" ? "the masks cancelled exactly, to fixed-point precision"
       : d.mode === "he" ? "the encrypted sum decrypted to the true sum" : "reference computation"],
      ["Uploaded per hospital per round", kb(perHosp), "measured on the emulated links"],
      ["Median round time", secs.length ? secs[Math.floor(secs.length/2)].toFixed(2) + " s" : "", "slowest hospital, including every upload and download"],
      ["Transport", "TLS 1.3", "every request also signed with the hospital's Ed25519 key"],
    ];
    $("flmetrics").querySelector("tbody").innerHTML = rowsHtml(rows);
  }
}

let flTimer = null;
async function pollFl() {
  const d = await (await fetch("/api/fl/progress")).json();
  renderFl(d);
  if (d.status === "running") flTimer = setTimeout(pollFl, 600);
  else { $("flgo").disabled = false; flTimer = null; }
}

$("flgo").onclick = async () => {
  $("flgo").disabled = true;
  $("fl_a").innerHTML = $("fl_b").innerHTML = "<em>Awaiting the first round.</em>";
  const r = await fetch("/api/fl/start", {method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({mode: $("flmode").value, rounds: +$("flrounds").value})});
  if (!r.ok) { $("flstatus").textContent = (await r.json()).error; $("flgo").disabled = false; return; }
  drawChart({rounds: +$("flrounds").value});
  if (!flTimer) pollFl();
};
</script></body></html>"""


@app.route("/")
def index():
    return Response(PAGE, mimetype="text/html")


if __name__ == "__main__":
    try:
        requests.get(f"{INFERENCE_SERVER}/v2/ping", timeout=3)
    except requests.RequestException:
        raise SystemExit("Start the inference server first:  python server.py")
    print(f"Demo UI on http://127.0.0.1:{PORT}  (inference server: {INFERENCE_SERVER})")
    wsgi_serve.serve(app, "127.0.0.1", PORT)
