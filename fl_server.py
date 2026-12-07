"""
Federated-learning coordinator.

Hospitals train locally and send model updates; this server combines them into
the next global model. It runs one of three aggregation modes, which differ in
what the server is able to learn:

  plain    Server sees every hospital's update in plaintext. The insecure
           baseline -- fl_leakage_demo.py shows an update can give back a
           patient's record.
  secagg   Pairwise-masking secure aggregation (secagg.py). Server sees only
           the SUM of the updates, and survives hospitals dropping mid-round.
  he       CKKS homomorphic aggregation. Hospitals encrypt under a shared
           consortium key the server does not hold; the server adds
           ciphertexts and never sees any model, individual or aggregate.

Networking model
----------------
Rounds are split into phases, and every phase closes on whichever comes first:
every expected hospital has posted, or a deadline has passed since the first
post. A hospital on a slow or dead link therefore cannot stall the round -- it
misses the deadline and is treated as a dropout, which secagg is built to
recover from. A request for a phase blocks until that phase closes, then
returns what that hospital needs for the next phase (a long poll), so the
protocol needs no push channel through firewalls or NAT.

Transport is TLS 1.3 with a private CA (tls_util.py). Every POST is signed with
the hospital's Ed25519 identity key over the method, the exact path -- which
names the round and phase, so a signature cannot be replayed elsewhere -- and
the body.

    python fl_server.py --mode secagg --port 5003
"""
import argparse
import base64
import json
import threading
import time

import numpy as np
import tenseal as ts
from flask import Flask, Response, jsonify, request

import fl_common
import secagg
import tls_util
import wire
import wsgi_serve

PHASES = {
    "plain": ["plain"],
    "secagg": ["advertise", "share", "submit", "unmask"],
    "he": ["he_submit"],
}


class Phase:
    def __init__(self, name, expected, timeout, lock):
        self.name = name
        self.expected = set(expected)
        self.timeout = timeout
        self.received = {}
        self.opened = None
        self.closed = False
        self.result = None
        self.cond = threading.Condition(lock)


class Round:
    def __init__(self, index):
        self.index = index
        self.lock = threading.RLock()
        self.phases = {}
        self.started = None
        self.aborted = None


class FLServer:
    def __init__(self, mode, registry, identity_pubs, threshold, timeout,
                 update_rule="weighted"):
        if mode not in PHASES:
            raise ValueError(f"unknown mode {mode}")
        self.mode = mode
        self.pubs = identity_pubs
        self.hospitals = sorted(identity_pubs)
        self.threshold = threshold
        self.timeout = timeout
        # "weighted": hospitals send n_i * params, the server divides by sum n_i.
        # "delta":    hospitals send a clipped (and DP-noised) CHANGE, and the
        #             server adds the mean change to the current model.
        self.update_rule = update_rule
        self.state_lock = threading.Lock()
        # Signalled whenever a round finishes, so waiting hospitals wake at
        # once instead of polling across a slow link.
        self.round_advanced = threading.Condition(self.state_lock)
        self.round = Round(0)
        self.history = []
        self.model = fl_common.nn_model.flatten(fl_common.initial_model())
        self.he_ctx = None
        self.he_aggregate = None        # (round, ciphertext bytes) -- still encrypted
        if mode == "he":
            self.he_ctx = ts.context_from(base64.b64decode(registry["he_public_context"]))
            if self.he_ctx.is_private():
                raise ValueError("server must never be given the consortium secret key")

    # ---------------------------------------------------------------- phases
    def _phase(self, rnd, name):
        """Get or open a phase. Returns None if the protocol has not reached it."""
        order = PHASES[self.mode]
        if name in rnd.phases:
            return rnd.phases[name]
        pos = order.index(name)
        if pos == 0:
            expected = self.hospitals
        else:
            prev = rnd.phases.get(order[pos - 1])
            if prev is None or not prev.closed or rnd.aborted:
                return None
            expected = prev.received.keys()
        rnd.phases[name] = Phase(name, expected, self.timeout, rnd.lock)
        return rnd.phases[name]

    def post(self, r, name, cid, payload):
        """Record a hospital's message and block until the phase closes."""
        with self.state_lock:
            rnd = self.round
        if r != rnd.index:
            return 409, {"error": "wrong round", "current_round": rnd.index}

        with rnd.lock:
            if rnd.aborted:
                return 503, {"error": f"round aborted: {rnd.aborted}"}
            phase = self._phase(rnd, name)
            if phase is None:
                return 409, {"error": f"phase '{name}' is not open"}
            if phase.closed:
                # Arrived after the deadline: this hospital is a dropout for
                # this round and should rejoin the next one.
                return 409, {"error": "phase closed", "current_round": rnd.index}
            if cid not in phase.expected:
                return 403, {"error": "not a participant in this phase"}
            if cid in phase.received:
                return 409, {"error": "duplicate submission"}

            phase.received[cid] = payload
            if phase.opened is None:
                phase.opened = time.perf_counter()
                if rnd.started is None:
                    rnd.started = phase.opened

            while not phase.closed:
                if set(phase.received) == phase.expected:
                    self._close(rnd, phase)
                    break
                remaining = phase.opened + phase.timeout - time.perf_counter()
                if remaining <= 0:
                    self._close(rnd, phase)
                    break
                phase.cond.wait(remaining)

            if rnd.aborted:
                return 503, {"error": f"round aborted: {rnd.aborted}"}
            return 200, self._reply(rnd, phase, cid)

    def _close(self, rnd, phase):
        phase.closed = True
        try:
            phase.result = self._compute(rnd, phase)
        except Exception as e:
            # ANY failure -- a protocol violation, or a malformed update whose
            # shape doesn't match -- must abort the round and still wake every
            # waiting hospital. Letting it propagate would skip notify_all()
            # and leave the others blocked until their deadlines.
            self._finish(rnd, aborted=f"{type(e).__name__}: {e}")
        finally:
            phase.cond.notify_all()

    def _compute(self, rnd, phase):
        got = phase.received
        if len(got) < self.threshold:
            raise secagg.ProtocolError(
                f"only {len(got)} of {len(phase.expected)} hospitals in phase "
                f"'{phase.name}', threshold is {self.threshold}")

        if phase.name == "advertise":
            return {"adverts": [got[c] for c in sorted(got)]}

        if phase.name == "share":
            routed = {c: [] for c in got}
            for sender, msgs in got.items():
                for m in msgs:
                    if m.get("from") == sender and m.get("to") in routed:
                        routed[m["to"]].append(m)
            return {"routed": routed, "participants": sorted(got)}

        if phase.name == "submit":
            u1 = set(rnd.phases["share"].received)
            return {"survivors": sorted(got), "dropped": sorted(u1 - set(got))}

        if phase.name == "unmask":
            adverts = {a["cid"]: a for a in rnd.phases["advertise"].result["adverts"]
                       if a["cid"] in rnd.phases["share"].received}
            masked = {c: v for c, v in rnd.phases["submit"].received.items()}
            responses = [got[c] for c in sorted(got)]
            dim = len(next(iter(masked.values())))
            total = secagg.aggregate(masked, adverts, responses, rnd.index,
                                     self.threshold, dim)
            self._update_model(total)
            info = rnd.phases["submit"].result
            self._finish(rnd, included=info["survivors"], dropped=info["dropped"])
            return {"model": self.model.tolist(), "included": info["survivors"]}

        if phase.name == "plain":
            total = sum(np.asarray(v, dtype=float) for v in got.values())
            self._update_model(total)
            self._finish(rnd, included=sorted(got),
                         dropped=sorted(set(self.hospitals) - set(got)))
            return {"model": self.model.tolist(), "included": sorted(got)}

        if phase.name == "he_submit":
            cts = [ts.ckks_vector_from(self.he_ctx, got[c]) for c in sorted(got)]
            acc = cts[0]
            for ct in cts[1:]:
                acc += ct                       # ciphertext + ciphertext, never decrypted
            blob = acc.serialize()
            self.he_aggregate = (rnd.index, blob)
            self._finish(rnd, included=sorted(got),
                         dropped=sorted(set(self.hospitals) - set(got)))
            return {"aggregate": blob, "included": sorted(got)}

        raise ValueError(phase.name)

    def _update_model(self, total):
        # Hospitals upload n_k * params with n_k appended, so the sum carries
        # both the weighted parameters and the total sample count.
        if total[-1] <= 0:
            raise secagg.ProtocolError("aggregate has no samples")
        averaged = np.asarray(total[:-1], dtype=float) / total[-1]
        self.model = self.model + averaged if self.update_rule == "delta" else averaged

    def _finish(self, rnd, included=(), dropped=(), aborted=None):
        rnd.aborted = aborted
        duration = time.perf_counter() - rnd.started if rnd.started else 0.0
        # Who was missing from each phase. A hospital can vanish at any point,
        # and each point means something different: absent before 'share' it is
        # simply not in the round; absent from 'submit' its masks had to be
        # recovered; absent from 'unmask' its update still counted, because
        # peers revealed its self-mask share.
        absent = {name: sorted(p.expected - set(p.received)) for name, p in rnd.phases.items()
                  if p.expected - set(p.received)}
        record = {"round": rnd.index, "mode": self.mode, "included": list(included),
                  "not_included": sorted(set(self.hospitals) - set(included)),
                  "masks_recovered_for": list(dropped) if self.mode == "secagg" else [],
                  "absent_by_phase": absent, "aborted": aborted,
                  # Server-side span from the first message's ARRIVAL to the
                  # round closing. It cannot see upload time before arrival,
                  # so it is not the round's real latency -- see fl_benchmark.
                  "server_span_s": round(duration, 3)}
        with self.state_lock:
            self.history.append(record)
            self.round = Round(rnd.index + 1)
            self.round_advanced.notify_all()
        tag = f"ABORTED ({aborted})" if aborted else (
            f"{len(included)} hospitals" + (f", dropped {list(dropped)}" if dropped else ""))
        print(f"[fl] round {rnd.index} closed ({duration:.2f}s after first arrival): {tag}", flush=True)

    def _reply(self, rnd, phase, cid):
        res = phase.result
        if phase.name == "share":
            return {"shares": res["routed"].get(cid, []), "participants": res["participants"]}
        return res


def create_app(server):
    app = Flask(__name__)

    @app.route("/fl/status", methods=["GET"])
    def status():
        """
        ?after=R turns this into a long poll: it blocks until the server has
        moved past round R (or ~25 s pass). A hospital that missed a round
        waits here instead of polling -- on an 80 ms mobile link, a poll every
        200 ms would spend ~40% of the time just paying round trips.
        """
        after = request.args.get("after", type=int)
        with server.state_lock:
            if after is not None:
                server.round_advanced.wait_for(lambda: server.round.index > after, timeout=25)
            return jsonify({"mode": server.mode, "round": server.round.index,
                            "hospitals": server.hospitals, "threshold": server.threshold,
                            "update_rule": server.update_rule,
                            "history": server.history})

    @app.route("/fl/model", methods=["GET"])
    def model():
        if server.mode == "he":
            return jsonify({"error": "in he mode the server holds no plaintext model"}), 404
        with server.state_lock:
            return jsonify({"round": server.round.index, "model": server.model.tolist()})

    @app.route("/fl/he_aggregate", methods=["GET"])
    def he_aggregate():
        """The latest global model in he mode, still encrypted. Lets a hospital
        that missed a round catch up; the server has nothing more to give."""
        if server.mode != "he":
            return jsonify({"error": "only available in he mode"}), 404
        if server.he_aggregate is None:
            return jsonify({"error": "no completed round yet"}), 404
        r, blob = server.he_aggregate
        return Response(wire.pack({"round": r}, [blob]), mimetype="application/octet-stream")

    @app.route("/fl/<int:r>/<phase>", methods=["POST"])
    def phase_post(r, phase):
        if phase not in PHASES[server.mode]:
            return jsonify({"error": f"phase '{phase}' does not exist in {server.mode} mode"}), 404
        body = request.get_data(cache=False)
        try:
            cid = int(request.headers.get("X-FL-Client", ""))
        except ValueError:
            return jsonify({"error": "missing X-FL-Client"}), 401
        pub = server.pubs.get(cid)
        if pub is None or not fl_common.verify_request(
                pub, "POST", request.path, body, request.headers.get("X-FL-Sig", "")):
            return jsonify({"error": "signature check failed"}), 401

        try:
            if phase == "he_submit":
                _, blobs = wire.unpack(body)
                if len(blobs) != 1:
                    return jsonify({"error": "expected one ciphertext"}), 400
                payload = blobs[0]
            else:
                # Parse the bytes already read for signature checking: the
                # stream was consumed uncached, so asking Flask to parse it
                # again would see an empty body.
                try:
                    doc = json.loads(body)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return jsonify({"error": "body must be JSON"}), 400
                payload = _decode_payload(phase, doc)
                # The signature proves who SENT this request; the body must not
                # claim to speak for someone else, or one hospital could post an
                # advert or unmask response under another's name.
                if phase in ("advertise", "unmask") and payload["cid"] != cid:
                    return jsonify({"error": "body cid does not match signer"}), 403
        except (wire.FrameError, KeyError, ValueError, TypeError) as e:
            return jsonify({"error": f"malformed {phase} body: {e}"}), 400

        status_code, reply = server.post(r, phase, cid, payload)
        if status_code == 200 and phase == "he_submit":
            return Response(wire.pack({"included": reply["included"]}, [reply["aggregate"]]),
                            mimetype="application/octet-stream")
        return jsonify(reply), status_code

    return app


def _decode_payload(phase, doc):
    if phase == "advertise":
        adv = {k: doc[k] for k in ("cid", "c_pk", "s_pk", "sig")}
        adv["cid"] = int(adv["cid"])
        return adv
    if phase == "share":
        return list(doc["messages"])
    if phase == "submit":
        return np.frombuffer(base64.b64decode(doc["masked"]), dtype=np.uint64).copy()
    if phase == "unmask":
        return {"cid": int(doc["cid"]),
                "b": {int(k): v for k, v in doc["b"].items()},
                "s": {int(k): v for k, v in doc["s"].items()}}
    if phase == "plain":
        return np.asarray(doc["update"], dtype=float)
    raise ValueError(phase)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=sorted(PHASES), default="secagg")
    ap.add_argument("--port", type=int, default=5003)
    ap.add_argument("--threshold", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=30.0,
                    help="seconds a phase stays open after its first message")
    ap.add_argument("--updates", choices=["weighted", "delta"], default="weighted",
                    help="'delta' is required for differential privacy")
    a = ap.parse_args()

    registry, pubs = fl_common.load_registry()
    server = FLServer(a.mode, registry, pubs, a.threshold, a.timeout, a.updates)
    ca, cert, key = tls_util.ensure_certs()
    print(f"[fl] {a.mode} coordinator for hospitals {server.hospitals}, "
          f"threshold {a.threshold}, phase timeout {a.timeout}s, TLS 1.3, "
          f"keep-alive on port {a.port}", flush=True)
    wsgi_serve.serve(create_app(server), "127.0.0.1", a.port, cert=cert, key=key)


if __name__ == "__main__":
    main()
