"""
A hospital taking part in federated training.

Each round a hospital:
  1. fetches the current global model (or, in he mode, decrypts it itself),
  2. trains on its OWN patients for a few steps -- the data never leaves,
  3. sends back a weighted update through whichever protocol the server runs:
       plain   the update itself (the insecure baseline)
       secagg  a masked update, via the four-phase secagg.py protocol
       he      the update encrypted under the consortium CKKS key
  4. receives the new global model.

Every request goes over TLS 1.3 verified against the consortium CA and is
signed with this hospital's Ed25519 identity key.

`crash_plan` makes a hospital deliberately vanish before a given phase of a
given round -- a dead link, a crashed process -- so dropout recovery can be
exercised rather than assumed.
"""
import base64
import json
import time

import numpy as np
import requests
import tenseal as ts

import dp
import fl_common
import nn_model
import secagg
import wire

LOCAL_STEPS = 50
LR = 0.01
WEIGHT_DECAY = 0.1


class Hospital:
    def __init__(self, cid, identity_sk, identity_pubs, X, y, base_url, ca_path, mode,
                 threshold, he_secret=None, crash_plan=None, local_steps=LOCAL_STEPS,
                 request_timeout=300, dp_config=None, update_rule="weighted"):
        self.cid = cid
        self.identity = identity_sk
        self.pubs = identity_pubs
        self.X, self.y = X, y
        self.n = len(X)
        self.base = base_url.rstrip("/")
        self.mode = mode
        self.t = threshold
        self.crash_plan = crash_plan or {}          # {round: phase_name}
        self.local_steps = local_steps
        self.timeout = request_timeout
        self.http = requests.Session()
        self.http.verify = ca_path                  # verify the server; never verify=False
        self.he_ctx = ts.context_from(he_secret) if he_secret else None
        self.model = nn_model.flatten(fl_common.initial_model())
        # dp_config: {"clip": C, "z": noise multiplier, "hospitals": m}. DP needs
        # "delta" updates -- clipping bounds how far one hospital moves the
        # model, which is meaningless for an absolute parameter vector.
        self.dp = dp_config
        self.update_rule = "delta" if dp_config else update_rule
        # The server holds no plaintext model in he mode, so a hospital that
        # misses a round cannot rebuild the global from a delta aggregate.
        self.he_delta_no_catchup = bool(dp_config) and mode == "he"
        self.rng = np.random.default_rng()
        self.last_clip_norm = None
        self.log = []

    # ------------------------------------------------------------ transport
    def _post(self, path, body, content_type):
        headers = {"Content-Type": content_type, "X-FL-Client": str(self.cid),
                   "X-FL-Sig": fl_common.sign_request(self.identity, "POST", path, body)}
        return self.http.post(self.base + path, data=body, headers=headers, timeout=self.timeout)

    def _post_json(self, path, doc):
        return self._post(path, json.dumps(doc).encode(), "application/json")

    def status(self, after=None):
        params = {"after": after} if after is not None else None
        return self.http.get(self.base + "/fl/status", params=params, timeout=self.timeout).json()

    # ------------------------------------------------------------ one round
    def local_update(self):
        """Train on this hospital's data, starting from the global model."""
        params = nn_model.unflatten(self.model)
        nn_model.train(params, self.X, self.y, self.local_steps, lr=LR, weight_decay=WEIGHT_DECAY)
        trained = nn_model.flatten(params)

        if self.update_rule == "delta":
            # Send the CHANGE, clipped and noised. Uniform weighting, not by
            # patient count: weighting by size would let a large hospital move
            # the model further than the clipping bound allows, and the privacy
            # guarantee assumes every hospital's contribution is bounded by C.
            delta = trained - self.model
            if self.dp:
                delta, self.last_clip_norm = dp.clip_update(delta, self.dp["clip"])
                delta = delta + dp.noise_share(len(delta), self.dp["z"], self.dp["clip"],
                                               self.dp["hospitals"], self.rng)
            return np.concatenate([delta, [1.0]])

        # Weighted by patient count, with the count appended, so the server's
        # SUM carries everything needed for a weighted average -- and nothing
        # the server needs to see individually.
        return np.concatenate([self.n * trained, [float(self.n)]])

    def run_round(self, r):
        t0 = time.perf_counter()
        vec = self.local_update()
        try:
            status = {"plain": self._plain, "secagg": self._secagg, "he": self._he}[self.mode](r, vec)
        except requests.RequestException as e:
            status = f"network error: {type(e).__name__}"
        entry = {"round": r, "status": status, "seconds": time.perf_counter() - t0}
        if status == "ok":
            entry["model"] = self.model.copy()      # for per-round accuracy curves
        self.log.append(entry)
        return entry

    def _crash(self, r, phase):
        return self.crash_plan.get(r) == phase

    def _check(self, resp):
        if resp.status_code == 200:
            return None
        if resp.status_code in (409, 503):
            return "dropped" if resp.status_code == 409 else "aborted"
        raise RuntimeError(f"server returned {resp.status_code}: {resp.text[:200]}")

    def _plain(self, r, vec):
        if self._crash(r, "plain"):
            return "crashed"
        resp = self._post_json(f"/fl/{r}/plain", {"update": vec.tolist()})
        if (bad := self._check(resp)):
            return bad
        self.model = np.asarray(resp.json()["model"])
        return "ok"

    def _he(self, r, vec):
        if self._crash(r, "he_submit"):
            return "crashed"
        ct = ts.ckks_vector(self.he_ctx, vec.tolist()).serialize()
        resp = self._post(f"/fl/{r}/he_submit", wire.pack({"cid": self.cid}, [ct]),
                          "application/octet-stream")
        if (bad := self._check(resp)):
            return bad
        _, blobs = wire.unpack(resp.content)
        self.model = self._decrypt_aggregate(blobs[0])
        return "ok"

    def _decrypt_aggregate(self, blob):
        total = np.array(ts.ckks_vector_from(self.he_ctx, blob).decrypt())
        return self._apply(total)

    def _apply(self, total):
        """Turn an aggregate into the new global model."""
        averaged = np.asarray(total[:-1]) / total[-1]
        return self.model + averaged if self.update_rule == "delta" else averaged

    def _secagg(self, r, vec):
        client = secagg.Client(self.cid, self.identity, self.pubs, r, self.t)

        if self._crash(r, "advertise"):
            return "crashed"
        resp = self._post_json(f"/fl/{r}/advertise", client.advertise())
        if (bad := self._check(resp)):
            return bad
        adverts = resp.json()["adverts"]

        if self._crash(r, "share"):
            return "crashed"
        resp = self._post_json(f"/fl/{r}/share", {"messages": client.share(adverts)})
        if (bad := self._check(resp)):
            return bad
        body = resp.json()
        client.receive_shares(body["shares"])
        participants = body["participants"]

        if self._crash(r, "submit"):
            return "crashed"
        masked = client.masked_input(vec, participants)
        resp = self._post_json(f"/fl/{r}/submit",
                               {"masked": base64.b64encode(masked.tobytes()).decode()})
        if (bad := self._check(resp)):
            return bad
        body = resp.json()

        if self._crash(r, "unmask"):
            return "crashed"
        reveal = client.unmask(body["survivors"], body["dropped"])
        resp = self._post_json(f"/fl/{r}/unmask", {
            "cid": self.cid,
            "b": {str(k): v for k, v in reveal["b"].items()},
            "s": {str(k): v for k, v in reveal["s"].items()},
        })
        if (bad := self._check(resp)):
            return bad
        self.model = np.asarray(resp.json()["model"])
        return "ok"

    # ------------------------------------------------------------ catching up
    def catch_up(self, after_round, max_wait_s=600):
        if self.he_delta_no_catchup:
            raise NotImplementedError(
                "he mode with delta updates cannot rebuild the global model "
                "after a missed round: the server holds only ciphertext, and a "
                "delta is meaningless without the model it applied to")
        """After missing a round, wait for it to finish and fetch the new model.
        Uses the server's long poll: one request that returns the moment the
        round ends, not a stream of polls each paying a round trip."""
        deadline = time.perf_counter() + max_wait_s
        while self.status(after=after_round)["round"] <= after_round:
            if time.perf_counter() > deadline:
                raise TimeoutError("server did not advance")
        if self.mode == "he":
            resp = self.http.get(self.base + "/fl/he_aggregate", timeout=self.timeout)
            if resp.status_code == 200:
                _, blobs = wire.unpack(resp.content)
                self.model = self._decrypt_aggregate(blobs[0])
        else:
            self.model = np.asarray(
                self.http.get(self.base + "/fl/model", timeout=self.timeout).json()["model"])

    def run(self, rounds):
        for r in range(rounds):
            entry = self.run_round(r)
            if entry["status"] != "ok":
                self.catch_up(r)
        return self.log
