"""
Feedback-controlled adaptive execution of encrypted inference.

Three parts, each usable on its own:

  Optimizer           (B) Given the measured profile of every configuration
                          (profile.json), the current link estimate, what the
                          server already caches, and user constraints, predict
                          each configuration's latency and bytes, reject those
                          that violate a constraint, and pick the best.

  FeedbackEstimator   (C) Keeps the link and compute estimates the optimizer
                          uses, and corrects them from what each real request
                          actually cost. Detects drift (re-probes the link),
                          and tracks failures per configuration so a
                          configuration that keeps timing out is avoided.

  AdaptiveController  (A) Runs requests against the real server: decides,
                          executes with a hard deadline, observes, feeds back,
                          and falls back to the next candidate on failure.

What feedback can and cannot learn
----------------------------------
At run time the hospital does not know the true diagnosis, so ACCURACY CANNOT
BE LEARNED ONLINE. What CAN be judged per result is whether the encryption
noise could have changed THAT answer: a decrypted score far from the decision
boundary is safe whatever the noise, while one closer to the boundary than the
noise is not. Configurations are therefore admitted on a measured
decision-stability bound, and any individual result that lands inside its
noise margin is re-run on a higher-precision configuration (see
AdaptiveController(escalate=True)). That is a closed loop on answer
trustworthiness that needs no ground truth.

Accuracy and agreement with plaintext are measured offline, per configuration,
by profile_configs.py, and enter only as constraints. What IS observable per
request, and therefore learned: round-trip time, effective upload throughput,
server compute time, client crypto time, and failures.

The cost model (seconds), for n patients on configuration c
------------------------------------------------------------
    connect = [no keys] keygen_c
            + [no session] (HEAD + POST = 2 RTT)
            + [not cached] (ctx_c / up + ingest_c * k_srv + RTT)
    per_patient, r = ceil(n / 32) requests:
        T = connect + n*enc_c*k_cli + r*RTT + (n*ct_c + r*F)/up
            + n*srv_c*k_srv + n*res_c/down + n*dec_c*k_cli
    per_feature, r = ceil(n / slots_c) requests:
        T = connect + r*30*enc_c*k_cli + r*RTT + r*(30*ct_c + F)/up
            + r*srv_c*k_srv + r*res_c/down + r*dec_c*k_cli

with F a fixed frame overhead, k_srv / k_cli the learned compute multipliers
(1.0 = as profiled), and RTT / up / down the learned link estimate.
"""
import json
import math
import os
import statistics
import threading
import time

import numpy as np
import requests

import he_configs
from he_client_v2 import V2Client

N_FEATURES = 30
MICRO_BATCH = 32
# Starting guess for a link that has not been measured: a modest broadband
# connection. The feedback strategy begins here and corrects it from the first
# real request, instead of paying for probes before it has done any work --
# on a 600 ms satellite link the probes alone cost 7.4 s (measured).
PRIOR_LINK = {"rtt": 0.05, "up": 5e6 / 8, "down": 10e6 / 8}
# Escalation: a result is re-run at higher precision when its distance from the
# decision boundary is under ESCALATE_K times the configuration's measured 99th
# percentile error. k = 3 mirrors the decision-stability bound used offline.
ESCALATE_K = 3.0
ESCALATE_MAX_ERROR = 1e-4     # what "higher precision" has to mean
BOUNDARY = {"linear": 0.0, "nn": 0.0, "proba": 0.5}
FRAME_OVERHEAD = 256
PROBE_BYTES = 256 * 1024


def load_profile(path="profile.json"):
    with open(path) as f:
        return json.load(f)["configs"]


# ============================================================ link measurement
PROBE_TARGET_S = 1.0          # size the second probe to about this long a transfer
PROBE_MAX = 2 * 1024 * 1024


def measure_link(http, base, probe_bytes=PROBE_BYTES, timeout=30):
    """
    RTT from small pings; throughput from incompressible probes, in two steps.

    A probe that fits in the socket buffers measures how fast bytes can be
    handed to the operating system, not how fast the link carries them, and
    over-estimates a slow link. So a small first probe gives a rough rate, and
    a second probe is sized to last about PROBE_TARGET_S on that link
    (bounded, so probing a slow link never costs more than a few seconds).
    """
    http.get(f"{base}/v2/ping", timeout=timeout)                 # warm the connection
    rtts = []
    for _ in range(3):
        t0 = time.perf_counter()
        http.get(f"{base}/v2/ping", timeout=timeout)
        rtts.append(time.perf_counter() - t0)
    rtt = statistics.median(rtts)

    def up_probe(nbytes):
        payload = os.urandom(nbytes)
        t0 = time.perf_counter()
        http.post(f"{base}/v2/probe", data=payload, timeout=timeout)
        return nbytes / max(time.perf_counter() - t0 - rtt, 1e-4)

    def down_probe(nbytes):
        t0 = time.perf_counter()
        r = http.get(f"{base}/v2/probe", params={"bytes": nbytes}, timeout=timeout)
        return len(r.content) / max(time.perf_counter() - t0 - rtt, 1e-4)

    up = up_probe(probe_bytes)
    size = int(min(max(up * PROBE_TARGET_S, probe_bytes), PROBE_MAX))
    if size > probe_bytes * 1.5:
        up = up_probe(size)
    down = down_probe(probe_bytes)
    size = int(min(max(down * PROBE_TARGET_S, probe_bytes), PROBE_MAX))
    if size > probe_bytes * 1.5:
        down = down_probe(size)
    return {"rtt": rtt, "up": up, "down": down}


# ============================================================ (C) estimator
class FeedbackEstimator:
    """
    Link and compute estimates, corrected online.

    Each quantity is an exponentially weighted moving average (EWMA):
        estimate <- (1 - alpha) * estimate + alpha * observation
    Simple and explainable on purpose: every decision can be traced back to
    numbers a reviewer can check.

    Failures use a Beta prior per configuration: p_fail = (f + a) / (n + a + b),
    starting at a / (a + b) = 2%, so one timeout raises a configuration's
    estimated failure probability sharply and a run of successes lowers it.
    """
    ALPHA = 0.5
    DRIFT_RATIO = 1.6          # observed/predicted network time beyond this is suspicious
    # One slow request is not a changed link. On a lossy link TCP retransmits
    # make single requests vary wildly, and re-measuring on every outlier costs
    # more than it saves (measured: three needless probes, 9.4 s, under 1%
    # loss). Drift has to persist: two deviations in a row, and never two
    # probes within COOLDOWN requests of each other.
    # Deviations only count while they keep pointing the SAME way: the
    # estimator learns from every request, so one slow request drags the
    # estimate down and makes the next normal one look fast. That alternation
    # is noise; a link that really changed keeps deviating in one direction.
    DRIFT_STRIKES = 2
    COOLDOWN = 4
    PRIOR_A, PRIOR_B = 0.2, 9.8

    def __init__(self, link, learn=True):
        self.rtt, self.up, self.down = link["rtt"], link["up"], link["down"]
        self.k_srv = 1.0
        self.k_cli = 1.0
        self.learn = learn
        self.attempts, self.failures = {}, {}
        self.drift_strikes = 0
        self.drift_sign = 0
        self.since_probe = 0
        self.history = []

    def link(self):
        return {"rtt": self.rtt, "up": self.up, "down": self.down}

    def p_fail(self, cid):
        n, f = self.attempts.get(cid, 0), self.failures.get(cid, 0)
        return (f + self.PRIOR_A) / (n + self.PRIOR_A + self.PRIOR_B)

    def _ewma(self, old, new):
        return (1 - self.ALPHA) * old + self.ALPHA * new

    def reset_link(self, link):
        """A fresh probe replaces the link estimate outright."""
        self.rtt, self.up, self.down = link["rtt"], link["up"], link["down"]
        self.drift_strikes = 0
        self.drift_sign = 0
        self.since_probe = 0

    def observe_upload(self, nbytes, seconds):
        """A context upload: a large body with a tiny response measures uplink well."""
        if not self.learn or nbytes < 64 * 1024:
            return
        net = max(seconds - self.rtt, 1e-3)
        self.up = self._ewma(self.up, nbytes / net)

    def observe_request(self, cid, n_ct, up_bytes, down_bytes, http_s, compute_s,
                        predicted_compute_s, crypto_s, predicted_crypto_s, n_requests=1):
        """One completed inference request. Returns True if the link seems to have drifted."""
        self.attempts[cid] = self.attempts.get(cid, 0) + 1
        if not self.learn:
            return False
        if predicted_compute_s > 1e-3:
            self.k_srv = self._ewma(self.k_srv, compute_s / predicted_compute_s)
        if predicted_crypto_s > 1e-3:
            self.k_cli = self._ewma(self.k_cli, crypto_s / predicted_crypto_s)

        net = max(http_s - compute_s, 1e-4)
        rtts = n_requests * self.rtt
        predicted_net = rtts + up_bytes / self.up + down_bytes / self.down
        ratio = net / predicted_net
        # Attribute the network time: a big upload measures the uplink; a small
        # exchange measures the round trip.
        if up_bytes >= 256 * 1024:
            transfer = max(net - rtts - down_bytes / self.down, 1e-3)
            self.up = self._ewma(self.up, up_bytes / transfer)
        elif up_bytes + down_bytes < 16 * 1024:
            per_rtt = (net - (up_bytes / self.up + down_bytes / self.down)) / n_requests
            self.rtt = self._ewma(self.rtt, max(per_rtt, 1e-4))
        self.history.append({"cid": cid, "ratio": ratio})
        # Only exchanges long enough to measure count: a 20 ms request is
        # dominated by scheduling noise, not by the link.
        if predicted_net < 0.2 and net < 0.2:
            return False
        self.since_probe += 1
        sign = 1 if ratio > self.DRIFT_RATIO else (-1 if ratio < 1 / self.DRIFT_RATIO else 0)
        if sign and sign == self.drift_sign:
            self.drift_strikes += 1
        else:
            self.drift_strikes = 1 if sign else 0
        self.drift_sign = sign
        return (self.drift_strikes >= self.DRIFT_STRIKES
                and self.since_probe >= self.COOLDOWN)

    def observe_failure(self, cid, up_bytes_attempted, deadline_s):
        """A request that did not finish within the deadline: a censored observation.
        All we know is that the transfer took longer than the deadline."""
        self.attempts[cid] = self.attempts.get(cid, 0) + 1
        self.failures[cid] = self.failures.get(cid, 0) + 1
        if self.learn and up_bytes_attempted > 0:
            self.up = min(self.up, up_bytes_attempted / deadline_s)


# ============================================================ (B) optimizer
DEFAULT_CONSTRAINTS = {
    "min_accuracy": 0.95,        # encrypted accuracy, measured offline
    "min_agreement": 1.0,        # encrypted decisions identical to plaintext
    # Agreement on 114 test patients does not protect a future patient whose
    # score sits near the decision boundary; a bound on the numerical error does.
    "max_error": 0.01,
    # Fraction of profiled patients whose distance from the decision boundary is
    # within three times this configuration's 99th-percentile noise -- i.e. whose
    # diagnosis the noise could plausibly flip. None disables the check.
    "max_unstable_fraction": None,
    "output": "any",             # "score", "probability" or "any"
    "min_security_bits": 128,
    "max_latency_s": None,       # predicted end-to-end latency
    "max_upload_bytes": None,
    "objective": "latency",      # "latency" or "bytes"
}


class Optimizer:
    def __init__(self, profile, constraints=None):
        self.profile = {k: v for k, v in profile.items() if v.get("feasible")}
        self.infeasible = {k: v.get("reason", "") for k, v in profile.items() if not v.get("feasible")}
        self.constraints = dict(DEFAULT_CONSTRAINTS, **(constraints or {}))

    def predict(self, cid, n, est, state):
        """Predicted seconds and bytes for n patients. `state` holds what this
        client already has for cid: keys, session, server-side cache."""
        p = self.profile[cid]
        rtt, up, down = est.rtt, est.up, est.down
        st = state.get(cid, {})
        t = up_b = down_b = 0.0
        if not st.get("keys"):
            t += p["keygen_s"]
        if not st.get("session"):
            t += 2 * rtt
        if not st.get("cached"):
            t += p["public_bytes"] / up + p["ingest_s"] * est.k_srv + rtt
            up_b += p["public_bytes"]

        if p["layout"] == "per_patient":
            r = math.ceil(n / MICRO_BATCH)
            n_ct, n_res, srv = n, n, n * p["srv_s"]
        else:
            r = math.ceil(n / (p["params"]["poly_modulus_degree"] // 2))
            n_ct, n_res, srv = r * N_FEATURES, r, r * p["srv_s"]
        crypto = n_ct * p["enc_s_per_ct"] + n_res * p["dec_s_per_res"]
        up_req = n_ct * p["ct_bytes"] + r * FRAME_OVERHEAD
        down_req = n_res * p["res_bytes"]
        t += crypto * est.k_cli + r * rtt + up_req / up + srv * est.k_srv + down_req / down
        up_b += up_req
        down_b += down_req
        return {"latency_s": t, "upload_bytes": up_b, "download_bytes": down_b,
                "compute_s": srv, "crypto_s": crypto, "requests": r, "n_ct": n_ct}

    # Rent-or-buy threshold: upload a configuration's keys once the time already
    # lost by not having them reaches this fraction of the upload's own cost.
    # 1.0 is the textbook break-even rule, which carries a worst-case guarantee
    # (at most 2x the hindsight optimum). Lower values invest earlier and give
    # up that guarantee. 0.1 was chosen as the best mean on 20 random tuning
    # workloads x 5 links, then checked once on 20 held-out workloads -- never
    # tuned on the benchmark workload itself.
    INVEST_THRESHOLD = 0.1

    def rank(self, n, est, state, deadline_s=None, exclude=()):
        """Every configuration with its prediction and, if rejected, why."""
        c = self.constraints
        rows = []
        for cid, p in self.profile.items():
            pred = self.predict(cid, n, est, state)
            warm = self.predict(cid, n, est, {cid: {"keys": True, "session": True, "cached": True}})
            why = []
            if p["max_error"] > c["max_error"]:
                why.append(f"numerical error {p['max_error']:.1e} > {c['max_error']}")
            if c["max_unstable_fraction"] is not None and \
                    p.get("unstable_fraction", 0.0) > c["max_unstable_fraction"]:
                why.append(f"noise could flip {p['unstable_fraction']*100:.1f}% of diagnoses")
            if p["accuracy"] < c["min_accuracy"]:
                why.append(f"accuracy {p['accuracy']:.3f} < {c['min_accuracy']}")
            if p["agreement"] < c["min_agreement"]:
                why.append(f"agreement {p['agreement']:.3f} < {c['min_agreement']}")
            if c["output"] != "any" and p["output"] != c["output"]:
                why.append(f"returns a {p['output']}, not a {c['output']}")
            if p["security_bits"] < c["min_security_bits"]:
                why.append("security below requirement")
            if c["max_latency_s"] and pred["latency_s"] > c["max_latency_s"]:
                why.append(f"predicted {pred['latency_s']:.1f} s > {c['max_latency_s']} s")
            if c["max_upload_bytes"] and pred["upload_bytes"] > c["max_upload_bytes"]:
                why.append("upload exceeds budget")
            if cid in exclude:
                why.append("already failed for this request")
            pf = est.p_fail(cid)
            # Expected cost: a failure wastes the deadline and then the request
            # has to be done again, so it is charged once more on top.
            penalty = pf * ((deadline_s or pred["latency_s"]) + pred["latency_s"])
            if deadline_s and pred["latency_s"] > deadline_s:
                penalty += 10 * deadline_s                    # predicted to miss the deadline
            if c["objective"] == "latency":
                score, warm_score = pred["latency_s"] + penalty, warm["latency_s"]
            else:
                score, warm_score = pred["upload_bytes"] / 1e6, warm["upload_bytes"] / 1e6
            rows.append({"id": cid, "pred": pred, "p_fail": pf, "rejected": why,
                         "cost": score, "warm_cost": warm_score,
                         "cached": bool(state.get(cid, {}).get("cached"))})
        rows.sort(key=lambda r: (bool(r["rejected"]), r["cost"]))
        return rows

    def choose(self, n, est, state, deadline_s=None, exclude=(), regret=None):
        """
        The cheapest allowed configuration for this request -- unless a
        configuration not yet on the server has, over past requests, lost
        enough time by being absent that uploading its keys now is justified
        (the rent-or-buy rule). `regret` is that running total per
        configuration; pass the same dict on every call. None disables it.
        """
        rows = self.rank(n, est, state, deadline_s, exclude)
        ok = [r for r in rows if not r["rejected"]]
        if not ok:
            return None, rows
        best = ok[0]
        if regret is None:
            return best, rows
        # Decide on time ALREADY lost (earlier requests), then book this
        # request's loss. Counting the current request first would let a single
        # one-off request trigger a large upload it never benefits from.
        ready = [r for r in ok if not r["cached"] and r is not best
                 and regret.get(r["id"], 0.0) >= self.INVEST_THRESHOLD * (r["cost"] - r["warm_cost"])]
        choice = best
        if ready:
            pick = min(ready, key=lambda r: r["warm_cost"])
            within_deadline = not deadline_s or pick["pred"]["latency_s"] <= deadline_s
            # Invest only in something that will actually be cheaper once cached.
            if within_deadline and pick["warm_cost"] < best["warm_cost"]:
                pick["invested"] = True
                choice = pick
        for r in ok:
            if not r["cached"] and r is not choice:
                regret[r["id"]] = regret.get(r["id"], 0.0) + max(0.0, choice["cost"] - r["warm_cost"])
        return choice, rows


# ============================================================ (A) controller
class _Aborted(Exception):
    pass


class AdaptiveController:
    """
    strategy:
        "fixed"     always `fixed_config`
        "manual"    always `fixed_config` (chosen offline by the caller)
        "adaptive"  optimizer each request; link probed once; no feedback, no fallback
        "feedback"  optimizer + FeedbackEstimator learning + drift re-probe + fallback
    """

    def __init__(self, base, profile, strategy, constraints=None, fixed_config=None,
                 deadline_s=30.0, log=None, escalate=False, escalate_k=ESCALATE_K):
        self.base = base
        self.strategy = strategy
        self.opt = Optimizer(profile, constraints)
        self.fixed = fixed_config
        self.deadline = deadline_s
        self.http = requests.Session()
        self.clients, self.state = {}, {}
        self.est = None
        self.log = log or (lambda *_: None)
        # "adaptive" cannot learn, so it must measure up front. "feedback"
        # starts from a prior and corrects it from real traffic; it re-probes
        # only when an observation disagrees with the prediction (drift).
        self.pending_probe = strategy == "adaptive"
        if strategy == "feedback":
            self.est = FeedbackEstimator(dict(PRIOR_LINK), learn=True)
        self.regret = {}              # rent-or-buy bookkeeping, per configuration
        self.served = 0
        self.escalate = escalate
        self.escalate_k = escalate_k
        # A precise fallback for escalation: the cheapest configuration of the
        # same kind whose measured error cannot move a decision.
        self.precise_opt = Optimizer(profile, dict(self.opt.constraints,
                                                   max_error=ESCALATE_MAX_ERROR,
                                                   max_unstable_fraction=None))

    # ---------------------------------------------------------- helpers
    def _probe(self):
        t0 = time.perf_counter()
        link = measure_link(self.http, self.base)
        if self.est is None:
            self.est = FeedbackEstimator(link, learn=self.strategy == "feedback")
        else:
            self.est.reset_link(link)
        return time.perf_counter() - t0

    def _client(self, cid):
        if cid not in self.clients:
            cfg = he_configs.CONFIGS[cid]
            c = V2Client(self.base, cfg["layout"], params=cfg["params"],
                         session=requests.Session())
            c.config_id = cid
            self.clients[cid] = c
        return self.clients[cid]

    def _run_with_deadline(self, fn, abort):
        box = {}

        def target():
            try:
                box["value"] = fn()
            except Exception as e:            # noqa: BLE001 - reported to the caller
                box["error"] = e
        th = threading.Thread(target=target, daemon=True)
        th.start()
        th.join(self.deadline)
        if th.is_alive():
            abort()
            th.join(10)
            raise _Aborted(f"deadline of {self.deadline:.0f} s exceeded")
        if "error" in box:
            raise box["error"]
        return box["value"]

    def _execute(self, cid, X):
        """Connect if needed, encrypt, infer, decrypt. Returns outputs and observations."""
        cfg = he_configs.CONFIGS[cid]
        c = self._client(cid)
        obs = {"upload_s": 0.0, "upload_bytes": 0, "http_s": 0.0, "compute_s": 0.0,
               "crypto_s": 0.0, "up_bytes": 0, "down_bytes": 0, "n_ct": 0, "requests": 0}
        st = self.state.setdefault(cid, {})

        def work():
            if c.context is None:
                c.load_or_create_keys()
            st["keys"] = True
            if c.sid is None:
                before = c.timer.phases.get("context_upload", 0.0)
                c.connect()
                obs["upload_s"] = c.timer.phases.get("context_upload", 0.0) - before
                if c.uploaded_context:
                    obs["upload_bytes"] = len(c.public_bytes)
                    c.uploaded_context = False
                st["session"] = st["cached"] = True
            n = len(X)
            if cfg["layout"] == "per_patient":
                out = []
                for i in range(0, n, MICRO_BATCH):
                    t0 = time.perf_counter()
                    blobs = c.encrypt(X[i:i + MICRO_BATCH])
                    t_enc = time.perf_counter() - t0
                    res, comp = c.infer(cfg["model"], blobs)
                    t0 = time.perf_counter()
                    out.extend(c.decrypt(res))
                    obs["crypto_s"] += t_enc + time.perf_counter() - t0
                    obs["http_s"] += c.last_http_s
                    obs["compute_s"] += comp
                    obs["up_bytes"] += c.last_request_bytes
                    obs["down_bytes"] += c.last_response_bytes
                    obs["n_ct"] += len(blobs)
                    obs["requests"] += 1
            else:
                slots = cfg["params"]["poly_modulus_degree"] // 2
                out = []
                for i in range(0, n, slots):
                    part = X[i:i + slots]
                    t0 = time.perf_counter()
                    blobs = c.encrypt(part.T)
                    t_enc = time.perf_counter() - t0
                    res, comp = c.infer(cfg["model"], blobs)
                    t0 = time.perf_counter()
                    out.extend(c.decrypt(res, len(part)))
                    obs["crypto_s"] += t_enc + time.perf_counter() - t0
                    obs["http_s"] += c.last_http_s
                    obs["compute_s"] += comp
                    obs["up_bytes"] += c.last_request_bytes
                    obs["down_bytes"] += c.last_response_bytes
                    obs["n_ct"] += len(blobs)
                    obs["requests"] += 1
            return np.array(out)

        def abort():
            c.http.close()                     # closes the socket under the worker thread

        try:
            out = self._run_with_deadline(work, abort)
        except Exception as e:
            # Whatever the server holds for this client is now unknown: drop the
            # session and re-check the cache next time. Keys stay valid.
            fresh = V2Client(self.base, cfg["layout"], params=cfg["params"], session=requests.Session())
            fresh.config_id = cid
            fresh.context, fresh.public_bytes, fresh.hash = c.context, c.public_bytes, c.hash
            self.clients[cid] = fresh
            st["session"] = False
            st["cached"] = False
            raise
        return out, obs

    # ---------------------------------------------------------- escalation
    def _escalate(self, cid, X, out, rec):
        """
        Re-run, at higher precision, only those results whose distance from the
        decision boundary is smaller than this configuration's own noise.

        The hospital cannot check an answer against the truth, but it can ask
        whether the encryption noise could have changed it. For a score far
        from the boundary the answer is no whatever the noise; for one closer
        than the noise it is yes, and only those few patients are sent again.
        """
        p = self.opt.profile[cid]
        if p["max_error"] <= ESCALATE_MAX_ERROR:
            return                                     # already precise enough
        if self.est is None:                           # fixed strategies never probe
            self.est = FeedbackEstimator(dict(PRIOR_LINK), learn=False)
        boundary = BOUNDARY[p["model"]]
        band = self.escalate_k * p.get("error_p99", p["max_error"])
        flagged = [i for i, v in enumerate(out) if abs(float(v) - boundary) < band]
        rec["flagged"] = len(flagged)
        if not flagged:
            return
        best, _ = self.precise_opt.choose(len(flagged), self.est, self.state, self.deadline,
                                          regret=self.regret)
        if best is None or best["id"] == cid:
            rec["escalation"] = "no more precise configuration available"
            return
        t0 = time.perf_counter()
        try:
            precise, _ = self._execute(best["id"], X[flagged])
        except Exception as e:                          # noqa: BLE001
            rec["escalation"] = f"failed: {str(e)[:80]}"
            return
        changed = 0
        for slot, i in enumerate(flagged):
            if (float(precise[slot]) >= boundary) != (float(out[i]) >= boundary):
                changed += 1
            out[i] = precise[slot]
        rec.update(escalated=len(flagged), escalation_config=best["id"],
                   escalation_s=time.perf_counter() - t0, decisions_changed=changed)

    # ---------------------------------------------------------- one request
    def infer(self, X):
        """Diagnose the patients in X (standardised). Returns (outputs, record)."""
        t_start = time.perf_counter()
        rec = {"n": len(X), "probe_s": 0.0, "attempts": []}
        if self.pending_probe:
            rec["probe_s"] = self._probe()
            self.pending_probe = False

        exclude = []
        while True:
            if self.strategy in ("fixed", "manual"):
                cid, pred = self.fixed, None
                if self.est is not None:
                    pred = self.opt.predict(cid, len(X), self.est, self.state)
            else:
                best, rows = self.opt.choose(len(X), self.est, self.state, self.deadline, exclude,
                                             regret=self.regret)
                if best is None:
                    rec.update(ok=False, error="no configuration satisfies the constraints")
                    break
                cid, pred = best["id"], best["pred"]
            # If every candidate is predicted to miss the deadline, the
            # request is hopeless: try the best one once and report that the
            # constraints cannot be met on this link, rather than burning the
            # deadline again on each fallback.
            if self.strategy in ("adaptive", "feedback") and pred and                     all(r["rejected"] or r["pred"]["latency_s"] > self.deadline for r in rows):
                rec["constraints_infeasible"] = True
            attempt = {"config": cid, "predicted_s": pred["latency_s"] if pred else None}
            t0 = time.perf_counter()
            try:
                out, obs = self._execute(cid, X)
            except Exception as e:  # noqa: BLE001
                attempt.update(ok=False, error=str(e)[:160], elapsed_s=time.perf_counter() - t0)
                rec["attempts"].append(attempt)
                if self.est is not None:
                    planned = pred["upload_bytes"] if pred else 0
                    self.est.observe_failure(cid, planned, self.deadline)
                if self.strategy == "feedback" and len(exclude) < 2                         and not rec.get("constraints_infeasible"):
                    exclude.append(cid)
                    if self.est is not None:
                        rec["probe_s"] += self._probe()      # conditions changed: look again
                    continue
                rec.update(ok=False, error=attempt["error"])
                break
            attempt.update(ok=True, elapsed_s=time.perf_counter() - t0, **{
                k: obs[k] for k in ("up_bytes", "down_bytes", "compute_s", "crypto_s", "http_s")})
            rec["attempts"].append(attempt)
            if self.est is not None:
                if obs["upload_bytes"]:
                    self.est.observe_upload(obs["upload_bytes"], obs["upload_s"])
                p = self.opt.profile[cid]
                drift = self.est.observe_request(
                    cid, obs["n_ct"], obs["up_bytes"], obs["down_bytes"], obs["http_s"],
                    obs["compute_s"], pred["compute_s"] if pred else p["srv_s"],
                    obs["crypto_s"], pred["crypto_s"] if pred else 0.0, n_requests=obs["requests"])
                if drift and self.strategy == "feedback":
                    self.pending_probe = True
            rec.update(ok=True, config=cid, outputs=out)
            if self.escalate:
                self._escalate(cid, X, out, rec)
            break

        self.served += 1
        rec["latency_s"] = time.perf_counter() - t_start
        rec["config"] = rec.get("config", rec["attempts"][-1]["config"] if rec["attempts"] else None)
        rec["predicted_s"] = rec["attempts"][-1]["predicted_s"] if rec["attempts"] else None
        return rec.pop("outputs", None), rec


def decide_offline(profile, workload, link, constraints=None):
    """The 'manual' baseline: the single configuration an expert would fix in
    advance -- the one minimising predicted total time for the whole workload
    on a nominal link, starting with nothing cached."""
    opt = Optimizer(profile, constraints)
    est = FeedbackEstimator(link, learn=False)
    allowed = {r["id"] for r in opt.rank(1, est, {}) if not r["rejected"]}
    best, best_t = None, float("inf")
    for cid in allowed:
        state, total = {}, 0.0
        for n in workload:
            total += opt.predict(cid, n, est, state)["latency_s"]
            state[cid] = {"keys": True, "session": True, "cached": True}
        if total < best_t:
            best, best_t = cid, total
    return best, best_t
