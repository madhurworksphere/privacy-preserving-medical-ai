"""
Privacy-accuracy-communication planning for federated training.

Given the hospitals' network links, how many there are, and the privacy the
consortium requires, predict what one training round costs in each
aggregation mode and pick the cheapest mode that satisfies the requirements.

    plain    the coordinator sees every hospital's update     1 phase
    secagg   the coordinator sees only the sum (masking)      4 phases
    he       the coordinator sees only an encrypted sum       1 phase, large

The round-time model
--------------------
A phase closes when every hospital has submitted, so each phase costs as much
as its SLOWEST hospital:

    T_round = C0(mode, n) + sum over phases p of
              max over hospitals h of ( RTT_h + up_p(n) / upBps_h + down_p(n) / downBps_h )

  up_p(n), down_p(n)  bytes one hospital sends and receives in phase p, as
                      measured on the wire (TLS and HTTP headers included) by
                      fl_planner_benchmark.py, and interpolated linearly in n
                      (secure aggregation's key-share messages grow with n)
  C0(mode, n)         everything that is not the network: local training,
                      signing, masking or encryption, server aggregation --
                      measured on an unshaped localhost link

Accuracy side
-------------
All three modes compute the same weighted average, so they converge in the
same number of rounds (measured: fl_results.json). Differential privacy does
change accuracy, and how much depends on the number of hospitals; that is
read from the measured fl_dp_results.json, never extrapolated beyond it.
"""
import json
import math

MODES = ["plain", "secagg", "he"]
PHASES = {"plain": ["plain"], "secagg": ["advertise", "share", "submit", "unmask"], "he": ["he_submit"]}
WHAT_SERVER_SEES = {"plain": "every individual update",
                    "secagg": "only the sum of updates",
                    "he": "only an encrypted sum"}


def _interp(points, x):
    """Linear interpolation / extrapolation through (x, y) points sorted by x."""
    pts = sorted(points)
    if len(pts) == 1:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            break
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


class FLPlanner:
    def __init__(self, calibration, dp_results=None, fl_results=None):
        self.cal = calibration
        self.dp = dp_results
        self.fl = fl_results

    @classmethod
    def from_files(cls, cal="fl_calibration.json", dp="fl_dp_results.json", fl="fl_results.json"):
        def load(p):
            try:
                with open(p) as f:
                    return json.load(f)
            except OSError:
                return None
        return cls(load(cal), load(dp), load(fl))

    # ---------------------------------------------------------------- costs
    def phase_bytes(self, mode, phase, n):
        table = self.cal["bytes"][mode]
        up = _interp([(int(k), v[phase]["up"]) for k, v in table.items()], n)
        down = _interp([(int(k), v[phase]["down"]) for k, v in table.items()], n)
        return up, down

    def base_time(self, mode, n):
        return _interp([(int(k), v) for k, v in self.cal["c0_s"][mode].items()], n)

    def predict_round(self, mode, links):
        """links: list of (rtt_ms, up_mbps, down_mbps), one per hospital."""
        n = len(links)
        t = self.base_time(mode, n)
        up_total = down_total = 0.0
        for phase in PHASES[mode]:
            up_b, down_b = self.phase_bytes(mode, phase, n)
            t += max(rtt / 1000 + up_b * 8 / (up * 1e6) + down_b * 8 / (down * 1e6)
                     for rtt, up, down in links)
            up_total += up_b
            down_total += down_b
        return {"round_s": t, "up_bytes_per_hospital": up_total,
                "down_bytes_per_hospital": down_total, "phases": len(PHASES[mode])}

    # ---------------------------------------------------------------- accuracy
    def rounds_to(self, target):
        """Rounds the (mode-independent) federated model needs to reach target accuracy."""
        if not self.fl:
            return None
        curve = self.fl["part_a"]["secagg"]["curve"]
        return next((i + 1 for i, a in enumerate(curve) if a >= target), None)

    def dp_accuracy(self, hospitals):
        """Measured accuracy at epsilon = 10 for this federation size, or None
        outside the measured range (5..100 hospitals)."""
        if not self.dp:
            return None
        pts = [(c["hospitals"], c["accuracy"]) for c in self.dp["crowd"]]
        lo, hi = min(p[0] for p in pts), max(p[0] for p in pts)
        if not lo <= hospitals <= hi:
            return None
        return _interp([(math.log(h), a) for h, a in pts], math.log(hospitals))

    # ---------------------------------------------------------------- decision
    def plan(self, links, hide_updates=True, target_accuracy=0.95, dp_epsilon=None, rounds=None):
        n = len(links)
        rounds = rounds or self.rounds_to(target_accuracy) or 20
        rows = []
        for mode in MODES:
            p = self.predict_round(mode, links)
            why = []
            if hide_updates and mode == "plain":
                why.append("coordinator would see individual updates")
            rows.append({"mode": mode, "sees": WHAT_SERVER_SEES[mode], "rejected": why,
                         "rounds": rounds, "time_to_target_s": p["round_s"] * rounds, **p})
        notes = []
        if dp_epsilon is not None:
            acc = self.dp_accuracy(n)
            if dp_epsilon != 10:
                notes.append("differential-privacy accuracy was measured at epsilon = 10 only")
            if acc is None:
                notes.append(f"no measurement for {n} hospitals (measured: 5-100)")
            elif acc < target_accuracy:
                notes.append(f"with DP, {n} hospitals reach {acc:.1%}, below the {target_accuracy:.0%} target: "
                             "add hospitals or relax the privacy budget")
        ok = sorted((r for r in rows if not r["rejected"]), key=lambda r: r["round_s"])
        return (ok[0] if ok else None), rows, notes
