"""
A link emulator that can actually drop packets, using Linux `tc netem`.

Why this exists
---------------
netem_proxy.py shapes a TCP byte stream in Python: it can delay chunks and
cap the rate, but it can NOT lose packets. By the time bytes reach it, TCP has
already delivered them in order; dropping some would corrupt the stream, not
emulate loss. Real loss has to happen below TCP, in the kernel, which on
Windows means borrowing a Linux kernel -- here, a container:

    client ---> [ netem_proxy, counting only ] ---> [ container: tc netem ] ---> server
                                                      delay + loss + rate

Inside the container, `socat` relays TCP to the server on the host, and a
`netem` queueing discipline on the container's interface adds delay, loss and
a rate cap to everything the container sends. Both relayed directions leave
through that interface -- container to server, and container back to the
client -- so both are shaped, and a one-way delay of d appears as a round-trip
of roughly 2d.

Honest limits: loss and delay are applied on egress only (ingress is
unshaped), the rate cap is shared by both directions, and everything still
runs on one machine. What it does give, which the Python proxy cannot, is real
packet loss and therefore real TCP retransmission and congestion-control
behaviour.

    python docker_netem.py --check          # start, measure, report, stop
"""
import argparse
import json
import subprocess
import time
import urllib.request

IMAGE = "alpine:3.20"
CONTAINER = "he-netem"


class DockerUnavailable(RuntimeError):
    pass


def docker_ok():
    try:
        subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"],
                       capture_output=True, timeout=20, check=True)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def ensure_image(image=IMAGE):
    have = subprocess.run(["docker", "image", "inspect", image],
                          capture_output=True, text=True)
    if have.returncode == 0:
        return False
    pull = subprocess.run(["docker", "pull", image], capture_output=True, text=True, timeout=600)
    if pull.returncode != 0:
        raise DockerUnavailable(f"could not pull {image}: {pull.stderr[-200:]}")
    return True


class DockerNetem:
    """A shaped, lossy relay in a container. Same interface as NetemProxy:
    .start(), .stop(), .url"""

    def __init__(self, listen_port, target_port=5001, delay_ms=15.0, loss_pct=1.0,
                 rate_mbit=None, name=CONTAINER, image=IMAGE):
        self.listen_port, self.target_port = listen_port, target_port
        self.delay_ms, self.loss_pct, self.rate_mbit = delay_ms, loss_pct, rate_mbit
        self.name, self.image = name, image

    def _netem_args(self):
        parts = []
        if self.delay_ms:
            parts.append(f"delay {self.delay_ms}ms")
        if self.loss_pct:
            parts.append(f"loss {self.loss_pct}%")
        if self.rate_mbit:
            parts.append(f"rate {self.rate_mbit}mbit")
        return " ".join(parts) or "delay 0ms"

    def start(self, timeout=180):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        script = (
            "set -e; "
            "apk add --no-cache iproute2 socat >/dev/null 2>&1; "
            f"tc qdisc replace dev eth0 root netem {self._netem_args()}; "
            "echo READY; "
            f"exec socat TCP-LISTEN:{self.listen_port},fork,reuseaddr "
            f"TCP:host.docker.internal:{self.target_port}"
        )
        cmd = ["docker", "run", "-d", "--rm", "--name", self.name,
               "--cap-add", "NET_ADMIN",
               "--add-host", "host.docker.internal:host-gateway",
               "-p", f"{self.listen_port}:{self.listen_port}",
               self.image, "sh", "-c", script]
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode != 0:
            raise DockerUnavailable(f"docker run failed: {run.stderr[-300:]}")
        deadline = time.time() + timeout
        while time.time() < deadline:
            logs = subprocess.run(["docker", "logs", self.name], capture_output=True, text=True)
            if "READY" in logs.stdout:
                break
            if subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", self.name],
                              capture_output=True, text=True).stdout.strip() != "true":
                raise DockerUnavailable(f"container exited: {logs.stdout[-300:]}{logs.stderr[-300:]}")
            time.sleep(1)
        else:
            self.stop()
            raise DockerUnavailable("container did not become ready")
        # socat needs a moment more before it accepts connections
        for _ in range(int(timeout)):
            try:
                urllib.request.urlopen(f"{self.url}/v2/ping", timeout=5).read()
                return self
            except Exception:                      # noqa: BLE001 - polling until it answers
                time.sleep(1)
        self.stop()
        raise DockerUnavailable("relay never answered /v2/ping (is server.py running?)")

    def stop(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)

    def qdisc(self):
        """What the kernel says is configured -- evidence, not a claim."""
        r = subprocess.run(["docker", "exec", self.name, "tc", "-s", "qdisc", "show", "dev", "eth0"],
                           capture_output=True, text=True)
        return r.stdout.strip()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.listen_port}"


def measure(url, probe_bytes=1 << 20, pings=7):
    """
    Round-trip time and upload throughput through a link, measured.

    Uses ONE kept-alive connection, as the real client does. Opening a fresh
    connection per request would pay the TCP handshake -- two extra one-way
    delays -- and report an RTT about three times the truth.
    """
    import os
    import statistics

    import requests
    http = requests.Session()
    http.get(f"{url}/v2/ping", timeout=30)
    rtts = []
    for _ in range(pings):
        t0 = time.perf_counter()
        http.get(f"{url}/v2/ping", timeout=30)
        rtts.append(time.perf_counter() - t0)
    payload = os.urandom(probe_bytes)
    t0 = time.perf_counter()
    http.post(f"{url}/v2/probe", data=payload, timeout=120)
    up_s = time.perf_counter() - t0
    return {"rtt_ms": statistics.median(rtts) * 1000,
            "rtt_ms_max": max(rtts) * 1000,
            "up_mbit": probe_bytes * 8 / up_s / 1e6,
            "upload_s": up_s}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="measure the emulator and report")
    ap.add_argument("--port", type=int, default=5701)
    ap.add_argument("--delay-ms", type=float, default=15.0)
    ap.add_argument("--rate-mbit", type=float, default=40.0)
    ap.add_argument("--loss", type=float, nargs="*", default=[0.0, 1.0, 5.0])
    a = ap.parse_args()

    if not docker_ok():
        raise SystemExit("Docker is not running. Start Docker Desktop and try again.")
    print("image:", "pulled" if ensure_image() else "already present")

    rows = []
    for loss in a.loss:
        em = DockerNetem(a.port, delay_ms=a.delay_ms, loss_pct=loss, rate_mbit=a.rate_mbit)
        em.start()
        try:
            m = measure(em.url)
            m["loss_pct"] = loss
            rows.append(m)
            print(f"  loss {loss:>4.1f}%: RTT {m['rtt_ms']:6.1f} ms (max {m['rtt_ms_max']:6.1f}), "
                  f"upload {m['up_mbit']:5.1f} Mbit/s, 1 MB in {m['upload_s']:.2f} s", flush=True)
            if loss == a.loss[0]:
                print("  kernel qdisc:", em.qdisc().splitlines()[0])
        finally:
            em.stop()
    with open("docker_netem_check.json", "w") as f:
        json.dump({"delay_ms": a.delay_ms, "rate_mbit": a.rate_mbit, "rows": rows}, f, indent=2)
    print("wrote docker_netem_check.json")


if __name__ == "__main__":
    main()
