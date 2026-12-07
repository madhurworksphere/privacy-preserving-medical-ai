"""
A small network emulator: a TCP proxy that adds latency and caps bandwidth.

Everything else in this project runs on localhost, where a round trip costs
~0.1 ms and bandwidth is effectively unlimited. That hides the questions that
matter once client and server are actually apart -- "is one 10 MB request
better than 30 small ones?" has a different answer on fibre than on a mobile
link. This puts a real, shaped link between them.

    client ---> [ proxy :5002 ] ---> server :5001
                  +RTT/2 each way
                  token-bucket rate limit per direction

It shapes real TCP byte streams, so it is protocol-agnostic: HTTP, keep-alive
and chunked bodies all pass through unmodified.

Honest limits of the model: it adds propagation delay and a bandwidth cap. It
does not model packet loss, jitter, reordering, or TCP congestion-control
dynamics (Linux `tc netem` does). The shaping resolution is one read chunk
(64 KB), so very small transfers are slightly under-delayed.

    python netem_proxy.py --rtt-ms 80 --up-mbps 8 --down-mbps 30
"""
import argparse
import queue
import socket
import threading
import time

CHUNK = 64 * 1024

PROFILES = {
    # name        RTT ms  up Mbit/s  down Mbit/s
    "fiber":      (4,     200.0,     200.0),
    "wifi":       (8,     100.0,     100.0),
    "broadband":  (30,    40.0,      100.0),
    "mobile":     (80,    8.0,       30.0),
    "satellite":  (600,   20.0,      50.0),    # high latency, decent bandwidth
    "constrained": (40,   2.0,       4.0),     # low latency, very little bandwidth
}


class _ShapedPipe:
    """One direction of a connection: delay every chunk, then pace it.

    The delay and rate are read from `link()` for every chunk, so a proxy's
    conditions can be changed while connections are open (set_link): that is
    how a link that degrades mid-session is emulated."""

    def __init__(self, src, dst, link, counter):
        self.src, self.dst = src, dst
        self.link = link                                   # () -> (delay_s, rate_bps)
        self.q = queue.Queue()
        self.counter = counter

    def start(self):
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._write, daemon=True).start()

    def _read(self):
        try:
            while True:
                data = self.src.recv(CHUNK)
                if not data:
                    break
                self.q.put((time.perf_counter(), data))
        except OSError:
            pass
        self.q.put(None)

    def _write(self):
        next_free = 0.0   # virtual clock: when the link is next idle
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                arrived, data = item
                delay_s, rate_bps = self.link()
                rate = rate_bps / 8.0 if rate_bps else None   # bytes per second
                # Propagation delay: the chunk cannot leave before this.
                ready = arrived + delay_s
                # Serialisation delay: the link is busy sending earlier bytes.
                start = max(ready, next_free)
                wait = start - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                self.dst.sendall(data)
                self.counter[0] += len(data)
                if rate:
                    next_free = start + len(data) / rate
                    # Hold here so the sender genuinely experiences the cap.
                    wait = next_free - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
        except OSError:
            pass
        finally:
            try:
                self.dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass


class NetemProxy:
    def __init__(self, listen_port=5002, target_port=5001, rtt_ms=0.0,
                 up_mbps=None, down_mbps=None, host="127.0.0.1"):
        self.listen_port, self.target_port, self.host = listen_port, target_port, host
        self.one_way = rtt_ms / 2000.0
        self.up_bps = up_mbps * 1e6 if up_mbps else None
        self.down_bps = down_mbps * 1e6 if down_mbps else None
        self.bytes_up, self.bytes_down = [0], [0]
        self._sock = None
        self._stop = threading.Event()

    def start(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # Bound to loopback only: an emulator should never be reachable
        # from the real network.
        s.bind((self.host, self.listen_port))
        s.listen(32)
        s.settimeout(0.5)
        self._sock = s
        threading.Thread(target=self._accept_loop, daemon=True).start()
        return self

    def _accept_loop(self):
        while not self._stop.is_set():
            try:
                client, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                upstream = socket.create_connection((self.host, self.target_port))
            except OSError:
                client.close()
                continue
            for sk in (client, upstream):
                sk.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            _ShapedPipe(client, upstream, lambda: (self.one_way, self.up_bps), self.bytes_up).start()
            _ShapedPipe(upstream, client, lambda: (self.one_way, self.down_bps), self.bytes_down).start()

    def set_link(self, rtt_ms, up_mbps=None, down_mbps=None):
        """Change the emulated link; applies to open connections from the next chunk."""
        self.one_way = rtt_ms / 2000.0
        self.up_bps = up_mbps * 1e6 if up_mbps else None
        self.down_bps = down_mbps * 1e6 if down_mbps else None

    def stop(self):
        self._stop.set()
        if self._sock:
            self._sock.close()

    @property
    def url(self):
        return f"http://{self.host}:{self.listen_port}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--listen", type=int, default=5002)
    ap.add_argument("--target", type=int, default=5001)
    ap.add_argument("--profile", choices=sorted(PROFILES))
    ap.add_argument("--rtt-ms", type=float, default=0.0)
    ap.add_argument("--up-mbps", type=float)
    ap.add_argument("--down-mbps", type=float)
    a = ap.parse_args()
    if a.profile:
        a.rtt_ms, a.up_mbps, a.down_mbps = PROFILES[a.profile]
    p = NetemProxy(a.listen, a.target, a.rtt_ms, a.up_mbps, a.down_mbps).start()
    print(f"netem proxy {p.url} -> :{a.target}  RTT {a.rtt_ms:.0f} ms, "
          f"up {a.up_mbps or 'unlimited'} Mbit/s, down {a.down_mbps or 'unlimited'} Mbit/s")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        p.stop()


if __name__ == "__main__":
    main()
