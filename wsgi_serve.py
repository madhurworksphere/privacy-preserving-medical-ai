"""
Serving with HTTP keep-alive, which the Flask development server cannot do.

Werkzeug's dev server hardcodes `Connection: close` on every response -- its
own comment says "Always close the connection. This disables HTTP/1.1
keep-alive connections." On localhost that costs nothing. Over a real link it
costs a TCP handshake plus a TLS handshake on EVERY request, so a protocol
that takes four round trips of messages pays for four connections.

Measured on an emulated 600 ms satellite link, that was the difference between
a request costing 1.21 s and 0.61 s -- and it penalised multi-phase secure
aggregation four times over, which would have made the protocol comparison
meaningless.

So both servers run on production WSGI servers that speak HTTP/1.1 with
keep-alive, rather than on the development server.

Two servers, because of a Windows quirk
---------------------------------------
cheroot multiplexes keep-alive connections with a selector, and on Windows it
caps the select timeout at 50 ms, because (quoting its source) "select() does
not return when a socket is ready". So it notices a request on an idle
connection only at the next poll. Measured on loopback, regardless of payload:

    cheroot, default settings      ~61 ms per request
    cheroot, POLL_INTERVAL=2 ms    ~15 ms   (the Windows timer tick, 15.6 ms)
    waitress                       ~1.2 ms  (and scales with payload)

A 15 ms floor is larger than some of the link latencies emulated here, so
plain-HTTP serving uses waitress, which is properly event-driven. waitress
cannot terminate TLS, so the TLS server (federated learning) uses cheroot with
the reduced poll interval, and carries that ~15 ms per request. It is
negligible against that server's round times (2.46 s on the emulated satellite
link) but is stated rather than hidden.
"""
import ssl

import waitress
from cheroot.ssl.builtin import BuiltinSSLAdapter
from cheroot.wsgi import Server

POLL_INTERVAL = 0.002


def serve(app, host, port, cert=None, key=None, threads=32, tls13_only=True,
          poll_interval=POLL_INTERVAL):
    """
    Serve `app` forever, with keep-alive. Uses waitress for plain HTTP, and
    cheroot when cert/key are given, since waitress cannot terminate TLS.
    """
    if not (cert and key):
        waitress.serve(app, host=host, port=port, threads=threads, _quiet=True)
        return
    server = Server((host, port), app, numthreads=threads, request_queue_size=32)
    # Long polls block a worker thread until a round closes, so there must be
    # comfortably more threads than participants.
    server.timeout = 300
    server.expiration_interval = poll_interval
    if cert and key:
        adapter = BuiltinSSLAdapter(cert, key)
        if tls13_only:
            adapter.context.minimum_version = ssl.TLSVersion.TLSv1_3
        server.ssl_adapter = adapter
    try:
        server.start()
    except KeyboardInterrupt:
        server.stop()
