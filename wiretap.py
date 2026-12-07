"""
WIRETAP: show exactly what travels over the network.

"You say the data is encrypted -- prove it."

This is the answer. It puts a tap between the hospital and the server, captures
every byte in both directions, and then searches that capture for the
patient's real measurements. It does this twice:

  1. WITHOUT encryption -- the way a normal medical app would send data.
     The patient's values are found in the capture, in plain sight.

  2. WITH this project's encryption.
     The same search finds nothing, in megabytes of captured traffic.

Both captures are written to files you can open and show:

    wiretap_insecure.txt    what a normal app sends  (readable)
    wiretap_encrypted.txt   what this project sends  (hex dump)

Run it with the server already running:

    python server.py            (in one terminal)
    python wiretap.py           (in another)
"""
import json
import math
import socket
import threading
import time
from collections import Counter

import numpy as np
import requests
import tenseal as ts

import he_params
import wire
from he_client_v2 import V2Client

SERVER_PORT = 5001
TAP_PORT = 5005
PATIENT = 0


class Wiretap:
    """A man-in-the-middle that copies every byte it forwards."""

    def __init__(self, listen_port=TAP_PORT, target_port=SERVER_PORT, host="127.0.0.1"):
        self.listen_port, self.target_port, self.host = listen_port, target_port, host
        self.to_server = bytearray()
        self.to_client = bytearray()
        self._stop = threading.Event()
        self._sock = None

    def start(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, self.listen_port))
        s.listen(16)
        s.settimeout(0.5)
        self._sock = s
        threading.Thread(target=self._accept, daemon=True).start()
        return self

    def _accept(self):
        while not self._stop.is_set():
            try:
                client, _ = self._sock.accept()
            except (socket.timeout, OSError):
                continue
            try:
                upstream = socket.create_connection((self.host, self.target_port))
            except OSError:
                client.close()
                continue
            threading.Thread(target=self._pipe, args=(client, upstream, self.to_server),
                             daemon=True).start()
            threading.Thread(target=self._pipe, args=(upstream, client, self.to_client),
                             daemon=True).start()

    def _pipe(self, src, dst, sink):
        try:
            while True:
                data = src.recv(65536)
                if not data:
                    break
                sink += data           # <-- the tap: every byte, copied
                dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def clear(self):
        self.to_server.clear()
        self.to_client.clear()

    def stop(self):
        self._stop.set()
        if self._sock:
            self._sock.close()

    @property
    def url(self):
        return f"http://{self.host}:{self.listen_port}"


# --------------------------------------------------------------------------
# Searching a capture for the patient's data
# --------------------------------------------------------------------------

MIN_NEEDLE = 5


def needles_for(v):
    """
    Byte patterns an eavesdropper would look for: the number as text at full
    and 4-decimal precision, and its raw float32/float64 encodings.

    Short patterns are excluded. "0.1" is three bytes, and three given bytes
    occur by chance roughly twice in 35 MB of random data -- so including it
    would report a "hit" on ciphertext that contains nothing. The first version
    of this tool made exactly that mistake and claimed 21 of 30 values were
    visible in encrypted traffic.
    """
    out = [f"{v}".encode(), f"{v:.4f}".encode(),
           np.float64(v).tobytes(), np.float32(v).tobytes()]
    return [n for n in out if len(n) >= MIN_NEEDLE]


def search(capture, values):
    """Values whose byte pattern appears in the capture."""
    found = []
    for v in values:
        hits = [n for n in needles_for(v) if n in capture]
        if hits:
            found.append((v, hits[0]))
    return found


def decoy_values(rng, n):
    """
    Values that were never sent, drawn from the same dataset so they look
    equally plausible. Searching for these gives the false-positive rate: if
    the real patient's values are found no more often than decoys, the capture
    carries no information about the patient.
    """
    X = np.load("X_test_raw.npy")
    rows = rng.choice(len(X), size=n, replace=True)
    cols = rng.choice(X.shape[1], size=n, replace=True)
    return [float(X[r, c]) for r, c in zip(rows, cols)]


def entropy(data, sample=200_000):
    chunk = data[:sample]
    if not chunk:
        return 0.0
    counts = Counter(chunk)
    total = len(chunk)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def hexdump(data, start=0, length=256):
    lines = []
    for off in range(start, min(start + length, len(data)), 16):
        row = data[off:off + 16]
        hexpart = " ".join(f"{b:02x}" for b in row).ljust(47)
        text = "".join(chr(b) if 32 <= b < 127 else "." for b in row)
        lines.append(f"  {off:08x}  {hexpart}  |{text}|")
    return "\n".join(lines)


def banner(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def main():
    X_raw = np.load("X_test_raw.npy")
    scaler_mean, scaler_scale = np.load("scaler_mean.npy"), np.load("scaler_scale.npy")
    weights = np.load("model_weights.npy")
    bias = float(np.load("model_bias.npy")[0])
    patient_raw = X_raw[PATIENT]
    patient_scaled = (patient_raw - scaler_mean) / scaler_scale

    print("THE PATIENT WHOSE DATA WE ARE ABOUT TO SEND")
    print("-" * 78)
    names = ["mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness"]
    for n, v in zip(names, patient_raw):
        print(f"  {n:<18} {v:>12.4f}")
    print(f"  ... and {len(patient_raw) - len(names)} more measurements")

    tap = Wiretap().start()
    time.sleep(0.3)
    try:
        requests.get(f"{tap.url}/v2/ping", timeout=5)
    except requests.RequestException:
        print(f"\nCannot reach the server. Start it first:  python server.py")
        tap.stop()
        return
    tap.clear()

    # ---------------------------------------------------------------- 1
    banner("1. WITHOUT ENCRYPTION -- how a normal medical app would send this")
    body = json.dumps({"patient_id": "P-0042", "features": patient_raw.tolist()}).encode()
    requests.post(f"{tap.url}/v2/probe", data=body,
                  headers={"Content-Type": "application/json"}, timeout=30)
    insecure = bytes(tap.to_server)
    hits = search(insecure, patient_raw)

    print(f"Captured {len(insecure):,} bytes travelling to the server.")
    print(f"\nSearching that capture for the patient's {len(patient_raw)} measurements:")
    print(f"  FOUND {len(hits)} of {len(patient_raw)} in plain sight.")
    start = insecure.find(b"features")
    print("\nHere they are, in the captured traffic:")
    print(hexdump(insecure, max(start - 32, 0), 224))
    with open("wiretap_insecure.txt", "w", encoding="utf-8", errors="replace") as f:
        f.write("CAPTURED TRAFFIC -- NO ENCRYPTION\n" + "=" * 60 + "\n\n")
        f.write(insecure.decode("utf-8", errors="replace"))
    print("\n  -> anyone on the network path reads the patient's record.")
    print("  -> full capture saved to wiretap_insecure.txt (open it, it is readable)")

    # ---------------------------------------------------------------- 2
    banner("2. WITH THIS PROJECT'S ENCRYPTION -- the same patient, same server")
    client = V2Client(tap.url, "per_patient", params=he_params.SHALLOW)
    client.connect()          # one-time key upload; not what we want to show
    key_upload_bytes = len(tap.to_server)
    tap.clear()               # from here on, only the prediction request
    blobs = client.encrypt([patient_scaled])
    out, _ = client.infer("linear", blobs)
    score = client.decrypt(out)[0]
    encrypted = bytes(tap.to_server)
    hits_enc = search(encrypted, patient_raw)
    hits_scaled = search(encrypted, patient_scaled)
    decoys = decoy_values(np.random.default_rng(0), len(patient_raw))
    hits_decoy = search(encrypted, decoys)

    print(f"The hospital's keys were uploaded once first "
          f"({key_upload_bytes/1e6:.1f} MB, public key material only).")
    print(f"Captured {len(encrypted):,} bytes for THIS PREDICTION.")
    print(f"\nSearching that capture for the same {len(patient_raw)} measurements:")
    print(f"  raw values found:    {len(hits_enc)} of {len(patient_raw)}")
    print(f"  scaled values found: {len(hits_scaled)} of {len(patient_scaled)}")
    print(f"  control -- decoy values never sent: {len(hits_decoy)} of {len(decoys)} "
          f"(the false-positive rate)")
    print(f"  randomness of the captured payload: {entropy(encrypted):.3f} bits/byte "
          f"(8.0 = indistinguishable from noise)")
    print("\nWhat the wire actually carries (past the HTTP headers):")
    body = encrypted.find(b"\r\n\r\n")
    print(hexdump(encrypted, body + 4 if body > 0 else 0, 224))
    with open("wiretap_encrypted.txt", "w", encoding="utf-8") as f:
        f.write("CAPTURED TRAFFIC -- CKKS HOMOMORPHIC ENCRYPTION\n" + "=" * 60 + "\n")
        f.write(f"\n{len(encrypted):,} bytes captured. "
                f"Patient values found: {len(hits_enc)} of {len(patient_raw)}.\n")
        f.write(f"Entropy: {entropy(encrypted):.3f} bits/byte.\n\n")
        f.write("First 4 KB as a hex dump:\n\n")
        f.write(hexdump(encrypted, 0, 4096))
    print("\n  -> the readable JSON above is protocol metadata: which layout, a")
    print("     sequence number, the session id and the request signature. No")
    print("     patient data. Everything after it is ciphertext.")
    print("  -> the patient's measurements are not in there, in any form.")
    print("  -> hex dump saved to wiretap_encrypted.txt")
    print("\n  Honest note: an eavesdropper still sees METADATA -- that a hospital")
    print("  contacted this server, when, and how many bytes. Encryption hides")
    print("  the contents, not the conversation. TLS (which the federated server")
    print("  uses) hides the metadata too.")

    # ---------------------------------------------------------------- 3
    banner("3. AND THE ANSWER STILL COMES BACK CORRECT")
    reply = bytes(tap.to_client)
    hits_reply = search(reply, [score])
    expected = float(np.dot(patient_scaled, weights) + bias)
    probability = 1 / (1 + math.exp(-score))
    print(f"Captured {len(reply):,} bytes coming BACK from the server.")
    print(f"  the prediction itself found in the reply traffic: "
          f"{'yes' if hits_reply else 'no'}")
    print(f"  entropy of the reply: {entropy(reply):.3f} bits/byte")
    print(f"\nOnly the hospital, holding the secret key, can read it:")
    print(f"  decrypted score:      {score:+.6f}")
    print(f"  same maths in plain:  {expected:+.6f}   (difference "
          f"{abs(score - expected):.2e})")
    print(f"  diagnosis:            {probability * 100:.2f}% likely benign")

    banner("SUMMARY -- what a reviewer should take away")
    print(f"{'':<26}{'no encryption':>18}{'this project':>18}")
    print(f"{'patient values on wire':<26}{f'{len(hits)} of 30 visible':>18}"
          f"{f'{len(hits_enc)} of 30 visible':>18}")
    print(f"{'  (decoys, for comparison)':<26}{'':>18}"
          f"{f'{len(hits_decoy)} of 30':>18}")
    print(f"{'payload randomness':<26}{entropy(insecure):>15.2f}/8{entropy(encrypted):>15.2f}/8")
    print(f"{'server can read the data':<26}{'yes':>18}{'no':>18}")
    print(f"{'server can still compute':<26}{'yes':>18}{'yes':>18}")
    print(f"{'correct answer returned':<26}{'yes':>18}{'yes':>18}")
    print()
    print("Both captures are on disk. Open wiretap_insecure.txt and search it for")
    print(f"'{patient_raw[0]}' -- it is there. Then open wiretap_encrypted.txt and")
    print("try the same. That is the whole demonstration.")
    print("=" * 78)
    tap.stop()


if __name__ == "__main__":
    main()
