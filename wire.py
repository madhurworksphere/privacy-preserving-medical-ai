"""
Binary wire format for ciphertext transport, plus request signing.

Why replace base64-in-JSON
--------------------------
The v1 endpoints wrap every ciphertext in base64 inside JSON. Measured on this
project's ciphertexts, that inflates every byte on the wire by 1.333x -- pure
overhead, paid on the most expensive thing being sent. The obvious-looking fix,
compression, does nothing: CKKS ciphertext is statistically close to random
(7.97 bits/byte), and gzip/zlib-9 both shrink it by only 0.3%. So the saving
comes from not encoding, rather than from compressing.

Frame layout (all integers big-endian)
--------------------------------------
    magic      4 bytes   b"HEW1"
    hdr_len    u16       length of the JSON header
    header     hdr_len   UTF-8 JSON: session id, sequence number, etc.
    count      u16       number of ciphertext blobs
    repeated count times:
        blob_len u32
        blob     blob_len bytes

The header stays JSON because it is small and benefits from being readable;
only the bulky ciphertext goes raw.

This parser faces untrusted network input, so every length is checked against
both a hard cap and the bytes actually remaining BEFORE anything is sliced or
allocated. A frame claiming a 4 GB blob inside a 1 KB body is rejected, not
trusted.
"""
import hashlib
import json
import struct

MAGIC = b"HEW1"
MAX_HEADER = 16 * 1024                 # 16 KB of JSON is far more than needed
MAX_BLOBS = 64                         # 30 features + headroom
MAX_BLOB = 64 * 1024 * 1024            # a single ciphertext is ~0.33 MB
MAX_FRAME = 256 * 1024 * 1024


class FrameError(ValueError):
    """Raised for any malformed, truncated, or oversized frame."""


def pack(header, blobs):
    hdr = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(hdr) > MAX_HEADER:
        raise FrameError("header too large")
    if len(blobs) > MAX_BLOBS:
        raise FrameError("too many blobs")
    parts = [MAGIC, struct.pack(">H", len(hdr)), hdr, struct.pack(">H", len(blobs))]
    for b in blobs:
        if len(b) > MAX_BLOB:
            raise FrameError("blob too large")
        parts.append(struct.pack(">I", len(b)))
        parts.append(b)
    return b"".join(parts)


def unpack(data):
    if len(data) > MAX_FRAME:
        raise FrameError("frame too large")
    view = memoryview(data)
    pos = 0

    def take(n):
        nonlocal pos
        if n < 0 or pos + n > len(view):
            raise FrameError("truncated frame")
        chunk = view[pos:pos + n]
        pos += n
        return chunk

    if bytes(take(4)) != MAGIC:
        raise FrameError("bad magic")
    (hdr_len,) = struct.unpack(">H", take(2))
    if hdr_len > MAX_HEADER:
        raise FrameError("header too large")
    try:
        header = json.loads(bytes(take(hdr_len)).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise FrameError(f"bad header: {e}") from None
    if not isinstance(header, dict):
        raise FrameError("header must be an object")

    (count,) = struct.unpack(">H", take(2))
    if count > MAX_BLOBS:
        raise FrameError("too many blobs")
    blobs = []
    for _ in range(count):
        (blob_len,) = struct.unpack(">I", take(4))
        if blob_len > MAX_BLOB:
            raise FrameError("blob too large")
        blobs.append(bytes(take(blob_len)))
    if pos != len(view):
        raise FrameError("trailing bytes after frame")
    return header, blobs


# ---------------------------------------------------------------------------
# Signing
#
# The signature covers a digest of the header (minus the signature field) and
# every blob in order, so neither the metadata nor any ciphertext can be
# swapped, reordered, or truncated without detection.
# ---------------------------------------------------------------------------

def signing_digest(header, blobs):
    h = hashlib.sha256()
    unsigned = {k: v for k, v in header.items() if k != "sig"}
    h.update(json.dumps(unsigned, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    for b in blobs:
        h.update(struct.pack(">I", len(b)))
        h.update(hashlib.sha256(b).digest())
    return h.digest()


def content_hash(data):
    """Content address for a public HE context."""
    return hashlib.sha256(data).hexdigest()


def base64_json_size(blobs):
    """What the same blobs would cost as base64 strings in a JSON array."""
    # 4 bytes of base64 per 3 raw bytes, rounded up, plus quotes and a comma.
    return sum(4 * ((len(b) + 2) // 3) + 3 for b in blobs) + 2
