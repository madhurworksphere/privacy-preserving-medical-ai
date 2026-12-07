"""
Local TLS for the federated-learning server: a private certificate authority,
a server certificate signed by it, and a TLS 1.3-only server context.

Why TLS on top of everything else
---------------------------------
Secure aggregation already hides each hospital's update from the SERVER, and
every request is signed. TLS protects against a different party: anyone on the
network path. Without it, an eavesdropper still sees who talks to whom, when,
and how much, and in the homomorphic-encryption mode -- where hospitals share
one consortium key -- a hospital that could sniff the wire could decrypt a
PEER's ciphertext. TLS closes both.

Why a private CA, not a self-signed certificate that clients "just trust"
------------------------------------------------------------------------
Clients verify the server against ca.pem, with hostname checking left ON. The
alternative everyone reaches for in demos, verify=False, disables exactly the
check that stops a man-in-the-middle, and would make the TLS decorative.

The CA's private key is written to tls/ca.key. In a real deployment it would
live offline or in an HSM; here it is local and gitignored.
"""
import datetime
import ipaddress
import os
import ssl

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

TLS_DIR = "tls"


def _write(path, data):
    with open(path, "wb") as f:
        f.write(data)


def _key_pem(key):
    return key.private_bytes(serialization.Encoding.PEM,
                             serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


def ensure_certs(directory=TLS_DIR, days=30):
    """Create the CA and server certificate if missing. Returns (ca, cert, key) paths."""
    ca_path = os.path.join(directory, "ca.pem")
    cert_path = os.path.join(directory, "server.pem")
    key_path = os.path.join(directory, "server.key")
    if all(os.path.exists(p) for p in (ca_path, cert_path, key_path)):
        return ca_path, cert_path, key_path

    os.makedirs(directory, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Hospital Consortium Local CA")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name).issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=days))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.KeyUsage(digital_signature=False, content_commitment=False,
                                     key_encipherment=False, data_encipherment=False,
                                     key_agreement=False, key_cert_sign=True, crl_sign=True,
                                     encipher_only=False, decipher_only=False), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),
                       critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    server_key = ec.generate_private_key(ec.SECP256R1())
    server_cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")]))
        .issuer_name(ca_name)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=days))
        # Clients connect to 127.0.0.1 (directly or via the netem proxy), so the
        # IP must be in the SAN for hostname verification to pass honestly.
        .add_extension(x509.SubjectAlternativeName([
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        ]), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        # Key identifiers link the certificate to its issuer. Python 3.13+
        # verifies in RFC 5280 strict mode by default and rejects a chain
        # without them -- the right call, so the fix goes here, not in
        # loosening the client's checks.
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(server_key.public_key()),
                       critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
                       critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    _write(os.path.join(directory, "ca.key"), _key_pem(ca_key))
    _write(ca_path, ca_cert.public_bytes(serialization.Encoding.PEM))
    _write(key_path, _key_pem(server_key))
    _write(cert_path, server_cert.public_bytes(serialization.Encoding.PEM))
    return ca_path, cert_path, key_path


def server_context(cert_path, key_path):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(cert_path, key_path)
    return ctx
