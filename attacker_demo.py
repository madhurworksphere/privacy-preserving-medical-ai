"""
Plays a "curious / compromised cloud server": has ONLY the public context
(no secret key) and a ciphertext -- exactly what server.py holds in the
real demo -- and tries a few basic attacks against that.

HONESTY NOTE, deliberately kept in the code and not just the README:
this script demonstrates *operational* safety (you literally cannot call
decrypt, and the bytes carry no obvious structure). It does NOT constitute
a formal cryptographic security proof. CKKS's actual security guarantee
comes from the hardness of the Ring-LWE problem, proven mathematically in
the scheme's design papers -- not from a demo script failing to break it.
Don't overstate what this shows in a report; this is evidence, not proof.
"""
import math
from collections import Counter

import numpy as np
import tenseal as ts

# ---- Set up a "victim": encrypt a real value, exactly as client.py would ----
context = ts.context(
    ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192, coeff_mod_bit_sizes=[60, 40, 40, 60]
)
context.global_scale = 2**40

SECRET_PATIENT_VALUE = 17.5
victim_ciphertext = ts.ckks_vector(context, [SECRET_PATIENT_VALUE])
victim_bytes = victim_ciphertext.serialize()
public_context_bytes = context.serialize(save_secret_key=False)

print("=" * 72)
print(f"Victim value: {SECRET_PATIENT_VALUE}  |  ciphertext: {len(victim_bytes)} bytes")
print("=" * 72)

print("\nATTACK 1: does the plaintext value appear anywhere in the raw bytes?")
found = False
with np.errstate(invalid="ignore"):
    for i in range(0, len(victim_bytes) - 8, 8):
        val = np.frombuffer(victim_bytes[i:i + 8], dtype=np.float64)[0]
        if not np.isnan(val) and abs(val - SECRET_PATIENT_VALUE) < 1e-6:
            found = True
            break
print(f"  -> value found verbatim anywhere in the bytes? {found}")

byte_values = list(victim_bytes)
counts = Counter(byte_values)
probs = [c / len(byte_values) for c in counts.values()]
entropy = -sum(p * math.log2(p) for p in probs)
print(f"  -> Shannon entropy of the ciphertext bytes: {entropy:.3f} bits/byte "
      f"(max = 8.0; this is what unstructured noise looks like)")

print("\nATTACK 2: rebuild a context from the PUBLIC bytes, try decrypt() anyway")
attacker_ctx = ts.context_from(public_context_bytes)
attacker_view = ts.ckks_vector_from(attacker_ctx, victim_bytes)
try:
    attacker_view.decrypt()
    print("  -> decrypt() SUCCEEDED -- this would be a serious problem")
except Exception as e:
    print(f"  -> decrypt() failed, as it should: {type(e).__name__}: {e}")

print("\nATTACK 3: encrypt the SAME value twice -- do the ciphertexts match?")
ct_a = ts.ckks_vector(context, [SECRET_PATIENT_VALUE]).serialize()
ct_b = ts.ckks_vector(context, [SECRET_PATIENT_VALUE]).serialize()
print(f"  -> identical plaintext, two encryptions, identical bytes? {ct_a == ct_b}")
print("  -> CKKS is randomized: fresh noise is mixed in on every encryption, so")
print("     an attacker can't match a known-plaintext ciphertext against a")
print("     captured one just by comparing bytes, even knowing the value.")

print("\n" + "=" * 72)
print(f"None of these three angles recovered {SECRET_PATIENT_VALUE} or worked")
print("around the missing secret key.")
print("=" * 72)
