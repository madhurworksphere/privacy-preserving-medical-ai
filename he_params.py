"""
Shared CKKS parameter sets, in one place so every script agrees on them and
so the depth budget is documented rather than folded into magic numbers.

CKKS spends one "level" of its modulus chain on every multiplication. The
chain length is set by coeff_mod_bit_sizes, and the total bit-length of that
chain is capped by the ring degree if you want to keep 128-bit security:

    poly_modulus_degree   max total coeff modulus bits (128-bit security)
    8192                  218
    16384                 438

That cap is the whole reason deeper circuits cost more: more multiplications
require a longer chain, a longer chain requires a bigger ring, and a bigger
ring makes every single operation slower. The two configs below sit on
opposite sides of that trade.
"""
import tenseal as ts

# ---------------------------------------------------------------------------
# SHALLOW: the original linear-only path (dot product + bias = 1 level used).
# 60+40+40+60 = 200 bits, under the 218-bit cap for N=8192.
# ---------------------------------------------------------------------------
SHALLOW = dict(poly_modulus_degree=8192, coeff_mod_bit_sizes=[60, 40, 40, 60])
# Usable multiplicative depth is measured, not derived: see the empirical
# table in the README. A 4-prime chain carries the linear path comfortably.
SHALLOW_USABLE_DEPTH = 2

# ---------------------------------------------------------------------------
# DEEP: needed by both advanced paths.
#   - degree-7 polynomial sigmoid   -> 5 levels
#   - square-activation neural net  -> 3 levels
# 60+40+40+40+40+60 = 280 bits, over the N=8192 cap, so N must be 16384.
# Measured empirically: a 5-prime chain is enough for degree 3 but NOT for
# degree 5 or 7 ("scale out of bounds"), so 6 primes it is.
# ---------------------------------------------------------------------------
DEEP = dict(poly_modulus_degree=16384, coeff_mod_bit_sizes=[60, 40, 40, 40, 40, 60])
DEEP_USABLE_DEPTH = 5

GLOBAL_SCALE = 2 ** 40


def make_context(params=DEEP, galois=False):
    """
    Build a CKKS context. galois=False keeps the public context small: rotation
    keys are only needed to sum WITHIN one ciphertext, and every advanced path
    here uses the transposed SIMD layout (one ciphertext per feature, one slot
    per patient), where summation happens ACROSS ciphertexts instead.

    params may carry "scale_bits" (default 40): the CKKS encoding precision.
    It is not a SEAL parameter, so it is removed before the context is built.
    """
    params = dict(params)
    scale_bits = params.pop("scale_bits", 40)
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, **params)
    if galois:
        ctx.generate_galois_keys()
    ctx.global_scale = 2 ** scale_bits
    return ctx


def describe(params):
    chain = params["coeff_mod_bit_sizes"]
    return (f"N={params['poly_modulus_degree']}, chain={chain} "
            f"({sum(chain)} bits total, {len(chain)} primes)")
