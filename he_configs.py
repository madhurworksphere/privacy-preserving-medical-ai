"""
The catalogue of encrypted-inference configurations the controller chooses from.

A configuration fixes four things:

    model   linear  score  = w.x + b          (the hospital applies the sigmoid)
            proba   probability via a degree-7 polynomial sigmoid on the server
            nn      square-activation neural network (score)
    ring    N, the polynomial modulus degree (4096 / 8192 / 16384)
    chain   the coefficient-modulus primes, and the encoding scale 2^scale_bits
    layout  per_patient (one ciphertext per patient, needs rotation keys)
            per_feature (one ciphertext per measurement, all patients in its slots)

Every entry keeps 128-bit security: SEAL refuses to build a context whose
total modulus exceeds the cap for its ring size (109 / 218 / 438 bits), so a
configuration that would be weaker cannot be constructed at all.

Candidates are deliberately NOT pre-filtered by hand. Some will turn out not
to work -- a chain too short for the model's multiplicative depth, or a scale
too small for the answer to survive -- and profile_configs.py records that as
a measured result instead of anyone guessing in advance.
"""

# id -> definition. Chains follow the usual SEAL shape: a larger first prime
# (holds the integer part of the result plus precision), middle primes equal
# to the scale (one consumed per multiplication), and a special last prime.
_RINGS = {
    # model    id suffix        N      chain                          scale bits
    "linear": [
        ("n4096-s20",  4096,  [30, 20, 30], 20),
        ("n4096-s30",  4096,  [40, 30, 39], 30),
        ("n8192-s30",  8192,  [40, 30, 40], 30),
        ("n8192-s40",  8192,  [60, 40, 40, 60], 40),      # the original SHALLOW set
    ],
    "proba": [
        ("n8192-s30",  8192,  [34, 30, 30, 30, 30, 30, 34], 30),
        ("n16384-s30", 16384, [50, 30, 30, 30, 30, 30, 50], 30),
        ("n16384-s40", 16384, [60, 40, 40, 40, 40, 60], 40),   # the original DEEP set
    ],
    "nn": [
        ("n8192-s30",  8192,  [50, 30, 30, 30, 50], 30),
        ("n16384-s40a", 16384, [60, 40, 40, 40, 60], 40),
        ("n16384-s40", 16384, [60, 40, 40, 40, 40, 60], 40),   # the original DEEP set
    ],
}

OUTPUT = {"linear": "score", "proba": "probability", "nn": "score"}


def _build():
    configs = {}
    for model, rings in _RINGS.items():
        layouts = ["per_patient", "per_feature"] if model == "linear" else ["per_feature"]
        for suffix, n, chain, scale in rings:
            for layout in layouts:
                cid = f"{model}-{suffix}-{'pp' if layout == 'per_patient' else 'pf'}"
                configs[cid] = {
                    "id": cid,
                    "model": model,
                    "layout": layout,
                    "output": OUTPUT[model],
                    "params": {"poly_modulus_degree": n, "coeff_mod_bit_sizes": list(chain),
                               "scale_bits": scale},
                    "modulus_bits": sum(chain),
                    "security_bits": 128,
                    "slots": n // 2,
                }
    return configs


CONFIGS = _build()

# The configuration the project used before the controller existed: client.py's
# per-patient linear path on the SHALLOW parameters. "Fixed" baseline.
FIXED_BASELINE = "linear-n8192-s40-pp"


def describe(cid):
    c = CONFIGS[cid]
    p = c["params"]
    return (f"{cid}: {c['model']} / {c['layout']} / N={p['poly_modulus_degree']} / "
            f"chain {p['coeff_mod_bit_sizes']} / scale 2^{p['scale_bits']}")


if __name__ == "__main__":
    for cid in CONFIGS:
        print(describe(cid))
    print(f"{len(CONFIGS)} candidate configurations")
