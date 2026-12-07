"""
The square-activation network (30 -> hidden -> 1), shared by central training
(train_nn.py) and federated training (fl_*.py), so both optimise exactly the
same function with exactly the same arithmetic.

The forward pass is line-for-line the computation server.py performs on
ciphertext, which is what lets a model trained here -- centrally or across
hospitals -- be served under homomorphic encryption unchanged.

Parameters are a list [W1, b1, W2, b2] with shapes
    W1 (d, hidden)   b1 (hidden,)   W2 (hidden, 1)   b2 (1,)
"""
import numpy as np

BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def init_params(rng, d=30, hidden=4):
    # Small init: with a squaring non-linearity, a standard-scale init makes
    # the forward pass explode within a few steps.
    return [rng.normal(0, 0.1, size=(d, hidden)), np.zeros(hidden),
            rng.normal(0, 0.1, size=(hidden, 1)), np.zeros(1)]


def forward(params, X):
    """The exact computation server.py performs homomorphically."""
    W1, b1, W2, b2 = params
    h = X @ W1 + b1
    a = h * h                      # the only non-linearity CKKS gets for free
    return a @ W2 + b2


def gradients(params, X, y, weight_decay):
    """Logistic-loss gradients, in the order [W1, b1, W2, b2]."""
    W1, b1, W2, b2 = params
    n = len(X)
    h = X @ W1 + b1
    a = h * h
    z = a @ W2 + b2
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    dz = (p - y.reshape(-1, 1).astype(float)) / n
    gW2 = a.T @ dz + weight_decay * W2
    gb2 = dz.sum(axis=0)
    dh = (dz @ W2.T) * 2.0 * h
    gW1 = X.T @ dh + weight_decay * W1
    gb1 = dh.sum(axis=0)
    return [gW1, gb1, gW2, gb2]


class Adam:
    def __init__(self, params):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads, lr):
        self.t += 1
        bc1, bc2 = 1 - BETA1 ** self.t, 1 - BETA2 ** self.t
        for i, g in enumerate(grads):
            self.m[i] = BETA1 * self.m[i] + (1 - BETA1) * g
            self.v[i] = BETA2 * self.v[i] + (1 - BETA2) * g ** 2
            params[i] -= lr * (self.m[i] / bc1) / (np.sqrt(self.v[i] / bc2) + EPS)


def train(params, X, y, steps, lr=0.01, weight_decay=0.1, clip=1.0,
          adam=None, log_every=None):
    """Full-batch Adam with gradient clipping. Updates params in place."""
    adam = adam or Adam(params)
    for t in range(1, steps + 1):
        grads = gradients(params, X, y, weight_decay)
        # Clipping matters here: squaring makes the gradient scale with h,
        # so one bad step early on diverges permanently.
        gn = np.sqrt(sum(np.sum(g * g) for g in grads))
        if gn > clip:
            s = clip / gn
            grads = [g * s for g in grads]
        adam.step(params, grads, lr)
        if log_every and t % log_every == 0:
            print(f"  step {t:>5}  train acc {accuracy(params, X, y):.4f}")
    return params


def accuracy(params, X, y):
    return float(((forward(params, X).ravel() >= 0).astype(int) == y).mean())


def flatten(params):
    return np.concatenate([p.ravel() for p in params])


def unflatten(vec, d=30, hidden=4):
    """
    Rebuild parameter arrays from a flat vector. The arrays are COPIES, never
    views into `vec`.

    This matters: train() updates parameters in place, so views would silently
    mutate the caller's vector. Federated clients compute
    `delta = trained - global`, and with views that is exactly zero every time
    -- training appears to run, the model never moves, and nothing errors.
    """
    sizes = [d * hidden, hidden, hidden, 1]
    out, pos = [], 0
    for size, shape in zip(sizes, [(d, hidden), (hidden,), (hidden, 1), (1,)]):
        out.append(np.array(vec[pos:pos + size], dtype=float, copy=True).reshape(shape))
        pos += size
    if pos != len(vec):
        raise ValueError(f"expected {pos} parameters, got {len(vec)}")
    return out


def n_params(d=30, hidden=4):
    return d * hidden + hidden + hidden + 1
