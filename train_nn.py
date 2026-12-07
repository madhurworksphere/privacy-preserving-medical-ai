"""
Trains a small neural network that can be evaluated ENTIRELY under CKKS.

The design constraint drives everything: CKKS can add and multiply, so the
only activation available for free is x -> x**2. That is not a stylistic
choice, it is the CryptoNets trick -- pick the activation the cryptosystem
can actually compute, then train the network to work with it, rather than
training a ReLU network and trying to approximate ReLU afterwards.

Architecture: 30 -> 8 (square activation) -> 1 logit

Depth accounting (this is what has to fit in the modulus chain):
    layer 1   ciphertext x plaintext weight    1 level
    square    ciphertext x ciphertext          1 level
    layer 2   ciphertext x plaintext weight    1 level
                                       total   3 levels

Square activation is genuinely unstable to train -- it has no saturation, so
activations can blow up -- which is why the initialisation is deliberately
small and the training uses gradient clipping. Written in plain numpy so the
forward pass here is line-for-line the same arithmetic the server performs on
ciphertext.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import nn_model

RNG = np.random.default_rng(0)
# Chosen by sweeping (hidden units, weight decay, epochs) against a validation
# split carved out of the TRAINING set -- never against the test set. Heavy
# weight decay turned out to matter far more than width: without it the net
# hits 1.00 train accuracy, 0.93 test, and logits in the hundreds.
HIDDEN = 4
EPOCHS = 1000
LR = 0.01
WEIGHT_DECAY = 0.1
CLIP = 1.0


def main():
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # The model and optimiser live in nn_model.py, shared with federated
    # training, so a centrally trained and a federated model are the same
    # function trained with the same arithmetic.
    params = nn_model.init_params(RNG, d=X_train.shape[1], hidden=HIDDEN)
    nn_model.train(params, X_train, y_train, EPOCHS, lr=LR,
                   weight_decay=WEIGHT_DECAY, clip=CLIP, log_every=250)
    W1, b1, W2, b2 = params

    test_logits = nn_model.forward(params, X_test).ravel()
    test_acc = nn_model.accuracy(params, X_test, y_test)
    train_logits = nn_model.forward(params, X_train).ravel()

    np.save("nn_W1.npy", W1); np.save("nn_b1.npy", b1)
    np.save("nn_W2.npy", W2.ravel()); np.save("nn_b2.npy", b2)

    print(f"\nSquare-activation net (30 -> {HIDDEN} -> 1) test accuracy: {test_acc:.4f}")
    print(f"Logit range on test: [{test_logits.min():.2f}, {test_logits.max():.2f}]")
    print(f"Logit range on train: [{train_logits.min():.2f}, {train_logits.max():.2f}]")
    print("Saved nn_W1.npy, nn_b1.npy, nn_W2.npy, nn_b2.npy")
    return test_acc


if __name__ == "__main__":
    main()
