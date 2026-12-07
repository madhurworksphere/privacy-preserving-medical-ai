"""
Trains a plain logistic regression model on the Wisconsin Breast Cancer
dataset. This simulates a hospital / cloud provider that owns a diagnostic
model. The resulting weights and bias are what SERVER.PY will later use to
score ENCRYPTED patient data it can never actually read.

Run this once before starting server.py.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer()
X, y = data.data, data.target
print("Target classes:", dict(zip(data.target_names, range(len(data.target_names)))))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaler stats are NOT sensitive -- they're just dataset statistics, similar to
# an API documenting "here's how to normalize your input." We publish them so
# the CLIENT can scale its own raw features locally, before ever encrypting them.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=5000)
model.fit(X_train_scaled, y_train)

acc = model.score(X_test_scaled, y_test)
print(f"Plaintext model test accuracy: {acc:.4f}")

np.save("model_weights.npy", model.coef_[0])
np.save("model_bias.npy", model.intercept_)
np.save("scaler_mean.npy", scaler.mean_)
np.save("scaler_scale.npy", scaler.scale_)
np.save("X_test_raw.npy", X_test)   # unscaled -- what a "patient" would submit
np.save("y_test.npy", y_test)

print("Saved model + scaler artifacts, and sample patients for the demo client.")

# ---------------------------------------------------------------------------
# SECOND MODEL: an "HE-friendly" variant, for the encrypted-probability path.
#
# The model above is the accurate one, but its logits span roughly [-52, +15].
# Nothing can approximate a sigmoid over an interval that wide at a depth CKKS
# can afford (see he_sigmoid.py). So /predict_proba uses a more strongly
# regularised model whose logits stay small enough for a degree-7 polynomial
# to be faithful. C is chosen by cross-validation on the TRAINING set only.
#
# The accuracy this gives up is the honest price of moving the sigmoid onto
# the server, and it is reported rather than buried.
# ---------------------------------------------------------------------------
import json

from sklearn.model_selection import cross_val_score

import he_sigmoid

HE_FRIENDLY_C = 0.002

he_model = LogisticRegression(max_iter=5000, C=HE_FRIENDLY_C)
he_model.fit(X_train_scaled, y_train)
he_acc = he_model.score(X_test_scaled, y_test)
he_cv = cross_val_score(LogisticRegression(max_iter=5000, C=HE_FRIENDLY_C),
                        X_train_scaled, y_train, cv=5).mean()

train_logits = X_train_scaled @ he_model.coef_[0] + he_model.intercept_[0]
radius = he_sigmoid.choose_radius(train_logits)
coeffs = he_sigmoid.fit_sigmoid_poly(he_sigmoid.DEFAULT_DEGREE, radius)

np.save("he_model_weights.npy", he_model.coef_[0])
np.save("he_model_bias.npy", he_model.intercept_)
with open("he_sigmoid_config.json", "w") as f:
    json.dump({"degree": he_sigmoid.DEFAULT_DEGREE, "radius": radius,
               "coeffs": coeffs, "C": HE_FRIENDLY_C}, f, indent=2)

print()
print("HE-friendly model (for the encrypted-probability path):")
print(f"  C = {HE_FRIENDLY_C} (5-fold CV accuracy on train: {he_cv:.4f})")
print(f"  Test accuracy: {he_acc:.4f}   "
      f"(vs {acc:.4f} unregularised -- this is the cost of the poly sigmoid)")
print(f"  Max |logit| on train: {np.abs(train_logits).max():.2f} "
      f"-> fitting sigmoid on [-{radius:.0f}, {radius:.0f}]")
print(f"  Degree-{he_sigmoid.DEFAULT_DEGREE} max approximation error in that "
      f"interval: {he_sigmoid.max_error_in_range(coeffs, radius):.4f}")
print("  Saved he_model_weights.npy, he_model_bias.npy, he_sigmoid_config.json")
