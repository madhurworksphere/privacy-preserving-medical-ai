# Privacy-Preserving Medical AI: Training and Inference Without Exposing Patient Data

Five hospitals **train** a diagnostic model together without pooling their
patient records, and a cloud server then **runs** that model on data it cannot
read. Cryptography, computer networks and machine learning, each doing a job
the others depend on.

| Stage | What is protected | How |
|---|---|---|
| **Training** (`fl_*.py`) | Each hospital's patients, and each hospital's own model update | Federated learning + secure aggregation (Bonawitz et al.) or CKKS homomorphic aggregation |
| **Inference** (`server.py`, `client*.py`) | The patient being diagnosed | CKKS homomorphic encryption via TenSEAL |
| **Transport** (`server_v2.py`, `netem_proxy.py`) | Everything in flight, and the protocol itself | TLS 1.3, signed replay-protected sessions, network-aware transport |

The original core is still the inference half: a "cloud" server computes a
diagnostic prediction on a patient's data **without ever being able to see
it**. The server operates only on ciphertext; only the client ever holds a key
that can decrypt anything.

## Why this matters

Normally, to get a cloud model to predict on your data, you either send the
plaintext or trust the provider not to misuse it. Homomorphic encryption
removes that trust requirement for math-only operations: the server can add
and multiply *encrypted* numbers and hand back an *encrypted* answer, without
the computation ever touching plaintext.

## Architecture

```
CLIENT (holds the ONLY secret key)                SERVER (holds the model, never the key)
──────────────────────────────────                ───────────────────────────────────────
1. Generate HE keypair (local)
2. Scale raw features using public
   scaler stats (not sensitive)
3. Encrypt features               ── /register ──▶ cache public context (no secret key inside)
                                   ── /predict* ──▶ enc_result = f(enc_x, weights, bias)
                                   ◀── result ────  (every step above runs on ciphertext)
4. Decrypt result (local)
5. Apply sigmoid (local, on the
   now-plaintext score)
```

## Files

| File | Role |
|---|---|
| `train_model.py` | Trains logistic regression (scikit-learn) on the Wisconsin Breast Cancer dataset. Run once. |
| `server.py` | Flask API. `GET /` is a browser landing page listing the endpoints and their live status; `GET /health` is the machine-readable version. `/register` caches a client's public HE context. `/predict` scores ONE patient. `/predict_batch` scores MANY patients in a single homomorphic pass. Never sees plaintext or a secret key. |
| `client.py` | Baseline mode: one ciphertext per patient, one request per patient. Simplest to read first. |
| `client_batch.py` | Optimized mode: transposes the problem so one ciphertext holds one *feature's* value across *all* patients (CKKS SIMD packing). Scores the whole test set in a single request. |
| `attacker_demo.py` | Plays a curious/compromised server holding only the ciphertext + public context, and actually tests whether it can extract anything. |
| `benchmark.py` | Runs both modes against a live server across the full test set, verifies correctness, and produces `benchmark_results.png`. |
| `he_params.py` | The two CKKS parameter sets, with the depth budget documented rather than left as magic numbers. |
| `he_sigmoid.py` | Polynomial approximation of the sigmoid, plus the analysis showing why the interval matters. Writes `sigmoid_approx.png`. |
| `train_nn.py` | Trains a 30-4-1 network with a **square** activation, the only non-linearity CKKS computes natively. |
| `client_proba.py` | Encrypted **probability**: the server applies the sigmoid too, under encryption. |
| `client_nn.py` | Runs the whole neural network on ciphertext. |
| `multi_tenant_demo.py` | Two hospitals, two key pairs, one server. Tests whether tenants can read each other. |
| `benchmark_advanced.py` | Benchmarks all three inference paths; writes `advanced_results.png`. |
| `server_v2.py` | Network-facing v2 API: binary transport, content-addressed key cache, signed and replay-protected sessions. |
| `wire.py` | Binary frame format with strict bounds checks, and request signing digests. |
| `he_client_v2.py` | v2 client: key persistence, cache-aware connect, signing, per-phase timing. |
| `netem_proxy.py` | Network emulator: a real TCP proxy that adds latency and caps bandwidth. |
| `adaptive_client.py` | Measures the network and picks the faster ciphertext layout before sending anything. |
| `network_benchmark.py` | Validates that choice against measurement across 18 scenarios; writes `network_results.png`. |
| `he_configs.py` | The 14 candidate encrypted-inference configurations: model x ring size x precision x layout. |
| `profile_configs.py` | Measures every candidate for real (accuracy, error, sizes, timings); writes `profile.json`. |
| `controller.py` | The adaptive controller: cost model, constraint optimizer, rent-or-buy key caching, feedback estimator. |
| `tune_investment.py` | Reproduces how the investment threshold was chosen, on workloads held out from the benchmark. |
| `controller_benchmark.py` | Four strategies x eleven network conditions, end to end; writes `controller_results.json`. |
| `docker_netem.py` | A link emulator that really drops packets: Linux `tc netem` inside a container. |
| `controller_charts.py` | Charts for those results. |
| `escalation_benchmark.py` | Tests precision escalation against cheap and precise baselines (a negative result; see below). |
| `fl_planner.py` | Chooses the federated aggregation mode from the hospitals' links and the privacy requirement. |
| `fl_planner_benchmark.py` | Calibrates that planner and validates it on links it never saw. |
| `setup.bat`, `demo.bat`, `stop.bat`, `run.bat` | Double-click launchers, so nobody has to remember the virtual-environment path. |
| `DEMO.md` | How to demo this: three timed scripts, what to say, and the questions to expect. |
| `nn_model.py` | The square-activation network, shared by central and federated training. |
| `secagg.py` | Secure aggregation: pairwise masking, Shamir sharing, dropout recovery. |
| `fl_server.py` | Federated coordinator: phased rounds, deadlines, three aggregation modes. |
| `fl_client.py` | A hospital: trains locally, then masks / encrypts / sends its update. |
| `fl_common.py` | Non-IID data split, request signing, consortium key registry. |
| `fl_leakage_demo.py` | Recovers a patient's record from one unprotected update. |
| `fl_benchmark.py` | The whole federated story measured; writes `fl_results.png`. |
| `tls_util.py` | Private CA and TLS 1.3 server certificates. |
| `wsgi_serve.py` | Keep-alive HTTP serving (Flask's dev server cannot). |
| `dp.py` | Differential privacy: clipping, distributed noise, and the privacy accountant. |
| `fl_dp_benchmark.py` | What DP costs and what it buys; writes `fl_dp_results.png`. |
| `fl_seeds.py` | Repeats the whole comparison across data splits, for mean and spread. |
| `he_keyshare.py` | Splits custody of the consortium key so no one hospital can decrypt alone. |
| `he_keyshare_demo.py` | The quorum in action: 2 hospitals refused, 3 succeed. |
| `ed25519_safe.py` | Rejects small-order Ed25519 keys (see the note below). |
| `demo_ui.py` | Browser demo: watch a patient's data get encrypted, sent, and decrypted. |
| `wiretap.py` | Captures the actual bytes on the wire and searches them for the patient's data. |
| `poisoning_demo.py` | A malicious *hospital*, and what clipping does about it. |
| `membership_inference.py` | Does the finished model remember who it was trained on? |
| `tests/` | pytest suite pinning the correctness and security properties. |

## Run it

**On Windows, the short version:** double-click `setup.bat` once, then
`demo.bat` for the live demonstration, and `stop.bat` when finished. For any
individual script use `run.bat <script.py>` -- plain `python script.py` uses the
system Python, which has no TenSEAL and fails with `No module named 'tenseal'`.

Everything, with one command (starts and stops the server for you):

```bash
python run_all.py            # add --quick to skip the two slow benchmarks
```

That writes every result to `results.txt` and regenerates all three charts.
To run the pieces individually instead:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_model.py          # trains the model, writes .npy artifacts (once)

# terminal 1
python server.py

# terminal 2 — run any/all of these
python client.py               # baseline, one patient at a time, 8 samples
python client_batch.py         # optimized, whole test set in one request
python attacker_demo.py        # security validation (doesn't need the server running)
python benchmark.py            # both modes + generates benchmark_results.png

# advanced paths (run train_nn.py once first)
python train_nn.py             # trains the square-activation network
python client_proba.py         # encrypted probability -- server applies the sigmoid
python client_nn.py            # neural network evaluated on ciphertext
python multi_tenant_demo.py    # two hospitals, two keys, one server
python benchmark_advanced.py   # all three paths + advanced_results.png
python he_sigmoid.py           # approximation analysis + sigmoid_approx.png

# federated training across 5 hospitals (starts its own servers)
python fl_leakage_demo.py      # why updates must be protected
python fl_benchmark.py         # full federated benchmark, ~3 min
python fl_dp_benchmark.py      # differential privacy: cost and benefit, ~1 min
python fl_seeds.py             # accuracy across 8 data splits, ~1 min
python he_keyshare_demo.py     # no single hospital can decrypt alone
python poisoning_demo.py       # a malicious hospital, and the defence
python membership_inference.py # does the trained model remember its patients?

# see it in a browser (needs server.py running)
python demo_ui.py              # http://127.0.0.1:5006
python -m pytest tests -q      # 113 tests

# networking (server must be running)
python adaptive_client.py --n 5 --profile mobile          # picks a layout, runs it
python adaptive_client.py --n 5 --profile mobile --cold   # same link, nothing cached
python network_benchmark.py    # 18 scenarios, ~5 min, writes network_results.png
```

## Two inference modes

| | `client.py` (per-patient) | `client_batch.py` (batched) |
|---|---|---|
| Ciphertext layout | 1 patient's 30 features per ciphertext | 1 feature's value across all patients per ciphertext |
| Needs Galois keys? | Yes (rotation, to sum within a vector) | No (summation happens across ciphertexts, not within one) |
| Public context size | ~35 MB | ~1.9 MB |
| Latency | ~26–130 ms/patient (hardware-dependent) | ~9–10x cheaper per patient, amortized over the batch |
| Best for | One new patient at a time | Scoring many patients at once (e.g. a nightly batch job) |

Neither is strictly "better" — batched trades on-demand flexibility for
throughput. That trade-off is worth being able to explain, not just the
numbers.

**Caveat, found later:** the latency row above was measured on localhost, where
bytes are free. On a real network the batched layout can be several times
*slower*; see [Networking](#networking-what-changes-off-localhost).

## Security validation, not just a security claim

`attacker_demo.py` actually tests the privacy claim instead of asserting it:
- The plaintext value never appears anywhere in the raw ciphertext bytes.
- The ciphertext bytes measure ~7.97 bits/byte of Shannon entropy (max 8.0) —
  statistically indistinguishable from noise.
- Rebuilding a context from the public bytes and calling `.decrypt()` fails
  with a clean error — there's no secret key to fall back on.
- Encrypting the same value twice produces two *different* ciphertexts (CKKS
  mixes in fresh randomness every time), so an attacker holding a guess can't
  confirm it by comparing ciphertext bytes.

**Honesty note, worth repeating in any write-up:** this shows *operational*
safety, not a formal proof. CKKS's real security guarantee comes from the
mathematical hardness of Ring-LWE, established in the scheme's design papers
— a script failing to break something is evidence, not proof. Say that
explicitly if you present this; overclaiming "we proved it's secure" is
exactly the kind of thing that falls apart under one follow-up question.

## Full benchmark results (an actual run)

```
Per-patient mode: 20 requests, avg 128.1 ms/patient (std 16.6 ms)
Batched mode: all 114 patients in one request, 1562.7 ms total, 13.71 ms/patient amortized
Classification agreement: 100.0% (114/114)
Max |plaintext_prob - HE_prob| across all 114 patients: 3.69e-08
```

Absolute latency is hardware-dependent — the run above is on a Windows 11
laptop (Python 3.14). An earlier run on faster hardware measured 26.0 ms and
2.98 ms/patient for the two modes. What holds across machines is the *ratio*:
batching is consistently ~9-10x cheaper per patient, and correctness is
identical either way.

![benchmark results](benchmark_results.png)

100% classification agreement across the *entire* held-out test set (not a
handful of hand-picked examples), with the single largest gap between
plaintext and encrypted inference at 3.7×10⁻⁸ — no practical meaning at
that scale.

## Advanced: finishing the computation under encryption

The baseline above stops at an encrypted *logit* and lets the client apply the
sigmoid after decrypting. That is a defensible design, but it does mean the
server isn't computing the whole model. Two further paths close that gap, and
both are more interesting for what they cost than for the fact that they work.

### 1. The sigmoid itself, evaluated on ciphertext (`/predict_proba`)

CKKS offers addition and multiplication and nothing else, so a sigmoid has to
become a polynomial. The trap is that a polynomial only tracks sigmoid inside
the interval it was fitted on, and diverges hard outside it:

| degree | fitted on | max error in interval | value at z = -52 |
|---|---|---|---|
| 3 | +/-6 | 0.0816 | 426 |
| 7 | +/-6 | 0.0144 | 4.7e+06 |
| 7 | +/-16 | 0.1059 | 1.8e+04 |
| 9 | +/-56 | 0.2816 | 0.0498 |

Read the last row carefully: widening the interval far enough to cover the real
logits makes the fit useless *everywhere* (0.28 error is meaningless as a
probability). There is no degree that fixes this at a depth CKKS can afford.

So the fix isn't a better polynomial, it's a model whose logits stay inside the
interval. The unregularised model produces logits spanning **[-52, +15]**;
`train_model.py` therefore trains a *second*, more strongly regularised model
(C = 0.002, chosen by cross-validation on the training set) whose logits fit in
+/-6. **That costs 2.6 points of accuracy, 98.25% to 95.61%, and that is the
honest price of moving the sigmoid onto the server.**

The payoff is that the two error sources separate cleanly, which is the single
most useful number in this project:

```
HE noise      -- |encrypted poly - plaintext poly|  : 1.16e-04
Approximation -- |plaintext poly - true sigmoid|    : 0.0402   (347x larger)
```

The cryptography is not what costs you accuracy. Replacing the sigmoid is.

![sigmoid approximation](sigmoid_approx.png)

### 2. A neural network on ciphertext (`/predict_nn`)

A 30-4-1 network using `x^2` as its activation, the CryptoNets trick of
choosing the activation the cryptosystem can compute and training around it,
rather than training a ReLU net and approximating ReLU afterwards.

The line that matters is `enc_h * enc_h`: a **ciphertext x ciphertext**
multiply, unlike every other multiply in the project, which are ciphertext x
plaintext. That is what makes this qualitatively harder than the linear model
rather than merely bigger, and what forces the deeper modulus chain.

Square activation is genuinely awkward to train, since it never saturates and
so diverges easily. Heavy weight decay mattered far more than width: without it
the net reaches 1.00 train accuracy, 0.93 test, and logits in the hundreds.
With it, **98.25% test accuracy, matching the plaintext logistic regression,
with 100% agreement against its own plaintext evaluation.**

### What the depth actually costs

CKKS spends one level of its modulus chain per multiplication, and the chain
length is capped by the ring degree if you want to keep 128-bit security
(218 bits at N=8192, 438 at N=16384). Deeper circuit, longer chain, bigger
ring, everything slower. Measured on this machine:

| path | depth used | context | ms/patient | test accuracy |
|---|---|---|---|---|
| Linear (encrypted logit) | 1 | 1.86 MB | 6.0 | 98.25% |
| Poly sigmoid (encrypted probability) | 5 | 7.90 MB | 55.4 | 95.61% |
| Neural net (square activation) | 3 | 7.90 MB | 62.4 | 98.25% |

Max error against the identical computation in plaintext: 7e-06 (linear),
1.6e-05 (NN, relative), 1-3e-04 (probability).

Latencies move by roughly +/-15% between runs on the same machine, and the
CKKS noise figures move with them, since fresh randomness goes into every
encryption. Treat the column as an order of magnitude, not a stopwatch: the
claim worth defending is that the deep paths cost ~8-10x the linear one, and
that is stable.

![advanced results](advanced_results.png)

The depth numbers were measured, not derived: a 5-prime chain carries a
degree-3 polynomial but fails on degree 5 or 7 with `scale out of bounds`.
Degree 7 costs the same chain as degree 5, so degree 7 is free accuracy.

### 3. Multi-tenant isolation (`multi_tenant_demo.py`)

The single-client demo shows the server can't read your data. The sharper
question is whether *other tenants* can. Two hospitals register independent
keys against one server:

- Each decrypts its own results correctly (max error ~2e-06).
- St. Jude decrypting Mercy's ciphertext with its own key returns
  `[-9.6e+18, 2.6e+19, ...]`, noise rather than data. **Note it returns
  without raising**: a wrong-key decrypt in CKKS fails *silently*, which is
  worth knowing before building error handling around it.
- A public-only context still cannot decrypt at all.

It also surfaced a real gap rather than hiding it: **`client_id` is a cache
key, not authentication.** One tenant can submit ciphertext under another's
`client_id` and the server will process it. No data leaks, since the response
is still only readable by whoever holds the matching secret key, but production
would bind the context to an authenticated session. The point of running the
test was to find that, and it did. The v2 API closes it with signed sessions;
see [Networking](#networking-what-changes-off-localhost).

## Networking: what changes off localhost

Everything above ran on one machine, where a round trip costs ~0.1 ms and
bandwidth is effectively unlimited. The v2 layer asks what breaks once client
and server are actually apart, and measures it through a real shaped link.

### The finding: "batched is 10x faster" reverses on real networks

A CKKS ciphertext's size is set by the encryption parameters, **not by how many
slots are filled**. Measured:

| Layout | Upload per request | One-time keys |
|---|---|---|
| per_patient | 0.33 MB x patients | 35.3 MB (rotation keys) |
| per_feature (batched) | **9.94 MB, for 1 patient or 114** | 1.86 MB |

So for a few patients, the "fast" batched layout uploads ~30x more data. Which
layout wins depends on bandwidth, round-trip time, batch size, server compute
speed, and whether the server **already holds** the 35 MB rotation keys.
Localhost hides all of it.

Mobile link (80 ms RTT, 8 Mbit/s up), one patient, both layouts actually run:

| Server cache | Chosen | Its time | The other layout |
|---|---|---|---|
| warm | per_patient | **1.05 s** | per_feature: 10.67 s, **10x slower** |
| cold | per_feature | **12.55 s** | per_patient: 36.75 s (35 MB of keys to upload) |

### Network-aware layout selection (`adaptive_client.py`)

Before sending any patient data, the client measures RTT and throughput with
incompressible probes, fetches the server's own measured compute costs
(`/v2/costs`, since a client cannot separate server CPU time from network time
by watching the clock), checks the key cache, predicts both layouts, and picks
the faster one.

Validated in `network_benchmark.py` across 3 network profiles x 3 batch sizes x
cold/warm cache, **running both layouts end to end every time**:

| Measure | Result |
|---|---|
| Picked the truly faster layout | **18 / 18** |
| Median prediction error | **1.7%** (broadband + mobile), 4.2% including fibre |
| Always batched (the localhost conclusion) | 1.25x slower than optimal |
| Always per-patient | 2.78x slower than optimal |
| Adaptive | **matches optimal** |

![network results](network_results.png)

The network emulator (`netem_proxy.py`) was validated before being trusted:
throughput within 2-8% of target. Measured RTT sits a few ms above target on
the fastest link (6.1 ms measured on a 4 ms profile), because Windows sleeps
at ~1-15 ms granularity and the emulator paces with sleeps -- a floor on how
short a delay it can emulate. The client measures the real RTT, so the model
absorbs it. The emulator models delay and bandwidth, **not** packet loss,
jitter, or TCP congestion dynamics.

### The v2 protocol (`server_v2.py`, `wire.py`)

- **Binary transport.** Base64-in-JSON inflated every ciphertext byte by
  1.333x. Compression is no fix: CKKS ciphertext shrinks by only 0.3% under
  gzip, because it is already near-random. Raw frames remove the overhead.
- **Content-addressed key cache.** Public contexts are stored under the SHA-256
  of their bytes, so a 35 MB bundle is uploaded once, ever. The server
  re-hashes what it receives (no cache poisoning), refuses any context carrying
  a secret key, and caps the cache (an unauthenticated upload path is otherwise
  a memory-exhaustion hole).
- **Signed, replay-protected sessions.** Each session is bound to an Ed25519
  key; every frame is signed over its header and every ciphertext, with a
  strictly increasing sequence number. This closes the v1 `client_id` flaw.
  Tested against replay (409), a swapped ciphertext, session hijack and a
  truncated frame (all rejected).

**A bug worth knowing about.** TenSEAL serialization is *not canonical*: the
same keys, reloaded and re-serialized, produce different bytes (1,859,074 vs
1,859,645), so the hash changes and the cache silently never hits. The fix is to
persist the public bytes once and reuse them verbatim. There is a test pinning
the library behavior, so a future TenSEAL that fixes it will announce itself.

**A design rejected on purpose.** Having the client prove it holds the HE
secret key, by decrypting a server-chosen challenge, is insecure for CKKS: it
hands the server a decryption oracle, and Li & Micciancio (EUROCRYPT 2021)
showed CKKS decryption results can leak the secret key. Sessions use a
separate signature key instead.

## Tests

```bash
python -m pytest tests -q     # 131 passed
```

The suite asserts tolerances instead of printing them. CKKS is approximate, so
"correct" always means "within a stated bound", and pinning that bound is the
only way a regression in the parameter choices gets noticed. It also pins the
*failure* modes deliberately: that the polynomial diverges outside its
interval, and that a foreign key recovers noise.

One test earns its keep: held-out logits reach 6.20 against an interval of
+/-6.0 fitted from training data. Widening the interval to cover it would be
leakage, so the test instead pins that the excursion stays small and never
flips a label. That gap is the actual deployment risk, stated rather than
tuned away.

## Choosing how to run each request (`controller.py`)

The layout choice above is one decision. There are more: which model, how big a
ring, how much encoding precision -- and they trade accuracy, precision, bytes
and time against each other. `profile_configs.py` measures all 14 combinations
for real, and the controller picks one per request under the user's
constraints, then learns from what actually happened.

### What the profiling found

| | original (`linear-n8192-s40-pp`) | best small (`linear-n4096-s30-pf`) |
|---|---|---|
| accuracy / agreement with plaintext | 98.25% / 100% | 98.25% / 100% |
| public keys uploaded once | 35.30 MB | **0.41 MB** |
| one ciphertext | 331 KB | **86 KB** |
| numerical error | 1.2e-05 | 2.4e-03 |

The original parameters were never needed for this model. They buy precision
(1e-5 against 2e-3) that a diagnosis does not use.

**Precision is a safety property, not a saving.** At a 2^20 scale the same
configuration measured 97.37%, 95.61% and 98.25% accuracy in three runs: CKKS
adds fresh noise at every encryption, and 20 bits let it reach the decision
boundary, so one patient can be diagnosed two ways. Agreement on the test set
does not catch that, so the optimizer bounds the numerical error too.

### The three parts

- **Optimizer.** Predicts latency and bytes for each configuration from the
  measured profile and the current link, rejects any that breaks a constraint
  (accuracy, agreement, numerical error, output type, 128-bit security,
  deadline, upload budget) *with a written reason*, and minimises expected cost
  including the chance of a timeout.
- **Rent or buy.** The per-patient layout needs a one-time key upload and is
  then cheap; the per-feature layout needs none but pays every request. The
  controller buys the keys once the time already lost without them reaches a
  fraction of what the upload costs -- the ski-rental rule. `tune_investment.py`
  shows how that fraction was chosen: tuned on 20 random workloads, checked on
  20 held-out ones, and never on the benchmark workload.
- **Feedback.** Learns round-trip time, upload rate, server and client compute
  time, and failures; re-measures the link when observations disagree with
  predictions; and, when *no* configuration can meet the deadline, says so
  instead of retrying. It cannot learn accuracy: at prediction time nobody knows
  the true diagnosis.

### Measured, four strategies x nine conditions

`controller_benchmark.py`, ten mixed-size requests per session, 30 s deadline,
bytes counted by the link emulator (probes and key uploads included):

| | fixed (original) | manual (expert, offline) | adaptive | adaptive + feedback |
|---|---|---|---|---|
| session time vs fixed, averaged over the eleven conditions | 1.0x | | | **4.9x faster** (median 4.5x, best 10.3x) |
| vs the expert's fixed choice | | 1.0x | | **21% faster** |
| uploaded per session | 103-182 MB | 26 MB | 18-21 MB | **18-21 MB** |
| timeouts (of 110 requests) | 27 | 10 | 10 | **6** |
| median prediction error | -- | -- | 24.2% | **14.7%** |

Where it wins most: a link that degrades mid-session (2.3x faster than the
expert's choice), wifi (1.5x), CPU contention (1.4x), packet loss (1.3x).

**Where it loses, honestly.** On a 600 ms satellite link the expert's fixed
choice wins the session (23.1 s against 27.6 s): the controller is 1.9x faster
per request once settled, but start-up -- a probe, or an early key upload --
costs 12.7 s on one request, and ten requests are too few to repay it.

**When nothing fits.** Requiring 1e-4 precision on a 2 Mbit/s link makes every
configuration miss the 30 s deadline (the smallest qualifying request is
9.94 MB, about 40 s). Every strategy fails most requests. The controller's
contribution there is to report the constraints as unsatisfiable rather than
thrash: that alone cut its session from 592.7 s to 313.0 s.

### Real packet loss (`docker_netem.py`)

`netem_proxy.py` shapes a TCP byte stream, so it can delay and rate-limit but
**cannot drop packets** -- by the time bytes reach it, TCP has already
delivered them in order. Real loss needs a kernel, so a container applies Linux
`tc netem` to its interface and relays the connection. Validated before use
(1 MB upload, `delay 15ms rate 40mbit`):

| loss | RTT | upload | 1 MB takes |
|---|---|---|---|
| 0% | 33.5 ms | 29.7 Mbit/s | 0.28 s |
| 1% | 33.3 ms | 9.9 Mbit/s | 0.85 s |
| 5% | 33.1 ms | 3.9 Mbit/s | 2.13 s |

RTT is untouched (one-way 15 ms shows as 33 ms) while throughput collapses --
TCP congestion control reacting to drops, which the Python proxy cannot
imitate. The container adds nothing measurable: 14.9 ms against 15.3 ms direct.

**It immediately found a bug in the controller.** Under 1% loss the feedback
strategy was *slower* than the same controller with feedback off (24.4 s vs
15.7 s): loss makes requests vary wildly, and the drift detector read each
outlier as a changed link, re-measuring three times for 9.4 s of overhead. A
real change deviates persistently *in one direction*; jitter alternates. The
rule now needs two consecutive deviations of the same sign plus a cooldown.
After the fix: 20.8 s, prediction error down from 41.5% to 12.3%, and genuine
drift still caught (27.9 s to 23.6 s).

```bash
run.bat docker_netem.py --check    # start Docker Desktop first
```

### A feature I measured and did not adopt: precision escalation

Low encryption precision is cheap but can be unsafe: at a 2^20 scale the
per-patient configuration has a 99th-percentile error of 1.00 while 21.9% of
patients sit within three times that of the decision boundary, and it disagreed
with the plaintext model on 4% of them. The same configuration measured 97.37%,
95.61% and 98.25% accuracy in three identical profiling runs -- encryption noise
reaching the boundary, so one patient can be diagnosed two ways.

That suggested a run-time guard. A hospital cannot check an answer against the
truth at prediction time, but it *can* ask whether the noise could have changed
that particular answer: a score far from the boundary is safe whatever the
noise, one closer than the noise is not. So `controller.py` can re-run just the
borderline results on a high-precision configuration
(`AdaptiveController(escalate=True)`).

**Measured, it did not earn its place.** `escalation_benchmark.py`, 150 patients
the profiling never saw, one patient batch of ten per request, mobile link:

| arm | time | uploaded | agreement with plaintext | flagged | decisions changed |
|---|---|---|---|---|---|
| precise only | 169.6 s | 151.0 MB | 100% | - | - |
| cheap, no escalation | 39.6 s | 30.9 MB | **100%** | - | - |
| cheap + escalation | 91.1 s | 80.6 MB | 100% | 10 | **0** |

Escalation flagged 10 patients, changed no diagnosis, and more than doubled both
time and bytes. The reason is that the *static* guard already does the work: the
optimizer rejects a configuration whose measured noise could flip decisions
(`max_error`, and optionally `max_unstable_fraction`), so by the time a request
runs, the configuration carrying it is already safe. The run-time check is
insurance against a risk the constraint has removed.

It is therefore **off by default** and kept as a measured negative result. It
would matter in a setting this project does not have: a configuration chosen
under pressure that is cheap but unsafe -- for instance a deadline so tight that
no safe configuration fits, where answering with a caveat beats not answering.

### The same idea for training (`fl_planner.py`)

A training round costs as much as its slowest hospital in each phase. The
planner predicts that per mode from the hospitals' links and the measured
per-phase bytes, rejects modes that break the privacy requirement, and picks
the rest. Validated on links it never saw: the faster privacy-preserving mode
chosen **5 of 5** times, median round-time prediction error **14.3%**. Always
choosing homomorphic aggregation instead would have been **2.96x slower** on
average -- 2.58 s against 0.67 s per round on the constrained link.

```bash
run.bat profile_configs.py         # measure the configurations (~6 min)
run.bat tune_investment.py         # how the investment threshold was chosen
run.bat controller_benchmark.py    # the full experiment (~55 min)
run.bat fl_planner_benchmark.py    # calibrate + validate the federated planner
```

## Federated learning: training without pooling the data

Everything above assumes the model already exists. Training it normally means
collecting every hospital's patients in one place -- the thing privacy law and
common sense both resist. Federated learning avoids that: the model travels,
the data does not.

### Keeping data local is not enough

`fl_leakage_demo.py` plays a curious coordinator that receives one hospital's
plaintext update and reconstructs a patient's **exact** biopsy record from it:

```
feature               real patient   recovered by server
mean radius                11.6900               11.6900
mean texture               24.4400               24.4400
mean area                 406.4000              406.4000
... all 30 features, max relative error 3.9e-15
```

The server never saw the data, only the update, and that was enough. So the
coordinator must never see an individual update -- only the sum of all of
them.

### Secure aggregation

`secagg.py` implements the double-masking protocol of Bonawitz et al. (CCS
2017). Every pair of hospitals agrees on a random mask; one adds it, the other
subtracts it, so masks cancel in the sum but each upload looks like noise:

    y_u = x_u + PRG(b_u) + sum_(v>u) PRG(s_uv) - sum_(v<u) PRG(s_uv)   (mod 2^64)

Measured: 0% of a hospital's uploaded values match its true update, and the
bits are 50.3% ones -- indistinguishable from random. Repeating the
reconstruction attack against a masked upload ranks the victim **#79 of 114**
patients (chance is #57), and #1 in **0 of 200** trials.

Two details that make it work in practice:

- **Dropouts.** A hospital that vanishes mid-round leaves its pairwise masks
  uncancelled, so each hospital Shamir-shares its mask secret in advance and
  survivors reveal the shares of whoever dropped. Tested at all three phases.
- **The self-mask.** Without it, a server could falsely declare a hospital
  dropped, collect its shares, then unmask its (merely late) update. A
  hospital therefore **never** reveals both kinds of share for the same peer;
  `Client.unmask()` refuses, and there is a test for it.

### Does privacy cost accuracy? No.

Five hospitals, non-IID split (one has 7 patients, another is 97% malignant),
20 rounds:

| | Test accuracy |
|---|---|
| Weakest hospitals training **alone** | **63.2%**, 64.0% |
| Federated, plain updates (insecure baseline) | **97.37%** |
| Federated, **secure aggregation** | **97.37%** |
| Federated, **homomorphic aggregation** | **97.37%** |
| All data pooled centrally (privacy-violating) | 98.25% |

After 20 rounds the secure-aggregation model differs from the plain one by at
most **7e-11**, and the homomorphic one by **1e-09**. The privacy is free; the
cost is bandwidth and round trips.

![federated results](fl_results.png)

### What each protocol costs on the network

Per hospital per round, and per-round latency measured **by the hospitals**
(the server cannot see upload time -- it only starts counting once a message
has arrived):

| | upload | download | round on mixed links |
|---|---|---|---|
| plain | 3.2 KB | 3.1 KB | 0.22 s |
| secure aggregation | 6.8 KB | 7.8 KB | 0.53 s |
| homomorphic | 332 KB | 332 KB | 0.74 s |

The interesting part is that **neither crypto protocol is simply better**.
With every hospital on the same link:

| Link | secure aggregation | homomorphic | winner |
|---|---|---|---|
| fiber (4 ms, 200 Mbit) | 0.25 s | 0.12 s | homomorphic |
| mobile (80 ms, 8 Mbit) | 0.39 s | 0.58 s | secure aggregation |
| satellite (600 ms, 20 Mbit) | **2.46 s** | 0.87 s | homomorphic, 2.8x |
| constrained (40 ms, 1 Mbit) | 0.26 s | **4.12 s** | secure aggregation, 16x |

Secure aggregation needs four phases, so it pays in **round trips**:
2.46 s on satellite is almost exactly 4 x 600 ms. Homomorphic aggregation
needs one phase but sends a 332 KB ciphertext, so it pays in **bytes**:
4.12 s on the 1 Mbit link is almost exactly the time to push 332 KB up and
back. Both match first-principles predictions, which is the real check that
the measurements are sound.

### Surviving hospitals that vanish

With hospitals crashing at three different phases during a 20-round run:

| Round | Crashed at | Outcome |
|---|---|---|
| 4 | before submitting | masks recovered from shares, 4 updates aggregated |
| 9 | before sharing secrets | simply not in the round, 4 updates aggregated |
| 14 | before unmask | **update still counted** -- peers revealed its self-mask share |

20/20 rounds completed, final accuracy 97.37%, identical to the run with no
crashes.

### Closing the loop

The federated model is the same square-activation network `server.py` can
evaluate homomorphically. So the model trained without pooling data is then
served without seeing queries: **97.37% accuracy under encryption, 100%
agreement** with plaintext evaluation of the same model.

### A note on HTTP keep-alive

Flask's development server hardcodes `Connection: close` -- its own source
says so -- which means a fresh TCP and TLS handshake on every request. On
localhost that is invisible. On the emulated satellite link it doubled every
request (1.21 s instead of 0.61 s) and penalised four-phase secure aggregation
four times over, which would have made the protocol comparison meaningless.
Both servers therefore run on cheroot (`wsgi_serve.py`). The first version of
this benchmark was measured before that was found; the numbers above are after.

## Closing three gaps

Three weaknesses were measured earlier and left open. Each now has a defence,
and each defence has a cost worth stating.

### 1. The aggregate leaked; now it is noised (`dp.py`)

Secure aggregation hides each hospital's update but not the SUM, and the sum
is what the coordinator legitimately gets. Inverting it ranked three of five
contributors in the top 15 of 114 patients. Differential privacy is the only
standard fix, because it bounds what the aggregate itself can reveal.

Each hospital clips its update to a fixed size (so one hospital's influence is
bounded) and adds its share of Gaussian noise, `sigma/sqrt(m)`, so the sum
carries exactly `sigma` -- **noise the hospitals add themselves, never the
server**. `epsilon` is then computed by an RDP accountant, not asserted.

**What it buys.** The attack on the aggregate falls to chance:

| | contributors ranked in the top 15 |
|---|---|
| no DP | **60%** |
| DP, any budget tested | 14-18% |
| chance | 13.2% |

**What it costs**, and this is the uncomfortable part:

| | test accuracy |
|---|---|
| weighted, no DP | 97.37% |
| clipped, no noise | 96.49% |
| DP, 20 rounds, 5 hospitals | 55-67%, ranges of 20+ points |

Clipping is nearly free. The noise is brutal -- and the error bars across
budgets overlap, so at this size **epsilon is not what determines accuracy,
the number of participants is**:

| hospitals (same epsilon = 10) | accuracy |
|---|---|
| 5 | 56% |
| 20 | 75% |
| 50 | 89% |
| 100 | 91% |

The noise is calibrated to one hospital's influence, so its total is fixed
while the signal grows with the federation. Five hospitals is simply too small
a crowd to hide in; published DP federated learning uses thousands of clients.
Reporting DP-at-five-hospitals as a success would be dishonest, so the
trade-off is charted rather than a single flattering number picked from it.

![differential privacy](fl_dp_results.png)

### 2. One data split became eight (`fl_seeds.py`)

Every federated number quoted above came from a single split, which is a
weak basis for a claim. Repeating the whole comparison over 8 splits:

| | mean | spread |
|---|---|---|
| Federated | **97.26%** | +/- 0.81 (range 95.6-98.2) |
| Weakest hospital alone | 74.78% | +/- 8.92 (range 63.2-86.8) |
| Centralised (data pooled) | 98.25% | one number; no split applies |

Federated learning beat the weakest hospital in **8 of 8 splits**, by +22.5
points on average. So the headline 97.37% is representative, not a lucky draw
-- and the *hospitals-alone* figures are the volatile ones, which is the
honest way round to say it.

### 3. Nobody holds the consortium key any more (`he_keyshare.py`)

In homomorphic aggregation mode every hospital held the same CKKS secret key,
so one stolen laptop could decrypt every ciphertext the consortium ever sent.
Now the key is encrypted under a data key that is Shamir-split: any 3 of 5
hospitals can rebuild it, 2 cannot, and the coordinator holds no share.
Tampering fails loudly, because the blob is authenticated with AES-GCM.

```
TEST 1: two hospitals try to decrypt   -> refused: 2 of 3 hospitals have joined
TEST 2: a third joins                  -> decrypted, max error 1.44e-09
TEST 3: a forged share                 -> shares did not rebuild the key
```

**The honest limit, stated twice in the code too:** this is split *custody*,
not threshold decryption. During a ceremony the whole key exists in one
process's memory. True threshold FHE never rebuilds it -- each party decrypts
partially with its own share -- but TenSEAL exposes no partial decryption, so
that needs OpenFHE or Lattigo. (An OpenFHE wheel was tried here; it has no
compiled extension for this platform.)

### A vulnerability found on the way

A test asserting "a bogus key is rejected" kept failing about a quarter of the
time. The test was wrong, but the flakiness was pointing at something real:
**an all-zero Ed25519 public key is a small-order point, and an all-zero
signature verifies against it for ~24% of messages** (measured: 477 of 2000).
A client registering such a key could forge its own session's requests by
retrying a few times. `ed25519_safe.py` now rejects small-order keys wherever
a public key is loaded -- v2 sessions and the federated registry -- and the
flaky test became two real ones.

## Seeing it, and attacking it

### Watch the data get encrypted (`demo_ui.py`)

Terminal output asserts that data is encrypted; this shows it. Four panels on
one page follow a single patient: the plaintext measurements at the hospital,
the bytes on the wire, what the server sees, and the decrypted diagnosis coming
back. A checkbox switches encryption off, so the same request can be sent the
way an ordinary medical app would.

| | encryption off | encryption on |
|---|---|---|
| patient values readable on the wire | **30 of 30** | **0 of 30** |
| payload randomness | 4.1 / 8 | 7.97 / 8 |
| what the server holds | the record | 331 KB of ciphertext |
| correct diagnosis returned | yes | yes |

### Prove it forensically (`wiretap.py`)

The same comparison as captured traffic, written to two files a reviewer can
open. It taps the connection, keeps every byte, and searches the capture for
each of the patient's 30 measurements: 30 of 30 found without encryption, 0 of
30 with it. A **decoy control** searches for 30 values that were never sent and
also finds 0, which is what shows the search itself works rather than being
broken.

Two honesty notes are printed with the result: the readable JSON in an
encrypted frame is protocol metadata (session id, signature), not patient data;
and an eavesdropper still learns that a request happened and how large it was.
Encryption hides contents, not the conversation.

### When the attacker is a hospital (`poisoning_demo.py`)

Everything else defends hospitals against the server. This is the other
direction: one hospital stays in the protocol but sends a harmful update.

| attack | no defence | with clipping |
|---|---|---|
| none (clean baseline) | 96.5% | 96.5% |
| scaling (boosted update) | 63.2% | 95.6% |
| label flip | **36.8%** | 86.0% |
| random noise | 74.6% | 97.4% |

The norm clipping built for differential privacy turns out to do double duty:
it caps how far any one hospital can move the model, so a boosted attack stops
scaling with effort. Pushing 1000x harder achieves no more than pushing 1x.

**The tension worth naming:** secure aggregation makes this *harder* to defend,
because the server only ever sees the sum and cannot inspect an individual
update to notice it is absurd. Here the hospitals clip themselves, which stops
a broken participant, not a determined one. A real deployment needs the client
to *prove* its update is within bounds without revealing it -- a zero-knowledge
range proof (ACORN, Bell et al. 2023). That is not implemented, and it is the
gap this leaves.

### Does the model remember its patients? (`membership_inference.py`)

A membership-inference attack on the finished model -- given a record, was it
in the training set? Measured as AUC, where 0.5 is chance:

| model | test accuracy | attack AUC |
|---|---|---|
| centralised | 98.2% | 0.522 |
| federated | 96.5% | 0.534 |
| federated + DP (eps=10) | 56.1% | 0.495 |
| federated + DP (eps=1) | 39.5% | 0.509 |

No model leaks measurable membership. That is a **negative result, and it is
reported as one**: this model has 129 parameters and little capacity to
memorise anyone, and a confidence threshold is the weakest attack in the
literature. Stronger attacks (shadow models, LiRA) find signal where this one
does not. A low number here means "this attack failed", not "the model is
private" -- the only line above whose privacy does not depend on the attack
being weak is the DP one.

## Real limitations (still true, still worth knowing)

- **CKKS is approximate, not exact.** Every operation adds a small amount of
  noise. Fine for a probability score; not fine if you needed bit-exact
  integers.
- **Only polynomial operations are "free."** Add and multiply on ciphertext
  are cheap; anything non-linear (like the sigmoid itself) generally needs a
  polynomial approximation or has to happen in plaintext after decryption.
  This project does the sigmoid client-side, after decryption — a legitimate
  design choice (it's the client's own number by then), not a shortcut.
- **Multiplicative depth is a real, finite budget**, set by
  `coeff_mod_bit_sizes`. The linear modes fit comfortably; the polynomial
  sigmoid uses 5 levels and needs the bigger ring. A deep multi-layer network
  would need bootstrapping, which TenSEAL does not implement.
- **The two advanced paths can't currently be composed.** Running the network
  *and* a polynomial sigmoid on its output would need 3 + 5 = 8 levels, beyond
  this chain. The network returns an encrypted logit for that reason.
- **v1's `client_id` is not authentication** (see the multi-tenant section).
  The v2 API fixes this with signed sessions; v1 is kept unchanged for
  comparison.
- **No TLS.** Ciphertext stays confidential without it, and v2 frames are
  signed, but traffic metadata (sizes, timing, which layout was chosen) is
  visible on the wire. A real deployment should still run over TLS.
- **The v2 key cache can be filled by anyone.** The cap stops memory
  exhaustion but lets an attacker lock out new clients. Production needs
  per-client quotas or eviction.
- **The network emulator is a model.** It captures latency and bandwidth, not
  loss, jitter or congestion control, and all results come from one machine.
- **Secure aggregation assumes a semi-honest coordinator.** Bonawitz's
  actively-secure version adds a consistency-check round so a malicious server
  cannot show different hospitals different dropout lists. That round is not
  implemented. Key substitution *is* prevented (adverts are signed).
- **Differential privacy is implemented but expensive here.** It drops the
  attack on the aggregate to chance, at a cost of 30+ accuracy points with
  only five hospitals. Usable DP at this accuracy needs a far larger
  federation (see the table above), not a tuning change.
- **The DP accountant is a closed-form bound, not a vetted library.** It
  assumes full participation every round, so there is no subsampling
  amplification. For anything that matters, check it against Opacus or
  Google's dp_accounting.
- **DP noise is added in floating point** before the fixed-point encoding
  secure aggregation uses. Rigorous distributed DP uses discrete mechanisms
  (discrete Gaussian, Skellam) that are exact in modular arithmetic.
- **Split custody is not threshold decryption.** A quorum of 3 of 5 is now
  needed to rebuild the consortium key, but at the moment of use the whole key
  exists in one process. True threshold FHE never reconstructs it; TenSEAL
  cannot do partial decryption, so that means OpenFHE or Lattigo.
- **The networked homomorphic mode still uses the single-custodian key file.**
  The quorum applies to `he_keyshare_demo.py`; wiring the ceremony into every
  round would need a protocol for collecting shares each round.
- **Never release a CKKS decryption to the coordinator.** Decryption results
  of ciphertexts it chose can leak the secret key (Li & Micciancio). In
  homomorphic mode the plaintext model stays with the hospitals.
- **Still one machine.** Accuracy is now averaged over 8 data splits
  (97.26% +/- 0.81), but every timing still comes from this laptop, with an
  emulated network rather than a real one.
- **Clipping is self-applied.** It bounds a hospital's influence only if the
  hospital cooperates; under secure aggregation the server cannot check. Real
  robustness needs zero-knowledge range proofs.
- **The membership-inference result is a negative one from a weak attack.** It
  says this attack found nothing, not that the model is safe from stronger
  ones.
- **The HE-friendly model gives up real accuracy** (98.25% to 95.61%) to keep
  its logits inside the polynomial's interval. If you only need a *label*, the
  linear path is both faster and more accurate. The encrypted-probability path
  is worth it only when the server genuinely must produce a calibrated
  probability without ever seeing the logit.

## Remaining extensions, if you want to go further still

- Validate the layout selection and the controller over a real WAN, not only an
  emulated link. Packet loss is now real (`docker_netem.py`); jitter,
  reordering and bursty loss still are not.
- Repeat the controller benchmark several times per condition: the published
  run is a single repetition, so small differences carry no error bars.
- A deeper network, which needs bootstrapping - the point at which TenSEAL
  runs out and you would move to OpenFHE or Lattigo.
- Encrypt the model weights too (they are plaintext on the server today), so
  the model owner and the compute host can be different, mutually distrusting
  parties.
