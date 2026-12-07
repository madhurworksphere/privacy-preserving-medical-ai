# How to demo this project

Four scripts, by how long you have. Every command below was run on this
machine; the timings are real.

---

## Before you start (once, not in front of anyone)

**Double-click `setup.bat`.** It builds the environment, installs the
libraries, and trains the models. A few minutes the first time.

For the demonstration itself, **double-click `demo.bat`**: it starts the
inference server and the browser demo in their own windows and opens the page.
`stop.bat` shuts them down afterwards.

> **Do not type `python server.py`.** The libraries live in this project's own
> `.venv`, not in the system Python, so plain `python` fails with
> `No module named 'tenseal'`. Use `run.bat` instead:
>
> ```
> run.bat server.py
> run.bat wiretap.py
> run.bat -m pytest tests -q
> ```
>
> Every command below can be written either way: `run.bat X`, or the longer
> `.venv\Scripts\python.exe X`.

Keys, certificates and the consortium registry are created automatically on
first use, so there is nothing else to set up.

Checklist:

- [ ] Two terminals side by side, font size up (Ctrl + `+`), and a browser
      window ready for the demo page.
- [ ] `demo.bat` already run, so both servers are up before anyone is watching.
- [ ] `fl_results.png`, `fl_dp_results.png`, `network_results.png`,
      `advanced_results.png` open in an image viewer as a fallback.
- [ ] No internet needed. Nothing here calls out.
- [ ] Know three numbers: **97.4%** (federated accuracy), **63%** (the weakest
      hospital alone), **113** (tests passing).

---

## The 3-minute version (a recruiter, a corridor conversation)

**1. The problem, made concrete** (~10 s)

```bash
run.bat fl_leakage_demo.py
```

The first table shows the server reconstructing a patient's exact biopsy
measurements from a model update alone.

> "Hospitals share model updates, not data. That's supposed to be private. It
> isn't -- this recovers a patient's record from one update, exactly, to
> fifteen decimal places."

**2. Show the data being encrypted** (~40 s) -- *the answer to "demonstrate how the data is going"*

Do this **in a browser**, not the terminal. With the server running in another
terminal:

```bash
run.bat demo_ui.py
```

Open `http://127.0.0.1:5006`. The page is laid out as a LaTeX-style article --
title block, abstract, numbered sections, Figure 1 and Table 1 -- so it reads as
a document rather than a dashboard, and prints cleanly if anyone wants it on
paper.

Pick a patient, press **Transmit**. Four stages fill in: the plaintext at the
hospital, the bytes on the wire, what the server can observe, and the decrypted
result. Then **untick "encrypt before transmission"** and press it again -- the
same patient, sent the way an ordinary application would, with the record now
readable in the capture.

> "Same patient, same server, one checkbox. Encrypted: stage II reports 0 of 30
> measurements recoverable and 7.97 bits per byte of entropy, and stage III says
> the server holds 331 KB of ciphertext it has no key to open. Unencrypted: 30
> of 30 recoverable, and there is the patient's record in stage III. Both return
> the same correct diagnosis."

**2b. Not just one patient: the whole project on the same page** (~1 min)

The first section follows one record so the bytes can be read. Scroll down:

- **Section 3 -- "Diagnose all 114 patients (encrypted)".** The entire test set
  in one encrypted request (~2 s). Shows 98.25% accuracy, 100% agreement with
  the unencrypted model, a confusion matrix, and every patient in a table.

  > "That was one patient so you could watch the bytes. Here is the whole test
  > set -- 114 patients in a single 9.94 MB request. Same accuracy as without
  > encryption, every single prediction identical."

- **Section 4 -- "Start training".** Five hospitals, on fibre, broadband and
  mobile links, train one model live over TLS 1.3 (~15 s the first time, ~5 s
  after). The chart climbs to 97.4% against 63% for the smallest hospital alone.
  Panel A is what hospital 1 computed; panel B is the exact request body the
  coordinator received.

  > "Secure aggregation: the coordinator receives random 64-bit integers, zero
  > of 129 values readable -- yet the model it produces matches the true average
  > to 10^-12, because the masks cancel. Switch to *plain* and run it again:
  > panel B now shows the update itself, 129 of 129 readable."

- **Section 5** is a table of every other result and the script that proves it
  -- use it to answer "what else does it do?"

If they want harder evidence, run the forensic version, which writes two files
they can open and search:

```bash
run.bat wiretap.py
```

It taps the connection and captures every byte, twice: once sent the way a
normal medical app would, once through this project.

| | no encryption | this project |
|---|---|---|
| patient values visible on the wire | **30 of 30** | **0 of 30** |
| decoy values (control) | -- | 0 of 30 |
| payload randomness | 5.06 / 8 | 7.97 / 8 |
| server can compute on it | yes | yes |
| correct answer returned | yes | yes |

> "This is a wiretap between the hospital and the server. First I send the
> patient the ordinary way -- there is the record, in the captured traffic, all
> 30 measurements readable. Now the same patient through my system: I search
> the captured bytes for every one of those values and find none. The control
> line matters: I also search for 30 values that were never sent, and find none
> either, so the search is working. And the server still returns the correct
> diagnosis."

Then open the two files it writes, on screen:

- `wiretap_insecure.txt` -- search it for `19.55`. It is there.
- `wiretap_encrypted.txt` -- search for the same. It is not.

**3. The fix, running live** (~15 s)

Terminal 1:

```bash
run.bat server.py
```

Terminal 2:

```bash
run.bat client_nn.py
```

> "Left is the cloud server, running a neural network on this patient's data
> and printing what it does -- and it never decrypts anything. Right is the
> hospital, holding the only key. 100% agreement with normal computation."

**4. The headline**

> "Five hospitals train this model together without pooling data: 97.4%
> accuracy, against 63% for the smallest hospital alone. Nobody sees anyone
> else's patients, at training time or at prediction time."

---

## The 10-minute version (recommended: viva, project evaluation)

Parts 1 to 4 above, then:

**5. The server cannot cheat** (~10 s)

```bash
run.bat attacker_demo.py
```

> "A fully compromised server. It searches the ciphertext for the value,
> measures entropy -- 7.97 of 8 bits per byte, indistinguishable from noise --
> tries to decrypt, tries a known-plaintext match. All four fail. Important:
> this is evidence, not proof. The real guarantee is Ring-LWE hardness, from
> the CKKS papers."

Say that last sentence out loud. It is the difference between a student demo
and someone who knows what their evidence supports.

**6. No single hospital can decrypt** (~10 s)

```bash
run.bat he_keyshare_demo.py
```

> "In the homomorphic mode the hospitals share one key, so one stolen laptop
> would decrypt everything. Now the key is split: two hospitals are refused, a
> third joins and it decrypts, and a forged share is rejected because the blob
> is authenticated. The coordinator holds no share at all."

Then the honest half:

> "This is split custody, not threshold decryption -- during the ceremony the
> whole key exists in one process. Real threshold FHE never rebuilds it, but
> TenSEAL has no partial decryption, so that needs OpenFHE or Lattigo."

**7. Two hospitals, one server** (~10 s, needs the server running)

```bash
run.bat multi_tenant_demo.py
```

> "Separate keys. One hospital decrypting the other's result gets 10^19 --
> noise. It doesn't raise an error, it silently returns garbage, which matters
> for error handling. This test also found a real flaw in my first version:
> the client ID was a label, not authentication. The v2 API fixed it with
> signed sessions."

**8. The measured results** (~1 min, just talk over the charts)

`fl_results.png`:

> "Left: all three privacy modes reach identical accuracy. Middle: what each
> costs on the wire, log scale. Right: which crypto protocol is faster depends
> on the network -- secure aggregation needs four round trips so it loses on
> satellite, homomorphic sends 332 KB so it loses on a 1 Mbit link, by 16x."

`fl_dp_results.png`:

> "Differential privacy closes the last gap -- the aggregate itself. The attack
> drops from 60% to chance. But with five hospitals it costs 30+ accuracy
> points, and the right-hand panel shows why: the noise is fixed while the
> signal grows with the federation. At 100 hospitals the same budget gives
> 91%. Five is too small a crowd to hide in."

**9. Everything is tested** (~15 s)

```bash
run.bat -m pytest tests -q
```

> "113 tests. They pin the failure modes too: that the polynomial diverges
> outside its range, that a wrong key recovers noise, that a replayed request
> is rejected, and that small-order keys are refused."

---

## The 20-minute version (add these)

**10. The network-aware decision, live** (~30 s)

With the server still running:

```bash
run.bat adaptive_client.py --n 5 --profile mobile
```

Measures an emulated mobile link, picks the batched layout: **~12.6 s**.

Now cache the other layout's keys (a second, over localhost), then run the
*exact same command* again:

```bash
run.bat adaptive_client.py --n 5 --force per_patient
```

```bash
run.bat adaptive_client.py --n 5 --profile mobile
```

This time it picks the per-patient layout: **~2.5 s**, about 4x faster, and it
predicted that within 1%.

> "Same command, same link, opposite decision. A CKKS ciphertext is the same
> size whether it holds 1 patient or 114, so the 'fast' batched layout sends
> 30x more data for a few patients. The client measures the link and predicts
> both layouts before choosing."

**10b. When the attacker is a hospital** (~40 s)

```bash
run.bat poisoning_demo.py
```

> "Everything so far defends hospitals against the server. This is a malicious
> hospital. A label-flip attack takes the model from 96.5% to 36.8%. The same
> clipping I added for differential privacy caps it at 86%, and pushing 1000x
> harder buys the attacker nothing. The honest catch: secure aggregation means
> the server can't inspect updates to catch this, so the clipping is
> self-applied -- a real system needs a zero-knowledge proof."

**11. Accuracy is not a lucky seed** (~1 min, let it run)

```bash
run.bat fl_seeds.py
```

> "Eight different data splits: 97.26% plus or minus 0.81. Federated beat the
> weakest hospital in 8 out of 8, by 22 points on average. The single number I
> quote is representative -- and it's the hospitals-alone figures that swing
> wildly, from 63% to 87%."

**12. The full federated run** (~2.5 min, talk while it runs)

```bash
run.bat fl_benchmark.py
```

Talk through the hospital split while it runs: one has 7 patients and is 100%
benign, another is 97% malignant. Point at the crash rounds as they appear --
hospitals vanishing at three different phases, training completing anyway.

**13. The browser view** (~10 s)

With the server running, open `127.0.0.1:5001`: the endpoint list with live
status. Shows it is a service, not a script.

---

## If something breaks

- **Fallback 1:** `run.bat run_all.py --quick` runs everything
  end to end and writes `results.txt`. About a minute.
- **Fallback 2:** show the five PNG charts and talk through them.
- **"Port already in use":** an old server is still running. Close the other
  terminal, or restart the machine before demoing.
- **Import errors:** you used `python` instead of `.venv\Scripts\python.exe`.

---

## Questions you should expect

**"How do I know the data is really encrypted?"**
> Run `wiretap.py` in front of them. It captures the actual bytes and searches
> them for the patient's values: 30 of 30 found without encryption, 0 of 30
> with it, and a decoy control showing the search works.

**"Is this actually secure, or does it just look secure?"**
> CKKS rests on Ring-LWE. My attacker script is evidence, not proof. Two gaps I
> know of: secure aggregation assumes the coordinator follows the protocol
> (Bonawitz's actively-secure version adds a consistency round I didn't
> implement), and split custody is not true threshold decryption.

**"Why is the encrypted accuracy identical? That seems too good."**
> Because it is the same arithmetic. CKKS noise is around 10^-6, far below
> anything that changes a diagnosis. Where privacy *does* cost accuracy is the
> polynomial sigmoid (98.25% to 95.61%) and differential privacy (30+ points at
> five hospitals).

**"What does it cost?"**
> Encrypted inference: tens of milliseconds instead of microseconds. Federated
> training: 7 KB per hospital per round with secure aggregation, 332 KB with
> homomorphic aggregation.

**"Why is differential privacy so expensive here?"**
> The noise is calibrated to one hospital's maximum influence, so its size is
> fixed, while the signal is the average over participants. With five
> hospitals the noise dominates. I measured it: same budget gives 56% at five
> hospitals and 91% at a hundred. It is a property of small federations, not a
> tuning problem.

**"What was the hardest bug?"**
> Two good ones. A test asserting "bogus keys are rejected" failed about a
> quarter of the time. The test was wrong, but it was pointing at something
> real: an all-zero Ed25519 key is a small-order point, and an all-zero
> signature verifies against it for 24% of messages. A client could register
> one and forge its own session's requests. I now reject small-order keys
> everywhere.
>
> The other: my flatten/unflatten helper returned numpy views instead of
> copies, so training mutated the source and every federated update was exactly
> zero. Training appeared to run; the model never moved. Nothing errored.

**"What would you do next?"**
> Deploy across a real WAN instead of an emulated one, and move to OpenFHE or
> Lattigo for true threshold decryption.

**"Did you write this yourself?"**
> Answer honestly. What shows understanding is explaining the depth budget, the
> polynomial range problem, why the layout choice flips, and why DP needs a
> crowd. Those are in `README.md` and here.
