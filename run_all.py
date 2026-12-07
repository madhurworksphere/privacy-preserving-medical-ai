"""
Runs the whole demo end to end with one command, so you don't need two
terminals: starts server.py, waits for it to come up, runs every client and
demo against it, then shuts the server down cleanly.

    python run_all.py              # everything
    python run_all.py --quick      # skip the two slow benchmarks

Every line of output is also written to results.txt.
"""
import subprocess
import sys
import time
import urllib.error
import urllib.request

PY = sys.executable
QUICK = "--quick" in sys.argv

STEPS = [
    ("train_model.py", "Train the models (plain + HE-friendly)", False),
    ("train_nn.py", "Train the square-activation network", False),
    ("he_sigmoid.py", "Why the sigmoid needs a bounded interval", False),
    ("client.py", "Baseline: one patient per request", True),
    ("client_batch.py", "Batched: whole test set in one request", True),
    ("client_proba.py", "Encrypted PROBABILITY (server applies the sigmoid)", True),
    ("client_nn.py", "Neural network evaluated on ciphertext", True),
    ("wiretap.py", "What actually travels on the wire, with and without encryption", True),
    ("attacker_demo.py", "Attacker's view of the ciphertext", False),
    ("fl_leakage_demo.py", "Why federated updates need protecting", False),
    ("he_keyshare_demo.py", "No single hospital can decrypt alone", False),
    ("poisoning_demo.py", "A malicious hospital, and the clipping defence", False),
    ("membership_inference.py", "Does the trained model remember its patients?", False),
    ("multi_tenant_demo.py", "Two hospitals, two keys, one server", True),
    ("adaptive_client.py", "Network-aware layout choice (emulated mobile link)", True),
    ("benchmark.py", "Benchmark: per-patient vs batched", True, "slow"),
    ("benchmark_advanced.py", "Benchmark: all three inference paths", True, "slow"),
    ("network_benchmark.py", "Benchmark: layout selection across 18 network scenarios", True, "slow"),
    # Starts its own TLS coordinators on separate ports, so it needs no server
    # of its own from this script.
    ("fl_benchmark.py", "Federated training across 5 hospitals, 3 crypto modes", False, "slow"),
    ("fl_dp_benchmark.py", "Differential privacy: what it costs and buys", False, "slow"),
    ("fl_seeds.py", "Accuracy across 8 data splits", False, "slow"),
]

ARGS = {"adaptive_client.py": ["--n", "5", "--profile", "mobile"]}

log_lines = []


def say(text=""):
    print(text, flush=True)
    log_lines.append(text)


def wait_for_server(timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:5001/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    return False


def run(script, title):
    say()
    say("#" * 78)
    say(f"# {title}")
    say(f"# ({script})")
    say("#" * 78)
    args = ARGS.get(script, [])
    p = subprocess.run([PY, script, *args], capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    say(out.rstrip())
    if p.returncode != 0:
        say(f"!! {script} exited with code {p.returncode}")
    return p.returncode


def main():
    steps = [s for s in STEPS if not (QUICK and len(s) > 3)]
    server = None
    failures = []
    try:
        for step in steps:
            script, title, needs_server = step[0], step[1], step[2]

            if needs_server and server is None:
                say()
                say("Starting server.py in the background...")
                server = subprocess.Popen([PY, "server.py"],
                                          stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL)
                if not wait_for_server():
                    say("!! server did not come up on port 5001 -- is it already in use?")
                    return 1
                say("Server is up on http://127.0.0.1:5001")

            if run(script, title) != 0:
                failures.append(script)
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
            say()
            say("Server stopped.")

    say()
    say("=" * 78)
    if failures:
        say(f"FINISHED WITH FAILURES: {', '.join(failures)}")
    else:
        say("All steps completed.")
    say("Charts written to this folder:")
    say("  benchmark_results.png   correctness + latency, baseline modes")
    say("  advanced_results.png    latency / depth / accuracy, all three paths")
    say("  sigmoid_approx.png      the polynomial vs the real sigmoid")
    if not QUICK:
        say("  network_results.png     layout selection vs measurement, 18 scenarios")
        say("  fl_results.png          federated accuracy, bandwidth and round time")
        say("  fl_dp_results.png       differential privacy: cost, benefit, crowd size")
    say("Full output saved to results.txt")
    say("=" * 78)

    with open("results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
