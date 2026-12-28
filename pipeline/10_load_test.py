"""
Step 10. A load test: how fast the API answers, and how often it fails, as requests arrive faster.

Requests are sent on a fixed timetable (an open loop): request n leaves at n / rate seconds,
whether or not the earlier ones have come back. That is how real traffic behaves, and it is
what shows a queue building up. Each level runs for a set time, then the next level starts.

Every request carries the header X-Check, so it stays out of the API's request log and its
drift check. The patients sent are the 20 known patients in models/known_answers.json, in turn.

It uses only Python's standard library.

    python pipeline/10_load_test.py --local                       start the API on this machine and test it
    python pipeline/10_load_test.py https://...lambda-url...on.aws --light
    python pipeline/10_load_test.py http://127.0.0.1:8000 --levels 5,20,50 --seconds 30

--light sends 2, 5 and 10 requests a second for 20 seconds each (about 340 requests): use it for
a live address. The default is 10, 50, 100 and 200 a second for 15 seconds each (5,400 requests):
use it on this machine.

It writes results/load_test_<target>.json, where <target> is local, lambda, render or other,
and prints a table. The response time that counts as a pass is a decision, kept in decision.json
as load_test_p95_limit_ms: the 95th percentile at every level must be under it, with no errors.
"""
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DEFAULT_LEVELS, DEFAULT_SECONDS = [10, 50, 100, 200], 15
LIGHT_LEVELS, LIGHT_SECONDS = [2, 5, 10], 20
MAX_REQUESTS = 6000                      # a guard against a typo such as --seconds 3000


def percentile(values, q):
    """The q-th percentile (0 to 100) by linear interpolation, the same rule as numpy's default."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * q / 100
    low = int(k)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (k - low)


def summarize(rate, seconds, outcomes, wall):
    """outcomes: one (milliseconds, ok, status) per request sent at this level."""
    times = [ms for ms, ok, _ in outcomes if ok]
    errors = [status for _, ok, status in outcomes if not ok]
    kinds = {}
    for status in errors:
        kinds[str(status)] = kinds.get(str(status), 0) + 1
    return {
        "requests_per_second_asked": rate,
        "seconds": seconds,
        "sent": len(outcomes),
        "answered": len(times),
        "errors": len(errors),
        "error_rate": round(len(errors) / len(outcomes), 4) if outcomes else None,
        "errors_by_kind": kinds,
        "requests_per_second_achieved": round(len(outcomes) / wall, 2) if wall else None,
        "median_ms": round(statistics.median(times), 1) if times else None,
        "p95_ms": percentile(times, 95),
        "p99_ms": round(percentile(times, 99), 1) if times else None,
        "slowest_ms": round(max(times), 1) if times else None,
    }


def run_level(send, rate, seconds, workers=64):
    """Send rate * seconds requests on a fixed timetable. send() returns (ok, status)."""
    total = int(rate * seconds)
    outcomes, lock = [], threading.Lock()

    def one(i):
        start = time.perf_counter()
        try:
            ok, status = send(i)
        except Exception as error:      # a timeout or a dropped connection is an error, not a crash
            ok, status = False, type(error).__name__
        ms = (time.perf_counter() - start) * 1000
        with lock:
            outcomes.append((ms, ok, status))

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(total):
            wait = t0 + i / rate - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            pool.submit(one, i)
    wall = time.perf_counter() - t0
    return summarize(rate, seconds, outcomes, wall)


def sender(base, patients, timeout=30):
    def send(i):
        body = json.dumps(patients[i % len(patients)]).encode()
        request = urllib.request.Request(base + "/predict", data=body,
                                         headers={"Content-Type": "application/json", "X-Check": "load-test"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                reply.read()
                return reply.status == 200, reply.status
        except urllib.error.HTTPError as refusal:
            return False, refusal.code
    return send


def first_request(base, timeout=120):
    """The time of the first request, before any other. On a service that sleeps or scales to zero
    this is the cold start. It is reported on its own and kept out of the levels."""
    start = time.perf_counter()
    request = urllib.request.Request(base + "/health", headers={"X-Check": "load-test"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        reply.read()
    return round((time.perf_counter() - start) * 1000, 1)


def target_name(base):
    if "127.0.0.1" in base or "localhost" in base:
        return "local"
    if "lambda-url" in base:
        return "lambda"
    if "onrender.com" in base:
        return "render"
    return "other"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_local():
    """Start the API with uvicorn on a free port, with one worker, and wait until it answers."""
    port = free_port()
    log = tempfile.TemporaryFile(mode="w+")
    env = dict(os.environ, REQUEST_LOG=str(Path(tempfile.mkdtemp()) / "requests.jsonl"))
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.app:app", "--host", "127.0.0.1", "--port", str(port),
                               "--log-level", "warning"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    started = time.time()
    while time.time() - started < 90:
        if server.poll() is not None:
            log.seek(0)
            raise SystemExit("The API stopped while starting:\n" + log.read())
        try:
            urllib.request.urlopen(base + "/health", timeout=2).read()
            return server, base
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(0.5)
    server.kill()
    raise SystemExit("The API did not answer within 90 seconds.")


def limit():
    decision = json.loads((ROOT / "decision.json").read_text(encoding="utf-8"))
    return decision.get("load_test_p95_limit_ms")


def verdict(levels, limit_ms):
    if limit_ms is None:
        return "no limit set: add load_test_p95_limit_ms to decision.json"
    failed = [l["requests_per_second_asked"] for l in levels
              if l["errors"] or l["p95_ms"] is None or l["p95_ms"] >= limit_ms]
    return "pass" if not failed else "fail at " + ", ".join(f"{r} a second" for r in failed)


def options(args):
    levels, seconds = DEFAULT_LEVELS, DEFAULT_SECONDS
    if "--light" in args:
        levels, seconds = LIGHT_LEVELS, LIGHT_SECONDS
    if "--levels" in args:
        levels = [float(x) if "." in x else int(x) for x in args[args.index("--levels") + 1].split(",")]
    if "--seconds" in args:
        seconds = int(args[args.index("--seconds") + 1])
    if sum(r * seconds for r in levels) > MAX_REQUESTS:
        raise SystemExit(f"That is more than {MAX_REQUESTS} requests. Lower --levels or --seconds.")
    return levels, seconds


def main(args):
    levels, seconds = options(args)
    patients = [p["features"] for p in json.loads((ROOT / "models" / "known_answers.json").read_text(encoding="utf-8"))]
    server = None
    if "--local" in args:
        server, base = start_local()
    else:
        addresses = [a for a in args if a.startswith("http")]
        if not addresses:
            raise SystemExit("Give an address, or --local. See the top of this file.")
        base = addresses[0].rstrip("/")
    try:
        name = target_name(base)
        print(f"load test on {name}: {base}")
        cold = first_request(base)
        print(f"first request: {cold:.0f} ms (a cold start if the service was asleep)")
        send = sender(base, patients)
        for _ in range(10):                # warm up: these are not counted
            send(0)
        rows = []
        for rate in levels:
            print(f"  {rate} a second for {seconds} seconds ...", flush=True)
            rows.append(run_level(send, rate, seconds))
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()

    limit_ms = limit()
    result = {
        "target": name,
        "address": base if name != "local" else "this machine, one uvicorn worker",
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "first_request_ms": cold,
        "endpoint": "POST /predict",
        "p95_limit_ms": limit_ms,
        "verdict": verdict(rows, limit_ms),
        "levels": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"load_test_{name}.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")

    print()
    print(f"{'asked/s':>8} {'got/s':>7} {'sent':>6} {'errors':>7} {'median':>8} {'p95':>8} {'p99':>8} {'slowest':>8}  (ms)")
    for r in rows:
        print(f"{r['requests_per_second_asked']:>8} {r['requests_per_second_achieved']:>7} {r['sent']:>6} {r['errors']:>7} "
              f"{r['median_ms'] or '-':>8} {round(r['p95_ms'], 1) if r['p95_ms'] is not None else '-':>8} {r['p99_ms'] or '-':>8} {r['slowest_ms'] or '-':>8}")
    for r in rows:
        if r["errors_by_kind"]:
            print(f"  errors at {r['requests_per_second_asked']} a second: {r['errors_by_kind']}")
    print(f"verdict against the limit ({limit_ms} ms at the 95th percentile): {result['verdict']}")
    print(f"written: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
