"""Load-test driver. Starts the real server as a subprocess, hammers it over real HTTP, reports.

    python -m loadtest.run scaling      # throughput/latency as concurrency grows
    python -m loadtest.run overload     # a burst far beyond capacity, with a health probe running
    python -m loadtest.run flaky        # a failing primary provider: breaker + fallback under load
    python -m loadtest.run deadline     # slow LLM: do requests stop at their time budget?
    python -m loadtest.run soak         # many requests: does memory or latency drift?
    python -m loadtest.run all
"""
import asyncio
import os
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import httpx

from loadtest.server import API_KEY

ROOT = Path(__file__).resolve().parent.parent
PORT = 8100
BASE = f"http://127.0.0.1:{PORT}"
HEADERS = {"X-API-Key": API_KEY}


def payload(i: int) -> dict:
    return {
        "contact": {"full_name": f"Load Tester{i}", "email": f"load{i}@example.com"},
        "profile": {
            "skills": ["SQL", "Tableau", "Python"],
            "experience": [{"job_title": "Data Analyst", "company": f"Company{i}", "start_date": "Mar 2021",
                            "description": f"Built weekly dashboards for client-{i}. Wrote SQL for ad-hoc analysis."}],
            "projects": [{"name": "Portfolio", "description": f"Dashboards hosted at https://example.com/u{i}."}],
        },
    }


@contextmanager
def server(**env):
    """Run the app in a separate process with the given LT_* settings."""
    full_env = {**os.environ, **{k: str(v) for k, v in env.items()}}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "loadtest.server:create", "--factory", "--port", str(PORT),
         "--log-level", "error"],
        cwd=ROOT, env=full_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            try:
                if httpx.get(f"{BASE}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.25)
        else:
            raise RuntimeError("server did not start")
        yield proc
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def rss_mb(pid: int) -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).decode().strip()
    return int(out) / 1024


def pct(values, p):
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


async def one(client, i, results, start_gate=None):
    if start_gate is not None:
        await start_gate.wait()
    t = time.perf_counter()
    try:
        r = await client.post(f"{BASE}/v1/resume/generate", json=payload(i), headers=HEADERS)
        results.append((r.status_code, time.perf_counter() - t, r.headers.get("Retry-After")))
    except httpx.HTTPError as exc:
        results.append((type(exc).__name__, time.perf_counter() - t, None))


async def probe_health(client, stop, latencies):
    """Poll /health every 100 ms and record how long each answer takes."""
    while not stop.is_set():
        t = time.perf_counter()
        try:
            r = await client.get(f"{BASE}/health", timeout=30)
            latencies.append((time.perf_counter() - t) if r.status_code == 200 else float("inf"))
        except httpx.HTTPError:
            latencies.append(float("inf"))
        await asyncio.sleep(0.1)


async def run_load(total: int, concurrency: int, with_health_probe=False, burst=False):
    results, health = [], []
    limits = httpx.Limits(max_connections=max(concurrency, total if burst else concurrency) + 10)
    async with httpx.AsyncClient(timeout=300, limits=limits) as client:
        stop = asyncio.Event()
        probe = asyncio.create_task(probe_health(client, stop, health)) if with_health_probe else None
        started = time.perf_counter()
        if burst:  # everything at once
            gate = asyncio.Event()
            tasks = [asyncio.create_task(one(client, i, results, gate)) for i in range(total)]
            await asyncio.sleep(0.2)
            gate.set()
            await asyncio.gather(*tasks)
        else:
            sem = asyncio.Semaphore(concurrency)

            async def guarded(i):
                async with sem:
                    await one(client, i, results)

            await asyncio.gather(*(guarded(i) for i in range(total)))
        elapsed = time.perf_counter() - started
        stop.set()
        if probe:
            await probe
    return results, health, elapsed


def summarize(label, results, elapsed, health=None):
    codes = Counter(code for code, _, _ in results)
    ok = [lat for code, lat, _ in results if code == 200]
    rejected = [lat for code, lat, _ in results if code in (429, 503)]
    line = (f"{label:<26} reqs={len(results):<4} ok={codes.get(200, 0):<4} "
            f"rps={codes.get(200, 0) / elapsed:5.1f}  ok-latency p50={pct(ok, 50):5.2f}s p95={pct(ok, 95):5.2f}s "
            f"p99={pct(ok, 99):5.2f}s")
    if rejected:
        line += f"  rejected-latency p95={pct(rejected, 95) * 1000:5.0f}ms"
    print(line)
    print(f"{'':<26} status codes: {dict(codes)}")
    if health is not None and health:
        bad = sum(1 for h in health if h == float("inf"))
        print(f"{'':<26} /health during load: n={len(health)} p50={pct(health, 50) * 1000:6.0f}ms "
              f"p95={pct(health, 95) * 1000:7.0f}ms max={max(health) * 1000:8.0f}ms failed={bad}")


# ---------------------------------------------------------------- scenarios
def scaling():
    print("\n=== SCALING: simulated LLM 250 ms/call (about 1 s per request), concurrency sweep ===")
    with server(LT_LATENCY_MS=250, LT_CAP=100):
        for c in (1, 2, 4, 8, 16, 32):
            results, _, elapsed = asyncio.run(run_load(total=max(12, 3 * c), concurrency=c))
            summarize(f"concurrency {c}", results, elapsed)


def overload():
    print("\n=== OVERLOAD: 80 simultaneous requests, LLM 1000 ms/call (about 4 s per request) ===")
    with server(LT_LATENCY_MS=1000) as proc:
        results, health, elapsed = asyncio.run(run_load(total=80, concurrency=80, with_health_probe=True, burst=True))
        summarize("burst of 80", results, elapsed, health)
        print(f"{'':<26} server RSS: {rss_mb(proc.pid):.0f} MB")


def flaky():
    print("\n=== FLAKY PRIMARY: 40% of 'flaky' provider calls fail; steady backup; 8 concurrent ===")
    with server(LT_LATENCY_MS=150, LT_FAIL_RATE=0.4, LT_CAP=100):
        results, _, elapsed = asyncio.run(run_load(total=60, concurrency=8))
        summarize("60 requests", results, elapsed)
        ready = httpx.get(f"{BASE}/ready").json()
        metrics = httpx.get(f"{BASE}/metrics", headers=HEADERS).text
        wanted = ("resume_llm_fallbacks_total", "resume_llm_circuit_skips_total", "resume_circuit_opened_total")
        print(f"{'':<26} /ready providers: {ready.get('providers')}")
        for line in metrics.splitlines():
            if line.startswith(wanted):
                print(f"{'':<26} {line}")


def deadline():
    print("\n=== DEADLINE: LLM 12 s/call, request budget 30 s, 6 concurrent (takes about 40 s) ===")
    with server(LT_LATENCY_MS=12000, LT_DEADLINE=30, LT_CAP=100):
        results, _, elapsed = asyncio.run(run_load(total=6, concurrency=6, burst=True))
        summarize("6 slow requests", results, elapsed)
        slowest = max(lat for _, lat, _ in results)
        print(f"{'':<26} slowest request: {slowest:.1f}s  (budget 30s + at most one in-flight call of 12s)")


def soak():
    print("\n=== SOAK: 600 requests, concurrency 6, LLM 20 ms/call ===")
    with server(LT_LATENCY_MS=20, LT_CAP=100) as proc:
        samples = []
        first = rss_mb(proc.pid)
        for _chunk in range(3):
            results, _, elapsed = asyncio.run(run_load(total=200, concurrency=6))
            samples.append((rss_mb(proc.pid), pct([lat for c, lat, _ in results if c == 200], 50), Counter(c for c, _, _ in results)))
        series = len([ln for ln in httpx.get(f"{BASE}/metrics", headers=HEADERS).text.splitlines() if ln.startswith("resume_")])
        print(f"{'':<26} RSS MB: start={first:.0f} " + " ".join(f"after-{(i + 1) * 200}={s[0]:.0f}" for i, s in enumerate(samples)))
        print(f"{'':<26} p50 latency per 200: " + " ".join(f"{s[1] * 1000:.0f}ms" for s in samples))
        print(f"{'':<26} status codes: {sum((s[2] for s in samples), Counter())}   metric series: {series}")


SCENARIOS = {"scaling": scaling, "overload": overload, "flaky": flaky, "deadline": deadline, "soak": soak}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (SCENARIOS if which == "all" else [which]):
        SCENARIOS[name]()
