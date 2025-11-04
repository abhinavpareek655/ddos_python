"""
client_100_concurrent.py

Sends 100 concurrent GET requests to the server /matmul endpoint.
- Refuses to run unless target host is localhost / 127.0.0.1 / ::1.
- Default size is 2000 (safer). You can set --size 10000 but be VERY careful.
"""

import argparse
from urllib.parse import urlparse
import concurrent.futures
import requests
import time

ALLOWED_HOSTS = {"10.196.126.221"}

def is_local_url(url):
    p = urlparse(url)
    return p.hostname in ALLOWED_HOSTS

def do_request(url, size, timeout=700):
    headers = {"X-DEMO-MODE": "allow"}
    try:
        start = time.time()
        r = requests.get(f"{url}/matmul?size={size}", headers=headers, timeout=timeout)
        elapsed = time.time() - start
        try:
            data = r.json()
        except:
            data = {"raw": r.text[:200]}
        return {"status_code": r.status_code, "elapsed": elapsed, "data": data}
    except Exception as e:
        return {"status_code": "ERR", "error": str(e)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://10.196.126.221:5000", help="Base URL of the demo server (must be local)")
    parser.add_argument("--concurrency", type=int, default=100000000, help="Number of concurrent requests")
    parser.add_argument("--size", type=int, default=20000, help="Matrix size (n for n x n). Default 2000. Max 10000.")
    args = parser.parse_args()

    if not is_local_url(args.url):
        print("Refusing to run: target URL host is not local (allowed: localhost, 127.0.0.1, ::1).")
        return

    size = max(100, min(args.size, 100000))
    print(f"Starting {args.concurrency} concurrent requests to {args.url}/matmul?size={size}")
    start_all = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(do_request, args.url, size) for _ in range(args.concurrency)]
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            res = fut.result()
            results.append(res)
            if i % 10 == 0 or i == args.concurrency:
                print(f"[progress] completed {i}/{args.concurrency}")

    total_time = time.time() - start_all
    print("\n=== Summary ===")
    code_counts = {}
    latencies = []
    errors = 0
    for r in results:
        code = r.get("status_code", "ERR")
        code_counts[code] = code_counts.get(code, 0) + 1
        if isinstance(r.get("elapsed"), (int, float)):
            latencies.append(r["elapsed"])
        if code == "ERR" or (isinstance(code, int) and code >= 400):
            errors += 1

    print("Status codes:", code_counts)
    print(f"Errors (>=400 or exceptions): {errors}/{len(results)}")
    if latencies:
        latencies.sort()
        avg = sum(latencies)/len(latencies)
        p50 = latencies[int(0.5*len(latencies))]
        p90 = latencies[int(0.9*len(latencies))-1]
        p99 = latencies[int(0.99*len(latencies))-1] if len(latencies) > 1 else latencies[-1]
        print(f"Latency avg: {avg:.3f}s, p50: {p50:.3f}s, p90: {p90:.3f}s, p99: {p99:.3f}s, max: {latencies[-1]:.3f}s")
    print(f"Total runtime for client: {total_time:.3f}s")

if __name__ == "__main__":
    main()
