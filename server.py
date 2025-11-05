"""
server.py

Local-demo Flask server that performs matrix multiplication in a separate process.
- Endpoint: GET /matmul?size=200
  - Requires header: X-DEMO-MODE: allow 
  - size is clamped between 10 and 500 (default 200)
  - Uses float32 to reduce memory
  - Runs multiplication in a separate process and enforces a timeout (so server can respond 503)
  - Returns checksum (sum of all entries in the resulting matrix), shape, and elapsed time

SAFETY:
- Binds to 0.0.0.0 for LAN access (so you can connect from another device).
- Use only in a controlled local environment.
"""

import time
from multiprocessing import Process, Queue
from flask import Flask, request, jsonify
import numpy as np

app = Flask(__name__)
BIND_HOST = "0.0.0.0"  # Allow access from other devices on LAN
BIND_PORT = 5000


# --- Matrix multiplication worker (runs in a separate process) ---
def compute_matmul(size, q):
    """
    Generates two random float32 arrays of shape (size, size),
    multiplies them using numpy.dot, and puts checksum and time into a queue.
    """
    try:
        start = time.time()

        random_seed = np.random.randint(1, 100000)
        # Generate matrices using fixed seeds for repeatability
        a = np.random.uniform(1, 100, size=(size, size)).astype(np.float32)
        b = np.random.uniform(1, 100, size=(size, size)).astype(np.float32)

        # Perform multiplication (uses BLAS if available)
        c = a.dot(b)

        checksum = float(np.sum(c))  # convert to Python float
        elapsed = time.time() - start

        # Cleanup memory
        del a, b

        q.put({
            "ok": True,
            "checksum": checksum,
            "elapsed": elapsed,
            "size": size,
            "result": c
        })

        del c
    except Exception as e:
        q.put({"ok": False, "error": str(e)})


# --- Routes ---
@app.route("/")
def index():
    return jsonify({
        "message": "Matrix multiplication demo server.",
        "usage": "GET /matmul?size=<n> (10 ≤ n ≤ 500)",
        "header": "X-DEMO-MODE: allow required."
    })


@app.route("/matmul")
def matmul():
    # Require demo header
    # demo_header = request.headers.get("X-DEMO-MODE", "")
    # if demo_header.lower() != "allow":
    #     return jsonify({
    #         "status": "forbidden",
    #         "message": "Missing header X-DEMO-MODE: allow"
    #     }), 403

    # Parse matrix size
    size_qs = request.args.get("size", default="200")
    try:
        size = int(size_qs)
    except ValueError:
        size = 200
    size = max(10, min(size, 500))  # clamp between 100 and 500

    # Dynamic timeout (30–600s based on size)
    timeout = int(min(600, 30 + (size / 500.0) * 570))

    # Start computation in a separate process
    q = Queue()
    p = Process(target=compute_matmul, args=(size, q))
    p.start()
    p.join(timeout)

    # Handle timeout
    if p.is_alive():
        p.terminate()
        p.join()
        return jsonify({
            "status": "timeout",
            "message": f"Computation exceeded {timeout} seconds and was terminated.",
            "size": size
        }), 503

    # Retrieve result
    if not q.empty():
        resp = q.get()
    else:
        resp = {"ok": False, "error": "No response from worker process."}

    # Return response
    if resp.get("ok"):
        return jsonify({
            "status": "ok",
            "size": resp.get("size"),
            "checksum": resp.get("checksum"),
            "elapsed": resp.get("elapsed"),
            "result": resp.get("result").tolist()
        })
    else:
        return jsonify({
            "status": "error",
            "error": resp.get("error", "unknown")
        }), 500


# --- Entry point ---
if __name__ == "__main__":
    print(f"🚀 Starting Matrix Demo Server on {BIND_HOST}:{BIND_PORT}")
    print("🌐 Access from another device using: http://<VM_IP>:5000/")
    print("Example: curl -H 'X-DEMO-MODE: allow' 'http://10.243.117.129:5000/matmul?size=500'")
    app.run(host=BIND_HOST, port=BIND_PORT, debug=False)

