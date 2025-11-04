import time
from multiprocessing import Process, Queue
from flask import Flask, request, jsonify
import numpy as np
import random # Used for the hash-like random value, mirroring the PHP code

app = Flask(__name__)
BIND_HOST = "0.0.0.0" # Allow access from other devices on LAN
BIND_PORT = 5000

# --- Matrix multiplication worker (runs in a separate process) ---
def compute_matmul(size, q):
    """
    Performs matrix multiplication for two random square matrices of 'size'
    and puts the result into the Queue 'q'.
    """
    try:
        # 1. Setup/Random value generation (Mirroring PHP's rand/hash setup)
        # Note: True hashing is omitted as it's not part of the core matmul logic.
        # We'll just generate a random seed-like value.
        random_seed = random.randint(1, 100000)

        # 2. Generate two random matrices (A and B)
        # PHP rand(500, 1000) -> NumPy generates integers in [500, 1000]
        matrix_a = np.random.randint(500, 1001, size=(size, size))
        matrix_b = np.random.randint(500, 1001, size=(size, size))

        # 3. Perform matrix multiplication
        start_time = time.time()
        result_matrix = np.matmul(matrix_a, matrix_b) # Efficient matrix multiplication
        end_time = time.time()
        
        # 4. Package result
        result = {
            "size": size,
            "random_seed": random_seed,
            "status": "success",
            "time_s": f"{end_time - start_time:.6f}",
            "result_matrix_top_left": result_matrix[0:2, 0:2].tolist(), # Return small snippet for brevity
            "message": "Matrix multiplication completed.",
        }
        q.put(result)
        
    except Exception as e:
        q.put({"status": "error", "message": str(e)})

# --- Routes ---

@app.route("/")
def index():
    """Default route to show usage instructions."""
    return jsonify({
        "message": "Matrix multiplication demo server.",
        "usage": "GET /matmul?size=<n> (100 <= n <= 1000, default 500)",
        "header": "X-DEMO-MODE: allow required.",
    })

@app.route("/matmul", methods=["GET"])
def matmul():
    """Endpoint to trigger the matrix multiplication."""
    
    # Check for required custom header
    if request.headers.get("X-DEMO-MODE") != "allow":
        return jsonify({"status": "error", "message": "Missing or incorrect X-DEMO-MODE header."}), 403

    # Get matrix size from query parameters
    try:
        size_str = request.args.get("size", "500")
        size = int(size_str)
    except ValueError:
        return jsonify({"status": "error", "message": "Invalid 'size' parameter. Must be an integer."}), 400

    # Enforce size limits
    if not 100 <= size <= 1000:
        return jsonify({"status": "error", "message": "Matrix 'size' must be between 100 and 1000."}), 400
    
    # Use a Queue to get the result from the worker process
    result_queue = Queue()
    
    # Start the multiplication worker process
    p = Process(target=compute_matmul, args=(size, result_queue))
    p.start()
    
    # Wait for the result (or implement a timeout for production)
    p.join() 
    
    # Get the result from the queue
    result = result_queue.get()

    if result.get("status") == "error":
        return jsonify(result), 500

    return jsonify(result)

# --- Entry point ---
if __name__ == "__main__":
    print(f"\n--- Starting Matrix Demo Server on {BIND_HOST}:{BIND_PORT} ---")
    print("Access from another device using: http://<VM_IP>:{BIND_PORT}/")
    print("Example: curl -H 'X-DEMO-MODE: allow' http://127.0.0.1:{BIND_PORT}/matmul?size=500\n")
    app.run(host=BIND_HOST, port=BIND_PORT, debug=False)
