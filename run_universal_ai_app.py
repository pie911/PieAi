import os
import threading
import time
import webbrowser
import uvicorn

# --- Start FastAPI app in a thread ---
def run_backend():
    os.system("uvicorn universal_ai_backend:app --host 127.0.0.1 --port 8000")

def open_frontend():
    # Wait for backend to start
    time.sleep(2)
    webbrowser.open("http://127.0.0.1:8000/static/index.html")

if __name__ == "__main__":
    # Start backend in a separate thread
    t = threading.Thread(target=run_backend)
    t.daemon = True
    t.start()
    open_frontend()
    # Keep main thread alive while backend runs
    try:
        while t.is_alive():
            time.sleep(1)
    except KeyboardInterrupt:
        print("Shutting down.")