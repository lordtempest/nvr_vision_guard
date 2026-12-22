import sys
import os
import argparse
import webbrowser
import threading
import time

def parse_args():
    parser = argparse.ArgumentParser(description="Smart Sentinel NVR/DVR Vision Guard Server")
    parser.add_argument("--host", type=str, default=None, help="Host address (default: 0.0.0.0 or from config)")
    parser.add_argument("--port", type=int, default=None, help="Port number (default: 8080 or from config)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open web browser")
    return parser.parse_args()

def open_browser(host, port):
    time.sleep(1.5)
    display_host = "localhost" if host in ["0.0.0.0", "127.0.0.1", ""] else host
    url = f"http://{display_host}:{port}"
    print(f"\n[Smart Sentinel] Launching dashboard at: {url}")
    try:
        webbrowser.open(url)
    except Exception as e:
        print(f"Could not launch browser automatically: {e}")

if __name__ == "__main__":
    args = parse_args()
    
    from config import HOST, PORT, DEBUG
    final_host = args.host if args.host is not None else HOST
    final_port = args.port if args.port is not None else PORT

    print("=========================================================")
    print(f"  SMART SENTINEL NVR/DVR VISION & TARGET ALERT SYSTEM    ")
    print(f"  Live Server running on: http://{final_host}:{final_port}     ")
    print(f"  Access locally via:     http://localhost:{final_port}         ")
    print("=========================================================")

    if not args.no_browser:
        threading.Thread(target=open_browser, args=(final_host, final_port), daemon=True).start()

    from app import app
    try:
        from waitress import serve
        print("[Smart Sentinel] Using Waitress WSGI server (16 threads — production quality).")
        serve(app, host=final_host, port=final_port, threads=16,
              channel_timeout=120, connection_limit=500, asyncore_use_poll=True)
    except ImportError:
        print("[Smart Sentinel] Waitress not found — falling back to Flask dev server.")
        app.run(host=final_host, port=final_port, debug=DEBUG, threaded=True, use_reloader=False)
