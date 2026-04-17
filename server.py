from flask import Flask, jsonify, render_template
from flask_cors import CORS
import threading
import subprocess
import sys
import os
import signal

app = Flask(__name__)
CORS(app)

gesture_process = None
process_lock = threading.Lock()
current_status = {
    "running": False,
    "gesture": "—",
    "message": "Stopped"
}


def run_gesture_engine():
    global gesture_process, current_status
    script_dir = os.path.dirname(os.path.abspath(__file__))
    main_path = os.path.join(script_dir, "main.py")

    gesture_process = subprocess.Popen(
        [sys.executable, main_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=script_dir
    )
    current_status["running"] = True
    current_status["message"] = "Running"
    gesture_process.wait()
    current_status["running"] = False
    current_status["message"] = "Stopped"
    current_status["gesture"] = "—"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/start", methods=["POST"])
def start():
    global gesture_process
    with process_lock:
        if current_status["running"]:
            return jsonify({"success": False, "message": "Already running"})
        t = threading.Thread(target=run_gesture_engine, daemon=True)
        t.start()
    return jsonify({"success": True, "message": "Started"})


@app.route("/api/stop", methods=["POST"])
def stop():
    global gesture_process
    with process_lock:
        if gesture_process and gesture_process.poll() is None:
            if sys.platform == "win32":
                gesture_process.terminate()
            else:
                os.kill(gesture_process.pid, signal.SIGTERM)
            gesture_process = None
            current_status["running"] = False
            current_status["message"] = "Stopped"
            current_status["gesture"] = "—"
            return jsonify({"success": True, "message": "Stopped"})
    return jsonify({"success": False, "message": "Not running"})


@app.route("/api/status")
def status():
    return jsonify(current_status)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
