import os
import io
import time
import json
import queue
import cv2
from pathlib import Path
from flask import Flask, render_template, request, jsonify, Response, send_from_directory, redirect, url_for

from config import HOST, PORT, DEBUG, TARGETS_DIR, SNAPSHOTS_DIR
from database import init_db, get_db, get_setting, set_setting, get_all_settings
from core.dvr_presets import PRESETS, build_rtsp_url
from core.stream_manager import stream_manager
from core.vision_engine import vision_engine
from core.alert_manager import alert_manager
from core.nvr_scanner import scan_and_detect_nvr_channels, batch_import_nvr_cameras

app = Flask(__name__)
app.secret_key = "nvr-vision-guard-secret-key-2026"

# Ensure DB is initialized
init_db()

# Synchronize cameras & start AI engine
stream_manager.sync_cameras_from_db()
vision_engine.start()

# ----------------- PAGE ROUTES ----------------- #

@app.route("/")
def index():
    conn = get_db()
    cameras = conn.execute("SELECT * FROM cameras WHERE is_active = 1").fetchall()
    target_persons_count = conn.execute("SELECT COUNT(*) FROM target_persons WHERE is_active = 1").fetchone()[0]
    target_objects_count = conn.execute("SELECT COUNT(*) FROM target_objects WHERE is_active = 1").fetchone()[0]
    recent_incidents = conn.execute("SELECT * FROM incident_logs ORDER BY id DESC LIMIT 15").fetchall()
    conn.close()
    return render_template(
        "dashboard.html",
        cameras=cameras,
        target_persons_count=target_persons_count,
        target_objects_count=target_objects_count,
        recent_incidents=recent_incidents
    )

@app.route("/cameras")
def cameras_page():
    conn = get_db()
    cameras = conn.execute("SELECT * FROM cameras ORDER BY id DESC").fetchall()
    conn.close()
    return render_template("cameras.html", cameras=cameras, presets=PRESETS)

@app.route("/targets")
def targets_page():
    conn = get_db()
    persons = conn.execute("SELECT * FROM target_persons ORDER BY id DESC").fetchall()
    objects = conn.execute("SELECT * FROM target_objects ORDER BY object_class ASC").fetchall()
    conn.close()
    return render_template("targets.html", persons=persons, objects=objects)

@app.route("/incidents")
def incidents_page():
    conn = get_db()
    cameras = conn.execute("SELECT id, name FROM cameras").fetchall()
    incidents = conn.execute("SELECT * FROM incident_logs ORDER BY id DESC LIMIT 100").fetchall()
    conn.close()
    return render_template("incidents.html", incidents=incidents, cameras=cameras)

@app.route("/settings")
def settings_page():
    settings = get_all_settings()
    return render_template("settings.html", settings=settings)


# ----------------- VIDEO STREAMING ----------------- #

def generate_mjpeg_stream(camera_id):
    """Generator for live MJPEG video stream — serves pre-encoded JPEG bytes (zero re-encode overhead)."""
    worker = stream_manager.get_worker(int(camera_id))
    if worker is None:
        return
    _BOUNDARY = b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
    _END      = b'\r\n'
    while True:
        jpeg = worker.get_jpeg_bytes()
        if jpeg:
            yield _BOUNDARY + jpeg + _END
        time.sleep(0.033)   # ~30 fps ceiling

@app.route("/video_feed/<int:camera_id>")
def video_feed(camera_id):
    return Response(
        generate_mjpeg_stream(camera_id),
        mimetype='multipart/x-mixed-replace; boundary=frame',
        headers={
            'Cache-Control': 'no-cache, no-store, must-revalidate',
            'Pragma':        'no-cache',
            'X-Accel-Buffering': 'no',   # nginx: disable proxy buffering
        }
    )


# ----------------- STATIC STORAGE SERVERS ----------------- #

@app.route("/targets/<path:filename>")
def serve_target_photo(filename):
    return send_from_directory(TARGETS_DIR, filename)

@app.route("/snapshots/<path:filename>")
def serve_snapshot(filename):
    return send_from_directory(SNAPSHOTS_DIR, filename)


# ----------------- API ENDPOINTS ----------------- #

# --- Live Server-Sent Events (SSE) Alerts Stream --- #
@app.route("/api/alerts/stream")
def alert_stream():
    def event_stream():
        q = queue.Queue(maxsize=20)
        with alert_manager.lock:
            alert_manager.subscribers.append(q)
        try:
            while True:
                msg = q.get()
                yield msg
        except GeneratorExit:
            with alert_manager.lock:
                if q in alert_manager.subscribers:
                    alert_manager.subscribers.remove(q)

    return Response(event_stream(), mimetype="text/event-stream")

@app.route("/api/alerts/recent")
def get_recent_alerts():
    return jsonify({"alerts": alert_manager.recent_alerts})

@app.route("/api/alerts/test", methods=["POST"])
def trigger_test_alert():
    workers = stream_manager.get_all_workers()
    cam_id = workers[0].camera_id if workers else 1
    cam_name = workers[0].name if workers else "Surveillance Cam 1"
    
    frame = workers[0].get_display_frame() if workers else None
    
    alert = alert_manager.trigger_alert(
        camera_id=cam_id,
        camera_name=cam_name,
        alert_type="person",
        target_name="Test VIP Person",
        confidence=0.96,
        frame=frame,
        tag="VIP"
    )
    return jsonify({"success": True, "alert": alert})

# --- Cameras API --- #
@app.route("/api/cameras", methods=["POST"])
def add_camera():
    data = request.form
    name = data.get("name", "Camera").strip()
    preset = data.get("preset", "generic_rtsp")
    ip = data.get("ip", "").strip()
    username = data.get("username", "admin").strip()
    password = data.get("password", "").strip()
    port = data.get("port", "554").strip()
    channel = data.get("channel", "1").strip()
    stream_type = data.get("stream_type", "main")
    custom_url = data.get("custom_url", "").strip()

    if preset == "webcam":
        final_url = data.get("webcam_index", "0").strip()
        cam_type = "webcam"
    elif preset == "demo":
        final_url = "demo"
        cam_type = "demo"
    elif custom_url:
        final_url = custom_url
        cam_type = "rtsp"
    else:
        final_url = build_rtsp_url(preset, ip, username, password, port, channel, stream_type)
        cam_type = "rtsp"

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO cameras (name, url, cam_type, is_active)
        VALUES (?, ?, ?, 1)
    ''', (name, final_url, cam_type))
    conn.commit()
    conn.close()

    stream_manager.sync_cameras_from_db()
    return redirect(url_for("cameras_page"))

@app.route("/api/cameras/<int:cam_id>/toggle", methods=["POST"])
def toggle_camera(cam_id):
    conn = get_db()
    row = conn.execute("SELECT is_active FROM cameras WHERE id = ?", (cam_id,)).fetchone()
    if row:
        new_state = 0 if row["is_active"] == 1 else 1
        conn.execute("UPDATE cameras SET is_active = ? WHERE id = ?", (new_state, cam_id))
        conn.commit()
    conn.close()
    stream_manager.sync_cameras_from_db()
    return jsonify({"success": True, "new_state": new_state})

@app.route("/api/cameras/<int:cam_id>/delete", methods=["POST"])
def delete_camera(cam_id):
    conn = get_db()
    conn.execute("DELETE FROM cameras WHERE id = ?", (cam_id,))
    conn.commit()
    conn.close()
    stream_manager.sync_cameras_from_db()
    return redirect(url_for("cameras_page"))

# --- Full NVR / DVR Auto-Scan & Batch Connect APIs --- #
@app.route("/api/nvr/scan", methods=["POST"])
def api_scan_nvr():
    data = request.get_json(silent=True) or request.form
    brand = data.get("brand", "hikvision")
    ip = data.get("ip", "").strip()
    username = data.get("username", "admin").strip()
    password = data.get("password", "").strip()
    port = int(data.get("port", 554) or 554)
    max_channels = int(data.get("max_channels", 16) or 16)
    stream_type = data.get("stream_type", "main")
    prefix = data.get("prefix", "Camera").strip() or "Camera"

    if not ip:
        return jsonify({"success": False, "error": "NVR/DVR IP address is required."}), 400

    scan_result = scan_and_detect_nvr_channels(
        brand=brand,
        ip=ip,
        username=username,
        password=password,
        port=port,
        max_channels=max_channels,
        stream_type=stream_type,
        prefix=prefix
    )
    return jsonify({"success": True, **scan_result})

@app.route("/api/nvr/import_all", methods=["POST"])
def api_import_all_nvr():
    data = request.get_json(silent=True) or {}
    cameras_to_import = data.get("cameras", [])
    replace_existing = bool(data.get("replace_existing", False))

    if not cameras_to_import:
        return jsonify({"success": False, "error": "No cameras provided to import."}), 400

    imported_ids = batch_import_nvr_cameras(cameras_to_import, replace_existing=replace_existing)
    return jsonify({"success": True, "imported_count": len(imported_ids), "imported_ids": imported_ids})

# --- Target Persons Enrollment API --- #
@app.route("/api/targets/person", methods=["POST"])
def enroll_person():
    name = request.form.get("name", "").strip()
    tag = request.form.get("tag", "Watchlist").strip()
    notes = request.form.get("notes", "").strip()
    photo = request.files.get("photo")

    if not name or not photo:
        return jsonify({"success": False, "error": "Name and photo are required."}), 400

    photo_bytes = photo.read()
    success, msg, target_id = vision_engine.face_recognizer.enroll_target_image(
        photo_bytes, name, tag, notes
    )
    if success:
        vision_engine.reload_rules_and_targets()
        return redirect(url_for("targets_page"))
    return jsonify({"success": False, "error": msg}), 400

@app.route("/api/targets/person/<int:target_id>/delete", methods=["POST"])
def delete_person(target_id):
    conn = get_db()
    row = conn.execute("SELECT photo_path FROM target_persons WHERE id = ?", (target_id,)).fetchone()
    if row and row["photo_path"]:
        p = TARGETS_DIR / row["photo_path"]
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass
    conn.execute("DELETE FROM target_persons WHERE id = ?", (target_id,))
    conn.commit()
    conn.close()
    vision_engine.reload_rules_and_targets()
    return redirect(url_for("targets_page"))

# --- Target Objects API --- #
@app.route("/api/targets/object/<int:obj_id>/toggle", methods=["POST"])
def toggle_target_object(obj_id):
    conn = get_db()
    row = conn.execute("SELECT is_active FROM target_objects WHERE id = ?", (obj_id,)).fetchone()
    if row:
        new_state = 0 if row["is_active"] == 1 else 1
        conn.execute("UPDATE target_objects SET is_active = ? WHERE id = ?", (new_state, obj_id))
        conn.commit()
    conn.close()
    vision_engine.reload_rules_and_targets()
    return jsonify({"success": True, "new_state": new_state})

# --- Incidents API --- #
@app.route("/api/incidents/<int:incident_id>/delete", methods=["POST"])
def delete_incident(incident_id):
    conn = get_db()
    row = conn.execute("SELECT snapshot_path FROM incident_logs WHERE id = ?", (incident_id,)).fetchone()
    if row and row["snapshot_path"]:
        p = SNAPSHOTS_DIR / row["snapshot_path"]
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass
    conn.execute("DELETE FROM incident_logs WHERE id = ?", (incident_id,))
    conn.commit()
    conn.close()
    return redirect(url_for("incidents_page"))

@app.route("/api/incidents/clear_all", methods=["POST"])
def clear_all_incidents():
    conn = get_db()
    rows = conn.execute("SELECT snapshot_path FROM incident_logs").fetchall()
    for r in rows:
        if r["snapshot_path"]:
            p = SNAPSHOTS_DIR / r["snapshot_path"]
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass
    conn.execute("DELETE FROM incident_logs")
    conn.commit()
    conn.close()
    return redirect(url_for("incidents_page"))

# --- Settings API --- #
@app.route("/api/settings", methods=["POST"])
def update_settings():
    for key, val in request.form.items():
        set_setting(key, val)
    vision_engine.reload_rules_and_targets()
    return redirect(url_for("settings_page"))

if __name__ == "__main__":
    print(f"==================================================")
    print(f"  SMART SENTINEL NVR/DVR VISION GUARD STARTED     ")
    print(f"  Web Dashboard: http://localhost:{PORT}          ")
    print(f"==================================================")
    app.run(host=HOST, port=PORT, debug=DEBUG, threaded=True)
