import cv2
import time
import threading
import numpy as np
from datetime import datetime
from database import get_db

# ─────────────────────────────────────────────
# PERFORMANCE CONSTANTS
# ─────────────────────────────────────────────
CAPTURE_FPS_CAP   = 30    # max native grab rate
STREAM_SLEEP      = 0.025 # ~40 fps loop
DEMO_SLEEP        = 0.033 # ~30 fps demo


class CameraWorker:
    def __init__(self, camera_id, name, url, cam_type="rtsp"):
        self.camera_id = camera_id
        self.name      = name
        self.url       = url
        self.cam_type  = cam_type

        self.cap       = None
        self.is_running = False
        self.thread    = None
        self.lock      = threading.Lock()

        # ─── pre-encoded JPEG bytes for instant MJPEG serving ───
        self.latest_raw_frame       = None
        self.latest_annotated_frame = None
        self.latest_jpeg_bytes      = None   # fast MJPEG: ready-encoded bytes

        self.last_frame_time = 0
        self.fps             = 0.0
        self.frame_count     = 0
        self.status          = "INITIALIZING"
        self.error_message   = ""
        self.demo_step       = 0

    # ────────────────────────────────────────────
    def start(self):
        if not self.is_running:
            self.is_running = True
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()

    def stop(self):
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)
        if self.cap:
            try: self.cap.release()
            except Exception: pass
            self.cap = None
        self.status = "STOPPED"

    # ────────────────────────────────────────────
    def _open_capture(self):
        if self.url == "demo" or self.cam_type == "demo":
            self.status = "ONLINE"
            return True

        source = self.url
        if str(source).isdigit():
            source = int(source)
            self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            # Use TCP for RTSP reliability; set buffer=1 to always get the
            # FRESHEST frame (avoids multi-second latency buildup).
            os_env = (
                "rtsp_transport;tcp"
                "|fflags;nobuffer"
                "|flags;low_delay"
                "|max_delay;0"
                "|stimeout;3000000"
            )
            try:
                import os
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = os_env
            except Exception:
                pass
            self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            if self.cap:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.cap.set(cv2.CAP_PROP_FPS, CAPTURE_FPS_CAP)

        if self.cap and self.cap.isOpened():
            self.status = "ONLINE"
            self.error_message = ""
            return True
        self.status = "OFFLINE"
        self.error_message = "Failed to open stream"
        return False

    # ────────────────────────────────────────────
    def _capture_loop(self):
        retry_delay   = 2.0
        fps_timer     = time.time()
        frames_in_sec = 0

        while self.is_running:
            # ── DEMO ──────────────────────────────
            if self.url == "demo" or self.cam_type == "demo":
                frame = self._generate_demo_frame()
                with self.lock:
                    self.latest_raw_frame = frame
                self.status = "ONLINE"
                time.sleep(DEMO_SLEEP)
                continue

            # ── RECONNECT if needed ────────────────
            if self.cap is None or not self.cap.isOpened():
                self.status = "RECONNECTING"
                if not self._open_capture():
                    time.sleep(retry_delay)
                    continue

            # ── GRAB: discard queued frames, keep only the newest ──
            # grab() is non-blocking; retrieve() decodes only when needed.
            grabbed = self.cap.grab()
            if not grabbed:
                self.status = "OFFLINE"
                self.error_message = "Stream interrupted"
                self.cap.release(); self.cap = None
                time.sleep(retry_delay)
                continue

            # Decode the grabbed frame
            ret, frame = self.cap.retrieve()
            if not ret or frame is None:
                continue

            now = time.time()
            frames_in_sec += 1
            if now - fps_timer >= 1.0:
                self.fps = round(frames_in_sec / (now - fps_timer), 1)
                frames_in_sec = 0
                fps_timer = now

            with self.lock:
                self.latest_raw_frame = frame
                self.last_frame_time  = now
                self.status           = "ONLINE"

            time.sleep(STREAM_SLEEP)

        if self.cap:
            self.cap.release(); self.cap = None

    # ────────────────────────────────────────────
    def _generate_demo_frame(self):
        """Lightweight animated security-camera simulation."""
        self.demo_step += 1
        t = self.demo_step * 0.035
        h, w = 360, 640   # reduced resolution for speed

        # Background — cheaper than per-pixel gradient
        frame = np.full((h, w, 3), (28, 32, 38), dtype=np.uint8)
        cv2.line(frame, (0, 220), (w, 220), (55, 65, 75), 2)

        # Moving person
        px = int(280 + 140 * np.sin(t))
        py = 180
        cv2.circle(frame, (px, py - 30), 12, (175, 185, 205), -1)   # head
        cv2.rectangle(frame, (px - 14, py - 18), (px + 14, py + 38), (120, 75, 55), -1)  # body
        cv2.line(frame, (px - 8, py + 38), (px - 11, py + 75), (55, 55, 75), 5)  # legs
        cv2.line(frame, (px + 8, py + 38), (px + 11, py + 75), (55, 55, 75), 5)

        # Moving vehicle (simpler)
        vx = int((self.demo_step * 4) % (w + 200) - 100)
        if -120 < vx < w + 20:
            cv2.rectangle(frame, (vx - 55, 238), (vx + 55, 270), (60, 60, 150), -1)
            cv2.rectangle(frame, (vx - 38, 220), (vx + 38, 238), (80, 80, 170), -1)
            cv2.circle(frame, (vx - 32, 270), 9, (18, 18, 18), -1)
            cv2.circle(frame, (vx + 32, 270), 9, (18, 18, 18), -1)

        # OSD
        ts = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, f"{self.name}  LIVE", (12, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 80), 1, cv2.LINE_AA)
        cv2.putText(frame, ts, (w - 72, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        return frame

    # ────────────────────────────────────────────
    def get_raw_frame(self):
        with self.lock:
            return self.latest_raw_frame.copy() if self.latest_raw_frame is not None else None

    def set_annotated_frame(self, frame):
        """Store annotated frame AND pre-encode to JPEG bytes for instant streaming."""
        ret, buf = cv2.imencode(
            '.jpg', frame,
            [cv2.IMWRITE_JPEG_QUALITY, 70,      # 70 = excellent speed/quality balance
             cv2.IMWRITE_JPEG_OPTIMIZE, 1]
        )
        with self.lock:
            self.latest_annotated_frame = frame
            if ret:
                self.latest_jpeg_bytes = bytes(buf)

    def get_jpeg_bytes(self):
        """Return pre-encoded JPEG bytes for zero-copy MJPEG streaming."""
        with self.lock:
            if self.latest_jpeg_bytes:
                return self.latest_jpeg_bytes
            # Fallback: encode raw frame on the fly
            if self.latest_raw_frame is not None:
                ret, buf = cv2.imencode('.jpg', self.latest_raw_frame,
                                        [cv2.IMWRITE_JPEG_QUALITY, 65])
                if ret:
                    return bytes(buf)
        # No frame yet — return placeholder
        return self._placeholder_jpeg()

    def _placeholder_jpeg(self):
        ph = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(ph, f"[{self.status}] {self.name}", (60, 175),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 150, 255), 2, cv2.LINE_AA)
        if self.error_message:
            cv2.putText(ph, self.error_message, (60, 210),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
        _, buf = cv2.imencode('.jpg', ph, [cv2.IMWRITE_JPEG_QUALITY, 60])
        return bytes(buf)


# ─────────────────────────────────────────────
class StreamManager:
    def __init__(self):
        self.workers = {}
        self.lock    = threading.Lock()

    def sync_cameras_from_db(self):
        conn = get_db()
        rows = conn.execute('SELECT id, name, url, cam_type, is_active FROM cameras').fetchall()
        conn.close()

        db_cam_ids = set()
        for r in rows:
            cam_id    = r['id']
            is_active = bool(r['is_active'])
            db_cam_ids.add(cam_id)

            with self.lock:
                if cam_id in self.workers:
                    w = self.workers[cam_id]
                    if w.url != r['url'] or w.name != r['name'] or not is_active:
                        w.stop()
                        del self.workers[cam_id]
                        if is_active:
                            nw = CameraWorker(cam_id, r['name'], r['url'], r['cam_type'])
                            nw.start()
                            self.workers[cam_id] = nw
                elif is_active:
                    nw = CameraWorker(cam_id, r['name'], r['url'], r['cam_type'])
                    nw.start()
                    self.workers[cam_id] = nw

        with self.lock:
            for cid in [c for c in self.workers if c not in db_cam_ids]:
                self.workers[cid].stop()
                del self.workers[cid]

    def get_worker(self, camera_id):
        with self.lock:
            return self.workers.get(camera_id)

    def get_all_workers(self):
        with self.lock:
            return list(self.workers.values())

    def stop_all(self):
        with self.lock:
            for w in self.workers.values():
                w.stop()
            self.workers.clear()


stream_manager = StreamManager()
