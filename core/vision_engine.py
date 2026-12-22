import time
import cv2
import threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO
from config import DEFAULT_YOLO_MODEL, DEFAULT_CONFIDENCE_THRESHOLD
from database import get_db, get_setting
from core.face_recognizer import FaceRecognizer
from core.alert_manager import alert_manager
from core.stream_manager import stream_manager

# ─────────────────────────────────────────────
# PERFORMANCE TUNING
# ─────────────────────────────────────────────
INFER_FPS          = 10      # AI runs up to 10 fps per camera
INFER_W            = 320     # run YOLO on 320-wide frame (much faster), scale boxes back
FACE_EVERY_N       = 5       # run face recognition once every N person detections
MOTION_THRESHOLD   = 800     # skip AI if no motion (pixel diff sum)
BOX_THICKNESS      = 2
LABEL_FONT         = cv2.FONT_HERSHEY_SIMPLEX
LABEL_SCALE        = 0.45
# ─────────────────────────────────────────────


class VisionEngine:
    def __init__(self):
        self.model            = None
        self.face_recognizer  = FaceRecognizer()
        self.is_running       = False
        self.thread           = None
        self.target_objects   = {}   # class -> {label, min_conf}
        self.alert_rules      = []
        self._load_model()
        self.reload_rules_and_targets()

        # Per-camera state for frame-skipping & face-call throttle
        self._prev_gray    = {}   # camera_id -> prev gray frame (for motion)
        self._face_counter = {}   # camera_id -> int (cycles through FACE_EVERY_N)

        # Thread pool: one worker per camera for parallel AI inference
        self._executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="vision")

    # ── Model Loading ───────────────────────────
    def _load_model(self):
        try:
            model_name = get_setting('yolo_model', DEFAULT_YOLO_MODEL)
            print(f"[VisionEngine] Loading YOLO model: {model_name} ...")
            self.model = YOLO(model_name)
            # Warm-up pass so the first real frame is instant
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            self.model(dummy, verbose=False)
            print(f"[VisionEngine] Model {model_name} ready (warm-up done).")
        except Exception as e:
            print(f"[VisionEngine] Model load error: {e}. Fallback yolov8n.pt")
            self.model = YOLO("yolov8n.pt")

    # ── Rules & Targets Cache ───────────────────
    def reload_rules_and_targets(self):
        self.face_recognizer.reload_targets()
        conn = get_db()
        rows = conn.execute(
            'SELECT object_class, label_alias, min_confidence FROM target_objects WHERE is_active = 1'
        ).fetchall()
        self.target_objects = {
            r['object_class']: {'label': r['label_alias'], 'min_conf': float(r['min_confidence'])}
            for r in rows
        }
        rule_rows = conn.execute('SELECT * FROM alert_rules WHERE is_active = 1').fetchall()
        self.alert_rules = [dict(r) for r in rule_rows]
        conn.close()
        print(f"[VisionEngine] {len(self.target_objects)} watch-objects | {len(self.alert_rules)} rules loaded.")

    # ── Start / Stop ────────────────────────────
    def start(self):
        if not self.is_running:
            self.is_running = True
            self.thread = threading.Thread(target=self._loop, daemon=True, name="VisionLoop")
            self.thread.start()
            print("[VisionEngine] Pipeline started.")

    def stop(self):
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)
        self._executor.shutdown(wait=False)

    # ── Main Loop ───────────────────────────────
    def _loop(self):
        frame_interval = 1.0 / INFER_FPS
        futures        = {}

        while self.is_running:
            t0 = time.monotonic()

            for worker in stream_manager.get_all_workers():
                if worker.status != "ONLINE":
                    continue
                cid = worker.camera_id
                # Don't pile up work for a slow camera
                if cid in futures and not futures[cid].done():
                    continue
                raw = worker.get_raw_frame()
                if raw is None:
                    continue
                futures[cid] = self._executor.submit(
                    self._infer_and_annotate, worker, raw
                )

            elapsed   = time.monotonic() - t0
            sleep_for = max(0.005, frame_interval - elapsed)
            time.sleep(sleep_for)

    # ── Per-camera Inference (runs in thread pool) ──
    def _infer_and_annotate(self, worker, frame):
        try:
            cid = worker.camera_id
            h, w = frame.shape[:2]

            # ── 1. Motion Guard ───────────────────
            gray = cv2.cvtColor(
                cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY
            )
            prev = self._prev_gray.get(cid)
            self._prev_gray[cid] = gray
            if prev is not None:
                diff = cv2.absdiff(gray, prev)
                if diff.sum() < MOTION_THRESHOLD:
                    # No motion: re-use the last annotated frame unchanged
                    return

            # ── 2. Downscale for YOLO ─────────────
            scale = INFER_W / w
            infer_h = int(h * scale)
            small = cv2.resize(frame, (INFER_W, infer_h))

            results = self.model(
                small, verbose=False,
                conf=DEFAULT_CONFIDENCE_THRESHOLD,
                imgsz=INFER_W
            )

            annotated = frame.copy()
            face_cnt  = self._face_counter.get(cid, 0)

            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                # ── batch-extract numpy arrays once ──
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                confs   = boxes.conf.cpu().numpy()
                xyxys   = (boxes.xyxy.cpu().numpy() / scale).astype(int)  # scale back

                for i, cls_id in enumerate(cls_ids):
                    cls_name = self.model.names[cls_id]
                    conf     = float(confs[i])
                    x1, y1, x2, y2 = xyxys[i]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)

                    box_color   = (0, 230, 80)
                    label_text  = f"{cls_name} {int(conf*100)}%"
                    is_alert    = False
                    alert_name  = cls_name
                    alert_tag   = "Object"
                    alert_type  = "object"
                    p_score     = conf

                    # ── Person + face recognition ──
                    if cls_name == "person":
                        # throttle face calls to every FACE_EVERY_N person boxes
                        face_cnt = (face_cnt + 1) % FACE_EVERY_N
                        if face_cnt == 0 and self.face_recognizer.target_cache:
                            crop = frame[y1:y2, x1:x2]
                            if crop.size > 0:
                                is_t, p_name, p_tag, p_score, _ = \
                                    self.face_recognizer.match_face(crop)
                                if is_t:
                                    label_text = f"[{p_tag.upper()}] {p_name} {int(p_score*100)}%"
                                    box_color  = (0, 0, 230) if p_tag in \
                                        ("Blacklist", "Watchlist", "Suspect") else (255, 180, 0)
                                    is_alert   = True
                                    alert_name = p_name
                                    alert_tag  = p_tag
                                    alert_type = "person"
                                else:
                                    label_text = f"Person {int(conf*100)}%"
                        else:
                            label_text = f"Person {int(conf*100)}%"

                    # ── Watchlist object ───────────
                    elif cls_name in self.target_objects:
                        obj = self.target_objects[cls_name]
                        if conf >= obj['min_conf']:
                            label_text = f"WATCH: {obj['label']} {int(conf*100)}%"
                            box_color  = (0, 130, 255)
                            is_alert   = True
                            alert_name = obj['label']
                            alert_tag  = "Watchlist"
                            alert_type = "object"

                    # ── Alert dispatch ─────────────
                    if is_alert and alert_manager.should_trigger(cid, alert_name):
                        alert_manager.trigger_alert(
                            camera_id   = cid,
                            camera_name = worker.name,
                            alert_type  = alert_type,
                            target_name = alert_name,
                            confidence  = p_score,
                            frame       = frame,
                            bbox        = (x1, y1, x2, y2),
                            tag         = alert_tag
                        )

                    # ── Draw box + label ───────────
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, BOX_THICKNESS)
                    (tw, _), _ = cv2.getTextSize(label_text, LABEL_FONT, LABEL_SCALE, 1)
                    lbg_y = max(0, y1 - 20)
                    cv2.rectangle(annotated, (x1, lbg_y), (x1 + tw + 8, y1), box_color, -1)
                    cv2.putText(annotated, label_text, (x1 + 4, y1 - 5),
                                LABEL_FONT, LABEL_SCALE, (0, 0, 0), 1, cv2.LINE_AA)

            self._face_counter[cid] = face_cnt
            worker.set_annotated_frame(annotated)

        except Exception as e:
            print(f"[VisionEngine] Inference error cam={worker.name}: {e}")


# Global Singleton
vision_engine = VisionEngine()
