import time
import os
import uuid
import threading
import subprocess
import requests
import cv2
import json
from datetime import datetime
from pathlib import Path
from config import SNAPSHOTS_DIR, DEFAULT_ALERT_COOLDOWN_SEC
from database import get_db, get_setting

class AlertManager:
    def __init__(self):
        self.last_alerts = {}  # (camera_id, target_name) -> timestamp
        self.subscribers = []  # List of SSE client queues
        self.lock = threading.Lock()
        self.recent_alerts = []  # In-memory recent alerts buffer

    def should_trigger(self, camera_id, target_name, cooldown_seconds=None):
        """Check if an alert for this target and camera is allowed past cooldown."""
        if cooldown_seconds is None:
            try:
                cooldown_seconds = int(get_setting('alert_cooldown', DEFAULT_ALERT_COOLDOWN_SEC))
            except Exception:
                cooldown_seconds = DEFAULT_ALERT_COOLDOWN_SEC

        key = (camera_id, target_name)
        now = time.time()
        last_time = self.last_alerts.get(key, 0)
        if now - last_time < cooldown_seconds:
            return False
        return True

    def trigger_alert(self, camera_id, camera_name, alert_type, target_name, confidence, frame=None, bbox=None, tag="Alert"):
        """
        Record and dispatch multi-channel alert.
        """
        now = time.time()
        key = (camera_id, target_name)
        self.last_alerts[key] = now

        # 1. Generate & Save Evidence Snapshot
        snapshot_filename = None
        snapshot_filepath = None
        if frame is not None:
            try:
                snap_frame = frame.copy()
                h, w = snap_frame.shape[:2]

                # Draw bounding box if provided
                if bbox:
                    x1, y1, x2, y2 = bbox
                    cv2.rectangle(snap_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

                # Draw top alert banner
                overlay = snap_frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, 50), (20, 20, 20), -1)
                cv2.addWeighted(overlay, 0.75, snap_frame, 0.25, 0, snap_frame)

                # Text watermark
                time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                banner_text = f"ALERT: [{tag.upper()}] {target_name} ({int(confidence*100)}%) | Cam: {camera_name} | {time_str}"
                cv2.putText(snap_frame, banner_text, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

                snapshot_filename = f"incident_{uuid.uuid4().hex[:10]}.jpg"
                snapshot_filepath = SNAPSHOTS_DIR / snapshot_filename
                cv2.imwrite(str(snapshot_filepath), snap_frame)
            except Exception as e:
                print(f"[AlertManager] Error saving snapshot: {e}")

        # 2. Insert to SQLite incident_logs
        incident_id = None
        try:
            conn = get_db()
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO incident_logs (camera_id, camera_name, alert_type, target_name, confidence, snapshot_path, timestamp, acknowledged)
                VALUES (?, ?, ?, ?, ?, ?, datetime('now', 'localtime'), 0)
            ''', (camera_id, camera_name, alert_type, target_name, round(confidence, 2), snapshot_filename))
            incident_id = cursor.lastrowid
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[AlertManager] Database log error: {e}")

        # 3. Formulate Alert Payload
        time_display = datetime.now().strftime("%I:%M:%S %p")
        alert_data = {
            "id": incident_id,
            "camera_id": camera_id,
            "camera_name": camera_name,
            "alert_type": alert_type,
            "target_name": target_name,
            "tag": tag,
            "confidence": round(confidence * 100, 1),
            "snapshot_url": f"/snapshots/{snapshot_filename}" if snapshot_filename else None,
            "time": time_display,
            "timestamp": time.time()
        }

        # Keep recent 50 in memory
        with self.lock:
            self.recent_alerts.insert(0, alert_data)
            if len(self.recent_alerts) > 50:
                self.recent_alerts.pop()

        # 4. Broadcast to Live SSE Subscribers (Web UI)
        self.broadcast_sse(alert_data)

        # 5. Local Audio & TTS Announcement (Non-blocking background thread)
        enable_tts = get_setting('enable_tts', '1') == '1'
        if enable_tts:
            threading.Thread(target=self._play_tts_alert, args=(camera_name, target_name, tag), daemon=True).start()

        # 6. Windows Desktop Toast Notification
        enable_desktop = get_setting('enable_desktop', '1') == '1'
        if enable_desktop:
            threading.Thread(target=self._send_windows_toast, args=(camera_name, target_name, tag), daemon=True).start()

        # 7. Telegram Bot Dispatcher
        enable_telegram = get_setting('enable_telegram', '0') == '1'
        if enable_telegram and snapshot_filepath and snapshot_filepath.exists():
            threading.Thread(target=self._send_telegram_alert, args=(camera_name, target_name, tag, confidence, snapshot_filepath), daemon=True).start()

        # 8. Webhook Dispatcher
        enable_webhook = get_setting('enable_webhook', '0') == '1'
        if enable_webhook:
            threading.Thread(target=self._send_webhook_alert, args=(alert_data,), daemon=True).start()

        print(f"[AlertManager] *** TRIGGERED ALERT *** [{tag}] {target_name} on {camera_name} ({confidence*100:.1f}%)")
        return alert_data

    def broadcast_sse(self, alert_data):
        """Notify all connected web clients via Server-Sent Events."""
        data_str = f"data: {json.dumps(alert_data)}\n\n"
        with self.lock:
            dead_subs = []
            for q in self.subscribers:
                try:
                    q.put_nowait(data_str)
                except Exception:
                    dead_subs.append(q)
            for d in dead_subs:
                self.subscribers.remove(d)

    def _play_tts_alert(self, camera_name, target_name, tag):
        """Speak alert announcement using Windows Text-To-Speech."""
        try:
            msg = f"Alert! {tag} target {target_name} detected on {camera_name}."
            ps_command = f'''
            Add-Type -AssemblyName System.Speech;
            $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer;
            $synth.Rate = 1;
            $synth.Speak('{msg}');
            '''
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_command], capture_output=True, timeout=5)
        except Exception as e:
            # Fallback to system beep
            try:
                import winsound
                winsound.Beep(1200, 350)
                winsound.Beep(1600, 450)
            except Exception:
                pass

    def _send_windows_toast(self, camera_name, target_name, tag):
        """Display native Windows Desktop Notification."""
        try:
            title = f"NVR Guard Alert: {target_name}"
            msg = f"[{tag}] Detected on camera '{camera_name}'"
            ps_toast = f'''
            [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
            [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
            $template = @"
            <toast>
                <visual>
                    <binding template="ToastGeneric">
                        <text>{title}</text>
                        <text>{msg}</text>
                    </binding>
                </visual>
                <audio src="ms-winsoundevent:Notification.Security" />
            </toast>
"@
            $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
            $xml.LoadXml($template)
            $toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
            [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("NVR Vision Guard").Show($toast)
            '''
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_toast], capture_output=True, timeout=5)
        except Exception as e:
            pass

    def _send_telegram_alert(self, camera_name, target_name, tag, confidence, snapshot_path):
        """Send alert snapshot and details to Telegram channel/group."""
        try:
            bot_token = get_setting('telegram_bot_token', '').strip()
            chat_id = get_setting('telegram_chat_id', '').strip()
            if not bot_token or not chat_id:
                return

            caption = (
                f"🚨 *SECURITY ALERT TRIGGERED*\n\n"
                f"👤 *Target:* `{target_name}`\n"
                f"🏷️ *Tag:* `{tag}`\n"
                f"📹 *Camera:* `{camera_name}`\n"
                f"🎯 *Confidence:* `{confidence*100:.1f}%`\n"
                f"⏰ *Time:* `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`"
            )

            url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
            with open(snapshot_path, "rb") as photo_file:
                payload = {"chat_id": chat_id, "caption": caption, "parse_mode": "Markdown"}
                files = {"photo": photo_file}
                requests.post(url, data=payload, files=files, timeout=10)
        except Exception as e:
            print(f"[AlertManager] Telegram dispatch failed: {e}")

    def _send_webhook_alert(self, alert_data):
        """POST alert data to external webhook."""
        try:
            webhook_url = get_setting('webhook_url', '').strip()
            if not webhook_url:
                return
            requests.post(webhook_url, json=alert_data, timeout=5)
        except Exception as e:
            print(f"[AlertManager] Webhook dispatch failed: {e}")

# Global Singleton Alert Manager
alert_manager = AlertManager()
