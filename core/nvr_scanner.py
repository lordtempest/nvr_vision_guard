import cv2
import time
import os
import concurrent.futures
from core.dvr_presets import build_rtsp_url
from database import get_db
from core.stream_manager import stream_manager

def probe_channel(ch, brand, ip, username, password, port, stream_type, prefix):
    """
    Test whether a specific NVR/DVR channel is active and receiving video frames.
    """
    url = build_rtsp_url(
        brand=brand,
        ip=ip,
        username=username,
        password=password,
        port=port,
        channel=ch,
        stream_type=stream_type
    )

    # Set FFMPEG RTSP options for fast 2.5-second timeout
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|timeout;2500000|stimeout;2500000"
    
    cap = None
    try:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if cap and cap.isOpened():
            # Grab a test frame
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                cap.release()
                return {
                    "channel": ch,
                    "name": f"{prefix} {ch}",
                    "url": url,
                    "resolution": f"{w}x{h}",
                    "is_active": True,
                    "status": "ONLINE"
                }
    except Exception as e:
        print(f"[NVR Scanner] Channel {ch} probe error: {e}")
    finally:
        if cap:
            try:
                cap.release()
            except Exception:
                pass

    return {
        "channel": ch,
        "name": f"{prefix} {ch}",
        "url": url,
        "resolution": "Unknown",
        "is_active": False,
        "status": "OFFLINE"
    }

def scan_and_detect_nvr_channels(brand, ip, username="admin", password="", port=554, max_channels=16, stream_type="main", prefix="NVR Cam"):
    """
    Concurrently scan all channels of an NVR/DVR and return active cameras.
    """
    print(f"[NVR Scanner] Starting multi-threaded channel scan for {brand} at {ip}:{port} (Up to {max_channels} channels)...")
    active_cameras = []
    all_results = []

    # Demo Simulation NVR support
    if brand == "demo" or ip.lower() in ["demo", "simulate"]:
        time.sleep(1.0)
        channels_to_sim = min(int(max_channels), 8)
        for ch in range(1, channels_to_sim + 1):
            cam_data = {
                "channel": ch,
                "name": f"{prefix} {ch}",
                "url": "demo",
                "resolution": "1280x720",
                "is_active": True,
                "status": "ONLINE"
            }
            active_cameras.append(cam_data)
            all_results.append(cam_data)
        return {"total_scanned": channels_to_sim, "active_count": len(active_cameras), "active_cameras": active_cameras, "all_results": all_results}

    # Real RTSP NVR Probing with ThreadPoolExecutor
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_channels, 12)) as executor:
        future_to_channel = {
            executor.submit(
                probe_channel, ch, brand, ip, username, password, port, stream_type, prefix
            ): ch for ch in range(1, int(max_channels) + 1)
        }

        for future in concurrent.futures.as_completed(future_to_channel):
            res = future.result()
            all_results.append(res)
            if res["is_active"]:
                active_cameras.append(res)
                print(f"[NVR Scanner] Found ACTIVE Camera: Channel {res['channel']} ({res['resolution']}) -> {res['url']}")

    # Sort by channel number
    active_cameras.sort(key=lambda x: x["channel"])
    all_results.sort(key=lambda x: x["channel"])

    return {
        "total_scanned": int(max_channels),
        "active_count": len(active_cameras),
        "active_cameras": active_cameras,
        "all_results": all_results
    }

def batch_import_nvr_cameras(cameras_list, replace_existing=False):
    """
    Save a batch of detected NVR cameras directly into SQLite and sync the stream engine.
    """
    conn = get_db()
    cursor = conn.cursor()

    if replace_existing:
        cursor.execute("DELETE FROM cameras WHERE cam_type = 'rtsp'")

    imported_ids = []
    for cam in cameras_list:
        name = cam.get("name", "NVR Camera")
        url = cam.get("url")
        cam_type = "demo" if url == "demo" else "rtsp"
        
        # Avoid duplicate URLs
        existing = cursor.execute("SELECT id FROM cameras WHERE url = ?", (url,)).fetchone()
        if existing:
            cursor.execute("UPDATE cameras SET name = ?, is_active = 1 WHERE id = ?", (name, existing["id"]))
            imported_ids.append(existing["id"])
        else:
            cursor.execute('''
                INSERT INTO cameras (name, url, cam_type, is_active)
                VALUES (?, ?, ?, 1)
            ''', (name, url, cam_type))
            imported_ids.append(cursor.lastrowid)

    conn.commit()
    conn.close()

    # Synchronize live streaming threads immediately
    stream_manager.sync_cameras_from_db()
    print(f"[NVR Scanner] Successfully imported and connected {len(imported_ids)} cameras to Live Surveillance!")
    return imported_ids
