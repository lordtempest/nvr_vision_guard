"""
NVR and DVR RTSP Stream URL Builders and Brand Presets
Supports Hikvision, Dahua, CP Plus, Uniview, Reolink, Hanwha, XM, and Webcams
"""

PRESETS = {
    "hikvision": {
        "name": "Hikvision / HiLook / Ezviz NVR/DVR",
        "description": "Standard Hikvision RTSP stream format",
        "default_port": 554,
        "template": "rtsp://{username}:{password}@{ip}:{port}/Streaming/Channels/{channel}0{stream_type}",
        "notes": "Channel format: 1, 2, 3... Stream Type: 1 (Main Stream / HD), 2 (Sub Stream / Fast)"
    },
    "dahua": {
        "name": "Dahua / Imou / Lorex NVR/DVR",
        "description": "Standard Dahua realmonitor RTSP protocol",
        "default_port": 554,
        "template": "rtsp://{username}:{password}@{ip}:{port}/cam/realmonitor?channel={channel}&subtype={subtype}",
        "notes": "Channel format: 1, 2, 3... Subtype: 0 (Main Stream), 1 (Sub Stream)"
    },
    "cpplus": {
        "name": "CP Plus Orange / Indigo / Cosmic NVR/DVR",
        "description": "CP Plus HD/IP RTSP stream format",
        "default_port": 554,
        "template": "rtsp://{username}:{password}@{ip}:{port}/cam/realmonitor?channel={channel}&subtype={subtype}",
        "notes": "Channel format: 1, 2, 3... Subtype: 0 (Main Stream), 1 (Sub Stream)"
    },
    "uniview": {
        "name": "Uniview (UNV) NVR/IPC",
        "description": "Uniview unicast live stream",
        "default_port": 554,
        "template": "rtsp://{username}:{password}@{ip}:{port}/unicast/c{channel}/s{subtype}/live",
        "notes": "Channel format: 1, 2... s0 (Main Stream), s1 (Sub Stream)"
    },
    "hanwha": {
        "name": "Hanwha / Samsung Techwin",
        "description": "Hanwha Wisenet RTSP stream profile",
        "default_port": 554,
        "template": "rtsp://{username}:{password}@{ip}:{port}/profile2/media.smp",
        "notes": "Profile 1 or Profile 2"
    },
    "reolink": {
        "name": "Reolink NVR / IP Camera",
        "description": "Reolink RTSP preview stream",
        "default_port": 554,
        "template": "rtsp://{username}:{password}@{ip}:{port}/h264Preview_0{channel}_main",
        "notes": "Channel format: 1, 2... main (HD) or sub (Fluent)"
    },
    "xiongmai": {
        "name": "XM / Xiongmai / Generic Chinese DVR (XVR/NVR)",
        "description": "Standard XM RTSP string",
        "default_port": 554,
        "template": "rtsp://{username}:{password}@{ip}:{port}/user={username}&password={password}&channel={channel}&stream={subtype}.sdp",
        "notes": "Stream: 0 (Main), 1 (Sub)"
    },
    "generic_rtsp": {
        "name": "Custom RTSP / ONVIF IP Camera",
        "description": "Direct custom RTSP URL",
        "default_port": 554,
        "template": "rtsp://{username}:{password}@{ip}:{port}/{path}",
        "notes": "Enter custom RTSP path (e.g. live/ch0, onvif1, stream1)"
    },
    "webcam": {
        "name": "Local USB Webcam / Built-in Camera",
        "description": "Direct USB camera index (0, 1, 2...)",
        "default_port": 0,
        "template": "{index}",
        "notes": "0 = Primary webcam, 1 = Secondary camera"
    },
    "demo": {
        "name": "Demo Simulation Camera",
        "description": "Built-in synthetic camera feed with animated objects for testing",
        "default_port": 0,
        "template": "demo",
        "notes": "Simulates security camera with moving persons & vehicles"
    }
}

def build_rtsp_url(brand, ip, username="admin", password="", port=554, channel=1, stream_type="main", path=""):
    brand = brand.lower().strip()
    if brand == "webcam":
        return str(channel if channel != "" else 0)
    if brand == "demo":
        return "demo"

    subtype = 0 if stream_type == "main" else 1
    stream_val = "1" if stream_type == "main" else "2"
    port = port or 554
    channel = channel or 1

    if brand in ["hikvision", "hilook", "ezviz"]:
        return f"rtsp://{username}:{password}@{ip}:{port}/Streaming/Channels/{channel}0{stream_val}"
    elif brand in ["dahua", "imou", "lorex", "cpplus"]:
        return f"rtsp://{username}:{password}@{ip}:{port}/cam/realmonitor?channel={channel}&subtype={subtype}"
    elif brand in ["uniview", "unv"]:
        return f"rtsp://{username}:{password}@{ip}:{port}/unicast/c{channel}/s{subtype}/live"
    elif brand in ["reolink"]:
        mode = "main" if stream_type == "main" else "sub"
        ch_str = f"0{channel}" if int(channel) < 10 else str(channel)
        return f"rtsp://{username}:{password}@{ip}:{port}/h264Preview_{ch_str}_{mode}"
    elif brand in ["hanwha", "samsung"]:
        prof = "profile1" if stream_type == "main" else "profile2"
        return f"rtsp://{username}:{password}@{ip}:{port}/{prof}/media.smp"
    elif brand in ["xiongmai", "xm"]:
        return f"rtsp://{username}:{password}@{ip}:{port}/user={username}&password={password}&channel={channel}&stream={subtype}.sdp"
    else:
        path = path.lstrip("/")
        if username and password:
            return f"rtsp://{username}:{password}@{ip}:{port}/{path}"
        elif ip:
            return f"rtsp://{ip}:{port}/{path}"
        return path
