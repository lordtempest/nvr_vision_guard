import sqlite3
import json
import os
from datetime import datetime
from config import DB_PATH

def get_db():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    cursor = conn.cursor()

    # 1. Cameras Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS cameras (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            url TEXT NOT NULL,
            cam_type TEXT DEFAULT 'rtsp',
            is_active INTEGER DEFAULT 1,
            roi TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # 2. Target Persons Table (Recognize specific people)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS target_persons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            tag TEXT DEFAULT 'Watchlist',
            photo_path TEXT,
            embedding TEXT,
            is_active INTEGER DEFAULT 1,
            notes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # 3. Target Objects Table (Watch specific objects from YOLO COCO)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS target_objects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            object_class TEXT UNIQUE NOT NULL,
            label_alias TEXT NOT NULL,
            is_active INTEGER DEFAULT 1,
            min_confidence REAL DEFAULT 0.45
        )
    ''')

    # 4. Alert Rules Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS alert_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            camera_id INTEGER,
            rule_type TEXT NOT NULL,
            target_id TEXT,
            cooldown_seconds INTEGER DEFAULT 15,
            enable_sound INTEGER DEFAULT 1,
            enable_desktop INTEGER DEFAULT 1,
            enable_telegram INTEGER DEFAULT 0,
            enable_webhook INTEGER DEFAULT 0,
            is_active INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (camera_id) REFERENCES cameras(id) ON DELETE CASCADE
        )
    ''')

    # 5. Incident Logs / Evidence Vault
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS incident_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id INTEGER,
            camera_name TEXT NOT NULL,
            alert_type TEXT NOT NULL,
            target_name TEXT NOT NULL,
            confidence REAL DEFAULT 0.0,
            snapshot_path TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            acknowledged INTEGER DEFAULT 0
        )
    ''')

    # 6. System Settings
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS system_settings (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    ''')

    # Seed Default Target Objects
    default_objects = [
        ('person', 'Any Person', 0, 0.45),
        ('car', 'Car / Automobile', 1, 0.45),
        ('motorcycle', 'Motorcycle / Bike', 1, 0.45),
        ('bicycle', 'Bicycle', 0, 0.45),
        ('dog', 'Dog / Pet', 0, 0.45),
        ('cat', 'Cat', 0, 0.45),
        ('backpack', 'Backpack / Bag', 0, 0.45),
        ('handbag', 'Handbag / Purse', 0, 0.45),
        ('suitcase', 'Suitcase / Luggage', 0, 0.45),
        ('knife', 'Knife / Weapon', 1, 0.35),
        ('cell phone', 'Mobile Phone', 0, 0.40)
    ]
    for obj in default_objects:
        cursor.execute('''
            INSERT OR IGNORE INTO target_objects (object_class, label_alias, is_active, min_confidence)
            VALUES (?, ?, ?, ?)
        ''', obj)

    # Seed Default Settings
    default_settings = {
        'enable_sound': '1',
        'enable_desktop': '1',
        'enable_tts': '1',
        'enable_telegram': '0',
        'telegram_bot_token': '',
        'telegram_chat_id': '',
        'enable_webhook': '0',
        'webhook_url': '',
        'alert_cooldown': '15',
        'yolo_model': 'yolov8n.pt',
        'face_threshold': '0.58'
    }
    for k, v in default_settings.items():
        cursor.execute('''
            INSERT OR IGNORE INTO system_settings (key, value)
            VALUES (?, ?)
        ''', (k, v))

    # Seed a Demo Camera if empty
    cursor.execute('SELECT COUNT(*) FROM cameras')
    if cursor.fetchone()[0] == 0:
        cursor.execute('''
            INSERT INTO cameras (name, url, cam_type, is_active)
            VALUES ('Demo Surveillance Feed', 'demo', 'demo', 1)
        ''')

    conn.commit()
    conn.close()

# Auto-initialize DB on import
init_db()

def get_setting(key, default=None):
    conn = get_db()
    row = conn.execute('SELECT value FROM system_settings WHERE key = ?', (key,)).fetchone()
    conn.close()
    return row['value'] if row else default

def set_setting(key, value):
    conn = get_db()
    conn.execute('INSERT OR REPLACE INTO system_settings (key, value) VALUES (?, ?)', (key, str(value)))
    conn.commit()
    conn.close()

def get_all_settings():
    conn = get_db()
    rows = conn.execute('SELECT key, value FROM system_settings').fetchall()
    conn.close()
    return {row['key']: row['value'] for row in rows}
