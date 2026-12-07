"""
Database helper for logging prediction history and user feedback.
Uses SQLite for zero-configuration, robust persistence.
"""

import sqlite3
import datetime
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional

DB_PATH = Path(__file__).resolve().parent / "history.sqlite"

def hash_password(password: str) -> str:
    """Hash a password using SHA-256 with a salt."""
    salt = "plant_disease_ai_secure_salt_2026"
    return hashlib.sha256((salt + password).encode("utf-8")).hexdigest()

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 1. Prediction History Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            filename TEXT,
            crop TEXT,
            disease_name TEXT,
            confidence REAL,
            severity TEXT,
            is_healthy INTEGER,
            notes TEXT
        )
    """)
    
    # 2. Users Table for Authentication
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            full_name TEXT NOT NULL,
            email TEXT,
            role TEXT DEFAULT 'Farmer',
            created_at TEXT NOT NULL
        )
    """)
    
    # Pre-seed default users if table is empty
    cursor.execute("SELECT COUNT(*) FROM users")
    if cursor.fetchone()[0] == 0:
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        default_users = [
            ("farmer", hash_password("farmer123"), "Kisan / Farmer User", "farmer@agrishield.ai", "Farmer", now),
            ("admin", hash_password("admin123"), "System Administrator", "admin@agrishield.ai", "Admin", now),
            ("ramu", hash_password("ramu123"), "Ramu (Farmer)", "ramu@agrishield.ai", "Farmer", now)
        ]
        cursor.executemany("""
            INSERT INTO users (username, password_hash, full_name, email, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, default_users)
        
    conn.commit()
    conn.close()

def create_user(username: str, password: str, full_name: str, email: str = "", role: str = "Farmer") -> bool:
    """Create a new registered user. Returns True if successful, False if username exists."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pwd_hash = hash_password(password)
    try:
        cursor.execute("""
            INSERT INTO users (username, password_hash, full_name, email, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (username.strip().lower(), pwd_hash, full_name.strip(), email.strip(), role, now))
        conn.commit()
        success = True
    except sqlite3.IntegrityError:
        success = False
    finally:
        conn.close()
    return success

def verify_user_credentials(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Verify credentials and return user info dict if valid, else None."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    pwd_hash = hash_password(password)
    cursor.execute("""
        SELECT id, username, full_name, email, role, created_at 
        FROM users 
        WHERE LOWER(username) = ? AND password_hash = ?
    """, (username.strip().lower(), pwd_hash))
    row = cursor.fetchone()
    conn.close()
    if row:
        return dict(row)
    return None

def log_prediction(filename: str, crop: str, disease_name: str, confidence: float, severity: str, is_healthy: bool, notes: str = "") -> int:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO prediction_history (timestamp, filename, crop, disease_name, confidence, severity, is_healthy, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (now, filename, crop, disease_name, confidence, severity, 1 if is_healthy else 0, notes))
    entry_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return entry_id

def get_recent_predictions(limit: int = 50) -> List[Dict[str, Any]]:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM prediction_history ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows

def clear_history():
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM prediction_history")
    conn.commit()
    conn.close()
