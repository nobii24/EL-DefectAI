"""
database.py — SQLite User Management
======================================
Handles all database operations for user accounts.
Uses SQLite — no extra database server needed.

Tables:
  users: id, username, email, password_hash, role, created_at, last_login

Roles:
  admin    → full access: analyze, dashboard, history, manage users
  engineer → limited: analyze + own history only
"""

import sqlite3
import hashlib
import os
import secrets
from datetime import datetime, timedelta
from pathlib import Path

# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════
DB_DIR  = "database"
DB_PATH = os.path.join(DB_DIR, "users.db")


# ══════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════
def hash_password(password: str) -> str:
    """SHA-256 hash of password + salt."""
    salt    = "solarai_salt_2024"
    salted  = f"{salt}{password}{salt}"
    return hashlib.sha256(salted.encode()).hexdigest()


def hash_api_key(api_key: str) -> str:
    """Hash automation API keys before storing them."""
    salt = "automation_api_salt_2026"
    return hashlib.sha256(f"{salt}{api_key}{salt}".encode()).hexdigest()


def get_connection():
    """Returns a SQLite connection with row_factory."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # access columns by name
    return conn


def _add_column_if_missing(conn, table: str, column: str, definition: str):
    existing = [row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


# ══════════════════════════════════════════════════════════
#  INITIALIZE DATABASE
# ══════════════════════════════════════════════════════════
def init_db():
    """
    Creates the database and users table if they don't exist.
    Also creates a default admin account on first run.
    """
    os.makedirs(DB_DIR, exist_ok=True)

    conn = get_connection()
    cur  = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            username     TEXT    UNIQUE NOT NULL,
            email        TEXT    UNIQUE NOT NULL,
            password_hash TEXT   NOT NULL,
            role         TEXT    NOT NULL DEFAULT 'engineer',
            created_at   TEXT    NOT NULL,
            last_login   TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS automation_api_keys (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            key_hash            TEXT UNIQUE NOT NULL,
            api_key_plain       TEXT,
            key_prefix          TEXT NOT NULL,
            label               TEXT,
            assigned_user_id    INTEGER NOT NULL,
            created_by_admin_id INTEGER,
            created_at          TEXT NOT NULL,
            expires_at          TEXT,
            revoked_at          TEXT,
            last_used_at        TEXT,
            last_used_ip        TEXT,
            last_user_agent     TEXT,
            use_count           INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (assigned_user_id) REFERENCES users(id),
            FOREIGN KEY (created_by_admin_id) REFERENCES users(id)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS automation_api_sessions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_token   TEXT UNIQUE NOT NULL,
            api_key_id      INTEGER NOT NULL,
            user_id         INTEGER NOT NULL,
            started_at      TEXT NOT NULL,
            last_seen_at    TEXT NOT NULL,
            expires_at      TEXT,
            ended_at        TEXT,
            ended_reason    TEXT,
            ip_address      TEXT,
            user_agent      TEXT,
            FOREIGN KEY (api_key_id) REFERENCES automation_api_keys(id),
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)
    _add_column_if_missing(conn, "automation_api_keys", "api_key_plain", "TEXT")
    _add_column_if_missing(conn, "automation_api_sessions", "expires_at", "TEXT")
    conn.commit()

    # Create default admin if no users exist
    count = cur.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if count == 0:
        _create_default_admin(cur, conn)

    conn.close()
    print("[DB] Database initialized.")


def _create_default_admin(cur, conn):
    """Creates the default admin account on first run."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute("""
        INSERT INTO users (username, email, password_hash, role, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, ("admin", "admin@solarai.com", hash_password("admin123"), "admin", now))
    conn.commit()
    print("[DB] Default admin created → username: admin | password: admin123")
    print("[DB] ⚠️  Please change the default password after first login!")


# ══════════════════════════════════════════════════════════
#  USER OPERATIONS
# ══════════════════════════════════════════════════════════
def get_user_by_username(username: str) -> dict | None:
    """Returns user dict or None if not found."""
    conn = get_connection()
    cur  = conn.cursor()
    row  = cur.execute(
        "SELECT * FROM users WHERE username = ?", (username,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict | None:
    """Returns user dict or None if not found."""
    conn = get_connection()
    cur  = conn.cursor()
    row  = cur.execute(
        "SELECT * FROM users WHERE id = ?", (user_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def verify_login(username: str, password: str) -> dict | None:
    """
    Verifies credentials.
    Returns user dict if valid, None if invalid.
    Also updates last_login timestamp.
    """
    user = get_user_by_username(username)
    if not user:
        return None
    if user["password_hash"] != hash_password(password):
        return None

    # Update last login
    conn = get_connection()
    conn.execute(
        "UPDATE users SET last_login = ? WHERE id = ?",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), user["id"])
    )
    conn.commit()
    conn.close()
    return user


def create_user(username: str, email: str,
                password: str, role: str = "engineer") -> dict:
    """
    Creates a new user.
    Returns {"success": True} or {"success": False, "error": "..."}
    """
    if role not in ("admin", "engineer"):
        return {"success": False, "error": "Invalid role"}

    if len(password) < 6:
        return {"success": False, "error": "Password must be at least 6 characters"}

    try:
        conn = get_connection()
        now  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute("""
            INSERT INTO users (username, email, password_hash, role, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (username.strip(), email.strip().lower(),
              hash_password(password), role, now))
        conn.commit()
        conn.close()
        return {"success": True}

    except sqlite3.IntegrityError as e:
        if "username" in str(e):
            return {"success": False, "error": "Username already exists"}
        if "email" in str(e):
            return {"success": False, "error": "Email already registered"}
        return {"success": False, "error": str(e)}

    except Exception as e:
        return {"success": False, "error": str(e)}


def get_all_users() -> list:
    """Returns list of all users (without password hashes)."""
    conn  = get_connection()
    rows  = conn.execute(
        "SELECT id, username, email, role, created_at, last_login FROM users"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_user(user_id: int) -> bool:
    """Deletes a user by ID. Returns True if deleted."""
    try:
        conn = get_connection()
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
        conn.close()
        return True
    except Exception:
        return False


# ══════════════════════════════════════════════════════════
#  AUTOMATION API KEY OPERATIONS
# ══════════════════════════════════════════════════════════
def create_automation_api_key(assigned_user_id: int, created_by_admin_id: int,
                              label: str = "", expires_at: str = "") -> dict:
    """Creates a browser automation API key and returns the one-time plaintext key."""
    user = get_user_by_id(assigned_user_id)
    if not user:
        return {"success": False, "error": "Assigned user not found"}

    raw_key = "elauto_" + secrets.token_urlsafe(32)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        conn = get_connection()
        cur = conn.execute("""
            INSERT INTO automation_api_keys
                (key_hash, api_key_plain, key_prefix, label, assigned_user_id, created_by_admin_id,
                 created_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            hash_api_key(raw_key),
            raw_key,
            raw_key[:16],
            (label or "").strip(),
            assigned_user_id,
            created_by_admin_id,
            now,
            (expires_at or "").strip(),
        ))
        conn.commit()
        key_id = cur.lastrowid
        conn.close()
        return {
            "success": True,
            "api_key": raw_key,
            "key": get_automation_api_key(key_id),
        }
    except sqlite3.IntegrityError:
        return {"success": False, "error": "Could not create a unique API key"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def _key_row_to_dict(row) -> dict:
    data = dict(row)
    data["is_revoked"] = bool(data.get("revoked_at"))
    data["is_expired"] = bool(data.get("expires_at") and data["expires_at"] < datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    data["status"] = "revoked" if data["is_revoked"] else ("expired" if data["is_expired"] else "active")
    data["has_copyable_key"] = bool(data.get("api_key_plain"))
    return data


def get_automation_api_key(key_id: int) -> dict | None:
    conn = get_connection()
    row = conn.execute("""
        SELECT k.*, u.username AS assigned_username, u.email AS assigned_email,
               creator.username AS created_by_username
        FROM automation_api_keys k
        JOIN users u ON u.id = k.assigned_user_id
        LEFT JOIN users creator ON creator.id = k.created_by_admin_id
        WHERE k.id = ?
    """, (key_id,)).fetchone()
    conn.close()
    return _key_row_to_dict(row) if row else None


def list_automation_api_keys() -> list:
    conn = get_connection()
    rows = conn.execute("""
        SELECT k.*, u.username AS assigned_username, u.email AS assigned_email,
               creator.username AS created_by_username,
               SUM(CASE
                   WHEN s.ended_at IS NULL
                    AND (s.expires_at IS NULL OR s.expires_at >= datetime('now', 'localtime'))
                   THEN 1 ELSE 0 END) AS active_sessions,
               COUNT(s.id) AS total_sessions
        FROM automation_api_keys k
        JOIN users u ON u.id = k.assigned_user_id
        LEFT JOIN users creator ON creator.id = k.created_by_admin_id
        LEFT JOIN automation_api_sessions s ON s.api_key_id = k.id
        GROUP BY k.id
        ORDER BY k.created_at DESC
    """).fetchall()
    conn.close()
    return [_key_row_to_dict(r) for r in rows]


def get_active_automation_key_for_user(user_id: int) -> dict | None:
    conn = get_connection()
    row = conn.execute("""
        SELECT k.*, u.username AS assigned_username, u.email AS assigned_email,
               u.role AS assigned_role,
               COUNT(s.id) AS total_sessions
        FROM automation_api_keys k
        JOIN users u ON u.id = k.assigned_user_id
        LEFT JOIN automation_api_sessions s ON s.api_key_id = k.id
        WHERE k.assigned_user_id = ?
          AND k.revoked_at IS NULL
          AND (k.expires_at IS NULL OR k.expires_at = '' OR k.expires_at >= datetime('now', 'localtime'))
        GROUP BY k.id
        ORDER BY k.created_at DESC
        LIMIT 1
    """, (user_id,)).fetchone()
    conn.close()
    return _key_row_to_dict(row) if row else None


def touch_automation_api_key_usage(key_id: int, ip_address: str = "", user_agent: str = ""):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection()
    conn.execute("""
        UPDATE automation_api_keys
        SET last_used_at = ?, last_used_ip = ?, last_user_agent = ?, use_count = use_count + 1
        WHERE id = ?
    """, (now, ip_address, user_agent[:240], key_id))
    conn.commit()
    conn.close()


def validate_automation_api_key(api_key: str, ip_address: str = "", user_agent: str = "") -> dict:
    """Returns key/user data if valid and records usage metadata."""
    conn = get_connection()
    row = conn.execute("""
        SELECT k.*, u.username AS assigned_username, u.email AS assigned_email, u.role AS assigned_role
        FROM automation_api_keys k
        JOIN users u ON u.id = k.assigned_user_id
        WHERE k.key_hash = ?
    """, (hash_api_key(api_key or ""),)).fetchone()
    if not row:
        conn.close()
        return {"success": False, "error": "Invalid automation API key"}
    key = _key_row_to_dict(row)
    if key["is_revoked"]:
        conn.close()
        return {"success": False, "error": "This API key was deleted by admin"}
    if key["is_expired"]:
        conn.close()
        return {"success": False, "error": "This API key has expired"}
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("""
        UPDATE automation_api_keys
        SET last_used_at = ?, last_used_ip = ?, last_user_agent = ?, use_count = use_count + 1
        WHERE id = ?
    """, (now, ip_address, user_agent[:240], key["id"]))
    conn.commit()
    conn.close()
    key["use_count"] = int(key.get("use_count") or 0) + 1
    return {"success": True, "key": key}


def _session_expiry_from_key(key_expires_at: str = "") -> str:
    default_expiry = datetime.now() + timedelta(hours=8)
    if key_expires_at:
        try:
            key_expiry = datetime.strptime(key_expires_at, "%Y-%m-%d %H:%M:%S")
            default_expiry = min(default_expiry, key_expiry)
        except Exception:
            pass
    return default_expiry.strftime("%Y-%m-%d %H:%M:%S")


def create_automation_session(api_key_id: int, user_id: int,
                              ip_address: str = "", user_agent: str = "") -> dict:
    token = secrets.token_urlsafe(32)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection()
    key = conn.execute("SELECT expires_at FROM automation_api_keys WHERE id = ?", (api_key_id,)).fetchone()
    session_expires_at = _session_expiry_from_key(key["expires_at"] if key else "")
    cur = conn.execute("""
        INSERT INTO automation_api_sessions
            (session_token, api_key_id, user_id, started_at, last_seen_at, expires_at, ip_address, user_agent)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (token, api_key_id, user_id, now, now, session_expires_at, ip_address, user_agent[:240]))
    conn.commit()
    sid = cur.lastrowid
    conn.close()
    return {"success": True, "session_id": sid, "session_token": token, "expires_at": session_expires_at}


def get_automation_session(session_token: str) -> dict | None:
    conn = get_connection()
    row = conn.execute("""
        SELECT s.*, k.key_prefix, k.label, k.revoked_at, k.expires_at AS key_expires_at,
               u.username, u.email, u.role
        FROM automation_api_sessions s
        JOIN automation_api_keys k ON k.id = s.api_key_id
        JOIN users u ON u.id = s.user_id
        WHERE s.session_token = ?
    """, (session_token or "",)).fetchone()
    conn.close()
    if not row:
        return None
    data = dict(row)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    data["is_active"] = not data.get("ended_at") and not data.get("revoked_at") and not (
        data.get("expires_at") and data["expires_at"] < now
    ) and not (
        data.get("key_expires_at") and data["key_expires_at"] < now
    )
    return data


def get_active_automation_session_for_user(user_id: int) -> dict | None:
    conn = get_connection()
    row = conn.execute("""
        SELECT s.*, k.key_prefix, k.label, k.revoked_at, k.expires_at AS key_expires_at,
               u.username, u.email, u.role
        FROM automation_api_sessions s
        JOIN automation_api_keys k ON k.id = s.api_key_id
        JOIN users u ON u.id = s.user_id
        WHERE s.user_id = ?
          AND s.ended_at IS NULL
          AND k.revoked_at IS NULL
          AND (s.expires_at IS NULL OR s.expires_at = '' OR s.expires_at >= datetime('now', 'localtime'))
          AND (k.expires_at IS NULL OR k.expires_at = '' OR k.expires_at >= datetime('now', 'localtime'))
        ORDER BY s.last_seen_at DESC
        LIMIT 1
    """, (user_id,)).fetchone()
    conn.close()
    if not row:
        return None
    data = dict(row)
    data["is_active"] = True
    return data


def touch_automation_session(session_token: str) -> bool:
    conn = get_connection()
    cur = conn.execute(
        "UPDATE automation_api_sessions SET last_seen_at = ? WHERE session_token = ? AND ended_at IS NULL",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), session_token or "")
    )
    conn.commit()
    ok = cur.rowcount > 0
    conn.close()
    return ok


def end_automation_session(session_token: str, reason: str = "closed") -> bool:
    conn = get_connection()
    cur = conn.execute("""
        UPDATE automation_api_sessions
        SET ended_at = ?, ended_reason = ?
        WHERE session_token = ? AND ended_at IS NULL
    """, (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), reason, session_token or ""))
    conn.commit()
    ok = cur.rowcount > 0
    conn.close()
    return ok


def update_automation_session_expiry(session_token: str, expires_at: str) -> bool:
    conn = get_connection()
    cur = conn.execute("""
        UPDATE automation_api_sessions
        SET expires_at = ?, ended_at = NULL, ended_reason = NULL
        WHERE session_token = ?
    """, (expires_at, session_token or ""))
    conn.commit()
    ok = cur.rowcount > 0
    conn.close()
    return ok


def revoke_automation_api_key(key_id: int, reason: str = "key deleted") -> bool:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection()
    cur = conn.execute(
        "UPDATE automation_api_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
        (now, key_id)
    )
    conn.execute("""
        UPDATE automation_api_sessions
        SET ended_at = ?, ended_reason = ?
        WHERE api_key_id = ? AND ended_at IS NULL
    """, (now, reason, key_id))
    conn.commit()
    ok = cur.rowcount > 0
    conn.close()
    return ok


def list_automation_api_sessions() -> list:
    conn = get_connection()
    rows = conn.execute("""
        SELECT s.*, k.key_prefix, k.label, u.username, u.email
        FROM automation_api_sessions s
        JOIN automation_api_keys k ON k.id = s.api_key_id
        JOIN users u ON u.id = s.user_id
        ORDER BY COALESCE(s.ended_at, s.last_seen_at) DESC
        LIMIT 300
    """).fetchall()
    conn.close()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sessions = []
    for row in rows:
        data = dict(row)
        data["is_expired"] = bool(data.get("expires_at") and data["expires_at"] < now)
        data["is_active"] = not data.get("ended_at") and not data["is_expired"]
        sessions.append(data)
    return sessions


def change_password(user_id: int, new_password: str) -> dict:
    """Changes a user's password."""
    if len(new_password) < 6:
        return {"success": False, "error": "Password must be at least 6 characters"}
    try:
        conn = get_connection()
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (hash_password(new_password), user_id)
        )
        conn.commit()
        conn.close()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}
