# auth.py
from __future__ import annotations
import os
import sqlite3
import time
import hashlib
import hmac
from dataclasses import dataclass
from typing import Optional, Tuple

DEFAULT_DB = os.path.join(os.getenv("INDEX_DIR", "data"), "users.db")
os.makedirs(os.path.dirname(DEFAULT_DB), exist_ok=True)


def _conn(db_path: str):
    return sqlite3.connect(db_path, check_same_thread=False)


@dataclass
class User:
    id: int
    email: str
    name: str


# ------------ Password hashing (PBKDF2-SHA256) ------------

ALGO = "sha256"
ITERATIONS = 120_000  # reasonable default


def _hash_password(password: str) -> str:
    """
    Hash password using PBKDF2-HMAC-SHA256.
    Format: 'sha256$iterations$salt_hex$hash_hex'
    """
    if not isinstance(password, str):
        password = str(password)
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac(ALGO, password.encode("utf-8"), salt, ITERATIONS)
    return f"{ALGO}${ITERATIONS}${salt.hex()}${dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    """
    Verify password against stored hash.
    """
    try:
        algo, iters_str, salt_hex, hash_hex = stored.split("$", 3)
        iters = int(iters_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except Exception:
        # malformed stored hash
        return False

    dk = hashlib.pbkdf2_hmac(algo, password.encode("utf-8"), salt, iters)
    return hmac.compare_digest(dk, expected)


# --------------------- Auth class --------------------------

class Auth:
    def __init__(self, db_path: str = DEFAULT_DB):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with _conn(self.db_path) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS users(
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  email TEXT UNIQUE NOT NULL,
                  name TEXT NOT NULL,
                  pw_hash TEXT NOT NULL,
                  created_at INTEGER NOT NULL
                )
                """
            )
            con.commit()

    # ---------- CRUD ----------
    def create_user(self, email: str, name: str, password: str) -> Tuple[bool, str]:
        email = (email or "").strip().lower()
        name = (name or "").strip()
        password = password or ""

        if not email or not name or not password:
            return False, "All fields are required."
        if len(password) < 8:
            return False, "Password must be at least 8 characters."

        try:
            pw_hash = _hash_password(password)
            with _conn(self.db_path) as con:
                con.execute(
                    "INSERT INTO users(email,name,pw_hash,created_at) VALUES(?,?,?,?)",
                    (email, name, pw_hash, int(time.time())),
                )
                con.commit()
            return True, "Account created. You can log in now."
        except sqlite3.IntegrityError:
            return False, "An account with that email already exists."
        except Exception as e:
            return False, f"Sign-up failed: {e}"

    def verify_user(self, email: str, password: str) -> Tuple[Optional[User], str]:
        email = (email or "").strip().lower()
        password = password or ""
        try:
            with _conn(self.db_path) as con:
                row = con.execute(
                    "SELECT id,email,name,pw_hash FROM users WHERE email=?",
                    (email,),
                ).fetchone()
            if not row:
                return None, "No account found for that email."

            uid, em, name, pw_hash = row
            if not _verify_password(password, pw_hash):
                return None, "Incorrect password."
            return User(id=uid, email=em, name=name), "OK"
        except Exception as e:
            return None, f"Login failed: {e}"

    def change_password(self, user_id: int, old_pw: str, new_pw: str) -> Tuple[bool, str]:
        old_pw = old_pw or ""
        new_pw = new_pw or ""

        if len(new_pw) < 8:
            return False, "New password must be at least 8 characters."

        try:
            with _conn(self.db_path) as con:
                row = con.execute(
                    "SELECT pw_hash FROM users WHERE id=?", (user_id,)
                ).fetchone()
                if not row:
                    return False, "User not found."

                current_hash = row[0]
                if not _verify_password(old_pw, current_hash):
                    return False, "Old password is incorrect."

                new_hash = _hash_password(new_pw)
                con.execute(
                    "UPDATE users SET pw_hash=? WHERE id=?",
                    (new_hash, user_id),
                )
                con.commit()
            return True, "Password updated."
        except Exception as e:
            return False, f"Password change failed: {e}"

    def get_user_by_email(self, email: str) -> Optional[User]:
        email = (email or "").strip().lower()
        with _conn(self.db_path) as con:
            row = con.execute(
                "SELECT id,email,name FROM users WHERE email=?", (email,)
            ).fetchone()
        return User(*row) if row else None
