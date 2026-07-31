"""
Simple authentication and account management for staff accounts
(Doctor, Nurse, Admin) using a local JSON file as the user store.

NOTE ON STORAGE: This uses a flat JSON file for simplicity, appropriate
for a hackathon prototype. On Streamlit Community Cloud specifically,
the filesystem is not permanently persistent across app restarts/redeploys
(it resets). For the demo this is fine - accounts created during a judging
session will work throughout that session. For a real production deployment,
swap this for a proper database (e.g. PostgreSQL, Supabase - both have free
tiers) so accounts survive restarts.

NOTE ON SECURITY: Passwords are hashed with salted SHA-256, which is
reasonable for a prototype but not bank-grade security. For production,
use a proper library like bcrypt or argon2.
"""
import json
import os
import hashlib
import secrets
from datetime import datetime

USERS_FILE = "users.json"


def _hash_password(password: str, salt: str) -> str:
    return hashlib.sha256((salt + password).encode()).hexdigest()


def _load_users() -> dict:
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_users(users: dict):
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def seed_admin():
    """Creates a default admin account on first run, if none exists."""
    users = _load_users()
    if not any(u.get("role") == "admin" for u in users.values()):
        salt = secrets.token_hex(8)
        users["admin"] = {
            "password_hash": _hash_password("admin123", salt),
            "salt": salt,
            "role": "admin",
            "requested_role": "admin",
            "status": "approved",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "last_login": None,
        }
        _save_users(users)


def create_account(username: str, password: str, requested_role: str):
    """Creates a new pending staff account request. Returns (success, message_key)."""
    users = _load_users()
    if username in users:
        return False, "account_exists"

    salt = secrets.token_hex(8)
    users[username] = {
        "password_hash": _hash_password(password, salt),
        "salt": salt,
        "role": requested_role,       # granted role once approved
        "requested_role": requested_role,
        "status": "pending",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "last_login": None,
    }
    _save_users(users)
    return True, "account_pending"


def verify_login(username: str, password: str):
    """Returns (success, message_key, user_role_or_None)."""
    users = _load_users()
    if username not in users:
        return False, "login_failed", None

    user = users[username]
    hashed = _hash_password(password, user["salt"])
    if hashed != user["password_hash"]:
        return False, "login_failed", None

    if user["status"] != "approved":
        return False, "account_not_approved", None

    # Update last login timestamp
    user["last_login"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    users[username] = user
    _save_users(users)

    return True, "login_success", user["role"]


def get_pending_accounts() -> dict:
    users = _load_users()
    return {u: d for u, d in users.items() if d["status"] == "pending"}


def get_all_accounts() -> dict:
    users = _load_users()
    return users


def approve_account(username: str):
    users = _load_users()
    if username in users:
        users[username]["status"] = "approved"
        _save_users(users)


def reject_account(username: str):
    users = _load_users()
    if username in users:
        users[username]["status"] = "rejected"
        _save_users(users)


def delegate_role(username: str, new_role: str):
    """Admin changes a user's role, e.g. delegating between nurse and doctor."""
    users = _load_users()
    if username in users:
        users[username]["role"] = new_role
        _save_users(users)


def change_password(username: str, old_password: str, new_password: str):
    """Lets a logged-in user change their own password. Returns (success, message_key)."""
    users = _load_users()
    if username not in users:
        return False, "login_failed"

    user = users[username]
    hashed_old = _hash_password(old_password, user["salt"])
    if hashed_old != user["password_hash"]:
        return False, "wrong_old_password"

    new_salt = secrets.token_hex(8)
    user["password_hash"] = _hash_password(new_password, new_salt)
    user["salt"] = new_salt
    users[username] = user
    _save_users(users)
    return True, "password_changed"
