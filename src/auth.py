"""Multi-tenant JWT auth with file-backed user store."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


SECRET_KEY = os.getenv("FTAD_JWT_SECRET", "change-me-in-production-please")
USERS_FILE = Path(os.getenv("FTAD_USERS_FILE", "data/users.json"))
TOKEN_TTL_SECONDS = int(os.getenv("FTAD_TOKEN_TTL", "86400"))


@dataclass
class User:
    username: str
    tenant_id: str
    roles: list[str]
    password_hash: str


@dataclass
class CurrentUser:
    username: str
    tenant_id: str
    roles: list[str]


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()


def _load_users() -> dict[str, User]:
    if not USERS_FILE.exists():
        return {}
    raw = json.loads(USERS_FILE.read_text(encoding="utf-8"))
    return {
        username: User(username=username, **{k: v for k, v in record.items() if k != "username"})
        for username, record in raw.items()
    }


def _save_users(users: dict[str, User]) -> None:
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        u.username: {
            "tenant_id": u.tenant_id,
            "roles": u.roles,
            "password_hash": u.password_hash,
        } for u in users.values()
    }
    USERS_FILE.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def create_user(username: str, password: str, tenant_id: str = "default",
                roles: list[str] | None = None) -> User:
    users = _load_users()
    salt = username  # username doubles as salt — simple but stable
    user = User(
        username=username,
        tenant_id=tenant_id,
        roles=roles or ["viewer"],
        password_hash=_hash_password(password, salt),
    )
    users[username] = user
    _save_users(users)
    return user


def verify_credentials(username: str, password: str) -> Optional[User]:
    users = _load_users()
    user = users.get(username)
    if user is None:
        return None
    if not hmac.compare_digest(user.password_hash, _hash_password(password, username)):
        return None
    return user


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def issue_token(user: User) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user.username,
        "tenant_id": user.tenant_id,
        "roles": user.roles,
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
        "jti": str(uuid.uuid4()),
    }
    h = _b64url_encode(json.dumps(header, separators=(",", ":")).encode())
    p = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode())
    sig = hmac.new(SECRET_KEY.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest()
    return f"{h}.{p}.{_b64url_encode(sig)}"


def verify_token(token: str) -> Optional[CurrentUser]:
    try:
        h, p, sig = token.split(".")
    except ValueError:
        return None
    expected = hmac.new(SECRET_KEY.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest()
    if not hmac.compare_digest(_b64url_decode(sig), expected):
        return None
    payload = json.loads(_b64url_decode(p))
    if payload.get("exp", 0) < time.time():
        return None
    return CurrentUser(
        username=payload["sub"],
        tenant_id=payload.get("tenant_id", "default"),
        roles=payload.get("roles", []),
    )


def ensure_default_admin() -> None:
    """Bootstrap an admin user if the store is empty (development only)."""
    if _load_users():
        return
    create_user("admin", os.getenv("FTAD_ADMIN_PASSWORD", "admin"),
                tenant_id="default", roles=["admin", "viewer"])
