"""JWT bearer authentication for write/score endpoints.

Credentials come from the environment (API_USERNAME / API_PASSWORD); the
password is bcrypt-hashed in memory at start-up and compared in constant time.
"""
from __future__ import annotations

import secrets
from datetime import UTC, datetime, timedelta
from functools import lru_cache

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from app.core.config import Settings, get_settings

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token", auto_error=False)


class AuthConfigError(RuntimeError):
    pass


@lru_cache
def _password_hash(password: str) -> bytes:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=10))


def _secret(settings: Settings) -> str:
    key = settings.jwt_secret_key.get_secret_value()
    if len(key) < 32:
        raise AuthConfigError("JWT_SECRET_KEY must be set to at least 32 characters")
    return key


def authenticate(username: str, password: str, settings: Settings) -> bool:
    expected = settings.api_password.get_secret_value()
    if not expected:
        raise AuthConfigError("API_PASSWORD is not configured")
    user_ok = secrets.compare_digest(username, settings.api_username)
    pw_ok = bcrypt.checkpw(password.encode(), _password_hash(expected))
    return user_ok and pw_ok


def create_access_token(subject: str, settings: Settings) -> tuple[str, int]:
    expires = settings.access_token_expire_minutes * 60
    payload = {
        "sub": subject,
        "iat": datetime.now(UTC),
        "exp": datetime.now(UTC) + timedelta(seconds=expires),
        "scope": "predict",
    }
    return jwt.encode(payload, _secret(settings), algorithm=settings.jwt_algorithm), expires


def require_user(token: str | None = Depends(oauth2_scheme), settings: Settings = Depends(get_settings)) -> str:
    """FastAPI dependency: returns the authenticated username (or 'anonymous' when auth is off)."""
    if not settings.auth_enabled:
        return "anonymous"
    unauthorized = HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing bearer token",
                                 headers={"WWW-Authenticate": "Bearer"})
    if not token:
        raise unauthorized
    try:
        payload = jwt.decode(token, _secret(settings), algorithms=[settings.jwt_algorithm])
    except jwt.PyJWTError as exc:
        raise unauthorized from exc
    return str(payload.get("sub", "unknown"))
