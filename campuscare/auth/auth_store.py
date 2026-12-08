"""用户注册/登录持久化（MySQL / JSON 双模式）与登录态 Token 存储（Redis / 内存双模式）。"""
from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
import secrets
import time
from typing import Any, Callable

from campuscare import PROJECT_ROOT
from campuscare.memory.session_store import USER_ID_PATTERN


def validate_username(username: str) -> str:
    """校验用户名格式（复用 user_id 规则：1-40位字母、数字、下划线或连字符）。"""
    cleaned = username.strip()
    if not USER_ID_PATTERN.fullmatch(cleaned):
        raise ValueError("用户名必须为1到40个英文字母、数字、下划线或连字符")
    return cleaned.lower()


def validate_password(password: str) -> str:
    """校验密码基本长度要求。"""
    if not isinstance(password, str) or not (4 <= len(password) <= 128):
        raise ValueError("密码长度须为4到128个字符")
    return password


def hash_password(password: str) -> str:
    """使用随机盐 + PBKDF2-HMAC-SHA256 加密密码（绝不明文存库）。"""
    salt = secrets.token_hex(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """安全比对明文密码与已保存的哈希值（防时序攻击）。"""
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    _, salt, expected_hex = parts
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return hmac.compare_digest(derived.hex(), expected_hex)


class JsonUserStore:
    """基于本地 JSON 文件的用户账号存储（未启用 MySQL 时的默认实现）。"""

    backend_name = "json"

    def __init__(self, memory_dir: Path | None = None) -> None:
        base = memory_dir if memory_dir is not None else (PROJECT_ROOT / "memory_data")
        self.file_path = base / "users.json"

    def init_schema(self) -> None:
        return

    def _read_all(self) -> dict[str, dict[str, Any]]:
        if not self.file_path.exists():
            return {}
        data = json.loads(self.file_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}

    def _write_all(self, users: dict[str, dict[str, Any]]) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file_path.with_name(self.file_path.name + ".tmp")
        tmp.write_text(json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.file_path)

    def create_user(self, username: str, password: str) -> str:
        user_id = validate_username(username)
        validate_password(password)
        users = self._read_all()
        if user_id in users:
            raise ValueError("该用户名已存在，请直接登录或更换用户名")
        users[user_id] = {
            "user_id": user_id,
            "password_hash": hash_password(password),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._write_all(users)
        return user_id

    def authenticate(self, username: str, password: str) -> str | None:
        try:
            user_id = validate_username(username)
        except ValueError:
            return None
        record = self._read_all().get(user_id)
        if not record:
            return None
        if verify_password(password, record.get("password_hash", "")):
            return user_id
        return None


class MySQLUserStore:
    """基于 MySQL users 表的用户账号存储。"""

    backend_name = "mysql"

    def __init__(
        self,
        config: dict[str, Any],
        *,
        connector: Callable[..., Any] | None = None,
    ) -> None:
        self.config = dict(config)
        self._connector = connector

    def _connect(self):
        if self._connector is not None:
            return self._connector()
        import pymysql

        return pymysql.connect(
            host=self.config["host"],
            port=int(self.config.get("port", 3306)),
            user=self.config["user"],
            password=self.config["password"],
            database=self.config["database"],
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
        )

    def init_schema(self) -> None:
        conn = self._connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        user_id VARCHAR(40) PRIMARY KEY,
                        password_hash VARCHAR(255) NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                    """
                )
            conn.commit()
        finally:
            conn.close()

    def create_user(self, username: str, password: str) -> str:
        user_id = validate_username(username)
        validate_password(password)
        pwd_hash = hash_password(password)
        conn = self._connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute("SELECT user_id FROM users WHERE user_id = %s", (user_id,))
                if cursor.fetchone() is not None:
                    raise ValueError("该用户名已存在，请直接登录或更换用户名")
                cursor.execute(
                    "INSERT INTO users (user_id, password_hash) VALUES (%s, %s)",
                    (user_id, pwd_hash),
                )
            conn.commit()
            return user_id
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def authenticate(self, username: str, password: str) -> str | None:
        try:
            user_id = validate_username(username)
        except ValueError:
            return None
        conn = self._connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT password_hash FROM users WHERE user_id = %s",
                    (user_id,),
                )
                row = cursor.fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        if verify_password(password, row.get("password_hash", "")):
            return user_id
        return None


class RedisAuthTokenStore:
    """基于 Redis 的登录态 Token 存储（默认 7 天过期，退出时立刻删除失效）。"""

    def __init__(
        self,
        redis_client: Any,
        *,
        prefix: str = "campuscare:auth:",
        ttl_seconds: int = 7 * 24 * 3600,
    ) -> None:
        self._redis = redis_client
        self._prefix = prefix
        self._ttl = max(60, int(ttl_seconds))

    def issue_token(self, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        self._redis.set(f"{self._prefix}{token}", user_id, ex=self._ttl)
        return token

    def get_user_id(self, token: str | None) -> str | None:
        if not token:
            return None
        key = f"{self._prefix}{token}"
        user_id = self._redis.get(key)
        if user_id:
            self._redis.expire(key, self._ttl)
        return user_id

    def revoke_token(self, token: str | None) -> None:
        if token:
            self._redis.delete(f"{self._prefix}{token}")


class MemoryAuthTokenStore:
    """未启用 Redis 时的进程内存 Token 存储。"""

    def __init__(self, *, ttl_seconds: int = 7 * 24 * 3600) -> None:
        self._ttl = max(60, int(ttl_seconds))
        self._tokens: dict[str, tuple[str, float]] = {}

    def issue_token(self, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        self._tokens[token] = (user_id, time.monotonic() + self._ttl)
        return token

    def get_user_id(self, token: str | None) -> str | None:
        if not token:
            return None
        entry = self._tokens.get(token)
        if entry is None:
            return None
        user_id, expires_at = entry
        if time.monotonic() >= expires_at:
            del self._tokens[token]
            return None
        self._tokens[token] = (user_id, time.monotonic() + self._ttl)
        return user_id

    def revoke_token(self, token: str | None) -> None:
        if token:
            self._tokens.pop(token, None)


def create_user_store(
    *,
    memory_dir: Path | None = None,
    mysql_config: dict[str, Any] | None = None,
) -> JsonUserStore | MySQLUserStore:
    if mysql_config is not None:
        return MySQLUserStore(mysql_config)
    return JsonUserStore(memory_dir=memory_dir)
