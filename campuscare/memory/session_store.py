"""会话记忆双模式存储层：支持本地 JSON 文件（默认）与 MySQL 数据库平滑切换。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from datetime import datetime
from typing import Any, Callable

from dotenv import dotenv_values, load_dotenv

from campuscare import PROJECT_ROOT
from campuscare.memory.history_summary import load_memory, save_memory

LOCAL_USER_ID = "local-user"
SESSION_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def validate_session_key(user_id: str, session_name: str) -> tuple[str, str]:
    """校验并规范化用户编号与会话名。"""
    if not USER_ID_PATTERN.fullmatch(user_id):
        raise ValueError("用户编号必须为1到40个英文字母、数字、下划线或连字符")
    if not SESSION_NAME_PATTERN.fullmatch(session_name):
        raise ValueError("会话名必须为1到64个英文字母、数字、下划线或连字符")
    return user_id.lower(), session_name.lower()


def memory_path_for_session(
    session_name: str,
    user_id: str = LOCAL_USER_ID,
    *,
    memory_dir: Path | None = None,
) -> Path:
    """根据用户编号与会话名定位本地 JSON 记忆文件路径。"""
    norm_user, norm_session = validate_session_key(user_id, session_name)
    filename = "session.json" if norm_session == "default" else f"session-{norm_session}.json"
    base_dir = memory_dir if memory_dir is not None else PROJECT_ROOT / "memory_data"
    if norm_user != LOCAL_USER_ID:
        base_dir = base_dir / f"user-{norm_user}"
    return base_dir / filename


def load_mysql_config(env_path: str | Path | None = None) -> dict[str, Any] | None:
    """读取 MySQL 配置；未填写 MYSQL_HOST 时返回 None（自动回退本地 JSON）。"""
    if env_path is not None:
        target_env = Path(env_path)
        values = dotenv_values(target_env) if target_env.exists() else {}
        get_val = lambda key, default="": (values.get(key) or default)
    else:
        target_env = PROJECT_ROOT / ".env"
        if target_env.exists():
            load_dotenv(target_env, override=False)
        get_val = lambda key, default="": os.getenv(key, default)

    host = str(get_val("MYSQL_HOST", "")).strip()
    if not host:
        return None

    port_raw = str(get_val("MYSQL_PORT", "3306")).strip() or "3306"
    try:
        port = int(port_raw)
    except ValueError as error:
        raise ValueError(f"MYSQL_PORT 必须是整数，当前值为：{port_raw}") from error

    user = str(get_val("MYSQL_USER", "root")).strip() or "root"
    password = str(get_val("MYSQL_PASSWORD", ""))
    database = str(get_val("MYSQL_DATABASE", "campuscare")).strip() or "campuscare"
    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "database": database,
    }


class JsonSessionStore:
    """基于本地 JSON 文件的会话存储（零外部依赖，默认模式）。"""

    backend_name = "json"

    def __init__(self, memory_dir: Path | None = None) -> None:
        self.memory_dir = memory_dir if memory_dir is not None else (PROJECT_ROOT / "memory_data")

    def init_schema(self) -> None:
        """JSON 模式无需建表。"""

    def path_for(self, user_id: str, session_name: str) -> Path:
        return memory_path_for_session(session_name, user_id, memory_dir=self.memory_dir)

    def load(self, user_id: str, session_name: str) -> dict[str, Any]:
        return load_memory(self.path_for(user_id, session_name))

    def save(
        self,
        user_id: str,
        session_name: str,
        history: list[dict[str, str]],
        summary: str,
        *,
        conversation_state: dict[str, Any] | None = None,
    ) -> None:
        save_memory(
            self.path_for(user_id, session_name),
            history,
            summary,
            conversation_state=conversation_state,
        )

    def reset(self, user_id: str, session_name: str) -> None:
        self.save(user_id, session_name, [], "", conversation_state={})

    def list_sessions(self, user_id: str) -> list[dict[str, Any]]:
        """列出该用户在本地 JSON 目录下的全部历史会话，按更新时间倒序排列。"""
        norm_user, _ = validate_session_key(user_id, "default")
        target_dir = self.memory_dir if norm_user == LOCAL_USER_ID else (self.memory_dir / f"user-{norm_user}")
        if not target_dir.exists():
            return []

        items: list[tuple[float, dict[str, Any]]] = []
        for path in target_dir.glob("session*.json"):
            if path.name == "session.json":
                sess_name = "default"
            elif path.name.startswith("session-") and path.name.endswith(".json"):
                sess_name = path.name[len("session-"):-len(".json")]
            else:
                continue
            try:
                data = load_memory(path)
                mtime = path.stat().st_mtime
            except (OSError, ValueError):
                continue
            history = data.get("history", [])
            summary = data.get("summary", "")
            preview = ""
            if history:
                preview = history[-1].get("content", "")[:40]
            elif summary:
                preview = summary[:40]
            items.append((
                mtime,
                {
                    "session_name": sess_name,
                    "msg_count": len(history),
                    "turns": len(history) // 2,
                    "updated_at": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "preview": preview,
                },
            ))
        items.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in items]


class MySQLSessionStore:
    """基于 MySQL 的会话存储：sessions 表存摘要与业务状态，messages 表存对话历史。"""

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
        """幂等创建 sessions 与 messages 两张表（已存在则跳过）。"""
        conn = self._connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        user_id VARCHAR(40) NOT NULL,
                        session_name VARCHAR(64) NOT NULL,
                        summary TEXT NOT NULL,
                        conversation_state JSON NOT NULL,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                        PRIMARY KEY (user_id, session_name)
                    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                    """
                )
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS messages (
                        id BIGINT AUTO_INCREMENT PRIMARY KEY,
                        user_id VARCHAR(40) NOT NULL,
                        session_name VARCHAR(64) NOT NULL,
                        seq INT NOT NULL,
                        role VARCHAR(16) NOT NULL,
                        content MEDIUMTEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        INDEX idx_user_session_seq (user_id, session_name, seq)
                    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                    """
                )
            conn.commit()
        finally:
            conn.close()

    def load(self, user_id: str, session_name: str) -> dict[str, Any]:
        """从 MySQL 读取指定会话的历史消息、摘要和业务状态；不存在则返回空结构。"""
        norm_user, norm_session = validate_session_key(user_id, session_name)
        conn = self._connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT summary, conversation_state
                    FROM sessions
                    WHERE user_id = %s AND session_name = %s
                    """,
                    (norm_user, norm_session),
                )
                session_row = cursor.fetchone()
                if session_row is None:
                    return {"history": [], "summary": "", "conversation_state": {}}

                cursor.execute(
                    """
                    SELECT role, content
                    FROM messages
                    WHERE user_id = %s AND session_name = %s
                    ORDER BY seq ASC, id ASC
                    """,
                    (norm_user, norm_session),
                )
                message_rows = cursor.fetchall()
        finally:
            conn.close()

        summary = session_row.get("summary") or ""
        raw_state = session_row.get("conversation_state")
        if isinstance(raw_state, str):
            state = json.loads(raw_state) if raw_state.strip() else {}
        elif isinstance(raw_state, dict):
            state = raw_state
        else:
            state = {}

        history = [
            {"role": row["role"], "content": row["content"]}
            for row in message_rows
        ]
        return {"history": history, "summary": summary, "conversation_state": state}

    def save(
        self,
        user_id: str,
        session_name: str,
        history: list[dict[str, str]],
        summary: str,
        *,
        conversation_state: dict[str, Any] | None = None,
    ) -> None:
        """在单个事务内原子保存会话摘要、业务状态与当前消息列表。"""
        norm_user, norm_session = validate_session_key(user_id, session_name)
        state_json = json.dumps(conversation_state or {}, ensure_ascii=False)
        conn = self._connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO sessions (user_id, session_name, summary, conversation_state)
                    VALUES (%s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        summary = VALUES(summary),
                        conversation_state = VALUES(conversation_state)
                    """,
                    (norm_user, norm_session, summary, state_json),
                )
                cursor.execute(
                    """
                    DELETE FROM messages
                    WHERE user_id = %s AND session_name = %s
                    """,
                    (norm_user, norm_session),
                )
                if history:
                    cursor.executemany(
                        """
                        INSERT INTO messages (user_id, session_name, seq, role, content)
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        [
                            (norm_user, norm_session, index, item["role"], item["content"])
                            for index, item in enumerate(history)
                        ],
                    )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def reset(self, user_id: str, session_name: str) -> None:
        """清空指定会话的近期历史、摘要和业务状态。"""
        self.save(user_id, session_name, [], "", conversation_state={})

    def list_sessions(self, user_id: str) -> list[dict[str, Any]]:
        """使用 LEFT JOIN + GROUP BY 列出该用户的全部历史会话，按更新时间倒序排列。"""
        norm_user, _ = validate_session_key(user_id, "default")
        conn = self._connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        s.session_name,
                        s.summary,
                        s.updated_at,
                        COUNT(m.id) AS msg_count
                    FROM sessions s
                    LEFT JOIN messages m
                        ON s.user_id = m.user_id AND s.session_name = m.session_name
                    WHERE s.user_id = %s
                    GROUP BY s.session_name, s.summary, s.updated_at
                    ORDER BY s.updated_at DESC
                    """,
                    (norm_user,),
                )
                rows = cursor.fetchall()
        finally:
            conn.close()

        result: list[dict[str, Any]] = []
        for row in rows:
            msg_count = int(row.get("msg_count") or 0)
            updated_at = row.get("updated_at")
            updated_str = (
                updated_at.strftime("%Y-%m-%d %H:%M:%S")
                if hasattr(updated_at, "strftime")
                else str(updated_at or "")
            )
            summary = row.get("summary") or ""
            result.append({
                "session_name": row["session_name"],
                "msg_count": msg_count,
                "turns": msg_count // 2,
                "updated_at": updated_str,
                "preview": summary[:40],
            })
        return result


def create_session_store(
    *,
    memory_dir: Path | None = None,
    mysql_config: dict[str, Any] | None = None,
) -> JsonSessionStore | MySQLSessionStore:
    """根据配置创建 MySQL 或本地 JSON 会话存储。"""
    if mysql_config is not None:
        return MySQLSessionStore(mysql_config)
    return JsonSessionStore(memory_dir=memory_dir)
