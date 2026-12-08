"""CampusCare FastAPI 服务入口：提供健康咨询对话、会话管理、健康画像与运维接口。"""
from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from campuscare.cache.redis_store import RateLimitExceededError
from campuscare.service import (
    CampusCareService,
    LOCAL_USER_ID,
    SESSION_NAME_PATTERN,
    USER_ID_PATTERN,
)

AUTH_COOKIE_NAME = "campuscare_token"
AUTH_COOKIE_MAX_AGE = 7 * 24 * 3600


class AuthCredentials(BaseModel):
    username: str = Field(
        ...,
        pattern=USER_ID_PATTERN.pattern,
        description="用户名（1-40位字母、数字、下划线或连字符）",
    )
    password: str = Field(..., min_length=4, max_length=128, description="密码（4-128位）")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=12000, description="用户消息内容")
    user_id: str = Field(
        default=LOCAL_USER_ID,
        pattern=USER_ID_PATTERN.pattern,
        description="用户编号（1-40位字母、数字、下划线或连字符）",
    )
    session_name: str = Field(
        default="default",
        pattern=SESSION_NAME_PATTERN.pattern,
        description="会话名（1-64位字母、数字、下划线或连字符）",
    )


class ChatResponse(BaseModel):
    status: str
    content: str
    user_id: str
    session_name: str
    intent: str | None = None
    entities: dict[str, Any] = Field(default_factory=dict)
    primary_agent: str | None = None
    supporting_agents: list[str] = Field(default_factory=list)
    routing_reason: str | None = None
    routing_confidence: float | None = None
    escalated: bool = False
    partial_reason: str | None = None
    tools_used: list[str] = Field(default_factory=list)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    removed_invalid_citations: list[str] = Field(default_factory=list)
    composition_source: str | None = None
    elapsed_ms: float
    history_turns: int


def create_app(service: CampusCareService | None = None) -> FastAPI:
    """创建 FastAPI 应用实例，支持在测试中注入自定义 CampusCareService。"""
    svc = service if service is not None else CampusCareService()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await svc.startup()
        try:
            yield
        finally:
            await svc.shutdown()

    app = FastAPI(
        title="CampusCare API",
        description="校园日常身体不适、用药安全、校医院就医与心理危机兜底的多角色健康求助 Agent HTTP 接口",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.service = svc

    web_dir = Path(__file__).resolve().parent / "web"
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @app.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            return FileResponse(web_dir / "index.html")

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, Any]:
        return svc.health()

    def _extract_token(request: Request) -> str | None:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            return auth_header[7:].strip() or None
        return request.cookies.get(AUTH_COOKIE_NAME)

    async def _verify_user_scope(request: Request, target_user_id: str) -> str:
        """若请求携带有效登录态，则强制校验只能操作自己的数据，防越权访问。"""
        token = _extract_token(request)
        if token:
            authed_user = await svc.get_user_by_token(token)
            if authed_user is None:
                raise HTTPException(status_code=401, detail="登录状态已过期，请重新登录")
            if authed_user != target_user_id.lower():
                raise HTTPException(status_code=403, detail="无权访问其他用户的数据")
            return authed_user
        return target_user_id

    @app.post("/api/v1/auth/register", tags=["auth"])
    async def register(payload: AuthCredentials, response: Response) -> dict[str, Any]:
        try:
            result = await svc.register_user(payload.username, payload.password)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        response.set_cookie(
            key=AUTH_COOKIE_NAME,
            value=result["token"],
            max_age=AUTH_COOKIE_MAX_AGE,
            httponly=True,
            samesite="lax",
        )
        return result

    @app.post("/api/v1/auth/login", tags=["auth"])
    async def login(payload: AuthCredentials, response: Response) -> dict[str, Any]:
        try:
            result = await svc.login_user(payload.username, payload.password)
        except PermissionError as error:
            raise HTTPException(status_code=401, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        response.set_cookie(
            key=AUTH_COOKIE_NAME,
            value=result["token"],
            max_age=AUTH_COOKIE_MAX_AGE,
            httponly=True,
            samesite="lax",
        )
        return result

    @app.post("/api/v1/auth/logout", tags=["auth"])
    async def logout(request: Request, response: Response) -> dict[str, Any]:
        token = _extract_token(request)
        result = await svc.logout_user(token)
        response.delete_cookie(key=AUTH_COOKIE_NAME)
        return result

    @app.get("/api/v1/auth/me", tags=["auth"])
    async def auth_me(request: Request) -> dict[str, Any]:
        token = _extract_token(request)
        user_id = await svc.get_user_by_token(token)
        return {"authenticated": user_id is not None, "user_id": user_id}

    @app.get("/api/v1/users/{user_id}/sessions", tags=["session"])
    async def list_user_sessions(user_id: str, request: Request) -> dict[str, Any]:
        try:
            effective_user = await _verify_user_scope(request, user_id)
            return await svc.list_user_sessions(user_id=effective_user)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/api/v1/chat", response_model=ChatResponse, tags=["chat"])
    async def chat(payload: ChatRequest, request: Request) -> dict[str, Any]:
        try:
            effective_user = await _verify_user_scope(request, payload.user_id)
            return await svc.chat(
                payload.message,
                user_id=effective_user,
                session_name=payload.session_name,
            )
        except RateLimitExceededError as error:
            raise HTTPException(
                status_code=429,
                detail=str(error),
                headers={"Retry-After": str(error.retry_after_seconds)},
            ) from error
        except TimeoutError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/api/v1/chat/stream", tags=["chat"])
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        effective_user = await _verify_user_scope(request, payload.user_id)

        async def event_generator():
            try:
                async for item in svc.chat_stream(
                    payload.message,
                    user_id=effective_user,
                    session_name=payload.session_name,
                ):
                    event_name = item["event"]
                    data_json = json.dumps(item["data"], ensure_ascii=False)
                    yield f"event: {event_name}\ndata: {data_json}\n\n"
            except RateLimitExceededError as error:
                err_json = json.dumps(
                    {"status_code": 429, "detail": str(error), "retry_after": error.retry_after_seconds},
                    ensure_ascii=False,
                )
                yield f"event: error\ndata: {err_json}\n\n"
            except (ValueError, TimeoutError, RuntimeError) as error:
                err_json = json.dumps({"status_code": 400, "detail": str(error)}, ensure_ascii=False)
                yield f"event: error\ndata: {err_json}\n\n"
            except Exception as error:
                err_json = json.dumps(
                    {"status_code": 500, "detail": f"服务端处理异常: {type(error).__name__}"},
                    ensure_ascii=False,
                )
                yield f"event: error\ndata: {err_json}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/v1/sessions/{session_name}/history", tags=["session"])
    async def get_session_history(
        session_name: str,
        request: Request,
        user_id: str = Query(default=LOCAL_USER_ID, pattern=USER_ID_PATTERN.pattern),
    ) -> dict[str, Any]:
        try:
            effective_user = await _verify_user_scope(request, user_id)
            return await svc.get_session_history(user_id=effective_user, session_name=session_name)
        except TimeoutError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/api/v1/sessions/{session_name}/reset", tags=["session"])
    async def reset_session(
        session_name: str,
        user_id: str = Query(default=LOCAL_USER_ID, pattern=USER_ID_PATTERN.pattern),
    ) -> dict[str, Any]:
        try:
            return await svc.reset_session(user_id=user_id, session_name=session_name)
        except RateLimitExceededError as error:
            raise HTTPException(
                status_code=429,
                detail=str(error),
                headers={"Retry-After": str(error.retry_after_seconds)},
            ) from error
        except TimeoutError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.get("/api/v1/users/{user_id}/profile", tags=["memory"])
    async def get_profile(user_id: str) -> dict[str, Any]:
        try:
            return await svc.get_profile(user_id=user_id)
        except RateLimitExceededError as error:
            raise HTTPException(
                status_code=429,
                detail=str(error),
                headers={"Retry-After": str(error.retry_after_seconds)},
            ) from error
        except TimeoutError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.delete("/api/v1/users/{user_id}/profile", tags=["memory"])
    async def clear_profile(user_id: str) -> dict[str, Any]:
        try:
            return await svc.clear_profile(user_id=user_id)
        except RateLimitExceededError as error:
            raise HTTPException(
                status_code=429,
                detail=str(error),
                headers={"Retry-After": str(error.retry_after_seconds)},
            ) from error
        except TimeoutError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.delete("/api/v1/users/{user_id}/episodes", tags=["memory"])
    async def clear_episodes(user_id: str) -> dict[str, Any]:
        try:
            return await svc.clear_episodes(user_id=user_id)
        except RateLimitExceededError as error:
            raise HTTPException(
                status_code=429,
                detail=str(error),
                headers={"Retry-After": str(error.retry_after_seconds)},
            ) from error
        except TimeoutError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.get("/api/v1/skills", tags=["admin"])
    async def list_skills() -> dict[str, Any]:
        try:
            items = svc.list_skills()
            return {"count": len(items), "skills": items}
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/api/v1/skills/reload", tags=["admin"])
    async def reload_skills() -> dict[str, Any]:
        try:
            return await svc.reload_skills()
        except OSError as error:
            raise HTTPException(status_code=500, detail=f"技能重载失败: {type(error).__name__}") from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/api/v1/knowledge/reload", tags=["admin"])
    async def reload_knowledge() -> dict[str, Any]:
        try:
            return await svc.reload_knowledge()
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=500, detail=f"知识库重载失败: {type(error).__name__}") from error

    @app.get("/api/v1/stats", tags=["admin"])
    async def get_stats() -> dict[str, Any]:
        try:
            return svc.get_stats()
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    return app


app = create_app()
