"""模型配置读取与异步客户端工厂。"""
import os
from pathlib import Path

from dotenv import load_dotenv

from campuscare import PROJECT_ROOT


def load_model_config(env_path: str | Path | None = None) -> dict:
    """读取项目根目录 .env 并返回模型凭证与端点配置（不打印任何密钥）。"""
    target_env = Path(env_path) if env_path is not None else (PROJECT_ROOT / ".env")
    load_dotenv(target_env, override=True)

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    model = os.getenv("ANTHROPIC_MODEL", "").strip()
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()

    if not api_key:
        raise ValueError("请在 .env 中填写 ANTHROPIC_API_KEY")
    if not model:
        raise ValueError("请在 .env 中填写 ANTHROPIC_MODEL")

    return {
        "api_key": api_key,
        "model": model,
        "base_url": base_url or None,
    }


def create_model_client(config: dict):
    """根据配置创建 AsyncAnthropic 客户端实例（创建阶段不发起网络请求）。"""
    from anthropic import AsyncAnthropic

    client_options = {"api_key": config["api_key"]}
    if config.get("base_url"):
        client_options["base_url"] = config["base_url"]
    return AsyncAnthropic(**client_options)
