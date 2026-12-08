"""可热加载业务技能系统：读取 Markdown/JSON 技能定义并按角色与关键词动态注入提示词。"""
import json
from pathlib import Path


def parse_markdown_skill(text: str, default_name: str) -> dict:
    """解析带 YAML 头部的 SKILL.md 文件，返回标准技能字典。"""
    lines = text.lstrip().splitlines()
    metadata = {}
    body = text.strip()
    if lines and lines[0].strip() == "---":
        for index, line in enumerate(lines[1:], start=1):
            if line.strip() == "---":
                body = "\n".join(lines[index + 1:]).strip()
                break
            if ":" in line:
                key, value = line.split(":", 1)
                metadata[key.strip()] = value.strip().strip("\"'")
        else:
            raise ValueError("技能头部缺少结束标记")

    headings = [line.lstrip("#").strip() for line in body.splitlines() if line.startswith("#")]
    name = metadata.get("name") or (headings[0] if headings else default_name)
    body_lines = body.splitlines()
    if body_lines and body_lines[0].startswith("#") and body_lines[0].lstrip("#").strip() == name:
        body = "\n".join(body_lines[1:]).strip()
    return {
        "name": name,
        "description": metadata.get("description", ""),
        "agents": [value.strip() for value in metadata.get("agents", "").split(",") if value.strip()],
        "keywords": [value.strip() for value in metadata.get("keywords", "").split(",") if value.strip()],
        "enabled": metadata.get("enabled", "true").lower() not in {"0", "false", "no", "off", "disabled"},
        "content": body,
    }


def load_skill_file(path: str | Path) -> dict:
    """加载并校验单个 Markdown 或 JSON 技能文件。"""
    skill_path = Path(path)
    text = skill_path.read_text(encoding="utf-8")
    if skill_path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        default_name = skill_path.parent.name if skill_path.name == "SKILL.md" else skill_path.stem
        data = parse_markdown_skill(text, default_name)
    if not isinstance(data, dict):
        raise ValueError("技能文件必须是JSON对象")

    name = data.get("name", skill_path.stem)
    description = data.get("description", "")
    content = data.get("content", "")
    agents = data.get("agents", [])
    keywords = data.get("keywords", [])
    enabled = data.get("enabled", True)

    if not isinstance(name, str) or not name.strip():
        raise ValueError("技能名称必须是非空字符串")
    if not isinstance(description, str):
        raise ValueError("技能描述必须是字符串")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("技能内容必须是非空字符串")
    for values in (agents, keywords):
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ValueError("适用角色和关键词必须是非空字符串组成的列表")
    if not isinstance(enabled, bool):
        raise ValueError("enabled必须是布尔值")

    return {
        "name": name.strip(),
        "description": description,
        "content": content.strip(),
        "agents": [agent.strip().lower() for agent in agents],
        "keywords": [keyword.strip() for keyword in keywords],
        "enabled": enabled,
        "path": str(skill_path),
    }


def matches_skill(skill: dict, message: str, agent_type: str) -> bool:
    """判断技能是否启用、匹配当前角色且命中触发关键词。"""
    if not skill["enabled"]:
        return False
    if skill["agents"] and agent_type.lower() not in skill["agents"]:
        return False
    if not skill["keywords"]:
        return True

    lowered_message = message.lower()
    return any(keyword.lower() in lowered_message for keyword in skill["keywords"])


def load_skills(directory: str | Path) -> list[dict]:
    """递归加载技能目录下所有合法技能文件（损坏文件打印提示并跳过）。"""
    skills_path = Path(directory)
    if not skills_path.exists():
        return []
    if not skills_path.is_dir():
        raise NotADirectoryError("技能路径必须是文件夹")

    skills = []
    for path in sorted(skills_path.rglob("*")):
        if (
            not path.is_file()
            or path.name.startswith(".")
            or path.name.upper() == "README.MD"
            or path.suffix.lower() not in {".json", ".md", ".txt"}
        ):
            continue
        try:
            skills.append(load_skill_file(path))
        except (OSError, ValueError) as error:
            print("跳过无法加载的技能文件：", path.name, "错误类型：", type(error).__name__)
    return skills


def build_skill_prompt(
    skills: list, message: str, agent_type: str, max_chars: int = 5000
) -> str:
    """按单技能 3200 字符、总预算 5000 字符拼装当前请求命中的业务技能提示词。"""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars必须是正整数")

    prefix = (
        "以下是本次匹配的业务技能说明，用于补充当前角色的处理流程。"
        "技能不改变角色职责或工具权限；与系统角色要求冲突时，以系统角色要求为准。\n\n"
    )
    blocks = []
    remaining = max_chars
    for skill in skills:
        if not matches_skill(skill, message, agent_type):
            continue

        body = skill["content"].strip()
        if len(body) > 3200:
            body = body[:3200].rstrip() + "\n..."

        block = f"### {skill['name']}\n"
        if skill["description"]:
            block += "说明：" + skill["description"] + "\n"
        block += body

        if len(block) > remaining:
            block = block[:remaining].rstrip() + "\n..."
        blocks.append(block)
        remaining -= len(block)
        if remaining <= 0:
            break

    if not blocks:
        return ""
    return prefix + "\n\n".join(blocks)
