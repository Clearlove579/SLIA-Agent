"""
Skill 接口模块 — 定义 Skill 的抽象基类和装饰器。

方便从网上/本地导入新的 skill，并自动注册为 LangChain tool，
无缝集成到现有的 LangGraph Agent 工作流中。

使用方式:
    # 方式1: 装饰器 (推荐)
    from skill_interface import skill

    @skill(
        name="translate_text",
        description="将文本翻译为目标语言",
        source="https://example.com/skills/translate.py",
        version="1.0.0",
    )
    def translate_text(text: str, target_lang: str = "zh") -> str:
        ...

    # 方式2: 继承 BaseSkill 类
    from skill_interface import BaseSkill

    class MySkill(BaseSkill):
        name = "my_skill"
        description = "我的自定义 skill"
        ...
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

# Lazy import: 只在转换时加载，确保 skill 接口本身不依赖 langchain
_langchain_tool = None


def _get_langchain_tool():
    """延迟导入 langchain tool，确保 skill 接口可以不依赖 langchain 独立使用。"""
    global _langchain_tool
    if _langchain_tool is None:
        from langchain_core.tools import tool as _langchain_tool
    return _langchain_tool

# ============================================
# Skill 元数据
# ============================================


@dataclass
class SkillMeta:
    """Skill 的元数据信息。"""

    name: str
    description: str
    version: str = "0.1.0"
    author: str = "unknown"
    source: str = ""  # URL 或文件路径，记录 skill 来源
    tags: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    config_schema: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "author": self.author,
            "source": self.source,
            "tags": self.tags,
            "dependencies": self.dependencies,
        }

    def fingerprint(self) -> str:
        """生成 skill 的指纹，用于去重和版本校验。"""
        raw = f"{self.name}|{self.version}|{self.source}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ============================================
# BaseSkill — 抽象基类
# ============================================


class BaseSkill:
    """Skill 抽象基类。

    所有 skill 必须继承此类，或使用 @skill 装饰器创建。

    子类需要提供:
        - name: str          — 唯一名称
        - description: str   — 功能描述 (给 LLM 看的 tool description)
        - execute(...)       — 核心执行逻辑
    """

    name: str = ""
    description: str = ""
    version: str = "0.1.0"
    author: str = "unknown"
    source: str = ""
    tags: list[str] = []
    dependencies: list[str] = []
    config: dict[str, Any] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """子类注册时自动校验必填字段。"""
        super().__init_subclass__(**kwargs)
        if not cls.name:
            raise TypeError(f"Skill {cls.__name__} 必须定义 'name' 类属性")
        if not cls.description:
            raise TypeError(f"Skill {cls.__name__} 必须定义 'description' 类属性")

    @property
    def meta(self) -> SkillMeta:
        """返回 skill 的元数据。"""
        return SkillMeta(
            name=self.name,
            description=self.description,
            version=self.version,
            author=self.author,
            source=self.source,
            tags=self.tags,
            dependencies=self.dependencies,
        )

    def execute(self, *args: Any, **kwargs: Any) -> str:
        """核心执行方法，子类必须实现。"""
        raise NotImplementedError(
            f"Skill '{self.name}' 必须实现 execute() 方法"
        )

    def setup(self) -> None:
        """可选的生命周期钩子：skill 被加载时调用 (如初始化连接、下载模型)。"""
        pass

    def teardown(self) -> None:
        """可选的生命周期钩子：skill 被卸载时调用 (如关闭连接、释放资源)。"""
        pass

    def to_langchain_tool(self) -> Any:
        """将 skill 转换为 LangChain tool，可直接被 agent 调用。

        这是 skill 集成到现有 Agent 工作流的关键桥梁。
        """
        skill_instance = self

        # 动态创建包装函数，保留原始签名和文档
        sig = inspect.signature(self.execute)
        params = list(sig.parameters.values())
        # 去掉 self 参数
        params = [p for p in params if p.name != "self"]

        def _wrapper(*args: Any, **kwargs: Any) -> str:
            return skill_instance.execute(*args, **kwargs)

        _wrapper.__name__ = self.name
        _wrapper.__doc__ = self.description
        _wrapper.__signature__ = sig.replace(parameters=params)
        _wrapper.__annotations__ = {
            k: v
            for k, v in self.execute.__annotations__.items()
            if k != "return"
        }

        return _get_langchain_tool()(_wrapper)

    def __repr__(self) -> str:
        return (
            f"<Skill name='{self.name}' version='{self.version}' "
            f"source='{self.source or 'local'}'>"
        )


# ============================================
# @skill 装饰器 — 快速创建 Skill
# ============================================


def skill(
    name: str,
    description: str,
    *,
    version: str = "0.1.0",
    author: str = "unknown",
    source: str = "",
    tags: Optional[list[str]] = None,
    dependencies: Optional[list[str]] = None,
    config: Optional[dict[str, Any]] = None,
) -> Callable[[Callable[..., str]], BaseSkill]:
    """装饰器：将普通函数快速包装为 Skill。

    使用示例:
        @skill(
            name="arxiv_search",
            description="在 arXiv 上搜索论文，返回标题和摘要列表",
            source="https://github.com/example/arxiv-skill",
            version="1.0.0",
            tags=["research", "paper"],
        )
        def arxiv_search(query: str, max_results: int = 5) -> str:
            ...

    装饰后的函数可以直接被 SkillRegistry 注册，并自动转为 LangChain tool。
    """
    tags = tags or []
    dependencies = dependencies or []
    config = config or {}

    def decorator(func: Callable[..., str]) -> BaseSkill:
        # 动态创建 Skill 子类
        skill_cls = type(
            f"Skill_{name}",
            (BaseSkill,),
            {
                "name": name,
                "description": description,
                "version": version,
                "author": author,
                "source": source,
                "tags": tags,
                "dependencies": dependencies,
                "config": config,
                "execute": staticmethod(func),
            },
        )
        return skill_cls()

    return decorator


# ============================================
# 工具函数：从远程 URL 加载 Skill
# ============================================


def load_skill_from_url(
    url: str,
    skill_name: Optional[str] = None,
    cache_dir: str = "./.skill_cache",
) -> BaseSkill:
    """从远程 URL 下载并加载一个 skill 模块。

    URL 指向的 Python 文件必须导出至少一个 BaseSkill 子类实例。

    示例:
        skill = load_skill_from_url(
            "https://raw.githubusercontent.com/.../skills/translate.py"
        )
        registry.register(skill)

    Args:
        url: skill Python 文件的 URL
        skill_name: 期望的 skill 名称 (可选，用于验证)
        cache_dir: 本地缓存目录

    Returns:
        加载好的 BaseSkill 实例
    """
    os.makedirs(cache_dir, exist_ok=True)

    # 生成本地缓存路径
    url_hash = hashlib.sha256(url.encode()).hexdigest()[:16]
    local_path = os.path.join(cache_dir, f"{url_hash}.py")

    # 下载文件
    req = urllib.request.Request(url, headers={"User-Agent": "paper-agent/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        code = resp.read().decode("utf-8")

    with open(local_path, "w", encoding="utf-8") as f:
        f.write(code)

    # 动态导入
    return _import_skill_from_file(local_path, skill_name)


def load_skill_from_file(
    file_path: str,
    skill_name: Optional[str] = None,
) -> BaseSkill:
    """从本地 Python 文件加载单个 skill。

    Args:
        file_path: Python 文件路径
        skill_name: 期望的 skill 名称 (可选)

    Returns:
        BaseSkill 实例
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Skill 文件不存在: {file_path}")
    return _import_skill_from_file(file_path, skill_name)


def load_skills_from_file(
    file_path: str,
) -> list[BaseSkill]:
    """从本地 Python 文件加载所有 skill（一个文件可导出多个 skill）。

    Args:
        file_path: Python 文件路径

    Returns:
        BaseSkill 实例列表
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Skill 文件不存在: {file_path}")
    return _import_skills_from_file(file_path)


def _import_skills_from_file(
    file_path: str,
    skill_name: Optional[str] = None,
) -> list[BaseSkill]:
    """动态导入 Python 文件并提取所有 BaseSkill 实例。"""
    mod_name = f"_skill_{hashlib.sha256(file_path.encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 skill 模块: {file_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)

    # 查找模块中的所有 BaseSkill 实例
    skills: list[BaseSkill] = []
    for attr_name in dir(module):
        obj = getattr(module, attr_name)
        if isinstance(obj, BaseSkill):
            if skill_name and obj.name != skill_name:
                continue
            # 自动记录来源
            if not obj.source:
                obj.source = file_path
            skills.append(obj)

    if not skills:
        raise ValueError(
            f"在文件 {file_path} 中未找到 BaseSkill 实例。"
            f"请确保文件导出一个 BaseSkill 子类实例。"
        )

    return skills


def _import_skill_from_file(
    file_path: str,
    skill_name: Optional[str] = None,
) -> BaseSkill:
    """动态导入 Python 文件并提取单个 BaseSkill 实例。"""
    skills = _import_skills_from_file(file_path, skill_name)
    return skills[0]


# ============================================
# 工具函数：从配置注册 Skill
# ============================================


def load_skills_from_config(config_path: str) -> list[BaseSkill]:
    """从 JSON 配置文件批量加载 skill。

    config.json 格式:
    {
        "skills": [
            {
                "type": "url",
                "url": "https://...",
                "name": "optional_name"
            },
            {
                "type": "local",
                "path": "./skills/my_skill.py",
                "name": "optional_name"
            }
        ]
    }

    Args:
        config_path: JSON 配置文件路径

    Returns:
        加载成功的 BaseSkill 列表
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    skills: list[BaseSkill] = []
    for entry in config.get("skills", []):
        try:
            stype = entry.get("type", "local")
            if stype == "url":
                s = load_skill_from_url(entry["url"], entry.get("name"))
            elif stype == "local":
                s = load_skill_from_file(entry["path"], entry.get("name"))
            else:
                print(f"⚠️ 未知 skill 类型: {stype}，跳过")
                continue
            skills.append(s)
            print(f"✅ 从配置加载 skill: {s.name}")
        except Exception as e:
            print(f"❌ 加载 skill 失败 ({entry}): {e}")

    return skills
