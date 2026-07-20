"""
Skill 注册中心 — 管理 skill 的注册、发现、加载和卸载。

核心职责:
    1. 维护已注册 skill 的集中索引
    2. 自动发现 skills/ 目录下的本地 skill
    3. 支持从 URL/文件/config 动态加载 skill
    4. 提供统一的 "全部 skill → LangChain tools" 转换接口
    5. 与 skill_interface.py 配合，实现从网上下载并注册 skill 的完整流程
"""

from __future__ import annotations

import importlib
import os
import pkgutil
from typing import Any, Optional

from skill_interface import (
    BaseSkill,
    SkillMeta,
    load_skill_from_file,
    load_skill_from_url,
    load_skills_from_config,
    load_skills_from_file,
)


class SkillRegistry:
    """Skill 注册中心 (单例模式)。

    全局唯一实例，统一管理所有 skill 的生命周期。

    使用方式:
        registry = SkillRegistry()

        # 从本地文件加载
        registry.load_from_file("./skills/my_skill.py")

        # 从 URL 加载
        registry.load_from_url("https://example.com/skills/translate.py")

        # 从配置文件批量加载
        registry.load_from_config("./skills_config.json")

        # 自动发现 skills/ 目录
        registry.auto_discover("./skills")

        # 获取所有 LangChain tools (直接喂给 agent)
        tools = registry.get_all_tools()

        # 获取特定 skill
        skill = registry.get("my_skill")
    """

    _instance: Optional["SkillRegistry"] = None

    def __new__(cls) -> "SkillRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._skills: dict[str, BaseSkill] = {}
            cls._instance._initialized = False
        return cls._instance

    # ==========================================
    # 基础操作
    # ==========================================

    def register(self, skill: BaseSkill) -> None:
        """注册一个 skill 实例。

        Args:
            skill: BaseSkill 实例

        Raises:
            ValueError: 如果同名 skill 已存在
        """
        if skill.name in self._skills:
            existing = self._skills[skill.name]
            # 版本相同则跳过，版本不同则更新
            if existing.meta.fingerprint() == skill.meta.fingerprint():
                print(f"⏭️  Skill '{skill.name}' 已注册 (同版本)，跳过")
                return
            print(
                f"🔄 更新 Skill '{skill.name}': "
                f"{existing.version} → {skill.version}"
            )
            existing.teardown()

        try:
            skill.setup()
        except Exception as e:
            print(f"⚠️ Skill '{skill.name}' setup() 失败: {e}")

        self._skills[skill.name] = skill
        print(f"✅ 注册 Skill: {skill.name} v{skill.version}")

    def unregister(self, name: str) -> Optional[BaseSkill]:
        """注销一个 skill。

        Args:
            name: skill 名称

        Returns:
            被移除的 skill 实例，不存在则返回 None
        """
        skill = self._skills.pop(name, None)
        if skill:
            try:
                skill.teardown()
            except Exception as e:
                print(f"⚠️ Skill '{name}' teardown() 失败: {e}")
            print(f"🗑️  注销 Skill: {name}")
        return skill

    def get(self, name: str) -> Optional[BaseSkill]:
        """按名称获取 skill 实例。"""
        return self._skills.get(name)

    def list_all(self) -> list[SkillMeta]:
        """列出所有已注册 skill 的元数据。"""
        return [s.meta for s in self._skills.values()]

    def list_by_tag(self, tag: str) -> list[SkillMeta]:
        """按标签筛选 skill。"""
        return [s.meta for s in self._skills.values() if tag in s.tags]

    def search(self, keyword: str) -> list[SkillMeta]:
        """按关键词搜索 skill (匹配名称和描述)。"""
        kw = keyword.lower()
        return [
            s.meta
            for s in self._skills.values()
            if kw in s.name.lower() or kw in s.description.lower()
        ]

    @property
    def count(self) -> int:
        """已注册 skill 数量。"""
        return len(self._skills)

    # ==========================================
    # 加载方式
    # ==========================================

    def load_from_file(
        self,
        file_path: str,
        skill_name: Optional[str] = None,
    ) -> list[BaseSkill]:
        """从本地 Python 文件加载并注册所有 skill。

        一个文件可以导出多个 skill（如 text_utils.py 同时导出
        word_counter 和 citation_formatter）。

        Args:
            file_path: Python 文件路径
            skill_name: 期望的 skill 名称 (可选，用于筛选)

        Returns:
            加载并注册的 skill 实例列表，失败返回空列表
        """
        try:
            skills = load_skills_from_file(file_path)
            if skill_name:
                skills = [s for s in skills if s.name == skill_name]
                if not skills:
                    print(f"⚠️ 在 {file_path} 中未找到名为 '{skill_name}' 的 skill")
                    return []
            for s in skills:
                self.register(s)
            return skills
        except Exception as e:
            print(f"❌ 从文件加载失败 '{file_path}': {e}")
            return []

    def load_from_url(
        self,
        url: str,
        skill_name: Optional[str] = None,
        cache_dir: str = "./.skill_cache",
    ) -> Optional[BaseSkill]:
        """从远程 URL 下载并注册 skill。

        Args:
            url: skill 的 Python 文件 URL
            skill_name: 期望的 skill 名称 (可选)
            cache_dir: 本地缓存目录

        Returns:
            加载并注册的 skill 实例，失败返回 None
        """
        try:
            skill = load_skill_from_url(url, skill_name, cache_dir=cache_dir)
            self.register(skill)
            return skill
        except Exception as e:
            print(f"❌ 从 URL 加载失败 '{url}': {e}")
            return None

    def load_from_config(self, config_path: str) -> list[BaseSkill]:
        """从 JSON 配置文件批量加载 skill。

        配置文件格式见 skill_interface.load_skills_from_config。
        """
        try:
            skills = load_skills_from_config(config_path)
            for s in skills:
                self.register(s)
            return skills
        except Exception as e:
            print(f"❌ 从配置加载失败 '{config_path}': {e}")
            return []

    def auto_discover(self, skills_dir: str = "./skills") -> list[BaseSkill]:
        """自动发现并加载 skills/ 目录下的所有 skill 模块。

        扫描 skills/ 下的所有 .py 文件 (排除 __init__.py)，
        寻找 BaseSkill 子类实例并自动注册。

        Returns:
            新注册的 skill 列表
        """
        if not os.path.isdir(skills_dir):
            print(f"⚠️ Skills 目录不存在: {skills_dir}")
            return []

        registered: list[BaseSkill] = []

        # 遍历 skills/ 下的所有 Python 文件
        for fname in sorted(os.listdir(skills_dir)):
            if fname.startswith("_") or not fname.endswith(".py"):
                continue

            fpath = os.path.join(skills_dir, fname)
            try:
                skills = self.load_from_file(fpath)
                if skills:
                    registered.extend(skills)
            except Exception as e:
                print(f"⚠️ 自动加载 '{fpath}' 时出错: {e}")

        print(
            f"📦 自动发现完成: 从 '{skills_dir}' 加载了 {len(registered)} 个 skill"
        )
        return registered

    # ==========================================
    # 转换为 LangChain Tools
    # ==========================================

    def get_tool(self, name: str) -> Optional[Any]:
        """获取单个 skill 的 LangChain tool 表示。"""
        skill = self._skills.get(name)
        if skill is None:
            return None
        return skill.to_langchain_tool()

    def get_all_tools(self) -> list[Any]:
        """获取所有已注册 skill 的 LangChain tool 列表。

        这是最重要的方法：返回的 tools 列表可以直接传给
        llm.bind_tools() 或 agent 的工具列表。

        Returns:
            LangChain tool 对象列表
        """
        return [s.to_langchain_tool() for s in self._skills.values()]

    def get_tools_by_tag(self, tag: str) -> list[Any]:
        """按标签获取 LangChain tools。"""
        return [
            s.to_langchain_tool() for s in self._skills.values() if tag in s.tags
        ]

    # ==========================================
    # 状态查看
    # ==========================================

    def print_summary(self) -> str:
        """打印 skill 注册总览。"""
        if not self._skills:
            return "📭 当前没有注册任何 skill。"

        lines = [f"📋 已注册 {len(self._skills)} 个 Skill:"]
        for name, skill in sorted(self._skills.items()):
            src = skill.source or "local"
            if len(src) > 60:
                src = "..." + src[-57:]
            lines.append(
                f"  • {name} v{skill.version}"
                f"  — {skill.description[:60]}"
                f"  [{src}]"
            )
        return "\n".join(lines)


# ============================================
# 全局单例入口
# ============================================

# 全局唯一的注册中心实例
skill_registry = SkillRegistry()


def get_skill_registry() -> SkillRegistry:
    """获取全局唯一的 SkillRegistry 实例。"""
    return skill_registry
