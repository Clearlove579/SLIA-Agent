"""
Nature Skill 加载器 — 解析 manifest.yaml，按轴加载 static fragments 和 references，
组装成完整的 system prompt 供 LLM 使用。

支持两个 skill:
    - nature-polishing: 润色/改写/翻译学术文本到 Nature 级英语
    - nature-writing:   从零起草 Nature 级论文章节

使用方式:
    loader = NatureSkillLoader("nature-polishing")
    prompt = loader.assemble(paper_type="research", section="abstract", language="en")
    # prompt 可直接作为 system message 喂给 LLM
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml


class NatureSkillLoader:
    """加载 Nature skill 的静态/动态内容并组装为 prompt。"""

    def __init__(self, skill_name: str, base_dir: str = "./skills") -> None:
        """
        Args:
            skill_name: "nature-polishing" 或 "nature-writing"
            base_dir: skills 根目录
        """
        self.skill_name = skill_name
        self.skill_dir = Path(base_dir) / skill_name
        self.base_dir = Path(base_dir)
        self._manifest: Optional[dict] = None
        self._cache: dict[str, str] = {}

    # ==========================================
    # 公开 API
    # ==========================================

    def assemble(
        self,
        paper_type: str = "research",
        section: str = "",
        language: str = "en",
        journal: str = "generic",
        load_references: Optional[list[str]] = None,
        include_skill_md: bool = True,
    ) -> str:
        """组装完整的 system prompt。

        Args:
            paper_type: research / methods / hypothesis / algorithmic / review
            section:   abstract / intro / results / discussion / conclusion / title / methods
                       空字符串表示无章节上下文（通用润色）
            language:  en / zh-to-en
            journal:   nature / nat-comms / generic
            load_references: 额外加载的 reference 文件路径列表
            include_skill_md: 是否包含 SKILL.md 路由指令

        Returns:
            组装好的 system prompt 字符串
        """
        self._load_manifest()
        parts: list[str] = []

        # 1. SKILL.md 路由指令
        if include_skill_md:
            skill_md = self._read("SKILL.md")
            if skill_md:
                parts.append(skill_md)
                parts.append("\n---\n## 已加载的写作规则片段\n")

        # 2. always_load 核心文件
        for path in self._manifest.get("always_load", []):
            content = self._resolve_and_read(path)
            if content:
                parts.append(content)

        # 3. 按轴加载 fragments
        axes = self._manifest.get("axes", {})
        axis_values = {
            "paper_type": paper_type,
            "section": section,
            "language": language,
            "journal": journal,
        }

        for axis_name, axis_def in axes.items():
            value = axis_values.get(axis_name, "")
            if not value:
                continue
            values_map = axis_def.get("values", {})
            fragment_path = values_map.get(value)
            if fragment_path:
                content = self._resolve_and_read(fragment_path)
                if content:
                    parts.append(content)
            elif axis_def.get("multi") and isinstance(value, str):
                # section 支持逗号分隔的多个值
                for v in value.split(","):
                    v = v.strip()
                    fp = values_map.get(v)
                    if fp:
                        c = self._resolve_and_read(fp)
                        if c:
                            parts.append(c)

        # 4. 按需加载 references
        if load_references:
            refs = self._manifest.get("references", {}).get("on_demand", [])
            for ref_def in refs:
                ref_path = ref_def.get("path", "")
                if ref_path in load_references:
                    content = self._resolve_and_read(ref_path)
                    if content:
                        parts.append(f"\n## Reference: {ref_path}\n{content}")

        return "\n\n".join(parts)

    def list_references(self) -> list[dict]:
        """列出可用的 reference 及其加载条件。"""
        self._load_manifest()
        return self._manifest.get("references", {}).get("on_demand", [])

    def list_axis_values(self) -> dict:
        """列出所有轴及可选值。"""
        self._load_manifest()
        result = {}
        for axis_name, axis_def in self._manifest.get("axes", {}).items():
            result[axis_name] = {
                "values": list(axis_def.get("values", {}).keys()),
                "default": axis_def.get("default", ""),
                "multi": axis_def.get("multi", False),
            }
        return result

    # ==========================================
    # 内部方法
    # ==========================================

    def _load_manifest(self) -> None:
        if self._manifest is not None:
            return
        manifest_path = self.skill_dir / "manifest.yaml"
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                self._manifest = yaml.safe_load(f) or {}
        else:
            self._manifest = {}

    def _read(self, rel_path: str) -> str:
        """读取 skill 目录下的文件，带缓存。"""
        file_path = self.skill_dir / rel_path
        cache_key = str(file_path)
        if cache_key in self._cache:
            return self._cache[cache_key]

        if not file_path.exists():
            return ""

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            self._cache[cache_key] = content
            return content
        except Exception:
            return ""

    def _resolve_and_read(self, rel_path: str) -> str:
        """解析相对路径（处理 ../_shared/ 引用），返回文件内容。"""
        # 先尝试 skill 目录下
        file_path = self.skill_dir / rel_path
        if file_path.exists():
            return self._read(str(file_path.relative_to(self.base_dir)))

        # 尝试从 base_dir 解析（处理 ../_shared/ 路径）
        resolved = (self.skill_dir / rel_path).resolve()
        if resolved.exists():
            # 转为相对 base_dir 的路径用于缓存
            try:
                cache_rel = str(resolved.relative_to(self.base_dir))
            except ValueError:
                cache_rel = str(resolved)
            # 直接用绝对路径读取
            cache_key = str(resolved)
            if cache_key in self._cache:
                return self._cache[cache_key]
            try:
                with open(resolved, "r", encoding="utf-8") as f:
                    content = f.read()
                self._cache[cache_key] = content
                return content
            except Exception:
                return ""

        return ""


# ============================================
# 便捷函数：直接调用 LLM 执行润色/写作
# ============================================

def run_nature_skill(
    skill_name: str,
    text: str,
    paper_type: str = "research",
    section: str = "",
    language: str = "en",
    journal: str = "generic",
    base_dir: str = "./skills",
    llm_model: str = "qwen2.5:7b",
    llm_base_url: str = "http://172.25.176.1:11434/v1",
    temperature: float = 0.3,
) -> str:
    """加载 Nature skill prompt 并用 LLM 执行，返回结果。

    这是给 tool 调用的便捷封装。
    """
    loader = NatureSkillLoader(skill_name, base_dir=base_dir)
    system_prompt = loader.assemble(
        paper_type=paper_type,
        section=section,
        language=language,
        journal=journal,
    )

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=llm_model,
        temperature=temperature,
        base_url=llm_base_url,
        api_key="ollama",
    )

    from langchain_core.messages import SystemMessage, HumanMessage

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=text),
    ])
    return str(response.content)
