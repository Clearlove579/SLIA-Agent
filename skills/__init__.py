"""
Skills 包 — 自动发现和导出所有 skill 模块。

将新的 skill 文件放入此目录，即可被自动发现并注册:
    skills/
    ├── __init__.py       ← 本文件：自动扫描逻辑
    ├── arxiv_search.py   ← 示例：arXiv 论文搜索
    └── my_custom.py      ← 你自己的 skill

注意：
    1. 文件名不要以 _ 开头
    2. 每个模块应导出一个 BaseSkill 子类实例
    3. 推荐使用 @skill 装饰器创建 skill
"""

import importlib
import os
from typing import Optional

from skill_interface import BaseSkill


def discover_skills(package_dir: Optional[str] = None) -> list[BaseSkill]:
    """自动发现 skills 包下的所有 skill 实例。

    扫描当前目录下所有非私有的 .py 模块，
    导入并提取其中的 BaseSkill 实例。

    Returns:
        发现的所有 BaseSkill 实例列表
    """
    if package_dir is None:
        package_dir = os.path.dirname(__file__) or "."

    skills: list[BaseSkill] = []
    imported: set[str] = set()

    for fname in sorted(os.listdir(package_dir)):
        if fname.startswith("_") or not fname.endswith(".py"):
            continue

        mod_name = fname[:-3]  # 去掉 .py

        try:
            mod = importlib.import_module(f"skills.{mod_name}")
        except ImportError:
            # 回退：用文件路径直接加载
            import importlib.util

            fpath = os.path.join(package_dir, fname)
            spec = importlib.util.spec_from_file_location(
                f"skills.{mod_name}", fpath
            )
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

        for attr_name in dir(mod):
            obj = getattr(mod, attr_name)
            if isinstance(obj, BaseSkill) and obj.name not in imported:
                skills.append(obj)
                imported.add(obj.name)

    return skills


# 自动暴露所有已发现的 skill
_discovered = discover_skills()
for _skill in _discovered:
    globals()[_skill.name] = _skill

__all__ = list(globals().get(s.name, None) and s.name for s in _discovered)
