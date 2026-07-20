"""
示例 Skill: 文本处理工具集

提供论文写作中常用的文本处理功能。
"""

import re
from typing import Optional

from skill_interface import BaseSkill


class WordCountSkill(BaseSkill):
    """统计文本字数、词数的 skill。

    使用 BaseSkill 继承方式创建 (相比装饰器，适合有状态的复杂 skill)。
    """

    name = "word_counter"
    description = (
        "统计文本的字数、词数和段落数。"
        "输入一段文本，返回统计信息。适用于检查论文章节长度。"
    )
    version = "1.0.0"
    author = "paper_agent"
    tags = ["text", "writing", "utility"]

    def execute(self, text: str, lang: str = "auto") -> str:
        """统计文本的各项指标。

        Args:
            text: 要统计的文本
            lang: 语言 ('zh'/'en'/'auto')，默认自动检测
        """
        if not text.strip():
            return "文本为空，无法统计。"

        chars_total = len(text)
        chars_no_space = len(text.replace(" ", "").replace("\n", ""))

        paragraphs = [p for p in text.split("\n\n") if p.strip()]

        # 简单的语言检测
        if lang == "auto":
            chinese_chars = len(re.findall(r"[一-鿿]", text))
            lang = "zh" if chinese_chars > len(text) * 0.3 else "en"

        if lang == "zh":
            words = len(re.findall(r"[一-鿿]", text))
            words += len(re.findall(r"[a-zA-Z0-9]+", text))
        else:
            words = len(re.findall(r"[a-zA-Z0-9]+(?:'[a-zA-Z]+)?", text))

        sentences = len(re.findall(r"[。！？.!?\n]", text)) or 1

        return (
            f"📊 文本统计结果:\n"
            f"  • 总字符数: {chars_total}\n"
            f"  • 不含空格: {chars_no_space}\n"
            f"  • 词数 (~{lang}): {words}\n"
            f"  • 句子数: {sentences}\n"
            f"  • 段落数: {len(paragraphs)}\n"
            f"  • 预估阅读时间: {max(1, words // 200)} 分钟"
        )


class CitationFormatterSkill(BaseSkill):
    """格式化引用的 skill。"""

    name = "citation_formatter"
    description = (
        "将论文引用信息格式化为标准 BibTeX 格式。"
        "输入标题、作者、年份等信息，返回 BibTeX 条目。"
    )
    version = "1.0.0"
    author = "paper_agent"
    tags = ["text", "writing", "citation"]

    def execute(
        self,
        title: str,
        authors: str,
        year: str = "",
        journal: str = "",
        doi: str = "",
        arxiv_id: Optional[str] = None,
    ) -> str:
        """生成 BibTeX 引用格式。

        Args:
            title: 论文标题
            authors: 作者 (用 ' and ' 分隔)
            year: 发表年份
            journal: 期刊/会议名称
            doi: DOI 号
            arxiv_id: arXiv ID (可选)
        """
        key = ""
        first_author = authors.split(" and ")[0].split(",")[0].split()[-1].lower()
        key = f"{first_author}{year}"

        entry_type = "article"

        lines = [f"@{entry_type}{{{key}}},"]
        lines.append(f"  title = {{{title}}},")
        lines.append(f"  author = {{{authors}}},")
        if year:
            lines.append(f"  year = {{{year}}},")
        if journal:
            lines.append(f"  journal = {{{journal}}},")
        if doi:
            lines.append(f"  doi = {{{doi}}},")
        if arxiv_id:
            lines.append(f"  archivePrefix = {{arXiv}},")
            lines.append(f"  eprint = {{{arxiv_id}}},")
        lines.append("}")

        return "\n".join(lines)


# 导出 skill 实例
word_counter = WordCountSkill()
citation_formatter = CitationFormatterSkill()
