"""
示例 Skill: arXiv 论文搜索

通过 arXiv API 搜索学术论文，返回标题、作者、摘要等。

注册为 skill 后，Agent 就能自动调用这个工具来搜索最新论文。
"""

import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Optional

from skill_interface import skill


@skill(
    name="arxiv_search",
    description=(
        "在 arXiv 上搜索学术论文。"
        "输入英文关键词，返回相关论文的标题、作者、摘要和发布日期。"
        "适用于查找最新研究、补充本地文献库中没有的论文。"
    ),
    version="1.0.0",
    author="paper_agent",
    source="https://arxiv.org/help/api",
    tags=["research", "paper", "search"],
)
def arxiv_search(
    query: str,
    max_results: int = 5,
    category: Optional[str] = None,
) -> str:
    """在 arXiv 上搜索论文。

    Args:
        query: 英文搜索关键词
        max_results: 最大返回数量 (1~20)
        category: arXiv 分类 (如 cs.AI, cs.CL, q-bio.BM)，可选

    Returns:
        格式化的论文列表
    """
    max_results = max(1, min(max_results, 20))

    # 构建 API 请求
    base_url = "http://export.arxiv.org/api/query"
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    if category:
        params["search_query"] = f"all:{query} AND cat:{category}"

    url = f"{base_url}?{urllib.parse.urlencode(params)}"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "paper-agent/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
    except Exception as e:
        return f"arXiv API 请求失败: {e}"

    # 解析 XML
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    root = ET.fromstring(raw)

    entries = root.findall("atom:entry", ns)
    if not entries:
        return f"arXiv 未找到与 '{query}' 相关的论文。"

    results = []
    for i, entry in enumerate(entries, 1):
        title = entry.findtext("atom:title", "", ns).strip().replace("\n", " ")
        summary = entry.findtext("atom:summary", "", ns).strip().replace("\n", " ")[:300]

        authors = [
            a.findtext("atom:name", "", ns)
            for a in entry.findall("atom:author", ns)
        ]
        authors_str = ", ".join(authors[:5])
        if len(authors) > 5:
            authors_str += f" et al."

        published = entry.findtext("atom:published", "", ns)[:10]

        arxiv_id = entry.findtext("atom:id", "", ns).split("/abs/")[-1]
        link = f"https://arxiv.org/abs/{arxiv_id}"

        results.append(
            f"[{i}] {title}\n"
            f"    作者: {authors_str}\n"
            f"    日期: {published} | {link}\n"
            f"    摘要: {summary}..."
        )

    return "\n\n".join(results)
