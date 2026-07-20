"""
示例 Skill: PubMed 文献搜索

通过 NCBI Entrez API 搜索 PubMed 生物医学文献。

这是一个展示如何从网上获取 skill 模式的示例 —
你可以把整个文件上传到 GitHub Gist，然后其他人通过 URL 加载:
    registry.load_from_url("https://gist.githubusercontent.com/.../pubmed_search.py")
"""

import json
import urllib.parse
import urllib.request
from typing import Optional

from skill_interface import skill


@skill(
    name="pubmed_search",
    description=(
        "在 PubMed 生物医学文献数据库中搜索论文。"
        "输入英文关键词，返回相关论文的标题、作者、期刊和 PMID。"
        "适用于生物信息学、蛋白质功能预测等生命科学领域。"
    ),
    version="1.0.0",
    author="paper_agent",
    source="https://eutils.ncbi.nlm.nih.gov/",
    tags=["research", "paper", "biomedical", "search"],
)
def pubmed_search(
    query: str,
    max_results: int = 5,
) -> str:
    """在 PubMed 中搜索文献。

    Args:
        query: 英文搜索关键词
        max_results: 最大返回数量 (1~10)

    Returns:
        格式化的论文列表
    """
    max_results = max(1, min(max_results, 10))

    # Step 1: Search — 获取 PMID 列表
    search_params = urllib.parse.urlencode({
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
    })
    search_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{search_params}"

    try:
        req = urllib.request.Request(search_url, headers={"User-Agent": "paper-agent/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            search_data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return f"PubMed 搜索失败: {e}"

    pmids = search_data.get("esearchresult", {}).get("idlist", [])
    if not pmids:
        return f"PubMed 未找到与 '{query}' 相关的论文。"

    # Step 2: Fetch — 获取论文摘要
    fetch_params = urllib.parse.urlencode({
        "db": "pubmed",
        "id": ",".join(pmids),
        "rettype": "abstract",
        "retmode": "xml",
    })
    fetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{fetch_params}"

    try:
        req = urllib.request.Request(fetch_url, headers={"User-Agent": "paper-agent/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
    except Exception as e:
        return f"PubMed 获取摘要失败: {e}"

    # 简单解析 XML (提取标题、作者、摘要)
    import xml.etree.ElementTree as ET
    root = ET.fromstring(raw)

    results = []
    for i, article in enumerate(root.findall(".//PubmedArticle"), 1):
        pmid_elem = article.find(".//PMID")
        pmid = pmid_elem.text if pmid_elem is not None else "N/A"

        title_elem = article.find(".//ArticleTitle")
        title = title_elem.text if title_elem is not None else "N/A"

        abstract_elem = article.find(".//AbstractText")
        abstract = (
            abstract_elem.text[:300] if abstract_elem is not None and abstract_elem.text
            else "无摘要"
        )

        authors = []
        for author in article.findall(".//Author"):
            last = author.findtext("LastName", "")
            fore = author.findtext("ForeName", "")
            if last:
                authors.append(f"{last} {fore}")
        authors_str = ", ".join(authors[:5])
        if len(authors) > 5:
            authors_str += " et al."

        journal_elem = article.find(".//Journal/Title")
        journal = journal_elem.text if journal_elem is not None else "N/A"

        year_elem = article.find(".//PubDate/Year")
        year = year_elem.text if year_elem is not None else "N/A"

        link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

        results.append(
            f"[{i}] {title}\n"
            f"    作者: {authors_str}\n"
            f"    期刊: {journal} ({year}) | {link}\n"
            f"    摘要: {abstract}..."
        )

    return "\n\n".join(results)
