import json
import urllib.parse
import urllib.request
from typing import Any

from langchain_core.tools import tool

from db_tools import (
    MILVUS_COLLECTION,
    add_paper_to_db,
    delete_paper,
    milvus_client,
    retrieve,
)


# ============================================
# 内置核心工具 (保持不变)
# ============================================


@tool
def add_to_db(filename: str) -> str:
    """Add a PDF from the local ./downloads directory into Milvus and OpenSearch."""
    return add_paper_to_db(f"./downloads/{filename}")


@tool
def delete_from_db(filename: str) -> str:
    """Delete one paper from both Milvus and OpenSearch. Use only after explicit user confirmation."""
    return delete_paper(filename)


@tool
def retrieve_papers(query: str, top_k: int = 3) -> str:
    """Retrieve relevant paper chunks from the literature database using hybrid search and reranking."""
    result = retrieve(query, top_k=top_k)
    if not result or not result.strip():
        return "未检索到可用的本地文献片段。"
    return result


@tool
def list_papers() -> str:
    """List all paper filenames currently stored in the literature database."""
    try:
        all_records = milvus_client.query(
            collection_name=MILVUS_COLLECTION,
            filter="filename != ''",
            output_fields=["filename"],
        )
        existing_files = sorted(set(r.get("filename", "") for r in all_records if r.get("filename")))

        if not existing_files:
            return "当前知识库为空。"
        return "\n".join(existing_files)
    except Exception as e:
        return f"当前知识库为空或查询失败: {e}"


@tool
def search_wikipedia(query: str, language: str = "en", sentences: int = 5) -> str:
    """Search Wikipedia as a fallback background source when local paper retrieval is insufficient."""
    safe_language = language if language in {"en", "zh"} else "en"
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "redirects": "1",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": "3",
            "exsentences": str(max(1, min(sentences, 10))),
        }
    )
    url = f"https://{safe_language}.wikipedia.org/w/api.php?{params}"
    request = urllib.request.Request(url, headers={"User-Agent": "paper-agent/1.0"})

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as e:
        return f"Wikipedia 查询失败：{e}"

    pages = payload.get("query", {}).get("pages", {})
    if not pages:
        return "Wikipedia 未找到相关条目。"

    snippets = []
    for page in pages.values():
        title = page.get("title", "Untitled")
        extract = page.get("extract", "").strip()
        if extract:
            snippets.append(f"[Wikipedia] {title}\n{extract}")

    return "\n\n".join(snippets) if snippets else "Wikipedia 未找到可用摘要。"


# ============================================
# 核心工具列表 (内置工具，保持不变)
# ============================================

@tool
def search_google_scholar(
    query: str,
    max_results: int = 10,
    year_low: int = 2022,
    year_high: int = 0,
    sort_by: str = "relevance",
) -> str:
    """Search Google Scholar for the latest papers in a specific field.

    Returns paper titles, authors, year, journal/conference venue, and citation count.
    Best for discovering recent research trends and landmark papers in any discipline.

    Args:
        query: English search keywords, e.g. "protein function prediction deep learning"
        max_results: Number of results (1-20, default 10)
        year_low: Earliest publication year filter (default 2022 for recent papers)
        year_high: Latest year limit (0 = no upper limit)
        sort_by: "relevance" (default) or "date" (newest first)
    """
    import time

    max_results = max(1, min(max_results, 20))

    # 构建年份过滤子句
    search_query = query.strip()
    if year_low:
        if year_high and year_high > 0:
            search_query += f" ({year_low}-{year_high})"
        else:
            search_query += f" ({year_low}-)"

    papers = []
    retries = 0
    max_retries = 2

    while retries <= max_retries:
        try:
            from scholarly import scholarly

            search_iter = scholarly.search_pubs(search_query)

            for i, pub in enumerate(search_iter):
                if i >= max_results:
                    break

                bib = pub.get("bib", {})

                # 作者
                authors_raw = bib.get("author", [])
                author_names = []
                for a in authors_raw[:6]:
                    if isinstance(a, str):
                        author_names.append(a)
                    elif isinstance(a, dict):
                        author_names.append(a.get("name", str(a)))
                authors_str = ", ".join(author_names)
                if len(authors_raw) > 6:
                    authors_str += " et al."

                # 标题
                title = bib.get("title", "N/A")

                # 年份
                year = str(bib.get("pub_year", bib.get("year", "N/A")))

                # 期刊/会议：三级兜底
                journal = bib.get("journal", "") or bib.get("venue", "")
                citation = bib.get("citation", "")
                publisher = bib.get("publisher", "")
                if journal:
                    venue = journal
                elif citation:
                    venue = citation.split(",")[0].strip()
                    if any(w in venue.lower() for w in ("arxiv", "ssrn", "researchgate")):
                        venue = publisher or "N/A"
                else:
                    venue = publisher or "N/A"

                # 引用数
                num_cite = pub.get("num_citations", "")

                # URL
                url = pub.get("pub_url", "") or pub.get("eprint_url", "")

                papers.append({
                    "title": title,
                    "authors": authors_str,
                    "year": year,
                    "venue": venue,
                    "num_citations": str(num_cite) if num_cite else "",
                    "url": url,
                })

                time.sleep(0.3)

            break  # 成功

        except Exception as e:
            retries += 1
            error_msg = str(e)
            if ("429" in error_msg or "CAPTCHA" in error_msg) and retries <= max_retries:
                time.sleep(5 * retries)
                continue
            return f"Google Scholar 搜索失败: {error_msg}"

    if not papers:
        return f"Google Scholar 未找到与 '{query}' 相关的论文。请尝试更宽泛的关键词或去掉年份限制。"

    # 排序
    if sort_by == "date":
        papers.sort(key=lambda p: p["year"], reverse=True)

    # 格式化输出
    lines = [f"🔬 Google Scholar 搜索: '{query}' | 共 {len(papers)} 篇\n"]
    for i, p in enumerate(papers, 1):
        title_line = f"[{p['title']}]({p['url']})" if p["url"] else p["title"]
        venue_year = f"{p['venue']}, {p['year']}"
        cite_str = f" | 被引 {p['num_citations']} 次" if p["num_citations"] else ""
        lines.append(
            f"[{i}] {title_line}\n"
            f"    {p['authors']}\n"
            f"    {venue_year}{cite_str}"
        )

    return "\n\n".join(lines)


CORE_TOOLS = [add_to_db, delete_from_db, retrieve_papers, list_papers, search_wikipedia, search_google_scholar]


# ============================================
# 🖊️ Nature 学术写作工具
# ============================================

@tool
def nature_polishing(
    text: str,
    paper_type: str = "research",
    section: str = "",
    language: str = "en",
    journal: str = "generic",
) -> str:
    """Polish, restructure, or translate academic prose into Nature-journal-level English.

    Uses Nature-journal style guides, section-specific moves, and academic phrase patterns.
    Call this whenever the user asks to polish/rewrite/improve academic/scientific text.
    Examples: polishing manuscript paragraphs, abstracts, introductions, results, discussions,
    conclusions, titles, methods sections, or Chinese-to-English academic translation.

    Args:
        text: The academic text to polish (required)
        paper_type: research / methods / hypothesis / algorithmic / review (default: research)
        section: abstract / intro / results / discussion / conclusion / title / methods (default: auto-detect)
        language: en for English source, zh-to-en for Chinese-to-English translation (default: en)
        journal: nature / nat-comms / generic (default: generic)
    """
    from nature_skill_loader import run_nature_skill

    return run_nature_skill(
        skill_name="nature-polishing",
        text=text,
        paper_type=paper_type,
        section=section,
        language=language,
        journal=journal,
    )


@tool
def nature_writing(
    text: str,
    paper_type: str = "research",
    section: str = "abstract",
    language: str = "en",
    journal: str = "generic",
) -> str:
    """Draft or restructure a section of an academic paper following Nature-journal standards.

    Uses section-specific writing workflows, example patterns, and structural templates.
    Call this when the user asks to draft/write/create a new section of a paper from scratch.
    Supports: abstract, introduction, related-work, method, experiments, discussion, conclusion, title.

    Args:
        text: The user's notes, outline, or draft material to work from (required)
        paper_type: research / methods / hypothesis / algorithmic / review (default: research)
        section: abstract / intro / related-work / method / experiments / discussion / conclusion / title
        language: en for English, zh-to-en for Chinese notes → English writing (default: en)
        journal: nature / nat-comms / generic (default: generic)
    """
    from nature_skill_loader import run_nature_skill

    return run_nature_skill(
        skill_name="nature-writing",
        text=text,
        paper_type=paper_type,
        section=section,
        language=language,
        journal=journal,
    )


CORE_TOOLS = CORE_TOOLS + [nature_polishing, nature_writing]
CORE_TOOLS_BY_NAME = {t.name: t for t in CORE_TOOLS}


# ============================================
# 🔌 Skill 集成层 — 将 Skill Registry 中的 skill 合并进来
# ============================================

def _get_skill_tools() -> list[Any]:
    """从 Skill Registry 获取所有 skill 转换后的 LangChain tools。"""
    try:
        from skill_registry import skill_registry
        if skill_registry.count > 0:
            return skill_registry.get_all_tools()
    except Exception:
        pass
    return []


def get_all_tools() -> list[Any]:
    """获取全部可用工具：核心工具 + 已注册的 Skill 工具。

    这是给 Agent 使用的统一入口。每次调用都会动态合并，
    确保新注册的 skill 能立即生效。

    Returns:
        LangChain tool 对象列表
    """
    return CORE_TOOLS + _get_skill_tools()


def get_tool_by_name(name: str) -> Any:
    """按名称查找工具，先查核心工具，再查 skill 注册表。

    Args:
        name: 工具名称

    Returns:
        对应的 tool 对象，未找到返回 None
    """
    if name in CORE_TOOLS_BY_NAME:
        return CORE_TOOLS_BY_NAME[name]

    try:
        from skill_registry import skill_registry
        tool = skill_registry.get_tool(name)
        if tool is not None:
            return tool
    except Exception:
        pass

    return None


def get_tool_names() -> list[str]:
    """获取所有可用工具的名称列表。"""
    return [t.name for t in get_all_tools()]


def get_tools_description() -> str:
    """生成所有可用工具的描述文本，用于 system prompt。"""
    lines = []
    for t in get_all_tools():
        desc = (t.description or "").split("\n")[0][:80]
        lines.append(f"  • {t.name}: {desc}")

    # 区分核心工具和 skill 工具
    skill_tools = _get_skill_tools()
    if skill_tools:
        lines.append(f"\n(共 {len(CORE_TOOLS)} 个核心工具 + {len(skill_tools)} 个动态加载的 Skill)")

    return "\n".join(lines)


# ============================================
# 向后兼容的别名
# ============================================

# 保持旧的变量名可用，但推荐使用 get_all_tools()
TOOLS = CORE_TOOLS  # 仅包含核心工具，不含动态 skill
TOOLS_BY_NAME = CORE_TOOLS_BY_NAME  # 仅包含核心工具，不含动态 skill
