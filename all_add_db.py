# batch_ingest.py
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1,172.25.176.1"
os.environ["no_proxy"] = "localhost,127.0.0.1,172.25.176.1,0.0.0.0" # 小写也加一份，确保万无一失
import glob
import hashlib
import pymupdf4llm
from opensearchpy import helpers

# 假设这些依赖、客户端和变量在你的 db_tools 或 config 中已经定义
# 请根据你的实际项目结构调整这些 import
from db_tools import (
    ensure_databases_exist,
    split_markdown_smartly,
    os_client,
    OS_INDEX,
    milvus_client,
    MILVUS_COLLECTION,
    dense_embeddings,
)

# 🌟 从 tools 导入 list_papers
from tools import list_papers
def add_paper_to_db(pdf_path):
    """
    (你提供的核心入库函数)
    """
    ensure_databases_exist()

    filename = os.path.basename(pdf_path)
    md_text = pymupdf4llm.to_markdown(pdf_path)
    
    print(f" ├── 🧠 正在使用大模型提取文献元数据(标题/作者/年份)...")
    try:
        from llm_service import llm
        from langchain_core.messages import HumanMessage
        import json
        prompt = (
            "Extract the following metadata from the provided research paper excerpt: Title, Authors (use 'et al.' if multiple), and Year.\n"
            "Return ONLY a strictly valid JSON object with keys: 'title', 'authors', 'year'. Do not include markdown formatting like ```json.\n\n"
            f"TEXT:\n{md_text[:2500]}"
        )
        res = llm.invoke([HumanMessage(content=prompt)]).content
        
        import re
        json_match = re.search(r'\{.*\}', res, re.DOTALL)
        if json_match:
            meta = json.loads(json_match.group())
            m_title = meta.get("title", filename)
            m_authors = meta.get("authors", "Unknown Author")
            m_year = meta.get("year", "Unknown Year")
        else:
            m_title, m_authors, m_year = filename, "Unknown Author", "Unknown Year"
    except Exception as e:
        print(f"     -> ⚠️ 提取元数据失败: {e}")
        m_title, m_authors, m_year = filename, "Unknown Author", "Unknown Year"
        
    metadata_prefix = f"[Metadata] Title: {m_title} | Authors: {m_authors} | Year: {m_year}"
    print(f"     -> 🏷️ 提取结果: {metadata_prefix}")

    chunks = split_markdown_smartly(md_text, filename, metadata_prefix=metadata_prefix)
    print(f"\n📄 [切分完成] 论文 {filename} 共切分为 {len(chunks)} 个 chunks")

    hashes = [hashlib.md5(c.encode()).hexdigest() for c in chunks]

    print(f" ├── ⏳ 正在调用 Ollama 进行稠密向量化计算...")
    dense_vecs = []
    batch_size = 15  
    
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_vecs = dense_embeddings.embed_documents(batch_chunks)
        dense_vecs.extend(batch_vecs)
        print(f"     -> 向量化进度: {min(i + batch_size, len(chunks))} / {len(chunks)}")

    print(f" ├── 💾 正在写入 OpenSearch (BM25 稀疏库)...")
    actions = []
    for h, c in zip(hashes, chunks):
        actions.append({
            "_index": OS_INDEX,
            "_id": h,
            "_source": {
                "chunk_hash": h,
                "filename": filename,
                "text": c
            }
        })
    helpers.bulk(os_client, actions)

    print(f" ├── 💾 正在准备写入 Milvus (稠密库)...")
    
    if len(dense_vecs) > 0:
        actual_dim = len(dense_vecs[0])
        print(f"     -> 🔍 [维度诊断] 准备入库的真实向量维度是: {actual_dim}")
    else:
        print("     -> ⚠️ [警告] 向量列表为空！")

    milvus_data = [
        {
            "chunk_hash": h,
            "filename": filename,
            "text": c,
            "dense_vector": v
        }
        for h, c, v in zip(hashes, chunks, dense_vecs)
    ]

    try:
        print("     -> ⏳ 正在向 Milvus 发送插入指令...")
        insert_res = milvus_client.insert(MILVUS_COLLECTION, milvus_data)
        print(f"     -> ✅ [Milvus 成功] 成功插入 {insert_res['insert_count']} 条数据。")
    except Exception as e:
        print(f"\n❌ [致命错误] Milvus 插入失败，原因: {e}")
        return f"入库失败：Milvus 异常 -> {e}"

    try:
        print(f" ├── 🔄 正在刷新 OpenSearch 索引...")
        os_client.indices.refresh(index=OS_INDEX)
    except Exception as e:
        print(f"\n❌ [致命错误] OpenSearch 刷新失败，原因: {e}")

    print("-" * 40)
    return f"✔ 入库完成: {filename}"


def batch_ingest_downloads(downloads_dir="./downloads"):
    """
    遍历指定文件夹，进行查重对比后批量入库。
    """
    if not os.path.exists(downloads_dir):
        print(f"📁 文件夹 {downloads_dir} 不存在，请先创建并放入 PDF 文件。")
        return

    # 1. 获取所有待处理的 PDF 文件
    pdf_files = glob.glob(os.path.join(downloads_dir, "*.pdf"))
    
    if not pdf_files:
        print(f"📭 在 {downloads_dir} 中没有找到任何 PDF 文件。")
        return

    print(f"🔍 找到 {len(pdf_files)} 个 PDF 文件，准备进行查重和入库...")

    # 2. 获取库中已存在的文件列表进行防重
    try:
        # 🌟 必须使用 .invoke({}) 来调用 LangChain 的 Tool 对象
        result_str = list_papers.invoke({})
        
        # 将大模型看的字符串，还原回代码能用的列表
        if "当前知识库为空" in result_str:
            existing_files = []
        else:
            existing_files = result_str.split("\n")
            
    except Exception as e:
        print(f"⚠️ 无法获取已存在文件列表，可能会产生重复数据 (错误: {e})")
        existing_files = []

    success_count = 0
    skip_count = 0

    # 3. 遍历执行入库
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        
        # 查重拦截
        if filename in existing_files:
            print(f"⏩ [跳过] {filename} 已在数据库中，无需重复入库。")
            skip_count += 1
            continue
            
        print(f"\n📥 [开始入库] 正在处理: {filename} ...")
        try:
            result = add_paper_to_db(pdf_path)
            print(result)
            success_count += 1
        except Exception as e:
            print(f"❌ [错误] 处理 {filename} 时发生崩溃: {e}")

    # 4. 打印最终统计日志
    print("\n" + "="*50)
    print(f"🎉 批量入库任务执行完毕！")
    print(f"📊 统计摘要:")
    print(f"   - 扫描到文件总数: {len(pdf_files)}")
    print(f"   - 成功新增入库数: {success_count}")
    print(f"   - 命中已存在跳过: {skip_count}")
    print("="*50)

if __name__ == "__main__":
    # 直接运行该文件即可触发批量入库
    batch_ingest_downloads("./downloads")