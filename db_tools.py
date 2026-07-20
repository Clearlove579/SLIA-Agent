import os
os.environ["HF_HUB_OFFLINE"] = "1"
for k in [
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
]:
    os.environ.pop(k, None)
import re
import hashlib
import pymupdf4llm

from opensearchpy import OpenSearch, helpers
from pymilvus import MilvusClient, DataType

from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from FlagEmbedding import FlagReranker

# ======================================================
# 1. CONFIG
# ======================================================
MILVUS_COLLECTION = "paper_dense_db"
OS_INDEX = "paper_sparse_db"

dense_embeddings = OllamaEmbeddings(
    model="bge-m3",
    base_url="http://172.25.176.1:11434"
)

reranker = FlagReranker(
    "BAAI/bge-reranker-v2-m3",
    use_fp16=True
)

milvus_client = MilvusClient("http://localhost:19530")

os_client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    use_ssl=False,
    verify_certs=False
)

# ======================================================
# 2. ADAPTIVE RECALL STRATEGY (优化重排池容量)
# ======================================================
def get_recall_k(query: str):
    q_len = len(query)

    scientific_keywords = [
        "protein", "gene", "gnn", "embedding", "model",
        "graph", "prediction", "function", "dataset",
        "蛋白", "论文", "机制"
    ]

    if q_len < 10:
        return 40
    if any(k.lower() in query.lower() for k in scientific_keywords):
        return 50
    return 30


def get_rerank_k(recall_k):
    # 🌟 优化：扩大精排候选池，充分释放 Cross-Encoder 模型从粗排大熔炉里挑金子的能力
    # 比如 recall_k = 50 时，送入 30 个给重排模型做深度语义交叉打分
    return min(30, max(15, recall_k - 10))

# ======================================================
# 3. INIT DB
# ======================================================
def ensure_databases_exist():
    # ---------------- Milvus ----------------
    if not milvus_client.has_collection(MILVUS_COLLECTION):
        schema = milvus_client.create_schema()

        schema.add_field(
            field_name="chunk_hash",
            datatype=DataType.VARCHAR,
            max_length=64,
            is_primary=True
        )

        schema.add_field("filename", DataType.VARCHAR, max_length=255)
        schema.add_field("text", DataType.VARCHAR, max_length=65535)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=1024)

        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_type="AUTOINDEX",
            metric_type="COSINE"
        )

        milvus_client.create_collection(
            collection_name=MILVUS_COLLECTION,
            schema=schema,
            index_params=index_params
        )

    # ---------------- OpenSearch ----------------
    if not os_client.indices.exists(index=OS_INDEX):
        os_client.indices.create(
            index=OS_INDEX,
            body={
                "mappings": {
                    "properties": {
                        "chunk_hash": {"type": "keyword"},
                        "filename": {"type": "keyword"},
                        "text": {"type": "text"}
                    }
                }
            }
        )

# ======================================================
# 4. CHUNKING (找回并固化核心学术切片逻辑)
# ======================================================
def split_markdown_smartly(md_text, filename, metadata_prefix=""):
    chunks = []
    paper_title = os.path.splitext(filename)[0]

    prefix = f"{metadata_prefix}\nPaper Title: {paper_title}\n" if metadata_prefix else f"Paper Title: {paper_title}\n"

    # --- 1. 强力保护 Abstract 不被切碎 ---
    abstract_pattern = re.compile(r'(?i)(?:^|\n)(#*\s*\**Abstract\**.*?\n)(.*?)(?=\n#|\n\*\*|\Z)', re.DOTALL)
    match = abstract_pattern.search(md_text)
    if match:
        chunks.append(f"{prefix}{match.group(1).strip()}\n{match.group(2).strip()}")
        md_text = md_text[:match.start()] + md_text[match.end():]

    # --- 2. 深度处理并拼入标题前缀的表格 ---
    segments = md_text.split("\n\n")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)

    for seg in segments:
        if not seg.strip():
            continue

        if "|" in seg and re.search(r'\|.*\|', seg):
            rows = seg.strip().split('\n')
            if len(rows) > 2:
                header = rows[0] + "\n" + rows[1]
                for i in range(2, len(rows)):
                    chunks.append(f"{prefix}Table Header:\n{header}\nRow Data:\n{rows[i]}")
            continue

        for c in splitter.split_text(seg):
            chunks.append(f"{prefix}{c}")

    return chunks

# ======================================================
# 5. INGESTION (BATCH + DUAL WRITE)
# ======================================================
def add_paper_to_db(pdf_path):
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
        
        # 尝试正则匹配 JSON 对象防格式错误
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

    # 调用恢复后的智能切分策略，并将元数据注入 chunk 头
    chunks = split_markdown_smartly(md_text, filename, metadata_prefix=metadata_prefix)

    print(f"\n📄 [切分完成] 论文 {filename} 共切分为 {len(chunks)} 个 chunks")

    # ---------------- hash ----------------
    hashes = [
        hashlib.md5(c.encode()).hexdigest()
        for c in chunks
    ]

    # ---------------- dense embedding (🌟 核心优化：分批防卡死) ----------------
    print(f" ├── ⏳ 正在调用 Ollama 进行稠密向量化计算...")
    dense_vecs = []
    batch_size = 15  # 每次只塞给 Ollama 15个片段，兼顾速度与稳定性
    
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        # 分批向 Ollama 请求向量
        batch_vecs = dense_embeddings.embed_documents(batch_chunks)
        dense_vecs.extend(batch_vecs)
        # 打印进度，让你知道程序依然活着
        print(f"     -> 向量化进度: {min(i + batch_size, len(chunks))} / {len(chunks)}")

    # ---------------- OpenSearch bulk ----------------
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

    # ---------------- Milvus batch insert ----------------
    print(f" ├── 💾 正在准备写入 Milvus (稠密库)...")
    
    # 🚨 终极诊断：透视向量的真实维度！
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

    # 🚨 加强防弹玻璃：捕获 Milvus 底层崩溃
    try:
        print("     -> ⏳ 正在向 Milvus 发送插入指令...")
        insert_res = milvus_client.insert(MILVUS_COLLECTION, milvus_data)
        print(f"     -> ✅ [Milvus 成功] 成功插入 {insert_res['insert_count']} 条数据。")
    except Exception as e:
        print(f"\n❌ [致命错误] Milvus 插入失败，原因: {e}")
        return f"入库失败：Milvus 异常 -> {e}"

    # 🚨 捕获 OpenSearch 刷新崩溃
    try:
        print(f" ├── 🔄 正在刷新 OpenSearch 索引...")
        os_client.indices.refresh(index=OS_INDEX)
    except Exception as e:
        print(f"\n❌ [致命错误] OpenSearch 刷新失败，原因: {e}")

    print("-" * 40)
    return f"✔ 入库完成: {filename}"

# ======================================================
# 6. DELETE
# ======================================================
def delete_paper(filename):
    ensure_databases_exist()

    milvus_client.delete(
        MILVUS_COLLECTION,
        filter=f'filename == "{filename}"'
    )

    os_client.delete_by_query(
        index=OS_INDEX,
        body={"query": {"term": {"filename": filename}}}
    )

    os_client.indices.refresh(index=OS_INDEX)

    return f"✔ 删除完成: {filename}"

# ======================================================
# 7. RETRIEVAL PIPELINE (CORE)
# ======================================================
def retrieve(query: str, top_k=3):
    ensure_databases_exist()

    recall_k = get_recall_k(query)
    rerank_k = get_rerank_k(recall_k)

    print(f"\n🔍 query: {query}")
    print(f"📊 recall_k={recall_k}, rerank_k={rerank_k}")

    # ================= BM25 =================
    bm25_res = os_client.search(
        index=OS_INDEX,
        body={
            "query": {"match": {"text": query}},
            "size": recall_k
        }
    )

    sparse = [
        {
            "chunk_hash": h["_source"]["chunk_hash"],
            "filename": h["_source"]["filename"],
            "text": h["_source"]["text"],
            "score": i
        }
        for i, h in enumerate(bm25_res["hits"]["hits"], 1)
    ]

    # ================= Dense =================
    qvec = dense_embeddings.embed_query(query)

    dense_res = milvus_client.search(
        collection_name=MILVUS_COLLECTION,
        data=[qvec],
        anns_field="dense_vector",
        search_params={"metric_type": "COSINE"},
        limit=recall_k,
        output_fields=["chunk_hash", "filename", "text"]
    )

    dense = []
    for hits in dense_res:
        for i, h in enumerate(hits, 1):
            dense.append({
                "chunk_hash": h["entity"]["chunk_hash"],
                "filename": h["entity"]["filename"],
                "text": h["entity"]["text"],
                "score": i
            })

    # ================= RRF =================
    merged = {}
    K = 60

    def add(items):
        for rank, item in enumerate(items, 1):
            key = item["chunk_hash"]
            if key not in merged:
                merged[key] = {
                    "filename": item["filename"],
                    "text": item["text"],
                    "rrf": 0.0
                }
            merged[key]["rrf"] += 1 / (K + rank)

    add(sparse)
    add(dense)

    # 🌟 享受调整后的合理截断深度
    candidates = sorted(
        merged.values(),
        key=lambda x: x["rrf"],
        reverse=True
    )[:rerank_k]

    # ================= Reranker =================
    pairs = [[query, c["text"]] for c in candidates]

    scores = reranker.compute_score(pairs)

    if isinstance(scores, float):
        scores = [scores]

    for c, s in zip(candidates, scores):
        c["rerank"] = s

    candidates.sort(key=lambda x: x["rerank"], reverse=True)

    # ================= OUTPUT =================
    return "\n\n".join([
        f"【来源文献: {c['filename']} | 精排得分={c['rerank']:.3f}】\n{c['text']}"
        for c in candidates[:top_k]
    ])

# ======================================================
if __name__ == "__main__":
    add_paper_to_db("./downloads/test_paper.pdf")