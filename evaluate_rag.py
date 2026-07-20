# evaluate_rag.py
import os

# 🚨 屏蔽全局代理，确保本地大模型与数据库高速直连
os.environ["HF_HUB_OFFLINE"] = "1"
for k in ["http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
    os.environ.pop(k, None)

import json
import random
import re
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

# 🌟 从你的最新版架构中导入核心组件
from db_tools import (
    milvus_client,
    MILVUS_COLLECTION,
    os_client,
    OS_INDEX,
    dense_embeddings,
    reranker,
    get_recall_k,
    get_rerank_k
)

# ======================================================
# 1. 评估配置
# ======================================================
EVAL_FILE = "eval_dataset.json"
TEST_SAMPLE_SIZE = 30  # 测试题数量
TOP_K = 5              # 评估 Top-5 的召回率和 MRR

# 初始化出题法官 (Qwen)
llm = ChatOpenAI(
    model="qwen2.5:7b",
    temperature=0.3, 
    base_url="http://172.25.176.1:11434/v1",
    api_key="ollama",
)

# ======================================================
# 2. 考卷生成 (提取真实 Hash)
# ======================================================
def generate_eval_dataset():
    """从本地知识库随机抽取切片，由大模型生成严格对应的测试题"""
    print(f"\n[1/3] 🔍 正在从 Milvus 抽取底层数据...")
    
    all_records = milvus_client.query(
        collection_name=MILVUS_COLLECTION,
        filter="filename != ''",
        output_fields=["chunk_hash", "text", "filename"]
    )
    
    if len(all_records) < TEST_SAMPLE_SIZE:
        print(f"⚠️ 库中总切片数不足 {TEST_SAMPLE_SIZE}，将使用全部数据。")
        sample_records = all_records
    else:
        sample_records = random.sample(all_records, TEST_SAMPLE_SIZE)

    print(f"✅ 成功抽取 {len(sample_records)} 个切片。开始生成刁钻提问...")
    
    eval_dataset = []
    for i, record in enumerate(sample_records):
        chunk_hash = record["chunk_hash"]
        text = record["text"]
        
        if len(text) < 100:
            continue
            
        print(f" ├── 📝 生成题目 {i+1}/{len(sample_records)}...")
        prompt = (
            "你是一个严厉的考官。请根据下面的文献片段提出一个具体的学术问题。\n"
            "要求：答案必须就在片段中。只输出 JSON 格式：{\"question\": \"你的问题\"}\n"
            f"【文献】\n{text[:1500]}"
        )
        try:
            res = llm.invoke([HumanMessage(content=prompt)]).content
            json_match = re.search(r'\{.*\}', res, re.DOTALL)
            if json_match:
                question = json.loads(json_match.group()).get("question", "")
                eval_dataset.append({"question": question, "expected_hash": chunk_hash})
        except Exception as e:
            print(f"     ⚠️ 失败: {e}")
            
    with open(EVAL_FILE, "w", encoding="utf-8") as f:
        json.dump(eval_dataset, f, ensure_ascii=False, indent=4)
    print(f"\n🎉 考卷生成完毕！已保存至 {EVAL_FILE}")
    return eval_dataset

# ======================================================
# 3. 核心评估流水线 (完全复刻你 db_tools 的查询逻辑)
# ======================================================
def run_full_pipeline(query: str, top_k: int) -> list[str]:
    """路线 B: 完整的 Dense + BM25 + RRF + BGE-Reranker 流水线"""
    recall_k = get_recall_k(query)
    rerank_k = get_rerank_k(recall_k)

    # 1. BM25 (Sparse)
    bm25_res = os_client.search(
        index=OS_INDEX,
        body={"query": {"match": {"text": query}}, "size": recall_k}
    )
    sparse = [{"chunk_hash": h["_source"]["chunk_hash"], "text": h["_source"]["text"], "score": i} 
              for i, h in enumerate(bm25_res["hits"]["hits"], 1)]

    # 2. Milvus (Dense)
    qvec = dense_embeddings.embed_query(query)
    dense_res = milvus_client.search(
        collection_name=MILVUS_COLLECTION,
        data=[qvec],
        limit=recall_k,
        output_fields=["chunk_hash", "text"]
    )
    dense = [{"chunk_hash": h["entity"]["chunk_hash"], "text": h["entity"]["text"], "score": i} 
             for hits in dense_res for i, h in enumerate(hits, 1)]

    # 3. RRF 融合
    merged = {}
    K = 60
    def add(items):
        for rank, item in enumerate(items, 1):
            key = item["chunk_hash"]
            if key not in merged:
                merged[key] = {"chunk_hash": key, "text": item["text"], "rrf": 0.0}
            merged[key]["rrf"] += 1 / (K + rank)
            
    add(sparse)
    add(dense)
    
    candidates = sorted(merged.values(), key=lambda x: x["rrf"], reverse=True)[:rerank_k]

    # 4. BGE-Reranker 精排
    if not candidates:
        return []
        
    pairs = [[query, c["text"]] for c in candidates]
    scores = reranker.compute_score(pairs)
    if isinstance(scores, float):
        scores = [scores]
        
    for c, s in zip(candidates, scores):
        c["rerank"] = s
        
    candidates.sort(key=lambda x: x["rerank"], reverse=True)
    
    # 返回最终 Top-K 的真实 Hash 列表
    return [c["chunk_hash"] for c in candidates[:top_k]]

# ======================================================
# 4. 双轨算分引擎
# ======================================================
def evaluate_retrieval(eval_dataset):
    print(f"\n[2/3] 🏃 开始极其严格的 Hash 双轨评估 (Top-{TOP_K})...")
    
    total = len(eval_dataset)
    b_hits, b_mrr_sum = 0, 0.0
    f_hits, f_mrr_sum = 0, 0.0
    
    for i, item in enumerate(eval_dataset):
        query = item["question"]
        expected_hash = item["expected_hash"]
        print(f"\n ├── 题目 {i+1}: {query[:35]}...")
        
        # ---------------- 路线 A: 仅 Dense ----------------
        qvec = dense_embeddings.embed_query(query)
        res_a = milvus_client.search(collection_name=MILVUS_COLLECTION, data=[qvec], limit=TOP_K, output_fields=["chunk_hash"])
        hashes_a = [h["entity"]["chunk_hash"] for hits in res_a for h in hits]
        
        if expected_hash in hashes_a:
            b_hits += 1
            rank = hashes_a.index(expected_hash) + 1
            b_mrr_sum += (1.0 / rank)
            print(f"     🟡 [路线A: Dense] 命中! (第 {rank} 名)")
        else:
            print(f"     ⚪ [路线A: Dense] 漏报.")

        # ---------------- 路线 B: Full Pipeline ----------------
        hashes_b = run_full_pipeline(query, TOP_K)
        
        if expected_hash in hashes_b:
            f_hits += 1
            rank = hashes_b.index(expected_hash) + 1
            f_mrr_sum += (1.0 / rank)
            print(f"     🟢 [路线B: Full]  命中! (第 {rank} 名)")
        else:
            print(f"     🔴 [路线B: Full]  漏报.")

    # ---------------- 结算 ----------------
    b_recall = (b_hits / total) * 100 if total > 0 else 0
    b_mrr = (b_mrr_sum / total) if total > 0 else 0
    
    f_recall = (f_hits / total) * 100 if total > 0 else 0
    f_mrr = (f_mrr_sum / total) if total > 0 else 0
    
    print("\n" + "="*60)
    print(" 📊 RAG 混合检索消融实验报告 (Strict Hash Match)")
    print("="*60)
    print(f" [路线 A] 单路稠密 (Milvus Only)")
    print(f"   - Recall@{TOP_K} : {b_recall:.2f}%")
    print(f"   - MRR@{TOP_K}    : {b_mrr:.4f}")
    print("-" * 60)
    print(f" [路线 B] 终极混合 (Dense + BM25 + RRF + BGE-Reranker)")
    print(f"   - Recall@{TOP_K} : {f_recall:.2f}%  (差距: {f_recall - b_recall:+.2f}%)")
    print(f"   - MRR@{TOP_K}    : {f_mrr:.4f}  (差距: {f_mrr - b_mrr:+.4f})")
    print("="*60)

if __name__ == "__main__":
    if not os.path.exists(EVAL_FILE):
        dataset = generate_eval_dataset()
    else:
        print(f"\n[1/3] 📂 发现已有测试集 {EVAL_FILE}，跳过出题...")
        with open(EVAL_FILE, "r", encoding="utf-8") as f:
            dataset = json.load(f)
            
    evaluate_retrieval(dataset)